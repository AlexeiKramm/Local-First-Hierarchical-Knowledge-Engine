import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Any

# Ensure the project root is on the path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# We will use the FastMCP wrapper from the official Anthropic SDK
# Install via: pip install mcp
from mcp.server.fastmcp import FastMCP
from pydantic import BeforeValidator, Field

from diary_search.opening import DEFAULT_WINDOW_CHARS, open_item
from diary_search.service import SearchService
from diary_search.settings import load_embedding_settings
from diary_search.types import (
    DEFAULT_LIMIT,
    LEVEL_FILTERS,
    MAX_LIMIT,
    ROLE_FILTERS,
    SEARCH_MODES,
    VECTORS_FILE_NAME,
    EmbeddingSettings,
    SearchRequest,
)
from mcp_server.agent_guide import MANUAL, SERVER_INSTRUCTIONS
from mcp_server.auth import BearerAuthMiddleware, MissingPasswordError, resolve_password
from mcp_server.db import (
    DatabaseError,
    get_db_connection,
    get_entity_profile as db_get_entity_profile,
    get_raw_entries_by_date,
    get_summary as db_get_summary,
    list_entity_profiles,
    list_raw_dates,
    list_summaries as db_list_summaries,
    list_week_ends,
)
from mcp_server.periods import (
    get_closest_files,  # noqa: F401  (still importable from here, as before)
    missing_period_hint,
    parse_date_bound,
    parse_date_range,
)
from mcp_server.responses import (
    DEFAULT_MAX_CHARS,
    RAW_ENTRY_OVERHEAD_CHARS,
    SUMMARY_FIELDS,
    SUMMARY_METADATA_FIELDS,
    as_list,
    char_budget,
    check_paging,
    compact_summary,
    entity_not_found,
    find_entity,
    page_evidence,
    page_raw_day,
    raw_truncation,
    summary_truncation,
    to_json,
)
from mcp_server.search import (
    describe_unindexed,
    find_unindexed,
    hits_per_year,
    search_index,
    search_user_messages,
)

# Define the server. Clients that support it show the instructions to the model at
# connection time; for the others, the tool descriptions stand on their own.
mcp = FastMCP("Personal Historian Diary MCP", instructions=SERVER_INSTRUCTIONS, dependencies=["mcp"])

# ─── Path Configuration ───────────────────────────────────────────────────────
# Data directory at the project root
BASE_DIR = Path(__file__).resolve().parent.parent / "data"
CONFIG_FILE = BASE_DIR.parent / "config" / "ingest_config.json"
ENV_FILE = BASE_DIR.parent / ".env"
# ─── Database Connection ──────────────────────────────────────────────────────
DB_PATH_ENV = "DIARY_DB_PATH"


def resolve_db_path(configured: str | None) -> str:
    """Choose the database file.

    Args:
        configured: Value of DIARY_DB_PATH, or None or blank when it is not set.

    Returns:
        The default data/diary.db, or the configured path. A relative path counts from
        the project root, because MCP clients start the server from their own folder.

    Raises:
        FileNotFoundError: If the configured file does not exist. SQLite would otherwise
            create an empty database there and every tool would report no data.
    """
    if not configured or not configured.strip():
        return str(BASE_DIR / "diary.db")
    path = BASE_DIR.parent / Path(configured.strip()).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{DB_PATH_ENV} points to {path}, which does not exist.")
    return str(path)


_DB_PATH = resolve_db_path(None)
_db_conn: sqlite3.Connection | None = None
_search_service: SearchService | None = None


def _get_search_service() -> SearchService:
    """Return the lazily initialised SearchService for the current database."""
    global _search_service
    if _search_service is not None:
        return _search_service

    vectors_path = Path(_DB_PATH).resolve().with_name(VECTORS_FILE_NAME)
    problem: str | None = None
    try:
        settings = load_embedding_settings(CONFIG_FILE, ENV_FILE, os.environ)
    except ValueError as exc:
        settings = EmbeddingSettings()
        problem = str(exc)

    _search_service = SearchService(vectors_path, settings, problem=problem)
    return _search_service

def _get_db() -> sqlite3.Connection:
    """Get or lazily initialize the database connection.

    Returns the existing connection if still open, or attempts to reconnect.
    Prints errors to stderr so MCP client logs capture them.

    Returns:
        An active sqlite3.Connection.

    Raises:
        RuntimeError: If the connection cannot be established.
    """
    global _db_conn
    if _db_conn is not None:
        try:
            _db_conn.execute("SELECT 1")
            return _db_conn
        except sqlite3.Error:
            _db_conn.close()
            _db_conn = None

    try:
        _db_conn = get_db_connection(_DB_PATH)
        _db_conn.execute("SELECT 1")
        return _db_conn
    except (DatabaseError, sqlite3.Error) as e:
        db_path_str = str(_DB_PATH)
        print(f"WARN: Read-write connection failed ({e}), trying read-only...", file=sys.stderr)
        try:
            uri_path = db_path_str.replace("\\", "/")
            if ":" in uri_path and not uri_path.startswith("/"):
                uri_path = "/" + uri_path
            _db_conn = sqlite3.connect(f"file://{uri_path}?mode=ro", uri=True)
            _db_conn.row_factory = sqlite3.Row
            _db_conn.execute("SELECT 1")
            return _db_conn
        except sqlite3.Error as e2:
            print(f"ERROR: Failed to connect to database at {_DB_PATH}: {e2}", file=sys.stderr)
            raise RuntimeError(f"Database connection unavailable: {e2}") from e2



# ─── Helper Functions ─────────────────────────────────────────────────────────

LEVELS = ("day", "week", "month", "year")
ENTITY_MODES = ("full", "arc", "mentions")
RAW_ROLES = ("all", "user", "assistant")
SUMMARY_SOURCES = tuple(f"summary_{level}" for level in LEVELS)
SEARCH_SCOPES = {
    "user": ("raw",),
    "all": ("raw", *SUMMARY_SOURCES),
    "raw": ("raw",),
    "summaries": SUMMARY_SOURCES,
    **{level: (f"summary_{level}",) for level in LEVELS},
}

# Parameter types shared by several tools. An enum goes into the schema the model
# sees, but the tools validate it, so a wrong value gets a short, helpful message.
LevelParam = Annotated[str, Field(json_schema_extra={"enum": list(LEVELS)})]
StringList = Annotated[list[str], BeforeValidator(as_list)]
OptionalStringList = Annotated[list[str] | None, BeforeValidator(lambda v: None if v is None else as_list(v))]
MaxChars = Annotated[int, Field(description="Approximate output limit in characters; 0 = no limit.")]
DateFrom = Annotated[str | None, Field(description="Earliest date: YYYY-MM-DD, YYYY-MM or YYYY.")]
DateTo = Annotated[str | None, Field(description="Latest date, inclusive; same formats.")]

# Finding unindexed entries compares all IDs, so the answer is kept until the
# database changes. data_version changes when another process writes to the file.
_unindexed_cache: tuple[tuple[int, int, int], list[tuple[str, str]]] | None = None


def _get_unindexed(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Return content missing from the search index, cached per database state."""
    global _unindexed_cache
    key = (id(conn), conn.execute("PRAGMA data_version").fetchone()[0], conn.total_changes)
    if _unindexed_cache is None or _unindexed_cache[0] != key:
        _unindexed_cache = (key, find_unindexed(conn))
    return _unindexed_cache[1]


def _available_range(everything: list[str]) -> str:
    """Finish a "nothing found" sentence with the range that does have data."""
    return f" in that range. Available: {everything[0]} to {everything[-1]}." if everything else "."


def _no_match_advice(query: str, scope: str, has_date_range: bool) -> str:
    """Suggest what to try next, based on why this search may have missed."""
    advice = []
    if scope == "user" and len(query.split()) > 1:
        advice.append("this scope matches the exact phrase, so search one distinctive word")
    if has_date_range:
        advice.append("drop the date range")
    if scope == "user":
        advice.append("try scope='summaries', where the topic may be worded differently")
    else:
        advice.append("try scope='user', which also matches inside words")
    advice.append("try a synonym or a shorter word stem")
    return "No matches. Next: " + "; ".join(advice) + "."

# ─── MCP Tools ────────────────────────────────────────────────────────────────
# structured_output=False: otherwise FastMCP sends every response twice, once as
# text and once wrapped in {"result": ...}, and some clients show both.

@mcp.tool(structured_output=False)
def get_diary_architecture_help() -> str:
    """
    Returns the diary manual: reading depth per kind of question, summary fields, examples.

    WHEN TO USE: once, before the first broad or multi-step diary question. Skip it for a simple
    lookup, or if you have already read it in this conversation.
    """
    return MANUAL


@mcp.tool(structured_output=False)
def list_entities() -> str:
    """
    Lists every person tracked in the diary, most-mentioned first.

    WHEN TO USE: "who are the important people?", or to find someone you only know by role.
    If you have a name or nickname, call get_entity_profile directly; it resolves both.

    RETURNS: JSON array of {id, mentions, role}. `role` appears only where one is recorded.
    """
    try:
        profiles = list_entity_profiles(_get_db())
    except RuntimeError as e:
        return f"ERROR: {e}"
    except DatabaseError:
        return "ERROR: Could not read entity profiles from database."

    if not profiles:
        return "No entity profiles found."

    entities = []
    for p in profiles:
        entity = {"id": p.id, "mentions": p.stable_facts.get("mention_count", len(p.timestamped_knowledge))}
        if p.role_in_authors_life:
            entity["role"] = p.role_in_authors_life
        entities.append(entity)

    entities.sort(key=lambda x: -x["mentions"])
    return to_json(entities)


@mcp.tool(structured_output=False)
def get_entity_profile(
    entity_id: Annotated[str, Field(description="ID, name or nickname.")],
    as_of_date: Annotated[
        str | None, Field(description="YYYY-MM-DD. Hides evidence after this date.")
    ] = None,
    mode: Annotated[
        str,
        Field(
            description="'arc' = relationship narrative, 'mentions' = dated evidence, 'full' = both.",
            json_schema_extra={"enum": list(ENTITY_MODES)},
        ),
    ] = "full",
    max_chars: MaxChars = DEFAULT_MAX_CHARS,
    offset: Annotated[int, Field(description="Evidence entries to skip, for paging.")] = 0,
) -> str:
    """
    Fetches what the diary records about one person: relationship arc and dated evidence, oldest first.

    WHEN TO USE: any question about a specific person or how a relationship changed.
    For the full story of an event, take its date to get_summary or get_raw_entry.

    RETURNS: JSON with `arc_summary` and/or `evidence_log`. An entry's `valid_from` is the diary day
    it comes from, unless `source_entries` lists other days. If the log is cut off, `next` says how
    to get the rest.
    """
    if mode not in ENTITY_MODES:
        return f"ERROR: Unknown mode '{mode}'. Valid: 'full', 'arc', 'mentions'."
    if error := check_paging(max_chars, offset):
        return error

    try:
        as_of = parse_date_bound(as_of_date, "as_of_date", end=True)
        conn = _get_db()
        profile = db_get_entity_profile(conn, entity_id)
        if profile is None:
            all_profiles = list_entity_profiles(conn)
            profile = find_entity(entity_id, all_profiles)
            if profile is None:
                return entity_not_found(entity_id, all_profiles)
    except (ValueError, RuntimeError) as e:
        return f"ERROR: {e}"
    except DatabaseError:
        return f"ERROR: Database error while retrieving entity profile for '{entity_id}'."

    # The ID shows whom a nickname resolved to; the aliases are useful search terms.
    result: dict[str, Any] = {"id": profile.id}
    if profile.aliases:
        result["aliases"] = profile.aliases
    if mode in ("full", "arc"):
        result["arc_summary"] = profile.relationship_arc_summary
        if not profile.relationship_arc_summary:
            result["arc_note"] = "No arc narrative exists for this person. Use the evidence log (mode='mentions')."
    if mode in ("full", "mentions"):
        result |= page_evidence(profile.to_dict()["timestamped_knowledge"], as_of, max_chars, offset)
    return to_json(result)


@mcp.tool(structured_output=False)
def get_summary(
    level: LevelParam,
    target_dates: Annotated[
        StringList,
        Field(
            description='Period starts: day/week "2024-11-04", month "2024-11", year "2024". '
            "Batch several in one call."
        ),
    ],
    fields: Annotated[
        OptionalStringList,
        Field(
            description='Return only these fields, e.g. ["summary","key_events","scalar_metrics"]. '
            "Much smaller; good for scanning many periods."
        ),
    ] = None,
    max_chars: MaxChars = DEFAULT_MAX_CHARS,
) -> str:
    """
    Reads AI-written diary summaries of days, weeks, months or years.

    This is the main source for most questions. One summary is roughly 2,000-6,000 tokens.

    WHEN TO USE: any question about a period ("how was my January?", "what was 2023 like?").
    Start one level above the question and go down only as far as needed. Each summary's
    `source_units` lists the periods one level down: pass them to the next call.
    Not for keywords (search_full_text) or people (get_entity_profile).

    You can request likely dates without listing them first. A period that does not exist returns
    "not_found" with a `smart_fallback_hint` naming the nearest ones, or the week that contains it.

    RETURNS: JSON array, one item per date: {request, status, data}. If the output limit is
    reached, the last item has status "truncated" and says how to continue.
    """
    if level not in LEVELS:
        return f"ERROR: Invalid level '{level}'. Choose 'day', 'week', 'month', 'year'."
    if error := check_paging(max_chars):
        return error
    target_dates = as_list(target_dates)
    if not target_dates:
        return "ERROR: target_dates is empty. Pass at least one period, e.g. [\"2024-11\"] for level 'month'."
    if fields is not None:
        fields = as_list(fields)
        if unknown := [name for name in fields if name not in SUMMARY_FIELDS]:
            return f"ERROR: Unknown fields: {', '.join(unknown)}. Valid: {', '.join(SUMMARY_FIELDS)}."

    try:
        conn = _get_db()
        available_periods = db_list_summaries(conn, level)
        week_ends = list_week_ends(conn) if level == "week" else None
    except RuntimeError as e:
        return f"ERROR: {e}"
    except DatabaseError as e:
        return f"ERROR: Could not list summaries: {e}"

    responses: list[dict[str, Any]] = []
    used, budget = 0, char_budget(max_chars)
    metadata_note_due = fields is None
    for position, period in enumerate(target_dates):
        item: dict[str, Any] = {"request": period}
        try:
            summary = db_get_summary(conn, level, period)
        except DatabaseError as e:
            # One damaged record should not cost the agent the other periods.
            item |= {"status": "error", "error": str(e)}
        else:
            if summary is None:
                hint = missing_period_hint(level, period, available_periods, week_ends)
                item |= {"status": "not_found", "smart_fallback_hint": hint}
            else:
                item |= {"status": "success", **compact_summary(summary, fields)}
                if metadata_note_due:
                    item["omitted"] = f"Processing metadata; to see it, pass fields={list(SUMMARY_METADATA_FIELDS)}"
                    metadata_note_due = False

        used += len(to_json(item)) + 1
        if responses and used > budget:
            responses.append(summary_truncation(target_dates, position))
            break
        responses.append(item)

    return to_json(responses)


@mcp.tool(structured_output=False)
def list_summary_files(level: LevelParam, date_from: DateFrom = None, date_to: DateTo = None) -> str:
    """
    Lists which summaries exist at a level, as period starts to pass to get_summary.

    WHEN TO USE: to see how far the diary reaches or where it has gaps. You do not need it before
    every get_summary call. For days and weeks, pass date_from/date_to; the full day list is long.

    RETURNS: JSON with `level`, `total_files` and `files`. With a date range, `files` holds every
    period that overlaps it.
    """
    if level not in LEVELS:
        return f"ERROR: Invalid level '{level}'. Choose 'day', 'week', 'month', 'year'."

    try:
        start, end = parse_date_range(date_from, date_to)
        conn = _get_db()
        periods = db_list_summaries(conn, level, start, end)
        if not periods:
            return f"No summaries found at the '{level}' level" + _available_range(db_list_summaries(conn, level))
    except (ValueError, RuntimeError) as e:
        return f"ERROR: {e}"
    except DatabaseError as e:
        return f"ERROR: Could not list summaries: {e}"
    return to_json({"level": level, "total_files": len(periods), "files": periods})


@mcp.tool(structured_output=False)
def list_raw_files(date_from: DateFrom = None, date_to: DateTo = None) -> str:
    """
    Lists the days that have raw diary entries.

    WHEN TO USE: "which days did I write?", or to check the coverage of a period. Pass
    date_from/date_to; the full list is long. You do not need it before get_raw_entry.

    RETURNS: JSON with `total_files` and `files` ("YYYY-MM-DD" strings).
    """
    try:
        start, end = parse_date_range(date_from, date_to)
        conn = _get_db()
        dates = list_raw_dates(conn, start, end)
        if not dates:
            return "No raw entries found" + _available_range(list_raw_dates(conn))
    except (ValueError, RuntimeError) as e:
        return f"ERROR: {e}"
    except DatabaseError as e:
        return f"ERROR: Could not list raw entry dates: {e}"
    return to_json({"total_files": len(dates), "files": dates})


@mcp.tool(structured_output=False)
def get_raw_entry(
    target_dates: Annotated[StringList, Field(description='Days, e.g. ["2024-11-08"].')],
    role: Annotated[
        str,
        Field(
            description="'user' = only the user's own messages. Usually far smaller than 'all', "
            "which includes the AI assistant's replies.",
            json_schema_extra={"enum": list(RAW_ROLES)},
        ),
    ] = "all",
    max_chars: MaxChars = DEFAULT_MAX_CHARS,
    offset: Annotated[
        int, Field(description="Characters of the first date to skip. Use the value a truncated response gives.")
    ] = 0,
) -> str:
    """
    Reads the verbatim diary messages of specific days: the user's words and the AI's replies.

    WHEN TO USE: questions about one specific day, exact quotes, or a key event that the day
    summary does not explain. Read the day summary first. A typical day is about 5,000 tokens, but
    some exceed 200,000, so request few days and prefer role="user".

    User messages can contain pasted text, including AI output. Check before quoting them as the
    user's own thoughts.

    RETURNS: JSON array, one item per date: {request, status, data: {date, entries}}. Missing days
    are "not_found" with the nearest dates in `smart_fallback_hint`. If the output limit is
    reached, the last item has status "truncated" and gives the offset to continue from.
    """
    if role not in RAW_ROLES:
        return f"ERROR: Unknown role '{role}'. Valid: 'all', 'user', 'assistant'."
    if error := check_paging(max_chars, offset):
        return error
    target_dates = as_list(target_dates)
    if not target_dates:
        return "ERROR: target_dates is empty. Pass at least one day, e.g. [\"2024-11-08\"]."

    responses: list[dict[str, Any]] = []
    budget = char_budget(max_chars)
    try:
        conn = _get_db()
        available_dates = list_raw_dates(conn)
        for position, day in enumerate(target_dates):
            if budget <= 0:
                responses.append(raw_truncation(target_dates, position, 0, None, role))
                break
            entries = get_raw_entries_by_date(conn, day)
            if not entries:
                hint = missing_period_hint("day", day, available_dates)
                responses.append({"request": day, "status": "not_found", "smart_fallback_hint": hint})
                budget -= len(hint)
                continue

            wanted = [e for e in entries if role in ("all", e.role)]
            day_chars = sum(len(e.text) for e in wanted)
            # offset belongs to the first date only; later days start at the top.
            skip = offset if position == 0 else 0
            page, stopped_at = page_raw_day(wanted, skip, budget)
            budget -= sum(len(e["text"]) + RAW_ENTRY_OVERHEAD_CHARS for e in page)

            item: dict[str, Any] = {"request": day, "status": "success", "data": {"date": day, "entries": page}}
            if len(wanted) < len(entries):
                item["omitted"] = f"{len(entries) - len(wanted)} messages by other roles; role='all' shows them"
            if skip and skip >= day_chars:
                item["note"] = f"offset={skip} is past the end of this day ({day_chars} characters)."
            responses.append(item)
            if stopped_at is not None:
                responses.append(raw_truncation(target_dates, position, stopped_at, day_chars, role))
                break
    except RuntimeError as e:
        return f"ERROR: {e}"
    except DatabaseError as e:
        return f"ERROR: Could not query raw entries: {e}"

    return to_json(responses)


@mcp.tool(structured_output=False)
def search_full_text(
    query: Annotated[str, Field(description="One distinctive word works best.")],
    scope: Annotated[
        str,
        Field(
            description="'user' = the user's own messages; 'raw' = messages by user and AI; "
            "'summaries' = all summary levels, or one of day/week/month/year; 'all' = everything.",
            json_schema_extra={"enum": list(SEARCH_SCOPES)},
        ),
    ] = "user",
    fuzzy_threshold: Annotated[int, Field(description="Ignored; kept for compatibility.")] = 80,
    context_chars: Annotated[int, Field(description="Characters shown on each side of a match.")] = 150,
    date_from: DateFrom = None,
    date_to: DateTo = None,
    limit: Annotated[int, Field(description="Max results per page; 0 = only count.")] = 50,
    offset: Annotated[int, Field(description="Results to skip, for paging.")] = 0,
) -> str:
    """
    Finds every place a word appears in the diary, with a short excerpt and date for each.

    WHEN TO USE: "did I ever mention X?", "when did I first bring up Y?", or to find the dates of
    a topic. Then read those dates with get_summary or get_raw_entry.

    MATCHING depends on scope:
      - "user": the query as one exact phrase, also inside longer words; oldest first.
      - other scopes: entries with any word that starts with a query word; most relevant first.
    There is no synonym or typo matching. Try related words, in every language the user writes in.

    RETURNS: JSON with `total_hits` (all matches, not just those shown), `truncated`, and `results`
    of {level, date, context}, where >>word<< marks the match. When truncated, `note` gives the
    next offset and `hits_by_year` shows where to narrow. An `index_warning` means that some
    entries could not be searched: do not conclude that something was never mentioned.
    """
    query = query.strip()
    if scope not in SEARCH_SCOPES:
        return to_json({"error": f"Unknown scope '{scope}'.", "valid_scopes": list(SEARCH_SCOPES)})
    if limit < 0 or offset < 0 or context_chars < 0:
        return to_json({"error": "limit, offset and context_chars cannot be negative."})
    if not query:
        return to_json({
            "query": query, "scope": scope, "total_hits": 0, "truncated": False,
            "note": "The query is empty. Pass a word to search for.", "results": [],
        })

    warning = None
    try:
        start, end = parse_date_range(date_from, date_to)
        conn = _get_db()
        if scope == "user":
            dates, results = search_user_messages(conn, query, start, end, context_chars, limit, offset)
        else:
            sources = SEARCH_SCOPES[scope]
            dates, results = search_index(conn, query, sources, start, end, context_chars, limit, offset)
            warning = describe_unindexed(_get_unindexed(conn), sources, start, end)
    except (ValueError, RuntimeError) as e:
        return to_json({"error": str(e)})
    except sqlite3.Error as e:
        return to_json({"error": f"Search failed: {e}"})

    total, shown_to = len(dates), offset + len(results)
    response: dict[str, Any] = {
        "query": query, "scope": scope, "total_hits": total, "truncated": shown_to < total,
    }
    if warning:
        response["index_warning"] = warning
    if total == 0:
        response["note"] = _no_match_advice(query, scope, bool(start or end))
    elif shown_to < total:
        # limit=0 asks only for the count, so there is no next page to offer.
        if limit:
            response["note"] = (
                f"Showing {len(results)} of {total} hits. Next page: offset={shown_to}. "
                "Or narrow with date_from/date_to."
            )
        response["hits_by_year"] = hits_per_year(dates)
    elif not results:
        response["note"] = f"offset={offset} is past the last hit."
    response["results"] = results
    return to_json(response)


@mcp.tool(structured_output=False)
def search_diary(
    query: Annotated[
        str,
        Field(
            description="Write it like the diary itself: people, places, things and feelings, "
            "not 'when did I ...'. 1 to 2,000 characters."
        ),
    ],
    mode: Annotated[
        str,
        Field(
            description="'hybrid' (default) combines words and meaning and works best for most topics "
            "and events; 'meaning' searches by meaning only for feelings, themes and indirect phrasing.",
            json_schema_extra={"enum": list(SEARCH_MODES)},
        ),
    ] = "hybrid",
    date_from: DateFrom = None,
    date_to: DateTo = None,
    level: Annotated[
        str,
        Field(
            description="'raw' for messages, 'summaries' for all summary levels, or one of day/week/month/year.",
            json_schema_extra={"enum": list(LEVEL_FILTERS)},
        ),
    ] = "raw",
    role: Annotated[
        str,
        Field(
            description="For raw entries only: 'both', 'user' or 'assistant'. Ignored for summaries.",
            json_schema_extra={"enum": list(ROLE_FILTERS)},
        ),
    ] = "both",
    limit: Annotated[int, Field(description="Maximum results to return (1 to 100).")] = DEFAULT_LIMIT,
) -> str:
    """
    Searches the diary by words and meaning, returning a ranked list of candidate entries.

    WHEN TO USE:
      - mode="hybrid" (default): most questions about a topic or an event. Found the most in testing.
      - mode="meaning": feelings, themes and things rarely named directly.
      - For names, exact terms, "did I ever mention X", or finding/counting every mention, use
        search_full_text instead.

    HOW TO QUERY: Write the query like the diary itself (people, places, things, feelings), not as
    a question ("when did I ..."). For open questions such as "situations where I felt sad", send
    several differently worded queries, raise limit to 30 or more, and combine the results with day
    and week summaries, because search returns the best matches, not every match. Use
    level="summaries" for periods and themes.

    RETURNS: JSON with `query`, `mode`, `searched_by`, optional `warning`/`index_warning`/`note`,
    and `results` of {id, level, role (raw only), date, matched_by, snippet}. Results are
    candidates: read snippet, date and role, then open only what looks relevant with open_entry(id).
    Prefer open_entry to get_raw_entry for a single message, because a whole day can be huge. User
    messages can hold pasted text.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        return to_json({"error": "query must not be empty (1 to 2,000 characters)."})
    if len(cleaned_query) > 2000:
        return to_json({"error": "query is too long (maximum 2,000 characters)."})
    if mode not in SEARCH_MODES:
        return to_json({
            "error": (
                f"Unknown mode '{mode}'. Valid: {', '.join(SEARCH_MODES)}. "
                "For exact word search, use search_full_text."
            )
        })
    if level not in LEVEL_FILTERS:
        return to_json({"error": f"Unknown level '{level}'. Valid: {', '.join(LEVEL_FILTERS)}."})
    if role not in ROLE_FILTERS:
        return to_json({"error": f"Unknown role '{role}'. Valid: {', '.join(ROLE_FILTERS)}."})
    if isinstance(limit, bool) or limit < 1 or limit > MAX_LIMIT:
        return to_json({"error": f"limit must be between 1 and {MAX_LIMIT}."})

    try:
        start, end = parse_date_range(date_from, date_to)
        conn = _get_db()
        request = SearchRequest(
            query=cleaned_query,
            date_from=start,
            date_to=end,
            level=level,
            role=role,
            limit=limit,
            mode=mode,
        )
        response = _get_search_service().search(conn, request)
        if response["searched_by"] != "meaning":
            try:
                index_warning = describe_unindexed(_get_unindexed(conn), SEARCH_SCOPES[level], start, end)
            except sqlite3.Error:
                # The results are fine; only the check for gaps failed, for example on a damaged summary.
                index_warning = "Could not check whether the word index is complete."
            if index_warning:
                # Keep keys ordered consistently with index_warning before note and results.
                ordered: dict[str, Any] = {
                    "query": response["query"],
                    "mode": response["mode"],
                    "searched_by": response["searched_by"],
                }
                if "warning" in response:
                    ordered["warning"] = response["warning"]
                ordered["index_warning"] = index_warning
                if "note" in response:
                    ordered["note"] = response["note"]
                ordered["results"] = response["results"]
                response = ordered
    except (ValueError, RuntimeError) as exc:
        return to_json({"error": str(exc)})
    except sqlite3.Error as exc:
        return to_json({"error": f"Search failed: {exc}"})

    return to_json(response)


@mcp.tool(structured_output=False)
def open_entry(
    id: Annotated[
        str,
        Field(
            description="Entry or summary id returned by search_diary, e.g. 'abc123', "
            "'abc123@12000' or 'day:2024-05-01'."
        ),
    ],
    offset: Annotated[
        int | None,
        Field(description="Start reading a raw entry at this exact character offset."),
    ] = None,
    window_chars: Annotated[
        int,
        Field(description="Characters to return for a raw entry (default 20,000); 0 returns the whole entry."),
    ] = DEFAULT_WINDOW_CHARS,
) -> str:
    """
    Opens one raw diary entry or summary by the id returned by search_diary.

    WHEN TO USE: after search_diary, to read only the entries whose snippet, date and role look
    relevant. Prefer open_entry to get_raw_entry for a single message, because a whole day can be
    huge. User messages can hold pasted text; check before quoting them as the user's own words.

    RETURNS: For a raw entry, JSON {id, level, date, time, role, source, source_file, text}. Long
    entries are windowed (a '@position' suffix in id centres the window near the match; pass offset
    to page through `previous`/`next`, or window_chars=0 for the full text). For a summary, the
    same compact fields as get_summary.
    """
    try:
        conn = _get_db()
    except RuntimeError as exc:
        return f"ERROR: {exc}"

    result = open_item(conn, id, offset=offset, window_chars=window_chars)
    if isinstance(result, str):
        return result
    return to_json(result)


# @mcp.tool()  # TEMPORARILY DISABLED to prevent LLM confusion
def _get_summary_dict(conn: sqlite3.Connection, level: str, period_start: str) -> dict | None:
    """Get a summary dict from the DB by level and period start."""
    summary = db_get_summary(conn, level, period_start)
    if summary is None:
        return None
    return summary.to_dict()

def search_timeline(query: str, level: str = "month") -> str:
    """
    Scan chronological summaries at a specific level for substring matches in KEY_EVENTS.
    Args:
        query: Substring keyword (e.g. "burnout", "vacation"). Case insensitive.
        level: "day", "week", "month", or "year". Defaults to "month".
    """
    if level not in ("day", "week", "month", "year"):
        return f"ERROR: Invalid level '{level}'."

    try:
        conn = _get_db()
    except RuntimeError as e:
        return f"ERROR: {e}"

    periods = db_list_summaries(conn, level)
    query_lower = query.lower()
    matches = []

    for period_start in periods:
        summary = _get_summary_dict(conn, level, period_start)
        if summary is None:
            continue

        events = summary.get("key_events") or summary.get("KEY_EVENTS") or []
        event_text = ""
        if isinstance(events, list):
            event_text = " ".join([
                e.get("description", str(e)) if isinstance(e, dict) else str(e)
                for e in events
            ]).lower()

        if query_lower in event_text:
            matches.append({
                "file": f"{period_start}.json",
                "matched_events": events
            })

    if not matches:
        return f"No matches found across '{level}' summaries containing the keyword '{query}'."

    return json.dumps({
        "query": query,
        "level": level,
        "total_matches": len(matches),
        "results": matches
    }, indent=2)

# @mcp.tool()  # TEMPORARILY DISABLED to prevent LLM confusion
def scan_scalar_metrics(level: str = "week") -> str:
    """
    Retrieves scalar trends (Energy Level, Social Connectedness, Forward Momentum) over time for a given level.
    Great for assessing overall well-being vectors without needing heavy summary contexts.
    """
    if level not in ("day", "week", "month", "year"):
        return f"ERROR: Invalid level '{level}'."

    try:
        conn = _get_db()
    except RuntimeError as e:
        return f"ERROR: {e}"

    periods = db_list_summaries(conn, level)
    results = []

    for period_start in periods:
        summary = _get_summary_dict(conn, level, period_start)
        if summary is None:
            continue
        metrics = summary.get("scalar_metrics") or summary.get("SCALAR_METRICS") or {}
        results.append({
            "file": f"{period_start}.json",
            "metrics": metrics
        })

    return json.dumps(results, indent=2)


# @mcp.tool()  # TEMPORARILY DISABLED to prevent LLM confusion
def scan_narrative_threads(level: str = "month") -> str:
    """
    Scans NARRATIVE_THREADS across summary files at a specific level to map open/closed life arcs.
    Especially useful to find out when a long-running thread started or resolved.
    Args:
        level: "day", "week", "month", or "year". Defaults to "month".
    """
    if level not in ("day", "week", "month", "year"):
        return f"ERROR: Invalid level '{level}'."

    try:
        conn = _get_db()
    except RuntimeError as e:
        return f"ERROR: {e}"

    periods = db_list_summaries(conn, level)
    all_threads = []

    for period_start in periods:
        summary = _get_summary_dict(conn, level, period_start)
        if summary is None:
            continue
        threads = summary.get("narrative_threads") or summary.get("NARRATIVE_THREADS") or []
        for thread in threads:
            if isinstance(thread, dict):
                all_threads.append({
                    **thread,
                    "found_in_file": f"{period_start}.json"
                })

    if not all_threads:
        return f"No narrative threads found across '{level}' summaries."

    return json.dumps({
        "level": level,
        "total_thread_entries": len(all_threads),
        "threads": all_threads
    }, indent=2)


HTTP_HOST = "0.0.0.0"
HTTP_PORT = 8008


def run_http(password: str) -> None:
    """Serve the tools over streamable HTTP, for web and network clients.

    Args:
        password: Shared secret that every request must carry as a Bearer token.
    """
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    mcp.settings.transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=False,
        allowed_hosts=["*"],
        allowed_origins=["*"],
    )
    mcp.settings.stateless_http = True  # match Open WebUI's connect-per-request pattern

    print(f"[Diary MCP] Starting Streamable HTTP server on http://{HTTP_HOST}:{HTTP_PORT}/mcp ...")
    app = BearerAuthMiddleware(mcp.streamable_http_app(), password)
    uvicorn.run(app, host=HTTP_HOST, port=HTTP_PORT)


def main(argv: list[str] | None = None) -> None:
    """Start the server in the requested mode.

    Args:
        argv: Command-line arguments, or None to read them from the command line.
    """
    global _DB_PATH
    parser = argparse.ArgumentParser(description="Diary MCP server.")
    parser.add_argument(
        "--mode", choices=("http", "stdio"), default="http",
        help="http (default) serves the network on port 8008 and needs a password; "
        "stdio is for clients that start the server",
    )
    mode = parser.parse_args(argv).mode
    try:
        _DB_PATH = resolve_db_path(os.environ.get(DB_PATH_ENV))
    except FileNotFoundError as error:
        parser.error(str(error))

    if mode == "stdio":
        # stdout carries the protocol here, so nothing else may be printed to it.
        mcp.run(transport="stdio")
    else:
        try:
            password = resolve_password(BASE_DIR.parent / ".env")
        except MissingPasswordError as error:
            parser.error(str(error))
        run_http(password)


if __name__ == "__main__":
    main()
