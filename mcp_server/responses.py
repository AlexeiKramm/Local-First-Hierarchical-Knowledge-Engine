"""
mcp_server/responses.py
=======================
Builds the tool responses: compact JSON, output limits and paging.

The rule throughout is that nothing disappears silently. Whatever is shortened
or left out is named in the response, together with the call that returns it.
"""

from __future__ import annotations

import difflib
import json
from typing import Any

from diary_core.schema import EntityProfile, RawEntry, SummaryUnit

# About 25k tokens. Common clients cut or reject tool results near this size, and
# then the agent cannot reach the rest. Paging keeps everything reachable.
DEFAULT_MAX_CHARS = 90_000
MIN_MAX_CHARS = 1_000
# JSON keys, timestamps and source names that accompany each raw message.
RAW_ENTRY_OVERHEAD_CHARS = 120

# How a summary was generated, not what happened. Left out unless asked for.
SUMMARY_METADATA_FIELDS = (
    "thinking_trace", "source_entry_count", "source_hash", "token_count_input", "token_count_output",
    "model_used", "mode", "processing_time_seconds", "timestamp_processed",
)
SUMMARY_FIELDS = tuple(SummaryUnit.__dataclass_fields__)


# ─── General ──────────────────────────────────────────────────────────────────

def to_json(data: Any) -> str:
    """Serialize a response in the fewest tokens that lose nothing.

    Indentation and ``\\uXXXX`` escapes cost tokens without telling a model
    anything. The encode step replaces broken characters (lone surrogates),
    which would otherwise crash the transport.

    Args:
        data: Any JSON-serializable value.

    Returns:
        Compact JSON text.
    """
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text.encode("utf-8", errors="replace").decode("utf-8")


def as_list(value: Any) -> list[str]:
    """Accept a bare value where a list is expected, a common model mistake.

    Args:
        value: A list, a string (commas separate items), a number or None.

    Returns:
        A list of strings.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def check_paging(max_chars: int, offset: int = 0) -> str | None:
    """Return an error message for unusable paging values, or None."""
    if max_chars < 0 or offset < 0:
        return "ERROR: max_chars and offset cannot be negative. max_chars=0 means no limit."
    return None


def char_budget(max_chars: int) -> float:
    """Convert max_chars to a character budget, where 0 means unlimited."""
    return max(max_chars, MIN_MAX_CHARS) if max_chars else float("inf")


# ─── Summaries ────────────────────────────────────────────────────────────────

def compact_summary(summary: SummaryUnit, fields: list[str] | None) -> dict[str, Any]:
    """Select the summary fields to return.

    Args:
        summary: The stored summary.
        fields: Field names to return as they are, or None for all diary content.

    Returns:
        {"data": ...}, plus "empty_fields" naming content fields that hold
        nothing, so the agent can tell "not recorded" from "not shown".
    """
    record = summary.to_dict()
    if fields is not None:
        return {"data": {name: record[name] for name in fields}}
    content = {name: value for name, value in record.items() if name not in SUMMARY_METADATA_FIELDS}
    empty = [name for name, value in content.items() if value in (None, "", [], {})]
    result: dict[str, Any] = {"data": {name: value for name, value in content.items() if name not in empty}}
    if empty:
        result["empty_fields"] = empty
    return result


def summary_truncation(target_dates: list[str], position: int) -> dict[str, Any]:
    """Build the final item that announces periods left out by the output limit.

    Args:
        target_dates: All requested periods.
        position: Index of the first period that is not shown.

    Returns:
        A "truncated" item with the period to continue from.
    """
    next_date = target_dates[position]
    return {
        "status": "truncated",
        "next_date": next_date,
        "next": f"Output limit reached; the last {len(target_dates) - position} of {len(target_dates)} requested "
                f"periods are not shown. Repeat the call with target_dates starting at {next_date}, or pass "
                "fields=[...] to fit more per call.",
    }


# ─── Raw entries ──────────────────────────────────────────────────────────────

def page_raw_day(entries: list[RawEntry], skip: int, budget: float) -> tuple[list[dict[str, Any]], int | None]:
    """Take the part of one day's messages that fits the budget.

    A single message can be larger than any reasonable response, so the position
    counts characters rather than messages, and a message can be split.

    Args:
        entries: The day's messages in order.
        skip: Characters of message text already read.
        budget: Characters available, including per-message overhead.

    Returns:
        The messages (split ones carry "partial": true), and the character
        position where the page stopped, or None if the day is complete.
    """
    page: list[dict[str, Any]] = []
    position = 0
    for entry in entries:
        entry_end = position + len(entry.text)
        if skip and entry_end <= skip:
            position = entry_end
            continue
        room = budget - RAW_ENTRY_OVERHEAD_CHARS
        if page and room <= 0:
            return page, position
        begin = max(0, skip - position)
        remaining = len(entry.text) - begin
        # At least one character, or a tiny budget would repeat the same page forever.
        end = begin + (remaining if room >= remaining else max(1, int(room)))
        message = {
            "time": entry.time, "source": entry.source, "source_file": entry.source_file,
            "role": entry.role, "text": entry.text[begin:end],
        }
        if begin or end < len(entry.text):
            message["partial"] = True
        page.append(message)
        if end < len(entry.text):
            return page, position + end
        budget -= remaining + RAW_ENTRY_OVERHEAD_CHARS
        position = entry_end
    return page, None


def raw_truncation(
    target_dates: list[str], position: int, next_offset: int, day_chars: int | None, role: str
) -> dict[str, Any]:
    """Build the final item that announces unread raw text and how to continue.

    Args:
        target_dates: All requested days.
        position: Index of the day where reading stopped.
        next_offset: Characters of that day already shown.
        day_chars: Total characters of that day, if known.
        role: The role filter in use.

    Returns:
        A "truncated" item with the day and offset to continue from.
    """
    day = target_dates[position]
    later = len(target_dates) - position - 1
    where = f"character {next_offset} of {day_chars} in {day}" if day_chars else f"the start of {day}"
    advice = " role=\"user\" would leave out the AI's replies." if role == "all" else ""
    return {
        "status": "truncated",
        "next_date": day,
        "next_offset": next_offset,
        "next": f"Output limit reached at {where}; {later} later dates not shown. To continue, repeat the call "
                f"with target_dates starting at {day} and offset={next_offset}.{advice}",
    }


# ─── People ───────────────────────────────────────────────────────────────────

def _normalize_name(name: str) -> str:
    """Reduce "Anna-Maria K", "anna_maria_k" and similar spellings to one form."""
    return " ".join(name.replace("_", " ").replace("-", " ").casefold().split())


def find_entity(name: str, profiles: list[EntityProfile]) -> EntityProfile | None:
    """Find a profile by ID, display name or alias, ignoring case and separators.

    Args:
        name: What the agent asked for.
        profiles: All entity profiles.

    Returns:
        The matching profile, or None.
    """
    wanted = _normalize_name(name)
    # IDs win over aliases: one person's ID can be another person's alias.
    for profile in profiles:
        if wanted in (_normalize_name(profile.id), _normalize_name(profile.display_name)):
            return profile
    for profile in profiles:
        if wanted in map(_normalize_name, profile.aliases):
            return profile
    return None


def entity_not_found(name: str, profiles: list[EntityProfile]) -> str:
    """Build the not-found message, naming similarly spelled people if any.

    Args:
        name: What the agent asked for.
        profiles: All entity profiles.

    Returns:
        An error message with the next steps.
    """
    wanted = _normalize_name(name)
    spellings = {_normalize_name(n): p.id for p in profiles for n in (*p.aliases, p.display_name, p.id)}
    matches = difflib.get_close_matches(wanted, spellings, n=5, cutoff=0.7)
    # Edit distance misses a first name on its own, so shared words count too.
    matches += [spelling for spelling in spellings if set(wanted.split()) & set(spelling.split())]
    similar = list(dict.fromkeys(spellings[match] for match in matches))[:5]
    hint = f"Similar IDs: {', '.join(similar)}. " if similar else ""
    return (
        f"ERROR: Entity ID or alias '{name}' not found. {hint}"
        "Call list_entities() to see available IDs. "
        "People without a profile can still be found with search_full_text()."
    )


def page_evidence(
    entries: list[dict[str, Any]], as_of: str | None, max_chars: int, offset: int
) -> dict[str, Any]:
    """Select and compact the part of an evidence log that fits the output limit.

    Args:
        entries: The person's timestamped_knowledge as dicts.
        as_of: Hide entries after this day (YYYY-MM-DD), or None.
        max_chars: Output limit, 0 for none.
        offset: Entries to skip.

    Returns:
        Response keys: evidence_total, evidence_log, and notes where needed.
    """
    visible = sorted(
        (e for e in entries if as_of is None or e["valid_from"][:10] <= as_of), key=lambda e: e["valid_from"]
    )
    page: list[dict[str, Any]] = []
    used, budget = 0, char_budget(max_chars)
    for entry in visible[offset:]:
        compact = _compact_evidence(entry)
        used += len(to_json(compact)) + 1
        if page and used > budget:
            break
        page.append(compact)

    result: dict[str, Any] = {"evidence_total": len(visible)}
    if len(entries) > len(visible):
        result["hidden_by_as_of_date"] = len(entries) - len(visible)
    result["evidence_log"] = page
    shown_to = offset + len(page)
    if shown_to < len(visible):
        result["next"] = (
            f"Output limit reached after entry {shown_to} of {len(visible)}. "
            f"Repeat the call with offset={shown_to} for the rest."
        )
    elif offset and not page:
        result["next"] = f"offset={offset} is past the end; there are {len(visible)} entries."
    return result


def _compact_evidence(entry: dict[str, Any]) -> dict[str, Any]:
    """Drop empty keys, and source days that only repeat valid_from."""
    compact = {key: value for key, value in entry.items() if value not in (None, "", [])}
    # Sources are stored as "2024-03-01.json", from when entries were files.
    sources = [name.removesuffix(".json") for name in entry["source_entries"]]
    compact.pop("source_entries", None)
    if sources and sources != [entry["valid_from"]]:
        compact["source_entries"] = sources
    return compact
