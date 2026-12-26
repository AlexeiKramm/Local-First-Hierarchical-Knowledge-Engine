"""
mcp_server/search.py
====================
Queries behind the search_full_text tool.

Two search methods exist, and they match differently:

* ``search_user_messages`` scans raw_entry with LIKE. It finds the query as an
  exact piece of text anywhere, even inside a word, and always sees every entry.
* ``search_index`` uses the FTS5 index. It finds words that start with the query
  words, ranked by relevance, but only in entries that have been indexed.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from itertools import islice
from typing import Any

# Private-use characters that wrap each match while an excerpt is being cut.
# ">>" cannot serve here, because pasted code and quoted mail contain it.
_MARK_OPEN, _MARK_CLOSE = "\ue000", "\ue001"
_MARKED = re.compile(f"{_MARK_OPEN}(.*?){_MARK_CLOSE}", re.DOTALL)
MAX_EXCERPT_CANDIDATES = 50

LATEST_DATE = "9999-12-31"


def search_user_messages(
    conn: sqlite3.Connection,
    query: str,
    date_from: str | None,
    date_to: str | None,
    context_chars: int,
    limit: int,
    offset: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Find the user's own messages that contain the query text, oldest first.

    Args:
        conn: Open database connection.
        query: Text to find, matched case-insensitively as one phrase.
        date_from: Earliest date, YYYY-MM-DD, or None.
        date_to: Latest date, YYYY-MM-DD, or None.
        context_chars: Characters to keep on each side of the match.
        limit: Maximum results to build.
        offset: Number of hits to skip.

    Returns:
        The dates of all hits, and the results for the requested page.

    Raises:
        sqlite3.Error: If the database cannot be read.
    """
    # SQLite's LIKE ignores case only for ASCII, so "Äiti" would miss "äiti".
    variants = {query} if query.isascii() else {query, query.lower(), query.upper(), query.capitalize()}
    patterns = [f"%{_escape_like(v)}%" for v in sorted(variants)]
    like = " OR ".join(["text LIKE ? ESCAPE '\\'"] * len(patterns))
    hits = conn.execute(
        f"""
        SELECT rowid, date FROM raw_entry
        WHERE role = 'user' AND ({like}) AND date >= ? AND date <= ?
        ORDER BY date, time, rowid
        """,
        [*patterns, date_from or "", date_to or LATEST_DATE],
    ).fetchall()

    matcher = re.compile(re.escape(query), re.IGNORECASE)
    results = []
    # Texts can be 200 KB each, so only those on this page are loaded.
    for rowid, entry_date in hits[offset:offset + limit]:
        text = conn.execute("SELECT text FROM raw_entry WHERE rowid = ?", (rowid,)).fetchone()[0]
        marked = matcher.sub(lambda m: f"{_MARK_OPEN}{m[0]}{_MARK_CLOSE}", text)
        results.append({"level": "raw", "date": entry_date, "context": excerpt(marked, context_chars)})
    return [entry_date for _, entry_date in hits], results


def search_index(
    conn: sqlite3.Connection,
    query: str,
    source_types: tuple[str, ...],
    date_from: str | None,
    date_to: str | None,
    context_chars: int,
    limit: int,
    offset: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Search the FTS5 index, best match first.

    Args:
        conn: Open database connection.
        query: One or more words. An entry matches if any word matches.
        source_types: content_fts.source_type values to include.
        date_from: Earliest date, YYYY-MM-DD, or None.
        date_to: Latest date, YYYY-MM-DD, or None.
        context_chars: Characters to keep on each side of the match.
        limit: Maximum results to build.
        offset: Number of hits to skip.

    Returns:
        The dates of all hits, and the results for the requested page.

    Raises:
        sqlite3.Error: If the index cannot be read.
    """
    # Month and year summaries are dated "2024-11" and "2024", so the bounds are
    # cut to the same length: a search from 2024-11-08 still covers "2024-11".
    where = f"""
        content_fts MATCH ? AND source_type IN ({",".join("?" * len(source_types))})
        AND date >= substr(?, 1, length(date)) AND date <= substr(?, 1, length(date))
    """
    params = [build_fts_query(query), *source_types, date_from or "", date_to or LATEST_DATE]
    dates = [row[0] for row in conn.execute(f"SELECT date FROM content_fts WHERE {where}", params)]
    rows = conn.execute(
        f"""
        SELECT source_type, source_id, date, highlight(content_fts, 3, ?, ?)
        FROM content_fts WHERE {where}
        ORDER BY rank, rowid LIMIT ? OFFSET ?
        """,
        [_MARK_OPEN, _MARK_CLOSE, *params, limit, offset],
    ).fetchall()

    results = []
    for source_type, source_id, entry_date, marked in rows:
        hit = {"level": source_type.removeprefix("summary_"), "date": entry_date}
        if source_type == "raw":
            # Tells the agent whether the user or the AI assistant wrote it.
            author = conn.execute("SELECT role FROM raw_entry WHERE id = ?", (source_id,)).fetchone()
            hit["role"] = author[0] if author else "unknown"
        hit["context"] = excerpt(marked, context_chars)
        results.append(hit)
    return dates, results


def build_fts_query(query: str) -> str:
    """Build an FTS5 query that matches any word starting with a query word.

    Each word is quoted, because unquoted punctuation ("self-care", "C++") and
    the words AND, OR and NOT are FTS5 syntax and would raise an error.

    Args:
        query: User-supplied search text.

    Returns:
        An FTS5 MATCH expression.
    """
    return " OR ".join('"{}"*'.format(word.replace('"', '""')) for word in query.split())


def excerpt(marked_text: str, context_chars: int) -> str:
    """Cut a readable excerpt around the best match in a marked text.

    Args:
        marked_text: Text whose matches are wrapped in the module's markers.
        context_chars: Characters to keep on each side of the chosen match.

    Returns:
        One line of text with matches shown as >>match<<, and "..." where text
        was cut off.
    """
    # Only early matches compete: a common word can occur thousands of times.
    matches = list(islice(_MARKED.finditer(marked_text), MAX_EXCERPT_CANDIDATES))
    if matches:
        def distinct_words_nearby(match: re.Match[str]) -> int:
            """Count different query words in the window that follows a match."""
            window_end = match.end() + context_chars
            return len({m[1].lower() for m in matches if match.start() <= m.start() < window_end})

        # With several query words, prefer the spot where most of them meet.
        best = max(matches, key=distinct_words_nearby)
        start = max(0, best.start() - context_chars)
        end = min(len(marked_text), best.end() + context_chars)
    else:
        start, end = 0, min(len(marked_text), 2 * context_chars)

    body = _MARKED.sub(r">>\1<<", marked_text[start:end])
    # A neighbouring match cut in half leaves a lone marker, which means nothing.
    body = " ".join(body.replace(_MARK_OPEN, "").replace(_MARK_CLOSE, "").split())
    return f"{'...' if start > 0 else ''}{body}{'...' if end < len(marked_text) else ''}"


def find_unindexed(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """List content that exists in the diary but is missing from the FTS index.

    auto_ingest.py updates the index at the end of each run. If that step fails or
    another program adds entries, they are invisible to indexed searches, which would
    otherwise look exactly like "the user never wrote about this".

    Args:
        conn: Open database connection.

    Returns:
        (source_type, date) for every missing item.

    Raises:
        sqlite3.Error: If the database cannot be read.
    """
    indexed = {(row[0], row[1]) for row in conn.execute("SELECT source_type, source_id FROM content_fts")}
    missing = [
        ("raw", entry_date)
        for entry_id, entry_date in conn.execute("SELECT id, date FROM raw_entry")
        if ("raw", entry_id) not in indexed
    ]
    # Summaries without narrative text are never indexed, so they are not "missing".
    summaries = conn.execute(
        "SELECT level, period_start FROM summary WHERE coalesce(json_extract(data_json, '$.summary'), '') != ''"
    )
    missing += [
        (f"summary_{level}", start)
        for level, start in summaries
        if (f"summary_{level}", f"{level}:{start}") not in indexed
    ]
    return missing


def describe_unindexed(
    missing: list[tuple[str, str]],
    source_types: tuple[str, ...],
    date_from: str | None,
    date_to: str | None,
) -> str | None:
    """Describe the index gap that affects one particular search.

    Args:
        missing: Output of ``find_unindexed``.
        source_types: Source types the search covers.
        date_from: Earliest date searched, or None.
        date_to: Latest date searched, or None.

    Returns:
        A warning for the agent, or None if this search is unaffected.
    """
    affected = [
        item_date
        for source_type, item_date in missing
        if source_type in source_types
        and (date_from or "")[:len(item_date)] <= item_date <= (date_to or LATEST_DATE)[:len(item_date)]
    ]
    if not affected:
        return None
    years = ", ".join(f"{year}: {count}" for year, count in hits_per_year(affected).items())
    return (
        f"Incomplete: {len(affected)} items are not in the search index ({years}), so matches in them are "
        "missing here. scope='user' does not use the index and covers every user message."
    )


def hits_per_year(dates: list[str]) -> dict[str, int]:
    """Count dates per year, in chronological order."""
    return dict(sorted(Counter(entry_date[:4] for entry_date in dates).items()))


def _escape_like(text: str) -> str:
    """Escape LIKE wildcards so that "100%" is searched literally."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
