"""
diary_search/corpus.py
======================
Reads entries and summaries from the diary database. Never writes to it.
"""

from __future__ import annotations

import calendar
import hashlib
import sqlite3

from diary_search.types import SUMMARY_LEVELS, CatalogItem

# json_valid: one damaged summary must not make every search fail. It counts as having no text.
_SUMMARY_TEXT = (
    "CASE WHEN json_valid(data_json) AND json_type(data_json, '$.summary') = 'text' "
    "THEN json_extract(data_json, '$.summary') ELSE '' END"
)


def load_catalog(conn: sqlite3.Connection) -> list[CatalogItem]:
    """List everything that can be searched: raw entries, and summaries with narrative text.

    The text of raw entries is not read, because that is most of the database and the diary may
    lie on a network share.

    Args:
        conn: Open diary database.

    Returns:
        Raw entries by date, time and row, then summaries by level and period.

    Raises:
        sqlite3.Error: If the database cannot be read.
    """
    items = [
        CatalogItem(entry_id, "raw", role, day, day, day, entry_id)
        for entry_id, day, role in conn.execute("SELECT id, date, role FROM raw_entry ORDER BY date, time, rowid")
    ]
    for level in SUMMARY_LEVELS:
        rows = conn.execute(
            f"SELECT period_start, period_end, {_SUMMARY_TEXT} FROM summary "
            f"WHERE level = ? AND {_SUMMARY_TEXT} != '' ORDER BY period_start",
            (level,),
        )
        for start, end, text in rows:
            first_day, last_day = _covered_days(level, start, end)
            key = hashlib.sha256(f"{start}\n{text}".encode("utf-8", "replace")).hexdigest()
            items.append(CatalogItem(f"{level}:{start}", level, None, start, first_day, last_day, key))
    return items


def load_text(conn: sqlite3.Connection, item_id: str) -> str | None:
    """Return the searchable text of one entry or summary, or None if it does not exist.

    Args:
        conn: Open diary database.
        item_id: An id as in ``CatalogItem``.

    Raises:
        sqlite3.Error: If the database cannot be read.
    """
    level, separator, period = item_id.partition(":")
    if separator:
        row = conn.execute(
            f"SELECT {_SUMMARY_TEXT} FROM summary WHERE level = ? AND period_start = ?", (level, period)
        ).fetchone()
    else:
        row = conn.execute("SELECT text FROM raw_entry WHERE id = ?", (item_id,)).fetchone()
    return None if row is None else row[0]


def passes_filters(item: CatalogItem, date_from: str | None, date_to: str | None, level: str, role: str) -> bool:
    """Tell whether an item may appear in a search with these filters.

    A summary passes the date filter if its period overlaps the range at all.
    """
    if level == "summaries":
        if item.level == "raw":
            return False
    elif item.level != level:
        return False
    if item.level == "raw" and role != "both" and item.role != role:
        return False
    return item.last_day >= (date_from or "") and item.first_day <= (date_to or "9999-12-31")


def _covered_days(level: str, start: str, end: str | None) -> tuple[str, str]:
    """Return the first and last day a summary covers."""
    if level == "year":
        return f"{start}-01-01", f"{start}-12-31"
    if level == "month":
        last = calendar.monthrange(int(start[:4]), int(start[5:7]))[1]
        return f"{start}-01", f"{start}-{last:02d}"
    if level == "week":
        return start, end or start
    return start, start
