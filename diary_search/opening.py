"""
diary_search/opening.py
=======================
Opens one diary entry or summary by the id that ``search_diary`` returns, with
windowing and paging for long raw entries.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from diary_search.types import SUMMARY_LEVELS
from mcp_server.db import DatabaseError, get_raw_entry_by_id, get_summary
from mcp_server.responses import compact_summary

DEFAULT_WINDOW_CHARS = 20_000


def split_id(item_id: str) -> tuple[str, int | None]:
    """Split an optional ``@position`` suffix from an entry or summary id.

    Args:
        item_id: Identifier such as ``"abc123"``, ``"abc123@120"``, or ``"day:2024-05-01"``.

    Returns:
        ``(base_id, position)``, where ``position`` is None if no suffix was given.

    Raises:
        ValueError: If the id is empty or the suffix is not a non-negative integer.
    """
    cleaned = item_id.strip()
    if not cleaned:
        raise ValueError("id must not be empty.")

    if "@" not in cleaned:
        return cleaned, None

    base, _, raw_pos = cleaned.partition("@")
    if not base or not raw_pos or not (raw_pos.isascii() and raw_pos.isdigit()):
        raise ValueError(f"Invalid id '{item_id}'. Expected '<id>' or '<id>@<character position>'.")
    return base, int(raw_pos)


def open_item(
    conn: sqlite3.Connection,
    item_id: str,
    offset: int | None = None,
    window_chars: int = DEFAULT_WINDOW_CHARS,
) -> dict[str, Any] | str:
    """Load one raw entry or summary by id, paging long raw entries.

    Args:
        conn: Open diary database connection.
        item_id: Entry or summary id, optionally with ``@position`` from ``search_diary``.
        offset: Exact character offset to start a raw entry window from, or None.
        window_chars: Maximum characters to return for a raw entry; 0 returns the whole text.

    Returns:
        A response dictionary ready for JSON serialization, or an ``"ERROR: ..."`` string.
    """
    if isinstance(window_chars, bool) or window_chars < 0:
        return "ERROR: window_chars cannot be negative. Use 0 to return the whole entry."
    if offset is not None and (isinstance(offset, bool) or offset < 0):
        return "ERROR: offset cannot be negative."

    try:
        base_id, position = split_id(item_id)
    except ValueError as exc:
        return f"ERROR: {exc} Pass an id returned by search_diary."

    try:
        if ":" in base_id:
            return _open_summary(conn, base_id)
        return _open_raw_entry(conn, base_id, position, offset, window_chars)
    except (DatabaseError, sqlite3.Error) as exc:
        return f"ERROR: Could not read entry '{base_id}': {exc}"


def _open_summary(conn: sqlite3.Connection, item_id: str) -> dict[str, Any] | str:
    """Open one summary record in the same compact shape as ``get_summary``."""
    level, _, period = item_id.partition(":")
    if level not in SUMMARY_LEVELS or not period:
        valid = ", ".join(SUMMARY_LEVELS)
        return (
            f"ERROR: Unknown summary id '{item_id}'. Expected '<level>:<period>' with level in ({valid}), "
            "or pass an id returned by search_diary."
        )

    try:
        summary = get_summary(conn, level, period)
    except (AttributeError, TypeError):
        # The row holds JSON, but not that of a summary.
        return f"ERROR: The stored summary '{item_id}' is damaged. Other ids from search_diary still open."
    if summary is None:
        return (
            f"ERROR: Summary '{item_id}' not found. Pass an id returned by search_diary, "
            "or call list_summary_files to check available periods."
        )
    return {"id": item_id, "level": level, "date": period, **compact_summary(summary, None)}


def _open_raw_entry(
    conn: sqlite3.Connection,
    entry_id: str,
    position: int | None,
    offset: int | None,
    window_chars: int,
) -> dict[str, Any] | str:
    """Open one raw entry, optionally slicing around ``position`` or starting at ``offset``."""
    entry = get_raw_entry_by_id(conn, entry_id)
    if entry is None:
        return (
            f"ERROR: Entry '{entry_id}' not found. Pass an id returned by search_diary, "
            "or use get_raw_entry to read a date."
        )

    total = len(entry.text)
    if offset is not None and (offset > total or (total > 0 and offset >= total)):
        return f"ERROR: offset={offset} is past the end of this entry ({total} characters)."

    start, end = _compute_window(total, position, offset, window_chars)
    result: dict[str, Any] = {
        "id": entry_id,
        "level": "raw",
        "date": entry.date,
        "time": entry.time,
        "role": entry.role,
        "source": entry.source,
        "source_file": entry.source_file,
        "text": entry.text[start:end],
    }

    if start > 0 or end < total:
        result["shown"] = [start, end]
        result["total_chars"] = total
        step = window_chars or DEFAULT_WINDOW_CHARS
        if start > 0:
            prev_offset = max(0, start - step)
            result["previous"] = (
                f"Earlier text before character {start}. "
                f"Call open_entry with id='{entry_id}' and offset={prev_offset}."
            )
        if end < total:
            result["next"] = (
                f"More text from character {end} of {total}. "
                f"Call open_entry with id='{entry_id}' and offset={end}."
            )

    return result


def _compute_window(
    total: int,
    position: int | None,
    offset: int | None,
    window_chars: int,
) -> tuple[int, int]:
    """Choose the ``[start, end)`` slice of a raw entry to return."""
    if window_chars == 0:
        return (offset or 0), total

    if offset is not None:
        return offset, min(total, offset + window_chars)

    if position is not None and total > window_chars:
        # Place the window slightly before the match so the surrounding lead-in is visible.
        clamped = min(position, total)
        start = max(0, clamped - window_chars // 4)
        end = min(total, start + window_chars)
        if end == total:
            start = max(0, total - window_chars)
        return start, end

    return 0, min(total, window_chars)
