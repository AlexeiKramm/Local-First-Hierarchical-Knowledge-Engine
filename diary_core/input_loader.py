"""
input_loader.py
===============
Loads diary entries as a sorted list of DayEntries, from the database or from
the merged JSON file that the desktop window uses.
"""

from __future__ import annotations

import json
import sqlite3

from mcp_server.db import DatabaseError, get_raw_entries_by_date
from .schema import DayEntries, RawEntry


# ─────────────────────────────────────────────
#  Primary loader — merged JSON
# ─────────────────────────────────────────────

def load_merged_json(
    filepath: str,
    roles: list[str] | None = None,
) -> list[DayEntries]:
    """
    Load the unified JSON produced by raw_data_merger.py.

    Args:
        filepath: path to the merged JSON file.
        roles:    optional role filter — e.g. ["user"], ["assistant"],
                  or ["user", "assistant"]. None (default) keeps all entries.

    Expected structure:
      {
        "metadata": {...},
        "entries": [
          {
            "date": "YYYY-MM-DD",
            "entries": [
              {"time": "...", "source": "...", "source_file": "...",
               "role": "user", "text": "..."},
              ...
            ]
          },
          ...
        ]
      }
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    days: list[DayEntries] = []
    for day_block in data.get("entries", []):
        date = day_block.get("date", "")
        raw_entries: list[RawEntry] = []
        for e in day_block.get("entries", []):
            text = e.get("text", "").strip()
            if not text:
                continue
            entry_role = e.get("role", "user")   # backward compat: default to "user"
            if roles is not None and entry_role not in roles:
                continue
            raw_entries.append(RawEntry(
                date=date,
                time=e.get("time", "00:00:00"),
                source=e.get("source", "unknown"),
                source_file=e.get("source_file", ""),
                text=text,
                role=entry_role,
            ))
        if raw_entries:
            days.append(DayEntries(date=date, entries=raw_entries))

    days.sort(key=lambda d: d.date)
    return days


# ─────────────────────────────────────────────
#  Database loader
# ─────────────────────────────────────────────

def load_from_db(
    db_conn: sqlite3.Connection,
    roles: list[str] | None = None,
) -> list[DayEntries]:
    """Load all raw entries from the SQLite database into DayEntries objects.

    Queries all distinct dates from the raw_entry table and fetches entries
    for each date, applying an optional role filter.

    Args:
        db_conn: An open SQLite connection to the diary database.
        roles: Optional list of roles to keep (e.g. ["user"], ["assistant"]).
            None (default) keeps all entries.

    Returns:
        A list of DayEntries sorted by date, each containing its RawEntries
        ordered by time.

    Raises:
        DatabaseError: If the database query fails.
    """
    try:
        cursor = db_conn.execute(
            "SELECT DISTINCT date FROM raw_entry ORDER BY date ASC"
        )
        dates = [row[0] for row in cursor.fetchall()]
    except sqlite3.Error as e:
        raise DatabaseError(f"Failed to query dates from raw_entry: {e}") from e

    days: list[DayEntries] = []
    for date_str in dates:
        raw_entries = get_raw_entries_by_date(db_conn, date_str)
        if roles is not None:
            raw_entries = [e for e in raw_entries if e.role in roles]
        if raw_entries:
            days.append(DayEntries(date=date_str, entries=raw_entries))

    return days
