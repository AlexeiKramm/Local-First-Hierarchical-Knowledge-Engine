"""
staleness.py
============
Decides which summaries are missing or out of date.

Every new summary stores ``source_hash``, a fingerprint of exactly what it was made
from. If the fingerprint of the current material differs, the summary is stale. The
check only reads the database, so an interrupted run needs no special recovery: the
next run compares again and carries on.

Summaries written before this field existed ("legacy") are treated as current, so
that upgrading does not trigger a full rebuild. They become stale when
  * the assembler recorded a change to their day, or
  * something below them was regenerated.
``refresh_legacy=True`` also redoes legacy summaries that look wrong.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Iterable, Optional

from .schema import DayEntries, SummaryUnit

# Key in the existing ``meta`` table, holding a JSON list of dates.
PENDING_DAYS_KEY = "pending_summary_days"

MISSING = "no summary yet"
CHANGED = "source changed"
REMOVED = "no entries left"
LEGACY = "older summary looks outdated"


def _digest(parts: Iterable[object]) -> str:
    """Hash a sequence of JSON-serialisable parts."""
    text = json.dumps(list(parts), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def fingerprint_day(day: DayEntries) -> str:
    """Fingerprint one day's own entries.

    Sorted, so the order in which files were read does not matter. The background
    days in the prompt are left out on purpose: one edit should refresh its own day,
    not the following week of days as well.
    """
    return _digest(sorted((e.time, e.role, e.text.strip()) for e in day.entries if e.text.strip()))


def fingerprint_children(children: list[SummaryUnit]) -> str:
    """Fingerprint the text of the summaries a rollup is built from."""
    return _digest((c.period_start, c.summary, c.emotional_tone, c.key_events) for c in children)


def day_reason(
    day: DayEntries,
    existing: Optional[SummaryUnit],
    pending: set[str],
    refresh_legacy: bool = False,
) -> Optional[str]:
    """Return why a day needs summarising, or None if its summary is current."""
    if existing is None:
        return MISSING
    if existing.source_hash:
        return CHANGED if existing.source_hash != fingerprint_day(day) else None
    if day.date in pending:
        return CHANGED
    if refresh_legacy and (not existing.summary or existing.source_entry_count != len(day.entries)):
        return LEGACY
    return None


def rollup_reason(
    children: list[SummaryUnit],
    existing: Optional[SummaryUnit],
    refresh_legacy: bool = False,
) -> Optional[str]:
    """Return why a week, month or year needs summarising, or None if it is current."""
    if existing is None:
        return MISSING
    if existing.source_hash:
        return CHANGED if existing.source_hash != fingerprint_children(children) else None

    made_at = existing.timestamp_processed or ""
    known = set(existing.source_units)
    for child in children:
        newer = (child.timestamp_processed or "") > made_at or child.period_start not in known
        if child.source_hash and newer:
            return CHANGED
    if refresh_legacy and (
        not existing.summary
        or existing.source_units != [c.period_start for c in children]
        or any((c.timestamp_processed or "") > made_at for c in children)
    ):
        return LEGACY
    return None


def read_pending_days(conn: sqlite3.Connection) -> set[str]:
    """Return the dates whose entries changed since they were last summarised."""
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (PENDING_DAYS_KEY,)).fetchone()
    return set(json.loads(row[0])) if row else set()


def write_pending_days(conn: sqlite3.Connection, dates: set[str]) -> None:
    """Replace the list of changed dates. The caller commits."""
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
        (PENDING_DAYS_KEY, json.dumps(sorted(dates))),
    )
