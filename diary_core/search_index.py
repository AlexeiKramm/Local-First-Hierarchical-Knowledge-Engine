"""
search_index.py
===============
Keeps the full-text search index in step with the stored entries and summaries.

The index is a separate copy of the text, and nothing updates it automatically.
Every program that writes entries or summaries calls ``refresh_search_index`` once at
the end of its run.

Only differences are written. ``rebuild_fts_index`` in mcp_server/db.py deletes and
rewrites everything, which takes seconds on a local disk but many minutes when the
database is on a network share.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Callable, Optional

from mcp_server.db import DatabaseError

logger = logging.getLogger(__name__)

# From this many texts on, warn that a network share will need patience.
SLOW_UPDATE_ROWS = 1000


def _summary_rows(conn: sqlite3.Connection) -> dict[tuple[str, str], tuple[str, str]]:
    """Return {(type, id): (period, text)} for all summaries, as rebuild_fts_index stores them."""
    rows = {}
    for level, period, data in conn.execute("SELECT level, period_start, data_json FROM summary"):
        text = json.loads(data).get("summary")
        if text:
            rows[(f"summary_{level}", f"{level}:{period}")] = (period, text)
    return rows


def refresh_search_index(
    conn: sqlite3.Connection, log: Optional[Callable[[str], None]] = None,
) -> int:
    """Add, replace and remove whatever differs between the index and the stored text.

    The comparison is with stored content, not with what this run did, so an index left
    behind by an interrupted run is repaired by the next one. All changes are one
    transaction: if it fails or is interrupted, the previous index stays in use, and the
    entries and summaries are not involved at all.

    Args:
        conn: Connection to an initialised diary database.
        log: Receives a message if the update may take long.

    Returns:
        How many texts were written or removed.

    Raises:
        DatabaseError: If the index cannot be updated.
    """
    try:
        wanted_summaries = _summary_rows(conn)
        missing_raw = {row[0] for row in conn.execute("SELECT id FROM raw_entry")}
        missing_summaries = dict(wanted_summaries)
        obsolete: list[int] = []

        # The text itself is only read for summaries. An entry's id is a hash of its text.
        for rowid, kind, key in conn.execute("SELECT rowid, source_type, source_id FROM content_fts"):
            if kind == "raw" and key in missing_raw:
                missing_raw.discard(key)
            elif kind == "raw" or (kind, key) not in wanted_summaries:
                obsolete.append(rowid)
        for rowid, kind, key, text in conn.execute(
            "SELECT rowid, source_type, source_id, content FROM content_fts WHERE source_type <> 'raw'"
        ):
            current = missing_summaries.get((kind, key))
            if current and current[1] == text:
                del missing_summaries[(kind, key)]
            elif (kind, key) in wanted_summaries:
                obsolete.append(rowid)

        changes = len(obsolete) + len(missing_raw) + len(missing_summaries)
        if changes >= SLOW_UPDATE_ROWS and log:
            log(f"  Updating {changes:,} texts in the search index. "
                "This may take many minutes if the database is on a network share.")
        if changes:
            with conn:
                conn.executemany("DELETE FROM content_fts WHERE rowid = ?", [(r,) for r in obsolete])
                conn.executemany(
                    "INSERT INTO content_fts (source_type, source_id, date, content) "
                    "SELECT 'raw', id, date, text FROM raw_entry WHERE id = ?",
                    [(entry_id,) for entry_id in sorted(missing_raw)],
                )
                conn.executemany(
                    "INSERT INTO content_fts (source_type, source_id, date, content) VALUES (?, ?, ?, ?)",
                    [(kind, key, period, text) for (kind, key), (period, text) in missing_summaries.items()],
                )
        return changes
    except (sqlite3.Error, ValueError) as e:
        logger.error("Failed to update the search index: %s", e)
        raise DatabaseError(f"Search index update failed: {e}") from e
