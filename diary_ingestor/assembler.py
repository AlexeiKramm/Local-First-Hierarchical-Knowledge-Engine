"""
diary_ingestor/assembler.py
===========================
Merges entries from the parsers into the SQLite database.

Running it twice with the same input changes nothing. An incoming entry is skipped if
the database already has
  * the same entry (same id), or
  * the same message from another export file, or
  * the same Gemini message extracted slightly differently. Google changes the markup of
    its exports, so a message does not always come out letter for letter.

When a plain-text diary was edited, the old version of the entry is replaced. When only
its date was corrected, the entry moves to the right day.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Optional

from diary_core.schema import RawEntry
from diary_core.staleness import read_pending_days, write_pending_days
from mcp_server.db import (
    DatabaseError,
    generate_entry_id,
    get_db_connection,
    init_db,
)

logger = logging.getLogger(__name__)

LogCallback = Callable[[str], None]

# Share of the shorter text that must be found in the other to call them versions of
# one another.
SAME_TEXT_RATIO = 0.8
EDITED_LINES_RATIO = 0.5
_COMPARE_CHARS = 2000


def is_same_message(first: str, second: str) -> bool:
    """Return True if two texts are the same message with different markup residue."""
    a, b = (re.sub(r"\W+", "", text).lower() for text in (first, second))
    shorter, longer = sorted((a, b), key=len)
    if shorter in longer:
        return True
    shorter, longer = shorter[:_COMPARE_CHARS], longer[:_COMPARE_CHARS]
    blocks = SequenceMatcher(None, shorter, longer, autojunk=False).get_matching_blocks()
    # Ignore tiny accidental matches, which any two texts share.
    return sum(block.size for block in blocks if block.size >= 8) >= SAME_TEXT_RATIO * len(shorter)


def is_edited_version(old: str, new: str) -> bool:
    """Return True if two diary texts share enough whole lines to be one entry, edited."""
    old_lines, new_lines = (
        {line.strip() for line in text.splitlines() if line.strip()} for text in (old, new)
    )
    if not old_lines or not new_lines:
        return False
    return len(old_lines & new_lines) >= EDITED_LINES_RATIO * min(len(old_lines), len(new_lines))


class Assembler:
    """Merges parsed diary entries into the SQLite store."""

    def __init__(
        self,
        raw_entries_dir: str | Path,
        log: Optional[LogCallback] = None,
    ):
        """Initialize the Assembler, resolving directory paths to database files.

        Args:
            raw_entries_dir: Path to raw entries directory or the SQLite database.
                For backward compatibility, directory paths are resolved to
                'diary.db' in the parent directory.
            log: Optional callback function to receive status update messages.
        """
        raw_path = Path(raw_entries_dir)

        # Compatibility resolution: if a directory is passed (like raw_entries/),
        # resolve it to the database file in the parent folder.
        if raw_path.is_dir() or raw_path.name == "raw_entries":
            self.db_path = raw_path.parent / "diary.db"
        else:
            self.db_path = raw_path

        self.log = log or (lambda m: None)

    def assemble(self, staged_entries: list[dict]) -> dict:
        """Merge staged entries into the raw_entry table.

        Everything happens in one transaction: either all entries are stored and their
        dates are marked for summarising, or nothing changes.

        Args:
            staged_entries: List of dictionaries matching RawEntry properties
                (date, time, source, source_file, role, text).

        Returns:
            Counts under "new_dates", "appended", "skipped_duplicates" and "replaced",
            plus "changed_dates", the sorted dates whose entries changed.

        Raises:
            DatabaseError: If the database cannot be read or written.
        """
        counts = {"new_dates": 0, "appended": 0, "skipped_duplicates": 0, "replaced": 0}
        by_date: dict[str, list[RawEntry]] = defaultdict(list)
        for item in staged_entries:
            if item.get("date") and (item.get("text") or "").strip():
                by_date[item["date"]].append(_to_entry(item))
        if not by_date:
            return {**counts, "changed_dates": []}

        conn = get_db_connection(self.db_path)
        try:
            init_db(conn)
            changed: set[str] = set()
            with conn:
                for date_str, entries in sorted(by_date.items()):
                    if self._merge_day(conn, date_str, entries, counts):
                        changed.add(date_str)
                changed |= self._remove_misdated(conn, by_date, counts)
                if changed:
                    write_pending_days(conn, read_pending_days(conn) | changed)
            logger.info("Assembly complete: %d records added.", counts["appended"])
            return {**counts, "changed_dates": sorted(changed)}
        except sqlite3.Error as e:
            logger.error("Failed to assemble staged entries to database: %s", e)
            raise DatabaseError(f"Assembly failed: {e}") from e
        finally:
            conn.close()

    def _merge_day(
        self, conn: sqlite3.Connection, date_str: str, entries: list[RawEntry], counts: dict[str, int],
    ) -> bool:
        """Merge the entries of one date, updating ``counts``. Return True if anything changed."""
        rows = conn.execute(
            "SELECT id, time, source, source_file, role, text FROM raw_entry WHERE date = ?", (date_str,)
        ).fetchall()
        ids = {row["id"] for row in rows}
        messages = {(row["time"], row["role"], row["text"]) for row in rows}
        stored_gemini = defaultdict(list)
        for row in rows:
            if row["source"] == "gemini":
                stored_gemini[(row["time"], row["role"], row["source_file"])].append(row["text"])
        staged_gemini = Counter(
            (e.time, e.role, e.source_file) for e in entries if e.source == "gemini"
        )
        staged_ids = {generate_entry_id(e) for e in entries}

        added = replaced = 0
        for entry in entries:
            entry_id = generate_entry_id(entry)
            message = (entry.time, entry.role, entry.text)
            # Timestamps have seconds, so one message per role and second is the rule. Only
            # when the export holds several is the text needed to tell them apart.
            slot = (entry.time, entry.role, entry.source_file)
            known_gemini = entry.source == "gemini" and slot in stored_gemini and (
                staged_gemini[slot] == 1
                or any(is_same_message(entry.text, text) for text in stored_gemini[slot])
            )
            if entry_id in ids or message in messages or known_gemini:
                counts["skipped_duplicates"] += 1
                continue
            if entry.source == "old_diary":
                for row in rows:
                    outdated = (
                        row["id"] in ids and row["id"] not in staged_ids
                        and row["source"] == "old_diary" and row["source_file"] == entry.source_file
                        and is_edited_version(row["text"], entry.text)
                    )
                    if outdated:
                        conn.execute("DELETE FROM raw_entry WHERE id = ?", (row["id"],))
                        ids.discard(row["id"])
                        replaced += 1
            # Written here rather than with db.upsert_raw_entry(), which commits after every
            # row and would break the all-or-nothing transaction.
            conn.execute(
                "INSERT INTO raw_entry (id, date, time, source, source_file, role, text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (entry_id, entry.date, entry.time, entry.source, entry.source_file, entry.role, entry.text),
            )
            ids.add(entry_id)
            messages.add(message)
            added += 1

        if added:
            counts["new_dates"] += not rows
            counts["appended"] += added
            counts["replaced"] += replaced
            note = f", {replaced} edited" if replaced else ""
            self.log(f"  {'[UPD]' if rows else '[NEW]'} {date_str} in DB — +{added} entries{note}")
        return bool(added)

    def _remove_misdated(
        self, conn: sqlite3.Connection, by_date: dict[str, list[RawEntry]], counts: dict[str, int],
    ) -> set[str]:
        """Remove text-diary entries that are now staged, word for word, under another date.

        Returns:
            The dates that lost an entry.
        """
        staged: dict[tuple[str, str], set[str]] = defaultdict(set)
        for entry in (e for entries in by_date.values() for e in entries if e.source == "old_diary"):
            staged[(entry.source_file, entry.text)].add(entry.date)
        emptied: set[str] = set()
        if not staged:
            return emptied
        rows = conn.execute(
            "SELECT id, date, source_file, text FROM raw_entry WHERE source = 'old_diary'"
        ).fetchall()
        for row in rows:
            dates = staged.get((row["source_file"], row["text"]))
            if dates and row["date"] not in dates:
                conn.execute("DELETE FROM raw_entry WHERE id = ?", (row["id"],))
                emptied.add(row["date"])
                counts["replaced"] += 1
                self.log(f"  [MOV] entry moved from {row['date']} to {min(dates)}")
        return emptied

    def regenerate_merged(self, output_path: str | Path) -> int:
        """Export all raw entries to one merged_diary.json file.

        The desktop summariser window reads this file.

        Args:
            output_path: Destination path to save the merged JSON file.

        Returns:
            The total number of entries written.

        Raises:
            DatabaseError: If reading the database or writing the file fails.
        """
        output_path = Path(output_path)
        logger.info("Regenerating monolithic merged JSON at %s", output_path)

        conn = get_db_connection(self.db_path)
        try:
            by_date: dict[str, list[dict]] = defaultdict(list)
            for date, time, source, source_file, role, text in conn.execute(
                "SELECT date, time, source, source_file, role, text FROM raw_entry ORDER BY date, time"
            ):
                by_date[date].append({
                    "time": time,
                    "source": source,
                    "source_file": source_file or "",
                    "role": role,
                    "text": text,
                })
            dates = list(by_date)
            total = sum(len(entries) for entries in by_date.values())
            output = {
                "metadata": {
                    "created": datetime.now().isoformat(timespec="seconds"),
                    "total_days": len(dates),
                    "total_entries": total,
                    "date_range": {"start": dates[0], "end": dates[-1]} if dates else {},
                    "format_version": "2.0",
                },
                "entries": [{"date": d, "entries": entries} for d, entries in by_date.items()],
            }

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)

            self.log(f"  ✓ Regenerated merged JSON — {len(dates)} days, {total} entries → {output_path.name}")
            return total
        except (sqlite3.Error, OSError) as e:
            logger.error("Failed to regenerate merged JSON: %s", e)
            raise DatabaseError(f"Regeneration of merged JSON failed: {e}") from e
        finally:
            conn.close()


def _to_entry(item: dict) -> RawEntry:
    """Convert a parser's dict to a RawEntry, filling in defaults."""
    return RawEntry(
        date=item["date"],
        time=item.get("time", "00:00:00"),
        source=item.get("source", "unknown"),
        source_file=item.get("source_file", ""),
        text=item["text"],
        role=item.get("role", "user"),
    )
