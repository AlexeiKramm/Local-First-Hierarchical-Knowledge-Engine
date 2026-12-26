"""
progress_store.py
=================
Tracks which source files have been ingested, maintains per-file
classification save-states, and manages the processed_sources.json manifest.
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .parsers.gemini_parser import message_key

logger = logging.getLogger(__name__)


_MANIFEST_FILE = "processed_sources.json"
_CHECKPOINT_VERSION = 2


def _read_json(path: Path, default: Any) -> Any:
    """Read a JSON file. A missing or damaged file gives ``default`` and, if damaged, a warning."""
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable file %s: %s", path.name, exc)
        return default


def _write_json(path: Path, data: Any) -> None:
    """Write a JSON file through a temporary one, so an interruption cannot damage it."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


class ProgressStore:
    """
    Manages the processed_sources.json manifest file in a chosen output directory.
    Also provides helpers for per-file classification checkpoints.
    """

    def __init__(self, store_dir: str):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.store_dir / _MANIFEST_FILE
        self._data: dict = self._load()

    # ── Manifest ──────────────────────────────────────────────────────────

    def _load(self) -> dict:
        return _read_json(self._manifest_path, {"sources": {}})

    def _save(self):
        _write_json(self._manifest_path, self._data)

    def is_processed(self, filepath: str) -> bool:
        """Return True if this file was already processed and hasn't changed."""
        # The folder is used from Windows and Linux under different paths, so a record made
        # on the other machine is matched by file name.
        name = Path(filepath).name
        sources = self._data["sources"]
        record = sources.get(str(filepath)) or next(
            (r for path, r in sources.items() if re.split(r"[\\/]", path)[-1] == name), None
        )
        if record is None:
            return False
        stored_mtime = record.get("mtime", -1)
        try:
            current_mtime = os.path.getmtime(filepath)
        except OSError:
            return False
        return abs(stored_mtime - current_mtime) < 1.0   # 1-second tolerance

    def mark_processed(self, filepath: str, source_type: str, entries_added: int,
                       extra: Optional[dict] = None):
        rec = {
            "type": source_type,
            "mtime": os.path.getmtime(filepath),
            "processed_at": datetime.now().isoformat(timespec="seconds"),
            "entries_added": entries_added,
        }
        if extra:
            rec.update(extra)
        self._data["sources"][str(filepath)] = rec
        self._save()

    # ── Classification checkpoints ────────────────────────────────────────

    def _checkpoint_path(self, filepath: str) -> Path:
        stem = Path(filepath).stem
        return self.store_dir / f"{stem}_classify_checkpoint.json"

    def load_classify_checkpoint(
        self, filepath: str, messages: Optional[list[dict]] = None,
    ) -> dict[int, str]:
        """Return {message index: category} for messages that are already classified.

        Args:
            filepath: The export file.
            messages: The messages parsed from it. Needed to find each message again when
                the file is a newer export, in which positions have shifted.

        Returns:
            An empty dict if there is no readable checkpoint.
        """
        raw = _read_json(self._checkpoint_path(filepath), {})
        if not raw:
            return {}
        if raw.get("version") == _CHECKPOINT_VERSION:
            categories = raw["categories"]
            return {
                i: categories[key]
                for i, key in enumerate(map(message_key, messages or []))
                if key in categories
            }
        old = {int(k): v for k, v in raw.items()}
        # The old format stored positions only. New activity is added at the top of an
        # export, so the oldest message is the fixed point to count from.
        shift = len(messages) - (max(old) + 1) if messages else 0
        if shift:
            logger.warning(
                "%s: old checkpoint covers %d messages, the export has %d. Counting from the oldest.",
                Path(filepath).name, max(old) + 1, len(messages),
            )
        return {i + shift: category for i, category in old.items() if i + shift >= 0}

    def save_classify_checkpoint(
        self, filepath: str, checkpoint: dict[int, str], messages: list[dict],
    ) -> None:
        """Save categories under each message's own key.

        Categories of messages that are not in this export are kept, because a later
        export may contain them again.
        """
        path = self._checkpoint_path(filepath)
        previous = _read_json(path, {})
        categories = previous["categories"] if previous.get("version") == _CHECKPOINT_VERSION else {}
        categories.update({message_key(messages[i]): category for i, category in checkpoint.items()})
        _write_json(path, {"version": _CHECKPOINT_VERSION, "categories": categories})

    def clear_classify_checkpoint(self, filepath: str):
        """Delete an existing checkpoint (force-reclassify mode)."""
        cp = self._checkpoint_path(filepath)
        if cp.exists():
            cp.unlink()

    # ── Date-extraction checkpoints (Old Diary) ───────────────────────────

    def _date_cache_path(self, filepath: str) -> Path:
        stem = Path(filepath).stem
        return self.store_dir / f"{stem}_dates_cache.json"

    def load_date_cache(self, filepath: str) -> list[dict]:
        """Return the date anchors found in an earlier scan, or an empty list."""
        return _read_json(self._date_cache_path(filepath), [])

    def save_date_cache(self, filepath: str, entries: list[dict]):
        """Save the date anchors found so far."""
        _write_json(self._date_cache_path(filepath), entries)

    def clear_date_cache(self, filepath: str):
        cp = self._date_cache_path(filepath)
        if cp.exists():
            cp.unlink()
