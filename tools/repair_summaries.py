#!/usr/bin/env python3
"""Repair stored summaries whose text is present but in the wrong place.

Older versions of the parser damaged two kinds of answer. Both can be undone from the
stored data, without a model:

  * The narrative had no SUMMARY label, so it was stored at the end of CONTEXT_BRIDGE
    and the summary itself is empty.
  * A single key event was split into several at its commas.

Usage:
    python tools/repair_summaries.py --db data/diary.db            # only count
    python tools/repair_summaries.py --db data/diary.db --apply    # write the repairs

Make a backup before using --apply. Summaries with nothing to recover are listed by the
count "still empty"; ``auto_ingest.py --refresh-stale`` redoes those with a model.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diary_core.response_parser import split_unlabelled_summary  # noqa: E402
from diary_core.search_index import refresh_search_index  # noqa: E402

_DATED = re.compile(r"^\W*\d{4}-\d{2}")


def repair(data: dict) -> list[str]:
    """Repair one summary in place.

    Args:
        data: The decoded ``data_json`` of a summary.

    Returns:
        The names of the repairs that were made.
    """
    done = []
    if not data.get("summary"):
        bridge, summary = split_unlabelled_summary(data.get("context_bridge") or "")
        if summary:
            data["context_bridge"], data["summary"] = bridge, summary
            done.append("summary text recovered")
    events = data.get("key_events") or []
    if len(events) > 1 and _DATED.match(events[0]) and not any(_DATED.match(e) for e in events[1:]):
        data["key_events"] = [", ".join(events)]
        done.append("split event joined")
    return done


def main() -> None:
    """Count the possible repairs and, if asked, write them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not args.db.exists():
        parser.error(f"{args.db} does not exist")

    counts: Counter = Counter()
    with closing(sqlite3.connect(args.db)) as conn:
        if not args.apply:
            conn.execute("PRAGMA query_only = ON")
        updates = []
        for level, period, text in conn.execute("SELECT level, period_start, data_json FROM summary"):
            data = json.loads(text)
            done = repair(data)
            counts.update((level, name) for name in done)
            if not data.get("summary"):
                counts[(level, "still empty")] += 1
            if done:
                updates.append((json.dumps(data, ensure_ascii=False, indent=2), level, period))
        if args.apply:
            with conn:
                conn.executemany(
                    "UPDATE summary SET data_json = ? WHERE level = ? AND period_start = ?", updates)
            refresh_search_index(conn, log=print)
    for (level, name), count in sorted(counts.items()):
        print(f"  {level:5s} {name}: {count}")
    print(f"{len(updates)} summaries {'repaired' if args.apply else 'can be repaired (nothing written)'}.")


if __name__ == "__main__":
    main()
