#!/usr/bin/env python3
"""Update, inspect, or rebuild search-by-meaning vectors for a diary database.

Usage:
    python tools/update_vectors.py --db data/diary.db             # catch up or resume
    python tools/update_vectors.py --db data/diary.db --status    # show coverage, exit 1 if incomplete
    python tools/update_vectors.py --db data/diary.db --rebuild   # build fresh file and swap in on completion
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diary_search import maintenance
from diary_search.settings import load_embedding_settings
from diary_search.types import SemanticSearchError

CONFIG_FILE = ROOT / "config" / "ingest_config.json"
ENV_FILE = ROOT / ".env"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Update search-by-meaning vectors for a diary database.")
    parser.add_argument("--db", type=Path, required=True, help="Path to the diary SQLite database.")
    parser.add_argument("--status", action="store_true", help="Show vector coverage and exit 1 if incomplete.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Build a new vector file beside the current one and replace it once complete.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the vector maintenance tool.

    Args:
        argv: Command-line arguments (excluding program name), or None to read ``sys.argv``.

    Returns:
        Exit code: 0 on success (or complete coverage for ``--status``), 1 on error or missing vectors.
    """
    args = _parse_args(argv)
    if args.status and args.rebuild:
        print("Error: --status and --rebuild cannot be used together.")
        return 1

    if not args.db.is_file():
        print(f"Error: database not found: {args.db}")
        return 1

    try:
        settings = load_embedding_settings(CONFIG_FILE, ENV_FILE, os.environ)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    if not settings.enabled:
        print("Error: embedding.api_base is not set.")
        return 1

    try:
        if args.status:
            with_vectors, total = maintenance.count_vectors(args.db, settings)
            print(f"Search by meaning: {with_vectors} of {total} entries and summaries have vectors")
            return 0 if with_vectors == total else 1

        report = maintenance.update_vectors(args.db, settings, ROOT, log=print, rebuild=args.rebuild)
        print(f"Vectors updated: {maintenance.format_refresh_report(report)}")
        return 1 if report.refused else 0
    except (SemanticSearchError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - show type only so unexpected messages never leak diary text
        print(f"Error: {type(exc).__name__}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
