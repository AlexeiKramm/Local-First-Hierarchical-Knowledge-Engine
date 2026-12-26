#!/usr/bin/env python3
"""Measure what the ingestion and summarisation pipeline costs.

Runs the real pipeline against a fake model server, so it is free, offline and
repeatable. It prints counts and sizes only, never diary text.

Usage:
    python tools/measure_pipeline.py                      # synthetic diary
    python tools/measure_pipeline.py --db COPY.db         # also a rebuild estimate
    python tools/measure_pipeline.py --raw-dir DIR        # also time the parsers

Only point --db at a COPY of a diary. It is opened read-only and duplicated into a
temporary folder, but a copy is still the safe habit.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import auto_ingest  # noqa: E402
from diary_core import token_logger  # noqa: E402
from diary_core.llm_client import LLMClient  # noqa: E402
from tests.support.fake_llm import FakeLLM  # noqa: E402

# Measured from the token usage log of real runs: about 4.4 characters per token.
CHARS_PER_TOKEN = 4.4
LEVELS = ("day", "week", "month", "year")
SETTINGS = auto_ingest.DEFAULT_CONFIG["summarization"]


def synthetic_entries(days: int = 70, start: date = date(2025, 12, 1)) -> list[dict]:
    """Build a diary of ``days`` days that crosses a year boundary."""
    entries = []
    for offset in range(days):
        day = (start + timedelta(days=offset)).isoformat()
        for hour, role in ((8, "user"), (8, "assistant"), (21, "user")):
            entries.append({
                "date": day, "time": f"{hour:02d}:00:0{int(role == 'assistant')}",
                "source": "owui", "source_file": "synthetic.json", "role": role,
                "text": f"Synthetic {role} text for {day} at {hour}. " * 40,
            })
    return entries


def report(label: str, fake: FakeLLM, elapsed: float) -> None:
    """Print calls and estimated prompt tokens per level, then reset the log."""
    calls, chars = Counter(), Counter()
    for call in fake.calls:
        calls[call.kind] += 1
        chars[call.kind] += call.chars
    print(label)
    for level in LEVELS:
        each = int(chars[level] / max(1, calls[level]) / CHARS_PER_TOKEN)
        print(f"  {level}: {calls[level]} calls, ~{each:,} tokens each")
    print(f"  total ~{int(sum(chars.values()) / CHARS_PER_TOKEN):,} prompt tokens, {elapsed:.1f}s")
    fake.calls.clear()


def run_step(entries: list[dict], client: LLMClient) -> None:
    """Assemble entries and summarise whatever that made necessary."""
    with contextlib.redirect_stdout(io.StringIO()):
        auto_ingest.assemble(entries)
        auto_ingest.run_summarization(client, SETTINGS)


def measure_synthetic(fake: FakeLLM, client: LLMClient) -> None:
    """Full build, unchanged rerun, and a rerun after one late entry."""
    entries = synthetic_entries()
    late = dict(entries[-3], time="23:30:00", text="A late synthetic entry.")
    for label, batch in (
        ("Full build, 70 synthetic days", entries),
        ("Rerun, nothing changed", entries),
        ("Rerun, one entry added to an already summarised day", entries + [late]),
    ):
        started = time.perf_counter()
        run_step(batch, client)
        report(label, fake, time.perf_counter() - started)
    conn = sqlite3.connect(auto_ingest.DIARY_DB)
    years = {k: json.loads(d)["source_units"] for k, d in conn.execute(
        "SELECT period_start, data_json FROM summary WHERE level = 'year'")}
    conn.close()
    print(f"  months behind each year summary: {years}")


def measure_rebuild(source: Path, fake: FakeLLM, client: LLMClient, target: Path) -> None:
    """Estimate a from-scratch rebuild of a real diary without calling a model."""
    src = sqlite3.connect(source)
    src.execute("PRAGMA query_only = ON")
    dst = sqlite3.connect(target)
    src.backup(dst)
    src.close()
    dst.execute("DELETE FROM summary")
    dst.commit()
    days = dst.execute("SELECT COUNT(DISTINCT date) FROM raw_entry").fetchone()[0]
    dst.close()
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        auto_ingest.run_summarization(client, SETTINGS)
    report(f"Rebuild estimate, {days} real days", fake, time.perf_counter() - started)


def _parse_worker(kind: str, path: str, queue: multiprocessing.Queue) -> None:
    """Parse one file in its own process so peak memory is attributable."""
    from diary_ingestor.parsers.gemini_parser import parse_gemini_html
    from diary_ingestor.parsers.owui_parser import parse_owui_file

    started = time.perf_counter()
    count = len((parse_gemini_html if kind == "gemini" else parse_owui_file)(path))
    elapsed = time.perf_counter() - started
    try:
        import resource  # not available on Windows
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except ImportError:
        peak = -1
    queue.put((count, elapsed, peak))


def measure_parsers(raw_dir: Path) -> None:
    """Time each export file and record its peak memory."""
    for path in sorted(raw_dir.iterdir()):
        kind = {".html": "gemini", ".json": "owui"}.get(path.suffix.lower())
        if kind is None:
            continue
        queue: multiprocessing.Queue = multiprocessing.Queue()
        worker = multiprocessing.Process(target=_parse_worker, args=(kind, str(path), queue))
        worker.start()
        count, elapsed, peak = queue.get()
        worker.join()
        size = path.stat().st_size / 1e6
        print(f"  {kind} {size:.0f} MB: {count} messages, {elapsed:.1f}s, peak {peak} MB", flush=True)


def main() -> None:
    """Run the requested measurements in a throwaway folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()

    if args.raw_dir:
        print("Parsers")
        measure_parsers(args.raw_dir)
    with tempfile.TemporaryDirectory() as tmp, FakeLLM() as fake:
        folder = Path(tmp)
        # Keep fake calls out of the real token usage log.
        token_logger.log_api_call.__kwdefaults__["log_path"] = folder / "tokens.csv"
        auto_ingest.DIARY_DB = folder / "synthetic.db"
        auto_ingest.MERGED_JSON = folder / "merged.json"
        client = LLMClient(api_base=fake.url, model_name="fake")
        measure_synthetic(fake, client)
        if args.db:
            auto_ingest.DIARY_DB = folder / "rebuild.db"
            measure_rebuild(args.db, fake, client, auto_ingest.DIARY_DB)


if __name__ == "__main__":
    main()
