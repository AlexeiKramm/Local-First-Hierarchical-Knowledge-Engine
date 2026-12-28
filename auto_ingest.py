#!/usr/bin/env python3
"""
auto_ingest.py
==============
One command from diary files to finished summaries.

    python auto_ingest.py              ingest new material, then update summaries
    python auto_ingest.py --status     show what is stored and what is out of date
    python auto_ingest.py --dry-run    show what a run would do, change nothing

What a run does:
    1. Scan data/raw_data/ for Open WebUI (.json), Gemini (.html) and plain-text
       (.txt, .md) files.
    2. Parse them. Gemini messages are classified once, text diaries are only read
       again when the file changed.
    3. Add new entries to the database, skipping what is already there.
    4. Create missing summaries and redo those whose source changed, together with
       the week, month and year above them.
    5. Bring the search index and (if configured) search-by-meaning vectors up to date.

It is safe to interrupt and to repeat: the next run carries on where this one ended.
Settings come from config/ingest_config.json, then .env, then the command line.
The exit code is 1 if something could not be completed.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Optional

# Try loading .env if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from diary_core.hierarchy_builder import LEVELS, HierarchyBuilder  # noqa: E402
from diary_core.input_loader import load_from_db  # noqa: E402
from diary_core.llm_client import LLMClient as AnalyzerLLMClient, LLMError  # noqa: E402
from diary_core.progress_manager import ProgressManager  # noqa: E402
from diary_core.search_index import refresh_search_index  # noqa: E402
from diary_core.summarizer import SummarizationConfig  # noqa: E402
from diary_ingestor.assembler import Assembler  # noqa: E402
from diary_ingestor.llm_client import LLMClient as IngestorLLMClient  # noqa: E402
from diary_ingestor.parsers import gemini_parser, old_diary_parser, owui_parser  # noqa: E402
from diary_ingestor.progress_store import ProgressStore  # noqa: E402
from diary_search.settings import load_embedding_settings  # noqa: E402
from diary_search.types import SemanticSearchError  # noqa: E402
from mcp_server.db import DatabaseError, get_db_connection, init_db  # noqa: E402

# ── Paths (set_data_dir changes them together) ─────────────────────────────

CONFIG_FILE = ROOT / "config" / "ingest_config.json"
RAW_DATA = ROOT / "data" / "raw_data"
CACHE_DIR = RAW_DATA / "cache"
MERGED_JSON = RAW_DATA / "processed" / "merged_diary.json"
# The MCP server takes this variable from its environment only, not from .env.
DIARY_DB = ROOT / (os.getenv("DIARY_DB_PATH") or "data/diary.db")

# ── Configuration ──────────────────────────────────────────────────────────

DEFAULT_CONFIG: dict = {
    "diary_categories": ["personal_reflection", "work_and_projects", "daily_logs"],
    "ingestor": {"api_base": "http://localhost:8080", "model": "local-model", "api_key": "",
                 "reasoning_effort": ""},
    "analyzer": {
        "api_base": "https://openrouter.ai/api", "model": "deepseek/deepseek-v4-pro", "api_key": "",
        "reasoning_effort": "",
    },
    "summarization": {
        "mode": "historical",
        "history_n": 4,
        "rollup_history_n": 3,
        "history_roles": ["user", "assistant"],
        "context_window": 262_144,
        "max_tokens": 16_384,
        "temperature": 0.3,
        "concurrency": 3,
        "timeout_seconds": 600,
        "inject_grandchild_data": False,
    },
}

# Setting -> environment variables, the first one that is set wins.
_ENV_OVERRIDES = {
    ("ingestor", "api_base"): ("INGESTOR_API_BASE", "LLM_API_BASE"),
    ("ingestor", "model"): ("INGESTOR_MODEL", "LLM_MODEL"),
    ("ingestor", "api_key"): ("INGESTOR_API_KEY", "LLM_API_KEY"),
    ("analyzer", "api_base"): ("ANALYZER_API_BASE", "OPENROUTER_API_BASE", "LLM_API_BASE"),
    ("analyzer", "model"): ("ANALYZER_MODEL", "OPENROUTER_MODEL", "LLM_MODEL"),
    ("analyzer", "api_key"): ("ANALYZER_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY"),
}


def load_config() -> dict:
    """Combine defaults, ingest_config.json and environment variables.

    Returns:
        A dict with the same sections as ``DEFAULT_CONFIG``.
    """
    config = json.loads(json.dumps(DEFAULT_CONFIG))  # a deep copy
    data: dict = {}
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[warn] Could not read {CONFIG_FILE.name}, using defaults: {exc}")

    if "diary_categories" in data:
        config["diary_categories"] = data["diary_categories"]
    if "ingestor" not in data and "analyzer" not in data:
        # Older flat format: the same endpoint for both steps
        flat = {k: data[k] for k in ("api_base", "model", "api_key") if data.get(k)}
        data = {**data, "ingestor": flat, "analyzer": flat}
    for section in ("ingestor", "analyzer", "summarization"):
        values = data.get(section) or {}
        for name in sorted(set(values) - set(DEFAULT_CONFIG[section])):
            print(f"[warn] Unknown setting '{section}.{name}' in {CONFIG_FILE.name}")
        config[section].update(
            {k: v for k, v in values.items() if k in DEFAULT_CONFIG[section] and v is not None}
        )

    for (section, name), variables in _ENV_OVERRIDES.items():
        value = next((os.environ[v] for v in variables if os.getenv(v)), None)
        if value:
            config[section][name] = value
    if os.getenv("DIARY_CATEGORIES"):
        config["diary_categories"] = [
            c.strip() for c in os.environ["DIARY_CATEGORIES"].split(",") if c.strip()
        ]
    return config


def summarization_config(settings: dict, refresh_legacy: bool = False) -> SummarizationConfig:
    """Translate the "summarization" section into a SummarizationConfig."""
    options = {k: v for k, v in settings.items() if k != "timeout_seconds"}
    options["history_roles"] = tuple(options["history_roles"]) if options["history_roles"] else None
    return SummarizationConfig(
        **options, output_budget=settings["max_tokens"], refresh_legacy=refresh_legacy,
    )


def set_data_dir(folder: Path) -> None:
    """Use another data folder for the input files, caches and database."""
    global RAW_DATA, CACHE_DIR, MERGED_JSON, DIARY_DB
    RAW_DATA = folder / "raw_data"
    CACHE_DIR = RAW_DATA / "cache"
    MERGED_JSON = RAW_DATA / "processed" / "merged_diary.json"
    DIARY_DB = folder / "diary.db"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Read the command line."""
    p = argparse.ArgumentParser(
        description="Drop files in data/raw_data/ and run this script to ingest and summarise them."
    )
    p.add_argument("--status", action="store_true",
                   help="Show what is stored and which summaries are missing or out of date, then exit.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would be done without writing anything.")
    p.add_argument("--skip-analysis", action="store_true",
                   help="Stop after adding entries, without summarising.")
    p.add_argument("--skip-embedding", action="store_true",
                   help="Skip updating search-by-meaning vectors.")
    p.add_argument("--refresh-stale", action="store_true",
                   help="Also redo older summaries that miss entries or text. See --status for how many.")
    p.add_argument("--rescan-diary", action="store_true",
                   help="Read text diaries again even if the files have not changed.")
    p.add_argument("--force-summarize", action="store_true",
                   help="Kept for older scripts. Missing summaries are now always created.")
    p.add_argument("--data-dir", type=Path,
                   help="Folder holding raw_data/ and diary.db (default: data/).")
    p.add_argument("--api-base", help="LLM API base URL for both steps")
    p.add_argument("--model", help="Model name for both steps")
    p.add_argument("--api-key", help="API key for both steps")
    for step in ("ingestor", "analyzer"):
        p.add_argument(f"--{step}-api-base", help=f"{step.capitalize()} LLM API base URL")
        p.add_argument(f"--{step}-model", help=f"{step.capitalize()} model name")
        p.add_argument(f"--{step}-api-key", help=f"{step.capitalize()} API key")
    return p.parse_args(argv)


def apply_overrides(config: dict, args: argparse.Namespace) -> None:
    """Let command-line endpoint options win over the configuration."""
    for step in ("ingestor", "analyzer"):
        for name in ("api_base", "model", "api_key"):
            value = getattr(args, f"{step}_{name}") or getattr(args, name)
            if value:
                config[step][name] = value


def log(msg: str) -> None:
    """Print a line with the time."""
    print(f"[{datetime.now():%H:%M:%S}] {msg}")


# ── Step 1: Scan ───────────────────────────────────────────────────────────

def scan_raw_data() -> dict[str, list[Path]]:
    """Return the input files by type: {'owui': [...], 'gemini': [...], 'old_diary': [...]}"""
    kinds = {".json": "owui", ".html": "gemini", ".txt": "old_diary", ".md": "old_diary"}
    sources: dict[str, list[Path]] = {"owui": [], "gemini": [], "old_diary": []}
    for path in sorted(RAW_DATA.iterdir()) if RAW_DATA.is_dir() else []:
        kind = kinds.get(path.suffix.lower())
        if kind and path.is_file():
            sources[kind].append(path)
    return sources


# ── Step 2: Parse ──────────────────────────────────────────────────────────

def process_owui(path: Path) -> list[dict]:
    """Parse one Open WebUI export."""
    return owui_parser.parse_owui_file(str(path), log=log)


def process_gemini(
    path: Path, llm_client: IngestorLLMClient, diary_categories: set[str], problems: list[str],
) -> list[dict]:
    """Parse one Gemini export and return the messages in the diary categories.

    If the model fails part-way, the messages classified so far are used and the rest is
    left for the next run.
    """
    messages = gemini_parser.parse_gemini_html(str(path), log=log)
    store = ProgressStore(str(CACHE_DIR))
    known = store.load_classify_checkpoint(str(path), messages)
    log(f"    {len(known)} already classified, {len(messages) - len(known)} new")

    latest = known

    def save(checkpoint: dict[int, str]) -> None:
        nonlocal latest
        latest = dict(checkpoint)
        store.save_classify_checkpoint(str(path), checkpoint, messages)

    if len(known) < len(messages):
        names = sorted(diary_categories)
        names += [c for c in gemini_parser.DEFAULT_CATEGORIES if c not in diary_categories]
        try:
            gemini_parser.classify_messages(messages, names, llm_client, known, on_checkpoint=save)
        except LLMError as exc:
            log(f"    ✗ {exc}")
        missing = len(messages) - len(latest)
        if missing:
            problems.append(f"{path.name}: {missing} message(s) not classified yet")
    return gemini_parser.to_assembler_entries(messages, latest, str(path), diary_categories)


def process_old_diary(path: Path, llm_client: IngestorLLMClient) -> list[dict]:
    """Split one text diary into dated entries.

    Raises:
        ValueError: If no date was found, because every entry would be misdated.
        LLMError: If the model fails. Dates found so far are kept for the next run.
    """
    store = ProgressStore(str(CACHE_DIR))
    anchors = old_diary_parser.scan_file(
        str(path), llm_client,
        prior_checkpoint=store.load_date_cache(str(path)),
        on_checkpoint=lambda found: store.save_date_cache(str(path), found),
        log=log,
    )
    lines = old_diary_parser.read_lines(str(path))
    if not anchors and any(line.strip() for line in lines):
        raise ValueError("no date headings found, so its entries cannot be placed")
    entries = old_diary_parser.resolve_undated(old_diary_parser.build_entries(lines, anchors))
    return old_diary_parser.to_assembler_entries(entries, str(path))


def parse_sources(
    sources: dict[str, list[Path]], config: dict, rescan_diary: bool, problems: list[str],
) -> tuple[list[dict], list[tuple[Path, int]]]:
    """Parse every input file. One bad file does not stop the others.

    Returns:
        All entries, and the text diaries read with their entry counts. The caller marks
        those as processed once their entries are safely stored.
    """
    client = IngestorLLMClient(
        api_base=config["ingestor"]["api_base"],
        model_name=config["ingestor"]["model"],
        api_key=config["ingestor"]["api_key"],
        reasoning_effort=config["ingestor"]["reasoning_effort"],
    )
    categories = set(config["diary_categories"])
    entries: list[dict] = []
    diaries_read: list[tuple[Path, int]] = []
    for kind, paths in sources.items():
        for path in paths:
            if kind == "old_diary" and not rescan_diary and ProgressStore(str(CACHE_DIR)).is_processed(str(path)):
                log(f"  {path.name}: unchanged")
                continue
            log(f"  {path.name}: reading…")
            try:
                if kind == "owui":
                    found = process_owui(path)
                elif kind == "gemini":
                    found = process_gemini(path, client, categories, problems)
                else:
                    found = process_old_diary(path, client)
                    diaries_read.append((path, len(found)))
            except Exception as exc:  # any fault in one file must not lose the others
                log(f"    ✗ {exc}")
                problems.append(f"{path.name}: {exc}")
                continue
            log(f"    → {len(found)} diary entries")
            entries.extend(found)
    return entries, diaries_read


# ── Step 3: Assemble ───────────────────────────────────────────────────────

def assemble(entries: list[dict]) -> list[str]:
    """Store new entries and return the dates that changed."""
    assembler = Assembler(DIARY_DB, log=log)
    result = assembler.assemble(entries)
    log(f"  {result['appended']} new, {result['skipped_duplicates']} already known, "
        f"{result['replaced']} replaced by an edited version")
    if DIARY_DB.exists() and (result["changed_dates"] or not MERGED_JSON.exists()):
        assembler.regenerate_merged(MERGED_JSON)
    return result["changed_dates"]


# ── Step 4: Summarise ──────────────────────────────────────────────────────

def make_builder(
    conn: sqlite3.Connection, client: AnalyzerLLMClient, settings: dict, refresh_legacy: bool = False,
) -> HierarchyBuilder:
    """Create a builder that logs to the console."""
    return HierarchyBuilder(
        client, ProgressManager(conn), summarization_config(settings, refresh_legacy), log=log,
    )


def run_summarization(
    client: AnalyzerLLMClient, settings: dict, refresh_legacy: bool = False,
) -> tuple[int, list[str]]:
    """Bring all summaries up to date.

    Returns:
        How many summaries were planned, and what could not be finished.
    """
    with closing(get_db_connection(DIARY_DB)) as conn:
        init_db(conn)
        builder = make_builder(conn, client, settings, refresh_legacy)
        days = load_from_db(conn)
        planned = sum(len(keys) for keys in builder.plan(days).values())
        if planned:
            builder.run(days)
        return planned, builder.failures


def update_search_index(problems: list[str]) -> None:
    """Bring the full-text index up to date. A failure is reported, not raised.

    Entries and summaries are already saved at this point, and the next run tries again.
    """
    if not DIARY_DB.exists():
        return
    try:
        with closing(get_db_connection(DIARY_DB)) as conn:
            init_db(conn)
            changed = refresh_search_index(conn, log)
            if changed:
                log(f"  ✓ Search index updated ({changed} texts)")
    except DatabaseError as exc:
        problems.append(f"search index not updated, new text cannot be searched yet: {exc}")


# ── Step 5: Search by meaning ──────────────────────────────────────────────

def update_embedding_vectors() -> None:
    """Bring search-by-meaning vectors up to date.

    Failures never change the exit code of ``auto_ingest.py``; they are reported in one line
    so the next run continues. ``KeyboardInterrupt`` passes through.
    """
    try:
        emb_settings = load_embedding_settings(CONFIG_FILE, None, os.environ)
    except ValueError as exc:
        log("=== 5. SEARCH BY MEANING ===")
        log(f"  ✗ Vectors are not up to date ({exc}); the next run continues.")
        return

    if not emb_settings.enabled:
        return

    log("=== 5. SEARCH BY MEANING ===")
    try:
        # Imported lazily so auto_ingest.py still works without numpy when embedding is off.
        from diary_search import maintenance

        report = maintenance.update_vectors(DIARY_DB, emb_settings, ROOT, log=lambda msg: log(f"  {msg}"))
    except (SemanticSearchError, ValueError) as exc:
        log(f"  ✗ Vectors are not up to date ({exc}); the next run continues.")
    except Exception as exc:  # noqa: BLE001 - show type only so unexpected messages never leak diary text
        log(f"  ✗ Vectors are not up to date ({type(exc).__name__}); the next run continues.")
    else:
        if report.added or report.removed or report.refused or report.chunks_embedded:
            log(f"  ✓ Vectors updated: {maintenance.format_refresh_report(report)}")
        else:
            log("  ✓ All vectors are up to date.")


# ── Status ─────────────────────────────────────────────────────────────────

def show_status(client: AnalyzerLLMClient, settings: dict) -> None:
    """Print what is stored and what a run would do. Reads only."""
    if not DIARY_DB.exists():
        log(f"  No database yet at {DIARY_DB}. A run will create it.")
        return
    with closing(get_db_connection(DIARY_DB)) as conn:
        # Not a "file:...?mode=ro" address: those do not work for Windows network paths.
        conn.execute("PRAGMA query_only = ON")
        days = load_from_db(conn)
        entries = sum(len(d.entries) for d in days)
        span = f", {days[0].date} to {days[-1].date}" if days else ""
        log(f"  Stored: {entries} entries on {len(days)} days{span}")

        builder = make_builder(conn, client, settings)
        stored = builder.progress.status_summary()
        plan = builder.plan(days)
        refresh = make_builder(conn, client, settings, refresh_legacy=True).plan(days)
        for level in LEVELS:
            reasons = ", ".join(f"{n} × {reason}" for reason, n in Counter(plan[level].values()).items())
            log(f"  {level:5s} {stored.get(level, 0):4d} stored, {len(plan[level])} to do"
                + (f" ({reasons})" if reasons else ""))
        extra = {level: len(refresh[level]) - len(plan[level]) for level in LEVELS}
        if any(extra.values()):
            log("  Older summaries that miss entries or text: "
                + ", ".join(f"{n} {level}" for level, n in extra.items() if n)
                + ". Redo them with --refresh-stale.")

    try:
        emb_settings = load_embedding_settings(CONFIG_FILE, None, os.environ)
    except ValueError as exc:
        log(f"  Search by meaning: invalid settings ({exc})")
    else:
        if emb_settings.enabled:
            try:
                from diary_search import maintenance

                with_vectors, total = maintenance.count_vectors(DIARY_DB, emb_settings)
                log(f"  Search by meaning: {with_vectors} of {total} entries and summaries have vectors")
            except SemanticSearchError as exc:
                log(f"  Search by meaning: unavailable ({exc})")


# ── Main ───────────────────────────────────────────────────────────────────

def main(argv: Optional[list[str]] = None) -> int:
    """Run the pipeline.

    Returns:
        The exit code: 0 if everything is up to date, 1 if something is unfinished.
    """
    args = parse_args(argv)
    # Windows consoles may use a code page without the symbols in the log.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    logging.basicConfig(level=logging.WARNING, format="  %(levelname)s: %(message)s")
    if args.data_dir:
        set_data_dir(args.data_dir.resolve())
    config = load_config()
    apply_overrides(config, args)
    settings = config["summarization"]
    analyzer = AnalyzerLLMClient(
        api_base=config["analyzer"]["api_base"],
        model_name=config["analyzer"]["model"],
        api_key=config["analyzer"]["api_key"],
        timeout=settings["timeout_seconds"],
        reasoning_effort=config["analyzer"]["reasoning_effort"],
    )

    if args.status:
        show_status(analyzer, settings)
        return 0

    log(f"Reading files with {config['ingestor']['model']} at {config['ingestor']['api_base']}")
    log(f"Summarising with   {config['analyzer']['model']} at {config['analyzer']['api_base']}")
    sources = scan_raw_data()
    log("=== 1. INPUT FILES === " + ", ".join(f"{len(paths)} {kind}" for kind, paths in sources.items()))
    if args.dry_run:
        for path in (p for paths in sources.values() for p in paths):
            log(f"  would read {path.name}")
        log("=== SUMMARIES, before any new entries ===")
        show_status(analyzer, settings)
        return 0

    problems: list[str] = []
    for folder in (CACHE_DIR, MERGED_JSON.parent):
        folder.mkdir(parents=True, exist_ok=True)

    log("=== 2. READ ===")
    entries, diaries_read = parse_sources(sources, config, args.rescan_diary, problems)

    log("=== 3. STORE ===")
    assemble(entries)
    store = ProgressStore(str(CACHE_DIR))
    for path, count in diaries_read:
        store.mark_processed(str(path), source_type="old_diary", entries_added=count)

    try:
        if not args.skip_analysis and DIARY_DB.exists():
            log("=== 4. SUMMARISE ===")
            planned, failures = run_summarization(analyzer, settings, args.refresh_stale)
            problems += failures
            if not planned:
                log("  ✓ All summaries are up to date.")
    finally:
        # Also after Ctrl+C or a crash: what was stored should be searchable.
        update_search_index(problems)

    if not args.skip_embedding and DIARY_DB.exists():
        update_embedding_vectors()

    if problems:
        log(f"⚠ Finished with {len(problems)} problem(s). Run again to retry:")
        for problem in problems:
            log(f"  - {problem}")
        return 1
    log("✓ Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
