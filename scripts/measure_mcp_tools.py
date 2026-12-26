#!/usr/bin/env python3
"""Measure what the Diary MCP tools cost an agent: response size, tokens, latency.

Runs a fixed set of calls against ``data/diary.db`` and prints one line per call.
Dates and entity IDs are picked from the database at run time and never printed,
so neither this file nor its output contains diary content.

Every call uses only the original parameters, so the same script can measure an
older checkout. That is how the before/after comparison is made:

    python scripts/measure_mcp_tools.py --json after.json
    python scripts/measure_mcp_tools.py --project-root /path/to/old/checkout --json before.json
    python scripts/measure_mcp_tools.py --compare before.json after.json

Work on a copy of the database: opening the original may write to it.

Tokens are counted with ``tiktoken`` (o200k_base) when it is installed and
estimated as characters / 4 otherwise. Neither is the exact count of any
particular model, but the same method is used for both sides of a comparison.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
REPEATS = 5
Case = tuple[str, str, dict[str, Any]]


def make_token_counter() -> tuple[Callable[[str], int], str]:
    """Return a token-counting function and a description of the method."""
    try:
        import tiktoken
    except ImportError:
        return (lambda text: len(text) // 4), "characters / 4"
    encoding = tiktoken.get_encoding("o200k_base")
    return (lambda text: len(encoding.encode(text, disallowed_special=()))), "tiktoken o200k_base"


def build_cases(conn: Any) -> list[Case]:
    """Choose representative calls from whatever the database contains.

    Args:
        conn: Open connection to a populated diary database.

    Returns:
        (label, tool name, keyword arguments) triples.
    """

    def column(sql: str, *args: Any) -> list[Any]:
        return [row[0] for row in conn.execute(sql, args).fetchall()]

    def periods(level: str) -> list[str]:
        return column("SELECT period_start FROM summary WHERE level = ? ORDER BY 1", level)

    days_by_size = column("SELECT date FROM raw_entry GROUP BY date ORDER BY sum(length(text))")
    people = column("SELECT id FROM entity_profile ORDER BY length(data_json)")
    months, weeks, days = periods("month"), periods("week"), periods("day")
    full_year = max({m[:4] for m in months}, key=lambda y: sum(m.startswith(y) for m in months))
    busy_month = max(months, key=lambda m: sum(d.startswith(m) for d in days))
    month_weeks = [w for w in weeks if w.startswith(busy_month)]

    return [
        ("help manual", "get_diary_architecture_help", {}),
        ("list_entities", "list_entities", {}),
        ("profile: largest person", "get_entity_profile", {"entity_id": people[-1]}),
        ("profile: median person", "get_entity_profile", {"entity_id": people[len(people) // 2]}),
        ("profile: arc only", "get_entity_profile", {"entity_id": people[-1], "mode": "arc"}),
        ("profile: misspelt id", "get_entity_profile", {"entity_id": max(people, key=len)[:-1]}),
        ("profile: unknown person", "get_entity_profile", {"entity_id": "zzz_nobody"}),
        ("profile: malformed as_of_date", "get_entity_profile",
         {"entity_id": people[len(people) // 2], "as_of_date": "last March"}),
        ("list years", "list_summary_files", {"level": "year"}),
        ("list months", "list_summary_files", {"level": "month"}),
        ("list weeks", "list_summary_files", {"level": "week"}),
        ("list days", "list_summary_files", {"level": "day"}),
        ("list: invalid level", "list_summary_files", {"level": "quarter"}),
        ("summary: one year", "get_summary", {"level": "year", "target_dates": [full_year]}),
        ("summary: one month", "get_summary", {"level": "month", "target_dates": [busy_month]}),
        ("summary: weeks of a month", "get_summary", {"level": "week", "target_dates": month_weeks}),
        ("summary: one day", "get_summary", {"level": "day", "target_dates": [days[len(days) // 2]]}),
        ("summary: all months of a year", "get_summary",
         {"level": "month", "target_dates": [m for m in months if m.startswith(full_year)]}),
        ("summary: every day (huge)", "get_summary", {"level": "day", "target_dates": days}),
        ("summary: out of range", "get_summary", {"level": "month", "target_dates": ["1999-01"]}),
        ("summary: malformed date", "get_summary", {"level": "month", "target_dates": ["June 2025"]}),
        ("list_raw_files", "list_raw_files", {}),
        ("raw: median day", "get_raw_entry", {"target_dates": [days_by_size[len(days_by_size) // 2]]}),
        ("raw: largest day", "get_raw_entry", {"target_dates": [days_by_size[-1]]}),
        ("raw: 30 days (huge)", "get_raw_entry", {"target_dates": sorted(days_by_size)[-30:]}),
        ("raw: out of range", "get_raw_entry", {"target_dates": ["1999-01-01"]}),
        ("raw: malformed date", "get_raw_entry", {"target_dates": ["yesterday"]}),
        ("search user: typical word", "search_full_text", {"query": "burnout"}),
        ("search user: broad word", "search_full_text", {"query": "work"}),
        ("search user: limit 10", "search_full_text", {"query": "work", "limit": 10}),
        ("search user: one year only", "search_full_text",
         {"query": "work", "date_from": "2025-01-01", "date_to": "2025-12-31"}),
        ("search user: no match", "search_full_text", {"query": "zzzqqq"}),
        ("search user: several words", "search_full_text", {"query": "summer vacation cottage"}),
        ("search summaries", "search_full_text", {"query": "burnout", "scope": "summaries"}),
        ("search raw", "search_full_text", {"query": "burnout", "scope": "raw"}),
        ("search all", "search_full_text", {"query": "work", "scope": "all"}),
        ("search raw: hyphen", "search_full_text", {"query": "self-care", "scope": "raw"}),
        ("search raw: quote mark", "search_full_text", {"query": '"burnout', "scope": "raw"}),
        ("search: unknown scope", "search_full_text", {"query": "burnout", "scope": "diary"}),
    ]


def describe_outcome(output: str) -> str:
    """Summarise a response as a short, content-free outcome label."""
    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return "error" if output.startswith("ERROR") else "text"
    if isinstance(data, dict) and "error" in data:
        return "error"
    if isinstance(data, dict) and "total_hits" in data:
        return f"{len(data['results'])} of {data['total_hits']} hits"
    if isinstance(data, list) and data and "status" in data[0]:
        statuses = [item["status"] for item in data]
        return ", ".join(f"{statuses.count(s)} {s}" for s in dict.fromkeys(statuses))
    return "ok, paged" if isinstance(data, dict) and "next" in data else "ok"


def measure(project_root: Path) -> dict[str, Any]:
    """Run every case against the server code and database in ``project_root``."""
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(project_root))
    from mcp_server import mcp_server as server

    count_tokens, method = make_token_counter()

    def row(label: str, text: str, outcome: str, millis: float | None) -> dict[str, Any]:
        return {"case": label, "chars": len(text), "tokens": count_tokens(text),
                "ms": millis, "outcome": outcome}

    # What a client loads before the first call. Only name, description and
    # inputSchema are shown to a model; outputSchema stays in the client.
    tools = asyncio.run(server.mcp.list_tools())
    listing = json.dumps(
        [{"name": t.name, "description": t.description, "inputSchema": t.inputSchema} for t in tools],
        ensure_ascii=False,
    )
    rows = [
        row("tool list", listing, f"{len(tools)} tools", None),
        row("server instructions", server.mcp.instructions or "", "", None),
    ]

    for label, tool_name, kwargs in build_cases(server._get_db()):
        timings: list[float] = []
        for _ in range(REPEATS):
            started = time.perf_counter()
            try:
                output = getattr(server, tool_name)(**kwargs)
            except Exception as exc:  # A crash is itself a result worth recording.
                output = f"ERROR (raised {type(exc).__name__})"
            timings.append((time.perf_counter() - started) * 1000)
        rows.append(row(label, output, describe_outcome(output), round(statistics.median(timings), 1)))
    return {"token_method": method, "rows": rows}


def print_rows(result: dict[str, Any]) -> None:
    """Print one measurement run as a Markdown table."""
    print(f"Tokens: {result['token_method']}. Latency: median of {REPEATS} in-process calls.\n")
    print("| Call | Chars | Tokens | ms | Outcome |\n|---|---:|---:|---:|---|")
    for r in result["rows"]:
        print(f"| {r['case']} | {r['chars']:,} | {r['tokens']:,} | {r['ms'] or ''} | {r['outcome']} |")


def print_comparison(before: dict[str, Any], after: dict[str, Any]) -> None:
    """Print two measurement runs side by side as a Markdown table."""
    old_rows = {r["case"]: r for r in before["rows"]}
    print("| Call | Tokens before | Tokens after | ms before | ms after | Outcome before | Outcome after |")
    print("|---|---:|---:|---:|---:|---|---|")
    for new in after["rows"]:
        old = old_rows[new["case"]]
        print(f"| {new['case']} | {old['tokens']:,} | {new['tokens']:,} | {old['ms'] or ''} | "
              f"{new['ms'] or ''} | {old['outcome']} | {new['outcome']} |")


def main() -> None:
    """Parse arguments and run or compare measurements."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_ROOT, help="checkout to measure")
    parser.add_argument("--json", type=Path, help="also save the result to this file")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()

    if args.compare:
        print_comparison(*(json.loads(path.read_text(encoding="utf-8")) for path in args.compare))
        return
    result = measure(args.project_root.resolve())
    print_rows(result)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
