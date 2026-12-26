"""
old_diary_parser.py
===================
Splits a plain-text or Markdown diary into dated entries.

A line that starts with a full numeric date (2024-03-17 or 17.3.2024) is recognised
directly. Other lines containing a digit are shown to a model, which also understands
"March 17th, 2024". Lines without a digit cannot hold a full date and are skipped.

Produces entries: {datetime_parsed, datetime_raw, user}
Supports checkpoint save-state to resume partial runs.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

from diary_core.llm_client import LLMError, LLMUnavailableError
from diary_core.prompt_templates import DATE_SYSTEM, DATE_USER

LogCallback = Callable[[str], None]

SNIPPET_CHARS = 400
CHECKPOINT_EVERY = 50
# Enough for a model that thinks first. Others stop by themselves after the date.
ANSWER_TOKENS = 2048
MAX_FAILURES_IN_A_ROW = 3

# A date at the very start of the line, not continued by more digits or a range.
_ISO_DATE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?![\d-])")
_DOTTED_DATE = re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})(?![\d-])")


def find_numeric_date(line: str) -> Optional[str]:
    """Return the date a line starts with, or None.

    Only the ISO form and the dotted day.month.year form are accepted. Dates with
    slashes can be read two ways, so they are left to the model.
    """
    text = line.strip().lstrip("#* \t")
    if match := _ISO_DATE.match(text):
        year, month, day = map(int, match.groups())
    elif match := _DOTTED_DATE.match(text):
        day, month, year = map(int, match.groups())
    else:
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _extract_date_with_llm(snippet: str, llm_client) -> Optional[str]:
    """Ask the model for the date in a line.

    An answer whose year does not appear in the line was guessed, and is ignored.

    Raises:
        LLMError: If the model gives no answer.
    """
    snippet = snippet[:SNIPPET_CHARS]
    answer = llm_client.complete(
        DATE_SYSTEM, DATE_USER.format(snippet=snippet), max_tokens=ANSWER_TOKENS, temperature=0.0,
    ).strip()
    try:
        found = date.fromisoformat(answer)
    except ValueError:
        return None
    numbers = re.findall(r"\d+", snippet)
    return found.isoformat() if str(found.year) in numbers or f"{found.year % 100:02d}" in numbers else None


def _valid_checkpoint(prior: list[dict], lines: list[str]) -> list[dict]:
    """Keep cached anchors that still match the file.

    Editing a diary moves its lines, so an anchor is looked up by its text. It keeps its
    order relative to the other anchors.
    """
    stripped = [line.strip() for line in lines]
    valid = []
    start = 0
    for anchor in sorted(prior, key=lambda a: a["line_index"]):
        text = anchor.get("line_text", "").strip()
        index = anchor["line_index"]
        if not (start <= index < len(stripped) and stripped[index] == text):
            try:
                index = stripped.index(text, start)
            except ValueError:
                continue
        valid.append({**anchor, "line_index": index})
        start = index + 1
    return valid


def scan_file(
    filepath: str,
    llm_client,
    prior_checkpoint: Optional[list[dict]] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    on_checkpoint: Optional[Callable[[list[dict]], None]] = None,
    stop_event=None,
    log: Optional[LogCallback] = None,
) -> list[dict]:
    """
    Scan a text file line by line for date headers.

    Args:
        filepath: The diary file.
        llm_client: Client whose ``complete`` returns text.
        prior_checkpoint: Anchors from an earlier scan of the same file.
        on_progress: Called with (line, total lines, result).
        on_checkpoint: Called regularly with the anchors found so far.
        stop_event: Stops the scan when set.
        log: Receives progress messages.

    Returns:
        Anchors {line_index, datetime_parsed, line_text}, in file order.

    Raises:
        LLMError: If the server is unreachable or keeps failing. Carrying on would merge
            the rest of the diary into one entry. Anchors found so far are checkpointed.
    """
    _log = log or (lambda m: None)
    lines = read_lines(filepath)
    total = len(lines)
    _log(f"  Scanning {total} lines for date headers…")

    anchors = {a["line_index"]: a for a in _valid_checkpoint(prior_checkpoint or [], lines)}
    model_calls = failures = 0

    def checkpoint() -> list[dict]:
        ordered = [anchors[i] for i in sorted(anchors)]
        if on_checkpoint:
            on_checkpoint(ordered)
        return ordered

    for i, line in enumerate(lines):
        if stop_event and stop_event.is_set():
            break
        stripped = line.strip()
        date_str = find_numeric_date(stripped)
        # Also when the line is cached: earlier model answers sometimes swapped day and month.
        if date_str:
            anchors[i] = {"line_index": i, "datetime_parsed": date_str, "line_text": stripped}
        elif stripped and i not in anchors:
            if re.search(r"\d", stripped[:SNIPPET_CHARS]):
                model_calls += 1
                try:
                    date_str = _extract_date_with_llm(stripped, llm_client)
                    failures = 0
                except LLMError as exc:
                    failures += 1
                    _log(f"    ⚠ Line {i + 1}: no answer from the model ({exc})")
                    if isinstance(exc, LLMUnavailableError) or failures == MAX_FAILURES_IN_A_ROW:
                        checkpoint()
                        raise
            if date_str:
                anchors[i] = {"line_index": i, "datetime_parsed": date_str, "line_text": stripped}
        if on_progress and stripped:
            on_progress(i + 1, total, anchors[i]["datetime_parsed"] if i in anchors else "none")
        if (i + 1) % CHECKPOINT_EVERY == 0:
            checkpoint()

    _log(f"  {len(anchors)} dates found, {model_calls} line(s) needed the model.")
    return checkpoint()


def read_lines(filepath: str) -> list[str]:
    """Read a diary file. A byte order mark, which Windows editors add, is dropped."""
    with open(filepath, "r", encoding="utf-8-sig") as f:
        return f.readlines()


def build_entries(lines: list[str], anchors: list[dict]) -> list[dict]:
    """
    Given raw file lines and detected anchor positions,
    group text between anchors into diary entries.
    """
    entries = []

    if not anchors:
        content = "".join(lines).strip()
        if content:
            entries.append({"datetime_parsed": None, "datetime_raw": "None", "user": content})
        return entries

    # Text before first anchor
    first_idx = anchors[0]["line_index"]
    if first_idx > 0:
        pre = "".join(lines[:first_idx]).strip()
        if pre:
            entries.append({"datetime_parsed": None, "datetime_raw": "Prior to first entry", "user": pre})

    for j, anchor in enumerate(anchors):
        start = anchor["line_index"]
        end = anchors[j + 1]["line_index"] if j + 1 < len(anchors) else len(lines)
        content = "".join(lines[start:end]).strip()
        entries.append({
            "datetime_parsed": f"{anchor['datetime_parsed']}T00:00:00" if anchor["datetime_parsed"] else None,
            "datetime_raw": lines[start].strip(),
            "user": content,
        })

    return entries


def resolve_undated(entries: list[dict]) -> list[dict]:
    """
    Assign undated entries to the day before the earliest dated entry.
    """
    dated = [e for e in entries if e.get("datetime_parsed")]
    undated = [e for e in entries if not e.get("datetime_parsed")]

    if not undated:
        return entries

    earliest = None
    if dated:
        dated.sort(key=lambda e: e["datetime_parsed"])
        try:
            earliest = datetime.strptime(dated[0]["datetime_parsed"][:10], "%Y-%m-%d")
        except ValueError:
            pass

    for e in undated:
        if earliest:
            target = (earliest - timedelta(days=1)).strftime("%Y-%m-%d")
            e["datetime_parsed"] = f"{target}T00:00:00"
            e["user"] += f"\n\n[Note: undated entry, placed before {earliest.strftime('%Y-%m-%d')}]"
        else:
            e["datetime_parsed"] = "1970-01-01T00:00:00"

    all_entries = dated + undated
    all_entries.sort(key=lambda e: e.get("datetime_parsed", ""))
    return all_entries


def to_cache_format(entries: list[dict]) -> list[dict]:
    """
    Convert parsed old diary entries to Gemini cache format:
    [{datetime_raw, datetime_parsed, user, response}]
    so they can be saved to disk and reloaded by preparsed_loader.
    """
    result = []
    for e in entries:
        result.append({
            "datetime_raw":    e.get("datetime_raw", ""),
            "datetime_parsed": e.get("datetime_parsed") or "",
            "user":            e.get("user", "").strip(),
            "response":        "",
        })
    return result


def to_assembler_entries(entries: list[dict], source_file: str) -> list[dict]:
    """Convert old diary entries to assembler-compatible format."""
    result = []
    name = Path(source_file).name
    for e in entries:
        dt_str = e.get("datetime_parsed")
        if not dt_str:
            continue
        try:
            dt = datetime.fromisoformat(dt_str)
        except ValueError:
            continue
        result.append({
            "date": dt.strftime("%Y-%m-%d"),
            "time": dt.strftime("%H:%M:%S"),
            "source": "old_diary",
            "source_file": name,
            "role": "user",
            "text": e.get("user", "").strip(),
        })
    return result
