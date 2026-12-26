"""
gemini_parser.py
================
Step 1: Parse MyActivity.html → list of {datetime_raw, datetime_parsed, user, response}
Step 2: Classify messages via LLM (local or OpenRouter) with checkpoint save-state

Output entries for assembler: {date, time, source, source_file, role, text, category}
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional
from zoneinfo import ZoneInfo

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

from diary_core.llm_client import LLMError, LLMUnavailableError
from diary_core.prompt_templates import CLASSIFY_SYSTEM, CLASSIFY_USER

LogCallback = Callable[[str], None]

FOOTER_SIGNAL = "This activity was saved to your Google Account"

DEFAULT_CATEGORIES = [
    "self_reflection_psychology_therapy_dating",
    "other_personal",
    "coding_related",
    "other",
]

# Enough for a model that thinks first. Others stop by themselves after the category.
ANSWER_TOKENS = 2048
CHECKPOINT_EVERY = 10
MAX_FAILURES_IN_A_ROW = 3

# Offsets of the zone names Google writes, and the zone the diary is kept in.
HOME_ZONE = "Europe/Helsinki"
_ZONE_HOURS = {"EET": 2, "EEST": 3, "UTC": 0, "GMT": 0}

# Every activity in the export is one top-level block that starts with this tag.
_ACTIVITY_START = re.compile(r'(?=<div class="outer-cell)')


# ── Step 1: HTML Parsing ──────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _to_home_time(moment: datetime, zone: str) -> datetime:
    """Return the local time that applied on that date.

    Google writes a whole export in the offset of the day it was made, so an export made in
    winter shows summer messages one hour early. Unknown zones are left as they are.
    """
    if zone not in _ZONE_HOURS:
        return moment
    fixed = moment.replace(tzinfo=timezone(timedelta(hours=_ZONE_HOURS[zone])))
    return fixed.astimezone(ZoneInfo(HOME_ZONE)).replace(tzinfo=None)


def _parse_datetime(raw: str) -> Optional[str]:
    zone = re.search(r"\s([A-Z]{2,5})$", raw.strip())
    raw_no_tz = re.sub(r"\s+[A-Z]{2,5}$", "", raw.strip()).strip()
    for fmt in [
        "%b %d, %Y, %I:%M:%S %p", "%b %d, %Y, %H:%M:%S",
        "%B %d, %Y, %I:%M:%S %p", "%B %d, %Y, %H:%M:%S",
    ]:
        try:
            moment = datetime.strptime(raw_no_tz, fmt)
            return _to_home_time(moment, zone.group(1) if zone else "").isoformat()
        except ValueError:
            continue
    return None


def _extract_response_bs4(cell, datetime_raw: str) -> Optional[str]:
    raw_html = str(cell)
    ts_escaped = re.escape(datetime_raw[:10])
    ts_pos = re.search(ts_escaped, raw_html)
    if ts_pos is None:
        return None
    frag = BeautifulSoup(raw_html[ts_pos.end():], "html.parser")
    parts = [
        tag.get_text(" ", strip=True)
        for tag in frag.find_all(["p", "h3", "li"])
        if tag.get_text(" ", strip=True) and FOOTER_SIGNAL not in tag.get_text()
    ]
    return " ".join(parts) if parts else None


def _extract_fields(full_text: str, cell=None) -> Optional[dict]:
    footer_idx = full_text.find(FOOTER_SIGNAL)
    if footer_idx != -1:
        full_text = full_text[:footer_idx]

    prompted_idx = full_text.find("Prompted")
    if prompted_idx == -1:
        return None
    after = full_text[prompted_idx + len("Prompted"):].strip()

    was_used_m = re.search(
        r"\s+was used in this chat\.\s+Manage your Gems\.\s*", after, re.DOTALL
    )

    if not was_used_m:
        ts_m = re.search(
            r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
            r"\s+\d{1,2},\s+\d{4},\s+\d{1,2}:\d{2}:\d{2}\s+(?:AM|PM)(?:\s+[A-Z]{2,5})?)",
            after,
        )
        if not ts_m:
            return None
        return {
            "datetime_raw": ts_m.group(1).strip(),
            "datetime_parsed": _parse_datetime(ts_m.group(1).strip()),
            "user": _clean_text(after[: ts_m.start()]),
            "response": _clean_text(after[ts_m.end():]),
        }

    before_was = after[: was_used_m.start()]
    after_was  = after[was_used_m.end():]

    ts_pat = re.compile(
        r"^((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"\s+\d{1,2},\s+\d{4},\s+\d{1,2}:\d{2}:\d{2}\s+(?:AM|PM)(?:\s+[A-Z]{2,5})?)\s*"
    )
    ts_m = ts_pat.match(after_was.strip())
    datetime_raw = ts_m.group(1).strip() if ts_m else ""
    response_raw = after_was.strip()[ts_m.end():].strip() if ts_m else after_was.strip()

    last_period = before_was.rfind(". ")
    if last_period != -1 and last_period > len(before_was) * 0.3:
        user_raw = before_was[: last_period + 1].strip()
    else:
        user_raw = before_was.strip()

    if cell is not None and BS4_AVAILABLE:
        response_raw = _extract_response_bs4(cell, datetime_raw) or response_raw

    return {
        "datetime_raw": datetime_raw,
        "datetime_parsed": _parse_datetime(datetime_raw),
        "user": _clean_text(user_raw),
        "response": _clean_text(response_raw),
    }


def _parse_with_bs4(html: str) -> list[dict]:
    """Parse the export one activity at a time.

    Building one tree for a whole 40 MB export takes minutes and most of a gigabyte.
    Activities are independent, so each block gets a small tree of its own.
    """
    messages = []
    for block in _ACTIVITY_START.split(html):
        if "Prompted" not in block:
            continue
        cell = BeautifulSoup(block, "html.parser").find(
            "div",
            class_=lambda c: c and "content-cell" in c and "mdl-typography--body-1" in c,
        )
        if cell is None:
            continue
        msg = _extract_fields(cell.get_text(" ", strip=False), cell)
        if msg:
            messages.append(msg)
    return messages


def _parse_with_regex(html: str) -> list[dict]:
    text = re.sub(r"<[^>]+>", " ", html)
    for ent, rep in [("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"),
                     ("&gt;", ">"), ("&#39;", "'"), ("&quot;", '"')]:
        text = text.replace(ent, rep)
    text = re.sub(r"\s+", " ", text)
    messages = []
    for chunk in re.split(r"Prompted", text)[1:]:
        footer_idx = chunk.find(FOOTER_SIGNAL)
        if footer_idx != -1:
            chunk = chunk[:footer_idx]
        msg = _extract_fields("Prompted" + chunk)
        if msg:
            messages.append(msg)
    return messages


def parse_gemini_html(filepath: str, log: Optional[LogCallback] = None) -> list[dict]:
    """Parse MyActivity.html -> list of message dicts."""
    _log = log or (lambda m: None)
    with open(filepath, "r", encoding="utf-8") as f:
        html = f.read()
    messages = _parse_with_bs4(html) if BS4_AVAILABLE else _parse_with_regex(html)
    _log(f"  Parsed {len(messages)} messages from {Path(filepath).name}")
    undated = sum(1 for m in messages if not m["datetime_parsed"])
    if undated:
        _log(f"  ⚠ {undated} message(s) have no readable date and will be left out")
    return messages


def message_key(message: dict) -> str:
    """Return an identifier for a message that stays the same in later exports.

    Google lists the newest activity first, so a message's position changes with every
    export and cannot be used to remember its category.
    """
    when = message.get("datetime_parsed") or message.get("datetime_raw", "")
    text = f"{when}|{message.get('user', '')}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]



# ── Step 2: Classification ────────────────────────────────────────────────

def _match_category(raw: str, categories: list[str]) -> str:
    """
    Robustly map a raw LLM response string to one of the known categories.

    Strategy (strictest to loosest):
    1. Exact match after normalising non-alphanumeric chars to '_'.
    2. If the normalised raw equals a single complete underscore-token that
       uniquely identifies one category, use that category.
    3. Fall back to the "other" category (or the last category if "other"
       is not in the list).

    The previous code used `c.lower() in raw` and `raw in c.lower()` which
    caused substring false-positives, e.g. the LLM returning "other" would
    match "other_personal" because "other" is a prefix of that name.
    """
    raw_norm = re.sub(r"[^a-z0-9_]", "_", raw.lower()).strip("_")

    # 1. Exact match
    for c in categories:
        if c.lower() == raw_norm:
            return c

    # 2. Unique single-token match — the raw response is one underscore-segment
    #    that appears in exactly one category (and only that category).
    if raw_norm:
        matches = [
            c for c in categories
            if raw_norm in c.lower().split("_")
        ]
        if len(matches) == 1:
            return matches[0]

    # 3. Fallback to "other"
    return next((c for c in categories if c.lower() == "other"), categories[-1])


def classify_messages(
    messages: list[dict],
    categories: list[str],
    llm_client,
    checkpoint: dict[int, str],
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    on_checkpoint: Optional[Callable[[dict[int, str]], None]] = None,
    stop_event=None,
) -> dict[int, str]:
    """
    Classify every message that is not in the checkpoint yet.

    A message the model could not classify is left out of the result, so the next run
    tries it again. Recording it as "other" would drop it from the diary for good.

    Args:
        messages: Output of ``parse_gemini_html``.
        categories: Allowed category names.
        llm_client: Client whose ``complete`` returns text.
        checkpoint: {message index: category} from earlier runs.
        on_progress: Called with (current, total, category).
        on_checkpoint: Called regularly with the result so far.
        stop_event: Stops classification when set.

    Returns:
        The checkpoint extended with the new classifications.

    Raises:
        LLMError: If the server is unreachable or fails several times in a row. The
            result so far is checkpointed first.
    """
    system_prompt = CLASSIFY_SYSTEM.format(
        categories="\n".join(f"- {c}" for c in categories)
    )
    total = len(messages)
    result = dict(checkpoint)
    failures = 0
    try:
        for i, msg in enumerate(messages):
            if stop_event and stop_event.is_set():
                break
            if i not in result:
                user_content = CLASSIFY_USER.format(
                    user=msg.get("user", "")[:600],
                    response_preview=msg.get("response", "")[:400],
                )
                try:
                    answer = llm_client.complete(
                        system_prompt, user_content, max_tokens=ANSWER_TOKENS, temperature=0.0,
                    )
                except LLMError as exc:
                    failures += 1
                    if isinstance(exc, LLMUnavailableError) or failures == MAX_FAILURES_IN_A_ROW:
                        raise
                    continue
                failures = 0
                result[i] = _match_category(answer, categories)
                if on_checkpoint and len(result) % CHECKPOINT_EVERY == 0:
                    on_checkpoint(result)
            if on_progress:
                on_progress(i + 1, total, result[i])
    finally:
        if on_checkpoint:
            on_checkpoint(result)
    return result


def to_assembler_entries(
    messages: list[dict],
    categories: dict[int, str],
    source_file: str,
    diary_categories: Optional[set[str]] = None,
) -> list[dict]:
    """
    Convert classified messages to assembler-compatible entry dicts.
    If diary_categories is set, only include messages in those categories.
    """
    entries = []
    name = Path(source_file).name
    for i, msg in enumerate(messages):
        cat = categories.get(i, "other")
        if diary_categories and cat not in diary_categories:
            continue

        dt_str = msg.get("datetime_parsed")
        if not dt_str:
            continue
        try:
            dt = datetime.fromisoformat(dt_str)
        except ValueError:
            continue

        date = dt.strftime("%Y-%m-%d")
        time = dt.strftime("%H:%M:%S")

        if msg.get("user"):
            entries.append({
                "date": date, "time": time,
                "source": "gemini", "source_file": name,
                "role": "user", "text": msg["user"].strip(),
                "category": cat,
            })
        if msg.get("response"):
            entries.append({
                "date": date, "time": time,
                "source": "gemini", "source_file": name,
                "role": "assistant", "text": msg["response"].strip(),
                "category": cat,
            })

    entries.sort(key=lambda e: (e["date"], e["time"]))
    return entries
