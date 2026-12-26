"""
response_parser.py
==================
Turns a model's answer into fields and judges whether it is good enough to store.

The expected answer is labelled text (``SECTION_LABEL: value``) because small local
models keep to it more reliably than to JSON. JSON is accepted as a fallback.
"""

from __future__ import annotations

import json
import re
from typing import Optional

SECTION_LABELS: dict[str, str] = {
    # Index fields
    "OVERALL_VIBE": "overall_vibe",
    "TIME_OF_DAY_TEXTURE": "time_of_day_texture",
    "KEY_EVENTS": "key_events",
    "PEAK_MOMENT": "peak_moment",
    "SCALAR_METRICS": "scalar_metrics",
    "NARRATIVE_THREADS": "narrative_threads",
    "SIGNIFICANT_DELTA": "significant_delta",
    "PHYSIOLOGICAL_FLAGS": "physiological_flags",
    "RELATIONAL_MAP": "relational_map",
    "ENTITY_MENTIONS": "entity_mentions",
    "AVOIDANCE_SIGNALS": "avoidance_signals",
    "GROWTH_MARKERS": "growth_markers",
    "COPING_MECHANISMS": "coping_mechanisms",
    "VALUES_IN_TENSION": "values_in_tension",
    "SELF_PERCEPTION_SNAPSHOT": "self_perception_snapshot",
    "CONTEXT_BRIDGE": "context_bridge",
    # Narrative fields
    "SUMMARY": "summary",
    "EMOTIONAL_TONE": "emotional_tone",
    "QUESTIONS_RAISED": "questions_raised",
    # Older layout: ratings and entities as sections of their own
    "ENERGY_LEVEL": "energy_level",
    "SOCIAL_CONNECTEDNESS": "social_connectedness",
    "FORWARD_MOMENTUM": "forward_momentum",
    "ENTITIES": "entities",
    # Entity synthesis
    "RELATIONSHIP_ARC": "relationship_arc",
    "EMOTIONAL_PATTERN": "emotional_pattern",
    "KEY_MOMENTS": "key_moments",
    "VALENCE_TREND": "valence_trend",
    "UNRESOLVED_QUESTIONS": "unresolved_questions",
    "OVERALL_ASSESSMENT": "overall_assessment",
}

VIBES = frozenset({"THRIVING", "POSITIVE", "NEUTRAL", "MIXED", "NEGATIVE", "CRISIS"})

_RATING_LABELS = ("ENERGY_LEVEL", "SOCIAL_CONNECTEDNESS", "FORWARD_MOMENTUM")
_ENUM_FIELDS = {"overall_vibe", "time_of_day_texture"}
_LIST_FIELDS = {"key_events", "questions_raised"}

# Sections every level asks for. TIME_OF_DAY_TEXTURE is left out: months and years skip it.
_EXPECTED_FIELDS = tuple(
    SECTION_LABELS[label] for label in (
        "OVERALL_VIBE", "KEY_EVENTS", "PEAK_MOMENT", "SCALAR_METRICS", "NARRATIVE_THREADS",
        "SIGNIFICANT_DELTA", "PHYSIOLOGICAL_FLAGS", "RELATIONAL_MAP", "ENTITY_MENTIONS",
        "CONTEXT_BRIDGE", "EMOTIONAL_TONE", "QUESTIONS_RAISED",
    )
)
_MAX_MISSING_SECTIONS = 3

# "SCALAR_METRICS" and "SCALAR METRICS" are the same label. Models also like to
# decorate headings, so **LABEL:**, ## LABEL and "3. LABEL:" are recognised.
_LABEL_ALTERNATIVES = "|".join(
    label.replace("_", "[_ ]") for label in sorted(SECTION_LABELS, key=len, reverse=True)
)
_HEADER = re.compile(
    rf"^(?:\#+\s*)?(?:\d+[.)]\s*)?(?:\*\*|__)?\s*({_LABEL_ALTERNATIVES})\s*(?:\*\*|__)?"
    rf"(?:\s*[:\-]\s*(?:\*\*|__)?[ \t]*|[ \t]*$)",
    re.IGNORECASE | re.MULTILINE,
)
_BANNER = re.compile(r"^\s*===.*===\s*$", re.MULTILINE)
# The last index line, then everything after it, if that starts with a blank line, a heading
# or an unindented line far longer than a wrapped one (stored data has lost its blank lines).
_BRIDGE_END = re.compile(r"\A(.*?SETS_UP_FOR_NEXT[^\n]*)\n(?=\s*\n|\s*#|\S[^\n]{200})(.*)\Z", re.DOTALL)
_HEADING_LINE = re.compile(r"^\s*(?:#+|\*\*)[^\n]*NARRATIVE[^\n]*$", re.MULTILINE)
_MIN_NARRATIVE_CHARS = 200
_BULLET = re.compile(r"^[-•*]\s+")
_DATED = re.compile(r"^\[?\d{4}-\d{2}")


def parse_section_format(text: str) -> dict:
    """Split labelled text into a dict of field name to value.

    Args:
        text: The model's answer without thinking tokens.

    Returns:
        Only the fields that were present. List fields become lists, ratings
        become ints, everything else stays text.
    """
    text = _BANNER.sub("\n", text)
    headers = _find_headers(text)
    result: dict = {}
    for index, match in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        content = text[match.end():end].strip()
        field = SECTION_LABELS[_label(match)]
        value = _convert(field, content)
        # A model that repeats a label usually leaves one copy empty: keep the full one.
        if value or field not in result:
            result[field] = value
    if not result.get("summary") and result.get("context_bridge"):
        bridge, summary = split_unlabelled_summary(result["context_bridge"])
        if summary:
            result["context_bridge"], result["summary"] = bridge, summary
    for field, rating in _ratings_from_block(result.get("scalar_metrics") or "").items():
        result.setdefault(field, rating)
    return result


def split_unlabelled_summary(bridge: str) -> tuple[str, str]:
    """Separate a narrative that was written without its SUMMARY label.

    Models sometimes finish the index, whose last line is SETS_UP_FOR_NEXT, and go straight
    on with the prose. It then looks like part of CONTEXT_BRIDGE.

    Args:
        bridge: Text of the CONTEXT_BRIDGE section.

    Returns:
        The real CONTEXT_BRIDGE text and the narrative, which is "" if there is none.
    """
    match = _BRIDGE_END.search(bridge)
    if not match:
        return bridge, ""
    narrative = _HEADING_LINE.sub("", match.group(2)).strip()
    if len(narrative) < _MIN_NARRATIVE_CHARS:
        return bridge, ""
    return match.group(1).strip(), narrative


def _label(match: re.Match) -> str:
    """Return the canonical label for a header match."""
    return match.group(1).upper().replace(" ", "_")


def _find_headers(text: str) -> list[re.Match]:
    """Find section headers, ignoring look-alikes in the text.

    A sentence such as "Summary: a long day" inside a section would otherwise cut
    that section short, so mixed-case labels count only if the answer has no
    capitalised ones. Ratings count as sections only when there is no
    SCALAR_METRICS section to hold them.
    """
    matches = list(_HEADER.finditer(text))
    capitals = [m for m in matches if m.group(1).isupper()]
    headers = capitals or matches
    if any(_label(m) == "SCALAR_METRICS" for m in headers):
        headers = [m for m in headers if _label(m) not in _RATING_LABELS]
    return headers


def _convert(field: str, content: str) -> object:
    """Convert one section's text to the type its field needs."""
    if field.upper() in _RATING_LABELS:
        return _rating(content)
    if field in _ENUM_FIELDS:
        word = re.search(r"[A-Za-z_]+", content)
        return word.group().upper() if word else None
    if field in _LIST_FIELDS:
        return _parse_list(content)
    if field == "entities":
        return _parse_entities(content)
    return content


def _rating(text: str) -> Optional[int]:
    """Return a 1-5 rating found at the start of ``text``, or None."""
    match = re.match(r"\W*([1-5])(?!\d)", text)
    return int(match.group(1)) if match else None


def _ratings_from_block(block: str) -> dict[str, int]:
    """Read the individual ratings out of a SCALAR_METRICS block."""
    ratings = {}
    for label in _RATING_LABELS:
        match = re.search(label.replace("_", "[_ ]") + r"\W*?[:\-]\W*?([1-5])(?!\d)", block, re.IGNORECASE)
        if match:
            ratings[label.lower()] = int(match.group(1))
    return ratings


def _parse_list(content: str) -> list[str]:
    """Split a section into items.

    When the section uses bullets or dates, any other line continues the item above
    it. A single line without either may be a comma-separated list, but a sentence
    containing commas must stay whole, so only short pieces are split.
    """
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    has_markers = any(_BULLET.match(line) or _DATED.match(line) for line in lines)
    items: list[str] = []
    for line in lines:
        starts_item = _BULLET.match(line) or _DATED.match(line)
        if has_markers and not starts_item and items:
            items[-1] += " " + line
        else:
            items.append(_BULLET.sub("", line))
    if len(items) == 1 and not has_markers and "," in items[0]:
        pieces = [piece.strip() for piece in items[0].split(",") if piece.strip()]
        if all(len(piece.split()) <= 3 for piece in pieces):
            items = pieces
    return [item for item in items if item.strip(" .").lower() not in {"", "none", "(none)", "n/a"}]


def _parse_entities(content: str) -> dict[str, str]:
    """Parse the older ENTITIES section into {name: note}."""
    entities: dict[str, str] = {}
    current: Optional[str] = None
    for line in content.splitlines():
        head = re.match(r"^[-•*]?\s*\[?(.+?)\]?\s*[:\-]\s*(.*)$", line.strip())
        if head and not line.startswith(" "):
            current = head.group(1).strip()
            entities[current] = head.group(2).strip()
        elif current and line.strip():
            entities[current] = f"{entities[current]} {line.strip()}".strip()
    return entities


def parse_json_format(text: str) -> dict:
    """Return the JSON object in ``text`` with lower-case keys, or {} if there is none."""
    outer = re.search(r"\{.*\}", text, re.DOTALL)
    for candidate in (text, outer.group() if outer else ""):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return {str(key).lower(): value for key, value in data.items()}
    return {}


def find_problems(structured: dict, finish_reason: Optional[str]) -> tuple[list[str], bool]:
    """Judge whether a parsed summary may be stored.

    Args:
        structured: Output of ``parse_section_format`` or ``parse_json_format``.
        finish_reason: Why the model stopped, as reported by the server.

    Returns:
        A list of problems, worded so they can be shown to the model, and whether
        any of them makes the summary unusable.
    """
    fatal: list[str] = []
    minor: list[str] = []
    if finish_reason == "length":
        fatal.append("it was cut off before the end")
    if not structured.get("summary"):
        fatal.append("the SUMMARY section was missing or empty")

    missing = [field.upper() for field in _EXPECTED_FIELDS if field not in structured]
    if len(missing) > _MAX_MISSING_SECTIONS:
        minor.append("these sections were missing: " + ", ".join(missing))
    vibe = structured.get("overall_vibe")
    if vibe and vibe not in VIBES:
        minor.append("OVERALL_VIBE was not one of the allowed words")
    return fatal + minor, bool(fatal)
