"""Tests for diary_core/response_parser.py and thinking_parser.py."""

from __future__ import annotations

import pytest

from diary_core.response_parser import find_problems, parse_json_format, parse_section_format
from diary_core.thinking_parser import strip_thinking
from tests.support.fake_llm import good_summary


def test_complete_answer_fills_every_field():
    parsed = parse_section_format(good_summary("x"))
    assert parsed["overall_vibe"] == "NEUTRAL"
    assert (parsed["energy_level"], parsed["social_connectedness"], parsed["forward_momentum"]) == (3, 2, 4)
    assert parsed["summary"].startswith("Synthetic summary")
    assert "EMOTIONAL_VALENCE: 3" in parsed["scalar_metrics"]
    assert find_problems(parsed, "stop") == ([], False)


@pytest.mark.parametrize("heading", [
    "SUMMARY:", "**SUMMARY:**", "**SUMMARY**:", "## SUMMARY", "## SUMMARY:", "18. SUMMARY:", "SUMMARY -", "Summary:",
])
def test_decorated_headings_are_recognised(heading):
    assert parse_section_format(f"{heading} Went skating.\n")["summary"] == "Went skating." if heading != "## SUMMARY" \
        else parse_section_format(f"{heading}\nWent skating.\n")["summary"] == "Went skating."


def test_single_event_with_commas_stays_whole():
    text = "KEY_EVENTS:\n- [2026-01-05]: Walked, cooked, and read. (medium)\n"
    assert parse_section_format(text)["key_events"] == ["[2026-01-05]: Walked, cooked, and read. (medium)"]


def test_wrapped_event_lines_are_joined():
    text = "KEY_EVENTS:\n- [2026-01-05]: Walked to\n  the shop.\n- [2026-01-05]: Slept.\n"
    assert parse_section_format(text)["key_events"] == ["[2026-01-05]: Walked to the shop.", "[2026-01-05]: Slept."]


@pytest.mark.parametrize("value", ["none", "- none", "None.", ""])
def test_empty_lists(value):
    assert parse_section_format(f"KEY_EVENTS: {value}\nSUMMARY: x")["key_events"] == []


def test_unindented_ratings_stay_inside_their_section():
    text = "SCALAR_METRICS:\nENERGY_LEVEL: 2\nSOCIAL_CONNECTEDNESS: unknown\nSCALAR_NOTES: Tired.\nSUMMARY: x"
    parsed = parse_section_format(text)
    assert parsed["energy_level"] == 2
    assert "social_connectedness" not in parsed
    assert "Tired." in parsed["scalar_metrics"]


def test_ratings_outside_the_scale_are_ignored():
    parsed = parse_section_format("SCALAR_METRICS:\n  ENERGY_LEVEL: 10\n  FORWARD_MOMENTUM: 7\nSUMMARY: x")
    assert "energy_level" not in parsed and "forward_momentum" not in parsed


def test_sentence_that_looks_like_a_heading_does_not_cut_a_section():
    text = "OVERALL_VIBE: MIXED\nSUMMARY: First part.\nEntities: the band, played.\nEnd."
    assert parse_section_format(text)["summary"].endswith("End.")


def test_repeated_heading_keeps_the_filled_one():
    assert parse_section_format("SUMMARY: Real text.\nSUMMARY:\n")["summary"] == "Real text."


def test_json_answers():
    assert parse_json_format('Here: {"SUMMARY": "x"} ok') == {"summary": "x"}
    assert parse_json_format("[1, 2]") == {}
    assert parse_json_format("not json") == {}


@pytest.mark.parametrize("structured, reason, fatal", [
    ({}, "stop", True),
    ({"summary": ""}, "stop", True),
    ({**parse_section_format(good_summary("x"))}, "length", True),
    ({"summary": "Only this."}, "stop", False),
    ({**parse_section_format(good_summary("x")), "overall_vibe": "HAPPY"}, None, False),
])
def test_problems_are_reported(structured, reason, fatal):
    problems, is_fatal = find_problems(structured, reason)
    assert problems and is_fatal is fatal


@pytest.mark.parametrize("raw, answer, trace", [
    ("<think>a</think>\nb", "b", "a"),
    ("a</think>\nb", "b", "a"),
    ("<think>never finished SUMMARY: x", "", "never finished SUMMARY: x"),
    ("plain", "plain", None),
])
def test_thinking_is_separated(raw, answer, trace):
    parsed = strip_thinking(raw)
    assert (parsed.clean_text, parsed.thinking_trace) == (answer, trace)


NARRATIVE = "The week began calmly. " * 12


@pytest.mark.parametrize("gap", ["\n", "\n\n", "\n\n## HUMAN-READABLE NARRATIVE\n\n", "\n\n=== HUMAN-READABLE NARRATIVE ===\n\n"])
def test_narrative_without_its_label_is_recovered(gap):
    """This is how most of the empty summaries in a real database came about."""
    text = f"CONTEXT_BRIDGE:\n  SETS_UP_FOR_NEXT: The scan.{gap}{NARRATIVE}\n\nEMOTIONAL_TONE: Calm."
    parsed = parse_section_format(text)
    assert parsed["summary"] == NARRATIVE.strip()
    assert parsed["context_bridge"] == "SETS_UP_FOR_NEXT: The scan."
    assert parsed["emotional_tone"] == "Calm."


def test_a_wrapped_bridge_line_is_not_taken_for_a_narrative():
    text = "CONTEXT_BRIDGE:\n  SETS_UP_FOR_NEXT: The scan\n  " + NARRATIVE
    assert "summary" not in parse_section_format(text)
