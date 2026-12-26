"""Tests for diary_core/prompt_templates.py: structure, not wording."""

from __future__ import annotations

import re

import pytest

from diary_core.prompt_templates import TEMPLATES, get_template
from diary_core.response_parser import SECTION_LABELS, parse_section_format

SUMMARY_KEYS = [k for k in TEMPLATES if k != "entity_synthesis"]
VALUES = {"date": "<<D>>", "entries": "<<E>>", "history": "<<H>>", "n": 2, "grandchild_items": ""}


@pytest.mark.parametrize("key", SUMMARY_KEYS)
def test_placeholders_are_filled_and_only_once(key):
    text = get_template(key).format(**VALUES)
    assert not re.search(r"\{\w+\}", text)
    assert text.count("<<E>>") == 1
    assert text.count("<<H>>") == key.endswith("historical")


@pytest.mark.parametrize("key", SUMMARY_KEYS)
def test_instructions_come_first_so_they_can_be_cached(key):
    template = get_template(key)
    first_variable = min(template.index("{" + name + "}") for name in VALUES if "{" + name + "}" in template)
    assert first_variable > 0.85 * len(template)


@pytest.mark.parametrize("key", SUMMARY_KEYS)
def test_every_requested_section_can_be_parsed(key):
    template = get_template(key).split("OUTPUT FORMAT")[1].split("\n===")[0]
    asked = set(re.findall(r"^([A-Z_]+):", template, re.MULTILINE))
    assert asked <= set(SECTION_LABELS)
    assert ("TIME_OF_DAY_TEXTURE" in asked) == key.startswith(("day", "week"))
    assert {SECTION_LABELS[a] for a in asked} <= set(parse_section_format(template))


def test_only_day_prompts_explain_the_roles():
    assert "[time - assistant]" in get_template("day_historical")
    assert "[time - assistant]" not in get_template("week_historical")


def test_no_sample_names_a_model_could_copy():
    text = "\n".join(TEMPLATES.values()).lower()
    assert "korhonen" not in text and "dr_maria" not in text


def test_unknown_key():
    with pytest.raises(KeyError, match="decade"):
        get_template("decade_isolated")
