"""
tests/diary_mcp/test_periods.py
===============================
Unit tests for date parsing and not-found hints (mcp_server/periods.py).
"""

from __future__ import annotations

import pytest

from mcp_server.periods import missing_period_hint, parse_date_bound, parse_date_range

WEEKS = ["2024-11-04", "2024-11-11", "2024-12-02"]
WEEK_ENDS = {"2024-11-04": "2024-11-10", "2024-11-11": "2024-11-17", "2024-12-02": "2024-12-08"}


@pytest.mark.parametrize("value, start, end", [
    ("2024-02-10", "2024-02-10", "2024-02-10"),
    ("2024-02", "2024-02-01", "2024-02-29"),
    ("2024", "2024-01-01", "2024-12-31"),
    (" 2024 ", "2024-01-01", "2024-12-31"),
    (None, None, None),
    ("", None, None),
])
def test_bounds_cover_the_whole_period(value: str | None, start: str | None, end: str | None) -> None:
    assert parse_date_bound(value, "date_from") == start
    assert parse_date_bound(value, "date_to", end=True) == end


@pytest.mark.parametrize("value", ["yesterday", "2024-13", "2024-02-30", "11/08/2024", "0000", "2024-1-5"])
def test_invalid_date_names_the_parameter_and_format(value: str) -> None:
    with pytest.raises(ValueError, match="as_of_date .* YYYY-MM-DD"):
        parse_date_bound(value, "as_of_date")


def test_range_within_one_period_is_valid() -> None:
    assert parse_date_range("2024", "2024") == ("2024-01-01", "2024-12-31")


def test_reversed_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="later than"):
        parse_date_range("2025", "2024")


@pytest.mark.parametrize("requested", ["2024-11-13", "2024-W46", "2024W46"])
def test_date_inside_a_week_points_to_its_start(requested: str) -> None:
    hint = missing_period_hint("week", requested, WEEKS, WEEK_ENDS)
    assert "2024-11-11" in hint
    assert "2024-12-02" not in hint


def test_date_between_weeks_names_both_neighbours() -> None:
    hint = missing_period_hint("week", "2024-11-25", WEEKS, WEEK_ENDS)
    assert "previous 2024-11-11" in hint and "next 2024-12-02" in hint


@pytest.mark.parametrize("requested, neighbour", [("1999-01", "next 2024-03"), ("2030-01", "previous 2024-07")])
def test_out_of_range_names_the_only_neighbour(requested: str, neighbour: str) -> None:
    hint = missing_period_hint("month", requested, ["2024-03", "2024-07"])
    assert neighbour in hint
    assert "None" not in hint


@pytest.mark.parametrize("level, requested, correct", [
    ("month", "2024-03-15", "2024-03"),
    ("year", "2024-03", "2024"),
])
def test_too_precise_date_is_corrected(level: str, requested: str, correct: str) -> None:
    assert f'Request "{correct}"' in missing_period_hint(level, requested, [correct])


def test_malformed_date_explains_the_format_and_range() -> None:
    hint = missing_period_hint("month", "June 2025", ["2024-03", "2024-07"])
    assert "YYYY-MM" in hint and "2024-03 to 2024-07" in hint


def test_empty_level() -> None:
    assert "nothing" in missing_period_hint("day", "2024-01-01", [])
