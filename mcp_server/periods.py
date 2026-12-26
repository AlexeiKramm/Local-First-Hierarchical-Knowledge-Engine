"""
mcp_server/periods.py
=====================
Parsing of the date arguments an agent sends, and hints for when they miss.

Kept separate from the tools because these are pure functions: they need no
database and no MCP server, so every odd input can be tested directly.
"""

from __future__ import annotations

import calendar
import re
from datetime import date

PERIOD_FORMATS = {
    "day": ("YYYY-MM-DD", "2024-11-08"),
    "week": ("YYYY-MM-DD, the first day of the week", "2024-11-04"),
    "month": ("YYYY-MM", "2024-11"),
    "year": ("YYYY", "2024"),
}

_PARTIAL_DATE = re.compile(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?")
_ISO_WEEK = re.compile(r"(\d{4})-?W(\d{1,2})", re.IGNORECASE)


def parse_date_bound(value: str | None, name: str, *, end: bool = False) -> str | None:
    """Turn a full or partial date into a YYYY-MM-DD range bound.

    Args:
        value: "YYYY-MM-DD", "YYYY-MM" or "YYYY". None or "" means unbounded.
        name: Parameter name, used in the error message.
        end: True for an upper bound, so "2024-02" becomes its last day
            rather than its first.

    Returns:
        The bound as YYYY-MM-DD, or None if unbounded.

    Raises:
        ValueError: If the value is not a real date. The message is written
            for the agent and names the accepted formats.
    """
    if not value:
        return None
    match = _PARTIAL_DATE.fullmatch(value.strip())
    if match:
        year = int(match[1])
        month = int(match[2] or (12 if end else 1))
        try:
            last_day = calendar.monthrange(year, month)[1]
            return date(year, month, int(match[3] or (last_day if end else 1))).isoformat()
        except ValueError:  # Right shape but impossible, such as 2024-02-31.
            pass
    raise ValueError(f"{name} '{value}' is not a valid date. Use YYYY-MM-DD, YYYY-MM or YYYY.")


def parse_date_range(date_from: str | None, date_to: str | None) -> tuple[str | None, str | None]:
    """Parse a from/to pair and reject a reversed range.

    Args:
        date_from: Lower bound, inclusive.
        date_to: Upper bound, inclusive.

    Returns:
        Both bounds as YYYY-MM-DD, or None where unbounded.

    Raises:
        ValueError: If either date is invalid or the range is reversed.
    """
    start = parse_date_bound(date_from, "date_from")
    end = parse_date_bound(date_to, "date_to", end=True)
    if start and end and start > end:
        # A reversed range would match nothing, which reads as "no data".
        raise ValueError(f"date_from '{date_from}' is later than date_to '{date_to}'. Swap them.")
    return start, end


def get_closest_files(target_file: str, available_files: list[str]) -> tuple[str | None, str | None]:
    """Find the periods just before and just after a target.

    Args:
        target_file: Period string to look around, e.g. "2024-11-08".
        available: Existing periods, sorted ascending.

    Returns:
        (previous, next), with None where there is none.
    """
    previous = next((p for p in reversed(available_files) if p < target_file), None)
    following = next((p for p in available_files if p > target_file), None)
    return previous, following


def missing_period_hint(
    level: str, requested: str, available: list[str], week_ends: dict[str, str] | None = None
) -> str:
    """Explain why a period was not found and what to request instead.

    Args:
        level: "day", "week", "month" or "year".
        requested: The string the agent sent.
        available: Existing periods at this level, sorted ascending.
        week_ends: For weeks, last covered day by week start. It lets the hint
            name the week that contains a mid-week date.

    Returns:
        A one- or two-sentence hint.
    """
    if not available:
        return f"The diary has nothing at '{level}' level."

    target = _as_iso_day(requested)
    if target is None:
        expected, example = PERIOD_FORMATS[level]
        return (
            f"'{requested}' is not a valid {level}. Use {expected}, e.g. \"{example}\". "
            f"Available: {available[0]} to {available[-1]}."
        )

    # Compare at the precision of the level: "2024-11-08" asks for month "2024-11".
    target = target[:len(available[0])]
    if target in available:
        return f"'{requested}' is not how this {level} is named. Request \"{target}\"."

    previous, following = get_closest_files(target, available)
    if previous and week_ends and target <= week_ends.get(previous, ""):
        return f"{target} is inside the week that starts {previous}. Request \"{previous}\"."
    nearest = ", ".join(
        f"{label} {period}" for label, period in (("previous", previous), ("next", following)) if period
    )
    return f"No {level} entry for {target}. Closest available: {nearest}."


def _as_iso_day(value: str) -> str | None:
    """Read a full date, partial date or ISO week as a YYYY-MM-DD day."""
    week = _ISO_WEEK.fullmatch(value.strip())
    try:
        if week:
            return date.fromisocalendar(int(week[1]), int(week[2]), 1).isoformat()
        return parse_date_bound(value, "date")
    except ValueError:
        return None
