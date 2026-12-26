"""Google writes a whole export in the offset of the day it was made."""

import pytest

from diary_ingestor.parsers.gemini_parser import _parse_datetime, message_key


@pytest.mark.parametrize("raw, expected", [
    ("Jul 10, 2026, 11:30:00 PM EET", "2026-07-11T00:30:00"),
    ("Jul 11, 2026, 12:30:00 AM EEST", "2026-07-11T00:30:00"),
    ("Jan 10, 2026, 8:00:00 AM EET", "2026-01-10T08:00:00"),
    ("Jan 10, 2026, 9:00:00 AM EEST", "2026-01-10T08:00:00"),
    ("Jan 10, 2026, 8:00:00 AM", "2026-01-10T08:00:00"),
    ("Jan 10, 2026, 8:00:00 AM XYZ", "2026-01-10T08:00:00"),
])
def test_times_are_local_to_their_own_date(raw, expected):
    assert _parse_datetime(raw) == expected


def test_a_message_keeps_its_key_in_exports_from_different_seasons():
    summer, winter = (
        {"datetime_raw": raw, "datetime_parsed": _parse_datetime(raw), "user": "Hello"}
        for raw in ("Jul 11, 2026, 12:30:00 AM EEST", "Jul 10, 2026, 11:30:00 PM EET"))
    assert message_key(summer) == message_key(winter)
