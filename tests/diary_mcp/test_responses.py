"""
tests/diary_mcp/test_responses.py
=================================
Tests for response size, paging and hints of the reading and listing tools.

The main promise under test: shortened output always says so, and following its
instructions returns every remaining character. All diary text here is invented.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest

import mcp_server.mcp_server as server
from diary_core.schema import EntityProfile, RawEntry, SummaryUnit, TimestampedKnowledge
from mcp_server.db import get_db_connection, init_db, upsert_entity_profile, upsert_raw_entry, upsert_summary
from mcp_server.responses import MIN_MAX_CHARS, as_list, to_json

LONG_TEXT = "".join(f"Sentence {i}. " for i in range(400))
DAY_MESSAGES = [("user", "Hyvää huomenta!"), ("assistant", LONG_TEXT), ("user", LONG_TEXT[::-1]), ("user", "Bye.")]


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> sqlite3.Connection:
    """In-memory diary with one long day, one short day, summaries and people."""
    connection = get_db_connection(":memory:")
    init_db(connection)
    for minute, (role, text) in enumerate(DAY_MESSAGES):
        upsert_raw_entry(connection, RawEntry("2026-03-02", f"08:{minute:02}:00", "chat", "c1", text, role))
    upsert_raw_entry(connection, RawEntry("2026-03-05", "08:00:00", "chat", "c1", "Short day.", "user"))
    for start, end in (("2026-03-02", "2026-03-08"), ("2026-03-30", "2026-04-05")):
        upsert_summary(connection, SummaryUnit(
            "week", start, end, summary="Kävin järvellä. " * 100, key_events=["Went to the lake"],
            source_units=[start], model_used="test-model", source_hash="0123abcd",
        ))
    upsert_entity_profile(connection, EntityProfile(
        id="test_person", display_name="Test Person", aliases=["Testy"],
        timestamped_knowledge=[
            TimestampedKnowledge(f"2026-01-{day:02}", [f"2026-01-{day:02}.json"], f"Note {day}. " * 10, "warm")
            for day in range(28, 0, -1)
        ] + [TimestampedKnowledge("2026-02-01", ["2026-01-30.json"], "Later note.", "warm")],
    ))
    monkeypatch.setattr(server, "_get_db", lambda: connection)
    yield connection
    connection.close()


def summary(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Call get_summary and decode its JSON."""
    return json.loads(server.get_summary(*args, **kwargs))


def raw(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Call get_raw_entry and decode its JSON."""
    return json.loads(server.get_raw_entry(*args, **kwargs))


def profile(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Call get_entity_profile and decode its JSON."""
    return json.loads(server.get_entity_profile(*args, **kwargs))


class TestJson:
    """Serialization is compact and survives broken text."""

    def test_no_padding_and_no_escapes(self) -> None:
        assert to_json({"a": ["ä", 1]}) == '{"a":["ä",1]}'

    def test_lone_surrogate_does_not_reach_the_transport(self) -> None:
        to_json({"a": "\ud83d"}).encode("utf-8")

    @pytest.mark.parametrize("value, expected", [
        (None, []), ("", []), ("2024", ["2024"]), ("2024, 2025", ["2024", "2025"]), (2024, ["2024"]),
        ([2024, "2025"], ["2024", "2025"]),
    ])
    def test_as_list(self, value: Any, expected: list[str]) -> None:
        assert as_list(value) == expected


class TestSummary:
    """get_summary output, field selection and paging."""

    def test_metadata_is_left_out_and_announced(self, conn: sqlite3.Connection) -> None:
        item = summary("week", ["2026-03-02"])[0]
        for name in ("model_used", "source_hash"):
            assert name not in item["data"]
            assert name in item["omitted"]
        assert item["data"]["source_units"] == ["2026-03-02"]

    def test_empty_content_fields_are_named(self, conn: sqlite3.Connection) -> None:
        item = summary("week", ["2026-03-02"])[0]
        assert "peak_moment" in item["empty_fields"]
        assert "peak_moment" not in item["data"]

    def test_fields_returns_exactly_what_was_asked(self, conn: sqlite3.Connection) -> None:
        item = summary("week", ["2026-03-02"], fields=["key_events", "model_used", "peak_moment"])[0]
        assert item["data"] == {"key_events": ["Went to the lake"], "model_used": "test-model", "peak_moment": None}

    def test_every_stored_field_is_reachable(self, conn: sqlite3.Connection) -> None:
        item = summary("week", ["2026-03-02"])[0]
        shown = set(item["data"]) | set(item["empty_fields"])
        hidden = [name for name in SummaryUnit.__dataclass_fields__ if name not in shown]
        assert all(name in item["omitted"] for name in hidden)

    def test_unknown_field_lists_valid_ones(self, conn: sqlite3.Connection) -> None:
        result = server.get_summary("week", ["2026-03-02"], fields=["mood"])
        assert result.startswith("ERROR") and "emotional_tone" in result

    def test_limit_announces_the_rest_and_the_rest_is_readable(self, conn: sqlite3.Connection) -> None:
        weeks = ["2026-03-02", "2026-03-30"]
        first = summary("week", weeks, max_chars=MIN_MAX_CHARS)
        assert [item["status"] for item in first] == ["success", "truncated"]
        assert first[1]["next_date"] == "2026-03-30"
        rest = summary("week", [first[1]["next_date"]], max_chars=MIN_MAX_CHARS)
        assert rest[0]["status"] == "success"

    def test_zero_means_no_limit(self, conn: sqlite3.Connection) -> None:
        items = summary("week", ["2026-03-02"] * 100, max_chars=0)
        assert len(items) == 100

    def test_bare_string_is_accepted(self, conn: sqlite3.Connection) -> None:
        assert summary("week", "2026-03-02")[0]["status"] == "success"

    def test_empty_list_is_an_error(self, conn: sqlite3.Connection) -> None:
        assert server.get_summary("week", []).startswith("ERROR")

    def test_mid_week_date_names_the_week(self, conn: sqlite3.Connection) -> None:
        item = summary("week", ["2026-03-04"])[0]
        assert item["status"] == "not_found"
        assert 'Request "2026-03-02"' in item["smart_fallback_hint"]

    def test_damaged_record_does_not_hide_the_others(self, conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE summary SET data_json = '{' WHERE period_start = '2026-03-02'")
        assert [i["status"] for i in summary("week", ["2026-03-02", "2026-03-30"])] == ["error", "success"]


class TestRawEntry:
    """get_raw_entry role filter and lossless paging."""

    @pytest.mark.parametrize("role", ["all", "user", "assistant"])
    @pytest.mark.parametrize("max_chars", [1, 1500, 4000])
    def test_following_the_paging_returns_all_text(
        self, conn: sqlite3.Connection, role: str, max_chars: int
    ) -> None:
        dates = ["2026-03-02", "2026-03-05"]
        pending, offset, text = dates, 0, ""
        for _ in range(100):
            items = raw(pending, role=role, max_chars=max_chars, offset=offset)
            text += "".join(e["text"] for item in items if "data" in item for e in item["data"]["entries"])
            if items[-1]["status"] != "truncated":
                break
            pending = pending[pending.index(items[-1]["next_date"]):]
            offset = items[-1]["next_offset"]
        else:
            pytest.fail("Paging never finished")
        messages = [*DAY_MESSAGES, ("user", "Short day.")]
        assert text == "".join(t for r, t in messages if role in ("all", r))

    def test_split_messages_are_marked(self, conn: sqlite3.Connection) -> None:
        items = raw(["2026-03-02"], max_chars=2000)
        assert "partial" not in items[0]["data"]["entries"][0]
        assert items[0]["data"]["entries"][-1]["partial"] is True

    def test_role_filter_reports_what_it_left_out(self, conn: sqlite3.Connection) -> None:
        item = raw(["2026-03-02"], role="user")[0]
        assert {e["role"] for e in item["data"]["entries"]} == {"user"}
        assert item["omitted"].startswith("1 messages")

    def test_offset_past_the_end_says_so(self, conn: sqlite3.Connection) -> None:
        item = raw(["2026-03-05"], offset=500)[0]
        assert item["data"]["entries"] == []
        assert "past the end" in item["note"]

    @pytest.mark.parametrize("kwargs", [{"role": "me"}, {"max_chars": -1}, {"offset": -1}])
    def test_invalid_arguments(self, conn: sqlite3.Connection, kwargs: dict[str, Any]) -> None:
        assert server.get_raw_entry(["2026-03-05"], **kwargs).startswith("ERROR")


class TestEntityProfile:
    """get_entity_profile lookup, compaction and paging."""

    @pytest.mark.parametrize("name", ["test_person", "Test Person", "TEST-PERSON", "testy"])
    def test_spelling_variants_resolve(self, conn: sqlite3.Connection, name: str) -> None:
        assert profile(name)["id"] == "test_person"

    @pytest.mark.parametrize("name", ["test_persn", "Test Smith"])
    def test_near_miss_suggests_the_id(self, conn: sqlite3.Connection, name: str) -> None:
        assert "Similar IDs: test_person" in server.get_entity_profile(name)

    def test_unrelated_name_gets_no_suggestion(self, conn: sqlite3.Connection) -> None:
        assert "Similar" not in server.get_entity_profile("Zebra")

    def test_missing_arc_is_explained(self, conn: sqlite3.Connection) -> None:
        assert "mode='mentions'" in profile("testy", mode="arc")["arc_note"]

    def test_log_is_chronological(self, conn: sqlite3.Connection) -> None:
        days = [e["valid_from"] for e in profile("testy")["evidence_log"]]
        assert days == sorted(days)

    def test_source_day_appears_only_when_it_differs(self, conn: sqlite3.Connection) -> None:
        log = profile("testy")["evidence_log"]
        assert "source_entries" not in log[0]
        assert log[-1]["source_entries"] == ["2026-01-30"]

    def test_paging_reaches_every_entry_once(self, conn: sqlite3.Connection) -> None:
        full = profile("testy")
        collected: list[dict[str, Any]] = []
        while True:
            page = profile("testy", max_chars=MIN_MAX_CHARS, offset=len(collected))
            collected += page["evidence_log"]
            if "next" not in page:
                break
            assert f"offset={len(collected)}" in page["next"]
        assert collected == full["evidence_log"]
        assert len(collected) == full["evidence_total"] == 29

    def test_as_of_date_counts_what_it_hides(self, conn: sqlite3.Connection) -> None:
        result = profile("testy", as_of_date="2026-01")
        assert result["hidden_by_as_of_date"] == 1
        assert result["evidence_total"] == 28

    def test_malformed_as_of_date_is_an_error(self, conn: sqlite3.Connection) -> None:
        assert server.get_entity_profile("testy", as_of_date="last March").startswith("ERROR: as_of_date")


class TestListings:
    """Listing tools accept a date range."""

    def test_week_overlapping_the_range_is_included(self, conn: sqlite3.Connection) -> None:
        # The week of 30 March runs into April.
        assert json.loads(server.list_summary_files("week", "2026-04", "2026-04"))["files"] == ["2026-03-30"]

    def test_raw_days_in_range(self, conn: sqlite3.Connection) -> None:
        data = json.loads(server.list_raw_files(date_from="2026-03-03"))
        assert data == {"total_files": 1, "files": ["2026-03-05"]}

    def test_empty_range_says_what_exists(self, conn: sqlite3.Connection) -> None:
        assert "2026-03-02 to 2026-03-05" in server.list_raw_files(date_to="1999")
        assert "2026-03-02 to 2026-03-30" in server.list_summary_files("week", date_to="1999")

    @pytest.mark.parametrize("call", [
        lambda: server.list_raw_files(date_from="soon"),
        lambda: server.list_summary_files("week", date_from="soon"),
    ])
    def test_malformed_range_is_an_error(self, conn: sqlite3.Connection, call: Any) -> None:
        assert call().startswith("ERROR: date_from")

    def test_entity_without_role_has_no_role_key(self, conn: sqlite3.Connection) -> None:
        assert json.loads(server.list_entities()) == [{"id": "test_person", "mentions": 29}]
