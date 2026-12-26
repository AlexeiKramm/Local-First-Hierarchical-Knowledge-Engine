"""
tests/diary_mcp/test_search.py
==============================
Tests for search_full_text and the queries behind it (mcp_server/search.py).
All diary text here is invented.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest

import mcp_server.mcp_server as server
from diary_core.schema import RawEntry, SummaryUnit
from mcp_server.db import get_db_connection, init_db, rebuild_fts_index, upsert_raw_entry, upsert_summary
from mcp_server.search import build_fts_query, excerpt

MARK = "\ue000{}\ue001"


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> sqlite3.Connection:
    """In-memory diary with three years of messages and an up-to-date index."""
    connection = get_db_connection(":memory:")
    init_db(connection)
    entries = [
        RawEntry("2024-03-01", "08:00:00", "chat", "c1", "Went sailing on the lake.", "user"),
        RawEntry("2024-03-01", "08:01:00", "chat", "c1", "Sailing sounds relaxing!", "assistant"),
        RawEntry("2025-07-10", "09:00:00", "chat", "c1", "More sailing, and some self-care.", "user"),
        RawEntry("2026-01-05", "10:00:00", "chat", "c1", "Sailing season is 100% over. Äiti soitti.", "user"),
    ]
    for entry in entries:
        upsert_raw_entry(connection, entry)
    upsert_summary(connection, SummaryUnit("day", "2025-07-10", "2025-07-10", summary="A calm sailing day."))
    upsert_summary(connection, SummaryUnit("month", "2025-07", "2025-07-31", summary="A month of sailing."))
    rebuild_fts_index(connection)
    monkeypatch.setattr(server, "_get_db", lambda: connection)
    yield connection
    connection.close()


def search(query: str, **kwargs: Any) -> dict[str, Any]:
    """Call the tool and decode its JSON."""
    return json.loads(server.search_full_text(query, **kwargs))


class TestExcerpts:
    """Every hit must show the matching text, which is the point of a search."""

    @pytest.mark.parametrize("scope", ["user", "raw", "summaries", "all"])
    def test_context_contains_highlighted_match(self, conn: sqlite3.Connection, scope: str) -> None:
        for hit in search("sailing", scope=scope)["results"]:
            assert ">>sailing<<" in hit["context"].lower()

    @pytest.mark.parametrize("scope", ["user", "raw"])
    def test_context_chars_limits_excerpt(self, conn: sqlite3.Connection, scope: str) -> None:
        upsert_raw_entry(conn, RawEntry("2026-02-01", "08:00:00", "chat", "c1", "a " * 500 + "kayak" + " b" * 500))
        rebuild_fts_index(conn)
        context = search("kayak", scope=scope, context_chars=20)["results"][0]["context"]
        assert len(context) < 60
        assert context.startswith("...") and context.endswith("...")

    def test_raw_hits_say_who_wrote_them(self, conn: sqlite3.Connection) -> None:
        hits = search("sailing", scope="raw", date_to="2024")["results"]
        assert {hit["role"] for hit in hits} == {"user", "assistant"}

    def test_excerpt_prefers_spot_where_query_words_meet(self) -> None:
        text = MARK.format("lake") + " x" * 200 + MARK.format("lake") + " and " + MARK.format("boat")
        assert ">>lake<< and >>boat<<" in excerpt(text, 30)

    def test_excerpt_leaves_no_marker_from_a_neighbour_cut_in_half(self) -> None:
        result = excerpt(MARK.format("sail") + " and " + MARK.format("sailing"), 9)
        assert result.startswith(">>sail<< and")
        assert "\ue000" not in result and "\ue001" not in result

    def test_excerpt_without_match_shows_the_beginning(self) -> None:
        assert excerpt("abcdefghij", 2) == "abcd..."


class TestDateFilter:
    """date_from and date_to restrict every scope."""

    @pytest.mark.parametrize("scope", ["user", "raw", "all"])
    def test_hits_outside_range_are_left_out(self, conn: sqlite3.Connection, scope: str) -> None:
        data = search("sailing", scope=scope, date_from="2025-01-01", date_to="2025-12-31")
        assert data["total_hits"] >= 1
        assert all(hit["date"].startswith("2025") for hit in data["results"])

    def test_month_summary_matches_range_inside_the_month(self, conn: sqlite3.Connection) -> None:
        data = search("sailing", scope="month", date_from="2025-07-08", date_to="2025-07-12")
        assert [hit["date"] for hit in data["results"]] == ["2025-07"]

    @pytest.mark.parametrize("bad_range", [
        {"date_from": "last summer"},
        {"date_to": "2025-02-30"},
        {"date_from": "2026", "date_to": "2024"},
    ])
    def test_unusable_range_is_an_error_not_zero_hits(
        self, conn: sqlite3.Connection, bad_range: dict[str, str]
    ) -> None:
        data = search("sailing", **bad_range)
        assert "date_" in data["error"]
        assert "total_hits" not in data


class TestCountsAndPaging:
    """total_hits counts all matches, and paging reaches each one once."""

    @pytest.mark.parametrize("scope", ["user", "raw", "all"])
    def test_total_is_not_capped_by_limit(self, conn: sqlite3.Connection, scope: str) -> None:
        full = search("sailing", scope=scope)
        page = search("sailing", scope=scope, limit=1)
        assert full["total_hits"] == len(full["results"]) >= 3
        assert not full["truncated"]
        assert page["total_hits"] == full["total_hits"]
        assert page["truncated"]
        assert "offset=1" in page["note"]
        assert sum(page["hits_by_year"].values()) == full["total_hits"]

    @pytest.mark.parametrize("scope", ["user", "all"])
    def test_pages_add_up_to_the_full_result(self, conn: sqlite3.Connection, scope: str) -> None:
        full = search("sailing", scope=scope)["results"]
        pages = [search("sailing", scope=scope, limit=1, offset=i)["results"][0] for i in range(len(full))]
        assert pages == full

    def test_limit_zero_only_counts(self, conn: sqlite3.Connection) -> None:
        data = search("sailing", limit=0)
        assert data["total_hits"] == 3
        assert data["results"] == []
        assert "note" not in data
        assert data["hits_by_year"] == {"2024": 1, "2025": 1, "2026": 1}

    def test_offset_past_the_end_says_so(self, conn: sqlite3.Connection) -> None:
        assert "past the last hit" in search("sailing", offset=99)["note"]

    @pytest.mark.parametrize("argument", ["limit", "offset", "context_chars"])
    def test_negative_numbers_are_rejected(self, conn: sqlite3.Connection, argument: str) -> None:
        assert "negative" in search("sailing", **{argument: -1})["error"]


class TestQueryText:
    """Punctuation is searched for, never interpreted as query syntax."""

    @pytest.mark.parametrize("query", ['"sailing', "self-care", "sailing AND", "(sailing", "NOT", "C++", "*", "?!"])
    @pytest.mark.parametrize("scope", ["user", "raw"])
    def test_special_characters_do_not_fail(self, conn: sqlite3.Connection, scope: str, query: str) -> None:
        assert "error" not in search(query, scope=scope)

    def test_hyphenated_word_is_found(self, conn: sqlite3.Connection) -> None:
        assert search("self-care", scope="raw")["total_hits"] == 1

    def test_percent_sign_is_literal(self, conn: sqlite3.Connection) -> None:
        assert search("100%")["total_hits"] == 1
        assert search("%")["total_hits"] == 1

    @pytest.mark.parametrize("query", ["äiti", "ÄITI", "Äiti"])
    def test_non_ascii_letters_ignore_case(self, conn: sqlite3.Connection, query: str) -> None:
        assert search(query)["total_hits"] == 1

    def test_fts_query_quotes_each_word(self) -> None:
        assert build_fts_query('say "hi" OR') == '"say"* OR """hi"""* OR "OR"*'


class TestNoMatches:
    """An empty result says what to try next."""

    def test_phrase_advice_in_user_scope(self, conn: sqlite3.Connection) -> None:
        assert "exact phrase" in search("sailing holiday cottage")["note"]

    def test_date_range_advice(self, conn: sqlite3.Connection) -> None:
        assert "date range" in search("sailing", date_from="2030")["note"]

    def test_unknown_scope_lists_valid_ones(self, conn: sqlite3.Connection) -> None:
        data = search("sailing", scope="diary")
        assert "user" in data["valid_scopes"] and "summaries" in data["valid_scopes"]


class TestIncompleteIndex:
    """Entries missing from the FTS index are reported, not silently skipped."""

    def test_no_warning_when_index_is_complete(self, conn: sqlite3.Connection) -> None:
        assert "index_warning" not in search("sailing", scope="all")

    def test_new_entry_triggers_warning_for_affected_scope_only(self, conn: sqlite3.Connection) -> None:
        upsert_raw_entry(conn, RawEntry("2026-05-01", "08:00:00", "chat", "c1", "Sailing again.", "user"))
        warning = search("sailing", scope="raw")["index_warning"]
        assert "1 items" in warning and "2026: 1" in warning
        assert "index_warning" not in search("sailing", scope="summaries")
        assert "index_warning" not in search("sailing", scope="raw", date_to="2025")

    def test_user_scope_sees_unindexed_entries(self, conn: sqlite3.Connection) -> None:
        upsert_raw_entry(conn, RawEntry("2026-05-01", "08:00:00", "chat", "c1", "Sailing again.", "user"))
        data = search("sailing")
        assert data["total_hits"] == 4
        assert "index_warning" not in data

    def test_summary_without_narrative_is_not_reported(self, conn: sqlite3.Connection) -> None:
        upsert_summary(conn, SummaryUnit("day", "2026-05-02", "2026-05-02", summary=None))
        assert "index_warning" not in search("sailing", scope="summaries")
