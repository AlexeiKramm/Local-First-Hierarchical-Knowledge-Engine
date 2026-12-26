"""Tests for diary_core/search_index.py and the repair tool that uses it."""

from __future__ import annotations

import json
import sqlite3
import sys

import pytest

from diary_core import search_index
from diary_core.schema import RawEntry, SummaryUnit
from diary_core.search_index import refresh_search_index
from mcp_server.db import (
    DatabaseError, get_db_connection, init_db, rebuild_fts_index, upsert_raw_entry, upsert_summary,
)
from tools import repair_summaries


@pytest.fixture
def conn(tmp_path):
    connection = get_db_connection(tmp_path / "diary.db")
    init_db(connection)
    for day in ("2026-01-05", "2026-01-06", "2026-01-07"):
        upsert_raw_entry(connection, RawEntry(day, "08:00:00", "owui", "f", f"walnut {day}"))
        upsert_summary(connection, SummaryUnit("day", day, day, summary=f"almond {day}"))
    upsert_summary(connection, SummaryUnit("week", "2026-01-05", "2026-01-07", summary=None))
    yield connection
    connection.close()


def index_rows(conn) -> list[tuple]:
    return sorted(tuple(r) for r in conn.execute("SELECT source_type, source_id, date, content FROM content_fts"))


def assert_same_as_full_rebuild(conn) -> None:
    updated = index_rows(conn)
    rebuild_fts_index(conn)
    assert updated == index_rows(conn)


def test_fills_an_empty_index_like_a_full_rebuild(conn):
    assert refresh_search_index(conn) == 6
    assert refresh_search_index(conn) == 0
    assert_same_as_full_rebuild(conn)


def test_only_differences_are_written(conn):
    rebuild_fts_index(conn)
    upsert_raw_entry(conn, RawEntry("2026-01-08", "08:00:00", "owui", "f", "pecan"))
    with conn:
        conn.execute("DELETE FROM raw_entry WHERE date = '2026-01-05'")
        conn.execute("DELETE FROM summary WHERE period_start = '2026-01-07'")
    upsert_summary(conn, SummaryUnit("day", "2026-01-06", "2026-01-06", summary="cashew"))
    # one new, one gone, one summary gone, one summary replaced (old out, new in)
    assert refresh_search_index(conn) == 5
    assert_same_as_full_rebuild(conn)


def test_duplicate_rows_are_cleaned_up(conn):
    rebuild_fts_index(conn)
    with conn:
        conn.execute("INSERT INTO content_fts (source_type, source_id, date, content) "
                     "SELECT source_type, source_id, date, content FROM content_fts")
    refresh_search_index(conn)
    assert_same_as_full_rebuild(conn)


def test_interrupted_update_keeps_the_old_index_and_the_data(conn, tmp_path):
    refresh_search_index(conn)
    before = index_rows(conn)
    upsert_raw_entry(conn, RawEntry("2026-01-08", "08:00:00", "owui", "f", "pecan"))
    upsert_summary(conn, SummaryUnit("day", "2026-01-08", "2026-01-08", summary="pecan"))
    conn.set_authorizer(  # refuse the insert, after the deletes and reads were allowed
        lambda action, table, *_: sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_INSERT and table == "content_fts" else sqlite3.SQLITE_OK)
    with pytest.raises(DatabaseError):
        refresh_search_index(conn)
    conn.set_authorizer(None)
    assert index_rows(conn) == before
    assert conn.execute("SELECT COUNT(*) FROM raw_entry").fetchone()[0] == 4
    refresh_search_index(conn)
    assert_same_as_full_rebuild(conn)


def test_long_updates_are_announced(conn, monkeypatch):
    monkeypatch.setattr(search_index, "SLOW_UPDATE_ROWS", 3)
    messages = []
    refresh_search_index(conn, messages.append)
    assert "many minutes" in messages[0]


def test_repair_tool_counts_first_and_writes_only_on_request(conn, tmp_path, monkeypatch, capsys):
    prose = "It was a long and good day. " * 10
    upsert_summary(conn, SummaryUnit(
        "day", "2026-01-06", "2026-01-06", key_events=["[2026-01-06]: Walked", "ate", "slept (low)"],
        context_bridge=f"SETS_UP_FOR_NEXT: Rest.\n\n{prose}"))
    before = conn.execute("SELECT data_json FROM summary ORDER BY 1").fetchall()
    options = ["repair", "--db", str(tmp_path / "diary.db")]

    monkeypatch.setattr(sys, "argv", options)
    repair_summaries.main()
    assert "nothing written" in capsys.readouterr().out
    assert conn.execute("SELECT data_json FROM summary ORDER BY 1").fetchall() == before

    monkeypatch.setattr(sys, "argv", options + ["--apply"])
    repair_summaries.main()
    data = json.loads(conn.execute(
        "SELECT data_json FROM summary WHERE period_start = '2026-01-06'").fetchone()[0])
    assert data["summary"] == prose.strip() and data["context_bridge"] == "SETS_UP_FOR_NEXT: Rest."
    assert data["key_events"] == ["[2026-01-06]: Walked, ate, slept (low)"]
    assert_same_as_full_rebuild(conn)
