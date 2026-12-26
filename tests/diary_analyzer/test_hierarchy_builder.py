"""Tests for the hierarchy builder, summarizer and staleness rules together.

The builder runs for real against a fake model server and an in-memory database.
"""

from __future__ import annotations

import threading
from datetime import date, timedelta

import pytest

from diary_core import token_logger
from diary_core.hierarchy_builder import HierarchyBuilder
from diary_core.llm_client import LLMClient
from diary_core.progress_manager import ProgressManager
from diary_core.schema import DayEntries, RawEntry, SummaryUnit
from diary_core.staleness import fingerprint_day, write_pending_days
from diary_core.summarizer import SummarizationConfig, Summarizer, shorten_assistant_replies, split_text
from mcp_server.db import get_db_connection, init_db
from tests.support.fake_llm import FakeLLM, good_summary


def make_day(day: str, text: str = "note", reply: str = "") -> DayEntries:
    entries = [RawEntry(day, "08:00:00", "owui", "f.json", f"{text} {day}")]
    if reply:
        entries.append(RawEntry(day, "08:01:00", "owui", "f.json", reply, "assistant"))
    return DayEntries(day, entries)


def make_days(start: str, count: int) -> list[DayEntries]:
    first = date.fromisoformat(start)
    return [make_day((first + timedelta(days=i)).isoformat()) for i in range(count)]


@pytest.fixture
def progress():
    conn = get_db_connection(":memory:")
    init_db(conn)
    yield ProgressManager(conn)
    conn.close()


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setitem(token_logger.log_api_call.__kwdefaults__, "log_path", tmp_path / "t.csv")
    with FakeLLM() as server:
        yield server


def make_builder(fake: FakeLLM, progress: ProgressManager, **options) -> HierarchyBuilder:
    options = {"mode": "historical", "context_window": 60_000, "concurrency": 2, **options}
    stop_event = options.pop("stop_event", None)
    client = LLMClient(fake.url, "fake", retry_waits=())
    return HierarchyBuilder(client, progress, SummarizationConfig(**options), stop_event=stop_event)


def counts(fake: FakeLLM) -> tuple[int, ...]:
    result = tuple(fake.count(level) for level in ("day", "week", "month", "year"))
    fake.calls.clear()
    return result


# ── Building ───────────────────────────────────────────────────────────────

def test_full_build_then_nothing_to_do(fake, progress):
    days = make_days("2025-12-22", 14)
    builder = make_builder(fake, progress)
    results = builder.run(days)
    # Two ISO weeks. The second starts on 29 December, so it belongs to December and 2025.
    assert counts(fake) == (14, 2, 1, 1)
    assert [u.period_start for u in results["week"]] == ["2025-12-22", "2025-12-29"]
    assert results["week"][1].source_units[-1] == "2026-01-04"
    assert not any(builder.plan(days).values())
    builder.run(days)
    assert counts(fake) == (0, 0, 0, 0)


def test_plan_matches_what_a_run_does(fake, progress):
    days = make_days("2026-01-05", 10)
    builder = make_builder(fake, progress)
    plan = builder.plan(days)
    builder.run(days)
    assert tuple(len(plan[level]) for level in plan) == counts(fake)


def test_changed_day_refreshes_only_its_branch(fake, progress):
    days = make_days("2026-01-05", 40)
    builder = make_builder(fake, progress)
    builder.run(days)
    counts(fake)
    days[8] = make_day(days[8].date, "edited")
    assert {level: len(keys) for level, keys in builder.plan(days).items()} == {
        "day": 1, "week": 1, "month": 1, "year": 1}
    builder.run(days)
    assert counts(fake) == (1, 1, 1, 1)


def test_change_in_a_week_across_new_year_updates_the_old_year(fake, progress):
    """The January days of that week are stored under December, so December must refresh."""
    days = make_days("2025-12-29", 14)
    builder = make_builder(fake, progress)
    builder.run(days)
    before = progress.load_unit("month", "2025-12").summary
    days[4] = make_day("2026-01-02", "edited")
    builder.run(days)
    assert progress.load_unit("month", "2025-12").summary != before


def test_date_range_still_uses_all_children(fake, progress):
    days = make_days("2026-01-05", 40)
    make_builder(fake, progress).run(days)
    days.append(make_day("2026-02-14"))
    make_builder(fake, progress).run(days, target_range=("2026-02-14", "2026-02-14"))
    assert progress.load_unit("week", "2026-02-09").source_units[0] == "2026-02-09"
    assert len(progress.load_unit("month", "2026-02").source_units) == 2
    assert progress.load_unit("year", "2026").source_units == ["2026-01", "2026-02"]
    assert "2026-02-13" not in progress.completed_keys("week")


def test_earlier_day_moves_the_week_key_without_a_duplicate(fake, progress):
    make_builder(fake, progress).run([make_day("2026-01-07")])
    make_builder(fake, progress).run([make_day("2026-01-05"), make_day("2026-01-07")])
    assert progress.completed_keys("week") == {"2026-01-05"}


def test_without_cascade_existing_rollups_are_left_alone(fake, progress):
    days = make_days("2026-01-05", 2)
    make_builder(fake, progress).run(days)
    counts(fake)
    days[0] = make_day(days[0].date, "edited")
    make_builder(fake, progress).run(days, cascade_updates=False)
    assert counts(fake) == (1, 0, 0, 0)


def test_empty_diary(fake, progress):
    results = make_builder(fake, progress).run([])
    assert results == {"day": [], "week": [], "month": [], "year": []}


# ── Failures and interruptions ─────────────────────────────────────────────

def test_failed_day_keeps_old_summary_and_is_retried(fake, progress):
    days = make_days("2026-01-05", 8)
    builder = make_builder(fake, progress, concurrency=1)
    builder.run(days)
    week = progress.load_unit("week", "2026-01-05").summary
    counts(fake)

    days[0] = make_day(days[0].date, "edited")
    fake.replies = ["nonsense", "nonsense"]
    builder.run(days)
    assert any("2026-01-05" in f for f in builder.failures)
    assert progress.load_unit("week", "2026-01-05").summary == week
    assert counts(fake) == (2, 0, 0, 0)

    builder.run(days)
    assert builder.failures == []
    assert counts(fake) == (1, 1, 1, 1)


def test_interrupted_after_the_days_continues_with_the_weeks(fake, progress):
    days = make_days("2026-01-05", 8)
    make_builder(fake, progress).run(days, levels=("day",))
    counts(fake)
    make_builder(fake, progress).run(days)
    assert counts(fake) == (0, 2, 1, 1)


def test_dead_server_stops_quickly(fake, progress):
    fake.replies = [503] * 50
    builder = make_builder(fake, progress, concurrency=1)
    builder.run(make_days("2026-01-05", 20))
    assert len(fake.calls) == 2
    assert progress.status_summary() == {}


def test_stop_request(fake, progress):
    stop = threading.Event()
    stop.set()
    make_builder(fake, progress, stop_event=stop).run(make_days("2026-01-05", 3))
    assert fake.calls == []


def test_cut_off_answer_is_never_stored(fake, progress):
    cut = {"message": {"content": good_summary("x")}, "finish_reason": "length"}
    fake.replies = [cut, cut]
    builder = make_builder(fake, progress)
    builder.run([make_day("2026-01-05")])
    assert "cut off" in builder.failures[0]
    assert progress.status_summary() == {}


def test_retry_tells_the_model_what_was_wrong(fake, progress):
    fake.replies = ["OVERALL_VIBE: MIXED"]
    make_builder(fake, progress).run([make_day("2026-01-05")], levels=("day",))
    assert "SUMMARY section was missing" in fake.calls[1].prompt
    assert progress.load_unit("day", "2026-01-05").summary


# ── Summaries from before source hashes ────────────────────────────────────

def make_legacy(progress: ProgressManager, days: list[DayEntries]) -> None:
    def save(unit, start, end, sources, entries=1):
        progress.save_unit(SummaryUnit(
            unit, start, end, summary="old", source_units=sources, source_entry_count=entries,
            timestamp_processed="2026-01-31T10:00:00"))
    for day in days:
        save("day", day.date, day.date, [day.date])
    save("week", days[0].date, days[-1].date, [d.date for d in days])
    save("month", days[0].date[:7], days[-1].date, [days[0].date])
    save("year", days[0].date[:4], days[-1].date, [days[0].date[:7]])


def test_legacy_summaries_are_left_alone(fake, progress):
    days = make_days("2026-01-05", 3)
    make_legacy(progress, days)
    days[1].entries.append(RawEntry(days[1].date, "20:00:00", "owui", "f", "late"))
    builder = make_builder(fake, progress)
    assert not any(builder.plan(days).values())
    builder.run(days)
    assert fake.calls == []


def test_legacy_summaries_can_be_refreshed_on_request(fake, progress):
    days = make_days("2026-01-05", 3)
    make_legacy(progress, days)
    days[1].entries.append(RawEntry(days[1].date, "20:00:00", "owui", "f", "late"))
    make_builder(fake, progress, refresh_legacy=True).run(days)
    assert counts(fake) == (1, 1, 1, 1)


def test_new_entries_refresh_a_legacy_day_and_everything_above(fake, progress):
    days = make_days("2026-01-05", 3)
    make_legacy(progress, days)
    write_pending_days(progress._conn, {days[1].date})
    make_builder(fake, progress).run(days)
    assert counts(fake) == (1, 1, 1, 1)
    assert progress.pending_days() == set()


def test_day_that_lost_its_entries_disappears(fake, progress):
    days = [make_day("2026-01-05"), make_day("2026-02-10")]
    make_builder(fake, progress).run(days)
    write_pending_days(progress._conn, {"2026-02-10"})  # raw_entry is empty in this test
    progress._conn.execute(
        "INSERT INTO raw_entry (id, date, time, source, role, text) VALUES ('a', '2026-01-05', '', '', '', '')")
    make_builder(fake, progress).run(days[:1])
    assert progress.status_summary() == {"day": 1, "week": 1, "month": 1, "year": 1}
    assert progress.load_unit("year", "2026").source_units == ["2026-01"]


# ── Prompts ────────────────────────────────────────────────────────────────

def test_background_days_have_a_calendar_limit_and_role_filter(fake):
    days = [make_day("2026-01-01"), make_day("2026-01-08", reply="ADVICE"), make_day("2026-01-10")]
    config = SummarizationConfig(mode="historical", history_n=7, history_roles=("user",))
    prompt = Summarizer(LLMClient(fake.url, "x"), config).build_day_prompt(days, 2, "TODAY")
    assert "[2026-01-08]" in prompt and "[2026-01-01]" not in prompt
    assert "ADVICE" not in prompt
    assert "previous 1 recorded day(s)" in prompt


def test_rollup_background_is_same_level_only(fake, progress):
    make_builder(fake, progress).run(make_days("2026-01-05", 35), levels=("day", "week"))
    last_week = [c for c in fake.calls if c.kind == "week"][-1].prompt
    assert "previous 3 week(s)" in last_week


def test_long_day_shortens_replies_but_not_the_author():
    day = make_day("2026-01-05", "mine " * 100, reply="r" * 5000)
    short = shorten_assistant_replies(day, 2000)
    assert len(short.combined_text) <= 2000
    assert short.entries[0].text == day.entries[0].text


def test_day_beyond_the_context_window_is_read_in_parts(fake, progress):
    day = make_day("2026-01-05", "word " * 12_000)
    make_builder(fake, progress, context_window=12_000).run([day])
    assert fake.count("notes") >= 2
    joined = "".join(c.prompt for c in fake.calls if c.kind == "notes")
    assert joined.count("word ") >= 11_990
    assert progress.load_unit("day", "2026-01-05").source_hash == fingerprint_day(day)


def test_split_text_loses_nothing():
    text = "\n".join(f"line {i}" for i in range(500))
    parts = split_text(text, 300)
    assert all(len(p) <= 300 for p in parts)
    assert "\n".join(parts).split() == text.split()


def test_fingerprint_ignores_order_but_not_text():
    day = make_day("2026-01-05", reply="hi")
    assert fingerprint_day(DayEntries(day.date, day.entries[::-1])) == fingerprint_day(day)
    assert fingerprint_day(make_day("2026-01-05", "other", reply="hi")) != fingerprint_day(day)


def test_impossible_budget_is_rejected():
    with pytest.raises(ValueError, match="context_window"):
        SummarizationConfig(context_window=8000, output_budget=8000)
