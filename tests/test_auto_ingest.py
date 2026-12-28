"""End-to-end tests of auto_ingest.py: files in, four summary levels out."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest

import auto_ingest
from diary_core import token_logger
from mcp_server.db import DatabaseError
from tests.support.fake_llm import FakeLLM
from tests.support.sample_files import ACTIVITY, CHAT, TEXT_DIARY, gemini_export, owui_export, write_samples


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Return a function that runs the command on synthetic files in a fresh folder."""
    for name in list(os.environ):
        if name.startswith(("INGESTOR_", "ANALYZER_", "OPENROUTER_", "LLM_", "DIARY_", "EMBEDDING_")):
            monkeypatch.delenv(name)
    for name in ("RAW_DATA", "CACHE_DIR", "MERGED_JSON", "DIARY_DB"):
        monkeypatch.setattr(auto_ingest, name, getattr(auto_ingest, name))
    monkeypatch.setattr(auto_ingest, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr("diary_core.llm_client.RETRY_WAITS", ())
    monkeypatch.setitem(token_logger.log_api_call.__kwdefaults__, "log_path", tmp_path / "t.csv")
    write_samples(tmp_path / "data" / "raw_data")
    with FakeLLM() as fake:
        def command(*options: str) -> int:
            fake.calls.clear()
            return auto_ingest.main(["--data-dir", str(tmp_path / "data"), "--api-base", fake.url, *options])
        command.fake = fake
        command.data = tmp_path / "data"
        yield command


def query(run, sql: str) -> list[tuple]:
    conn = sqlite3.connect(run.data / "diary.db")
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def levels(run) -> dict[str, int]:
    return dict(query(run, "SELECT level, COUNT(*) FROM summary GROUP BY level"))


def test_all_formats_to_all_levels_and_again(run):
    assert run() == 0
    assert dict(query(run, "SELECT source, COUNT(*) FROM raw_entry GROUP BY source")) == {
        "gemini": 6, "old_diary": 2, "owui": 6}
    first = query(run, "SELECT * FROM summary ORDER BY 1, 2")
    entries = query(run, "SELECT * FROM raw_entry ORDER BY id")
    assert set(levels(run)) == {"day", "week", "month", "year"}

    assert run() == 0
    assert run.fake.calls == []
    assert query(run, "SELECT * FROM summary ORDER BY 1, 2") == first
    assert query(run, "SELECT * FROM raw_entry ORDER BY id") == entries


def search(run, words: str) -> set[str]:
    """Return the kinds of text in which the index finds the words."""
    return {row[0] for row in query(
        run, f"SELECT source_type FROM content_fts WHERE content_fts MATCH '{words}'")}


def test_entries_and_summaries_become_searchable(run):
    run()
    assert search(run, "Lapland") == {"raw"}
    assert search(run, "synthetic") == {"summary_day", "summary_week", "summary_month", "summary_year"}

    chat = CHAT + [("2026-01-10T09:00:00", "Bought a xylophone.", "Lovely.")]
    (run.data / "raw_data" / "chats.json").write_text(json.dumps(owui_export(chat)))
    run("--skip-analysis")
    assert search(run, "xylophone") == {"raw"}


def test_index_left_behind_by_an_interrupted_run_is_repaired(run):
    run()
    conn = sqlite3.connect(run.data / "diary.db")
    with conn:
        conn.execute("UPDATE summary SET data_json = replace(data_json, 'two sentences', 'a zeppelin')")
    conn.close()
    assert search(run, "zeppelin") == set()
    run()
    assert "summary_day" in search(run, "zeppelin")


def test_index_is_only_rebuilt_when_needed(run, capsys):
    run()
    capsys.readouterr()
    run()
    assert "Search index updated" not in capsys.readouterr().out


def test_failed_index_is_reported_and_loses_nothing(run, monkeypatch, capsys):
    def fail(*_args):
        raise DatabaseError("disk full")
    monkeypatch.setattr(auto_ingest, "refresh_search_index", fail)
    assert run() == 1
    assert "search index not updated" in capsys.readouterr().out
    assert set(levels(run)) == {"day", "week", "month", "year"}


def test_index_is_updated_even_if_summarising_crashes(run, monkeypatch):
    def crash(*_args):
        raise KeyboardInterrupt
    monkeypatch.setattr(auto_ingest, "run_summarization", crash)
    with pytest.raises(KeyboardInterrupt):
        run()
    assert search(run, "Lapland") == {"raw"}


def test_late_message_updates_an_already_summarised_day(run):
    run()
    chat = CHAT + [("2026-01-07T22:00:00", "One more thing before bed.", "Good night.")]
    (run.data / "raw_data" / "chats-newer.json").write_text(json.dumps(owui_export(chat)))
    assert run() == 0
    assert [run.fake.count(level) for level in ("day", "week", "month", "year")] == [1, 1, 1, 1]
    # The new file repeats the earlier chat under another file name.
    assert query(run, "SELECT COUNT(*) FROM raw_entry WHERE source = 'owui'")[0][0] == 8


def test_edited_text_entry_replaces_the_old_one(run):
    run()
    before = query(run, "SELECT COUNT(*) FROM raw_entry")
    path = run.data / "raw_data" / "old_notes.txt"
    path.write_text(TEXT_DIARY.replace("Skipped the gym.", "Skipped the gym again."), encoding="utf-8")
    os.utime(path, (1, 1))
    assert run() == 0
    assert query(run, "SELECT COUNT(*) FROM raw_entry") == before
    assert run.fake.count("day") == 1


def test_only_new_gemini_messages_are_classified(run):
    run()
    newer = [("Jan 10, 2026, 7:00:00 AM EET", "Slept well.", "Great.")] + ACTIVITY
    (run.data / "raw_data" / "MyActivity.html").write_text(gemini_export(newer), encoding="utf-8")
    assert run() == 0
    assert run.fake.count("classify") == 1


def test_model_outage_loses_nothing(run):
    run.fake.replies = [503] * 100
    assert run() == 1
    assert query(run, "SELECT COUNT(*) FROM raw_entry WHERE date < '2000'")[0][0] == 0
    run.fake.replies = []
    assert run() == 0
    assert {row[0] for row in query(run, "SELECT DISTINCT source FROM raw_entry")} == {"gemini", "old_diary", "owui"}
    assert set(levels(run)) == {"day", "week", "month", "year"}


def test_misdated_entry_is_moved_by_a_rescan(run):
    run()
    conn = sqlite3.connect(run.data / "diary.db")
    with conn:
        conn.execute("UPDATE raw_entry SET date = '2025-02-08', id = 'wrong' WHERE text LIKE '30.12.2025%'")
        conn.execute(
            "UPDATE summary SET data_json = replace(data_json, '2025-12-30', '2025-02-08'), "
            "period_start = '2025-02-08' WHERE period_start = '2025-12-30'")
    conn.close()
    assert run("--rescan-diary") == 0
    assert query(run, "SELECT date FROM raw_entry WHERE text LIKE '30.12.2025%'") == [("2025-12-30",)]
    assert query(run, "SELECT 1 FROM summary WHERE period_start LIKE '2025-02%'") == []


def test_bad_file_is_reported_and_does_not_stop_the_rest(run):
    (run.data / "raw_data" / "broken.json").write_text("{not json")
    assert run() == 1
    assert set(levels(run)) == {"day", "week", "month", "year"}


def test_status_and_dry_run_change_nothing(run, capsys):
    assert run("--status") == 0 and run("--dry-run") == 0
    assert not (run.data / "diary.db").exists()
    run("--skip-analysis")
    assert levels(run) == {}
    capsys.readouterr()
    run("--status")
    assert "no summary yet" in capsys.readouterr().out
    assert run.fake.calls == []


def test_settings_file_and_environment(run, tmp_path, monkeypatch, capsys):
    (tmp_path / "config.json").write_text(json.dumps({
        "api_base": "http://flat", "summarization": {"temperature": 0.2, "tempratur": 1}}))
    monkeypatch.setenv("ANALYZER_MODEL", "from-env")
    config = auto_ingest.load_config()
    assert config["ingestor"]["api_base"] == config["analyzer"]["api_base"] == "http://flat"
    assert config["analyzer"]["model"] == "from-env"
    assert auto_ingest.summarization_config(config["summarization"]).temperature == 0.2
    assert "tempratur" in capsys.readouterr().out
    assert auto_ingest.DEFAULT_CONFIG["summarization"]["temperature"] == 0.3


def test_example_config_only_has_known_settings(monkeypatch, capsys):
    monkeypatch.setattr(auto_ingest, "CONFIG_FILE", auto_ingest.ROOT / "config" / "ingest_config.example.json")
    auto_ingest.load_config()
    assert "warn" not in capsys.readouterr().out


def test_each_step_sends_its_own_reasoning_effort(run, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "ingestor": {"reasoning_effort": "none"}, "analyzer": {"reasoning_effort": "low"}}))
    assert run() == 0
    sent = {(call.kind in ("classify", "date"), call.payload.get("reasoning_effort")) for call in run.fake.calls}
    assert sent == {(True, "none"), (False, "low")}


def test_no_reasoning_effort_is_sent_by_default(run):
    assert run() == 0
    assert run.fake.calls and all("reasoning_effort" not in call.payload for call in run.fake.calls)
