"""Tests for the Gemini, Open WebUI and text-diary parsers and the progress store."""

from __future__ import annotations

import json

import pytest

from diary_core.llm_client import LLMError, LLMUnavailableError
from diary_ingestor.parsers import gemini_parser as gemini
from diary_ingestor.parsers import old_diary_parser as diary
from diary_ingestor.parsers.owui_parser import parse_owui_file
from diary_ingestor.progress_store import ProgressStore
from tests.support.sample_files import ACTIVITY, TEXT_DIARY, gemini_export, owui_export


class StubClient:
    """Answers with a function of the user prompt. An exception is raised instead of returned."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def complete(self, _system, user, **_options):
        self.calls += 1
        result = self.answer(user)
        if isinstance(result, Exception):
            raise result
        return result


# ── Gemini ─────────────────────────────────────────────────────────────────

@pytest.fixture
def export(tmp_path):
    def write(activity):
        path = tmp_path / "MyActivity.html"
        path.write_text(gemini_export(activity), encoding="utf-8")
        return path, gemini.parse_gemini_html(str(path))
    return write


def test_gemini_messages_and_dates(export):
    _, messages = export(ACTIVITY)
    assert [m["datetime_parsed"] for m in messages] == [
        "2026-01-09T20:05:00", "2026-01-08T18:00:00", "2026-01-08T09:15:00"]
    assert messages[0]["user"].startswith("I called Otso")


def test_regex_fallback_agrees_on_dates():
    messages = gemini._parse_with_regex(gemini_export())
    assert [m["datetime_raw"] for m in messages] == [a[0] for a in ACTIVITY]


def test_categories_follow_messages_into_a_newer_export(export, tmp_path):
    """New activity goes on top, so every position shifts."""
    store = ProgressStore(str(tmp_path / "cache"))
    path, messages = export(ACTIVITY[1:])
    store.save_classify_checkpoint(str(path), {0: "other", 1: "diary"}, messages)
    path, newer = export(ACTIVITY)
    assert store.load_classify_checkpoint(str(path), newer) == {1: "other", 2: "diary"}


def test_old_position_checkpoint_is_counted_from_the_oldest(export, tmp_path):
    store = ProgressStore(str(tmp_path / "cache"))
    path, messages = export(ACTIVITY)
    (tmp_path / "cache" / "MyActivity_classify_checkpoint.json").write_text('{"0": "other", "1": "diary"}')
    assert store.load_classify_checkpoint(str(path), messages) == {1: "other", 2: "diary"}


def test_unreachable_model_stops_and_files_nothing_as_other(export):
    _, messages = export(ACTIVITY)
    saved = []
    client = StubClient(lambda _u: LLMUnavailableError("down"))
    with pytest.raises(LLMUnavailableError):
        gemini.classify_messages(messages, ["diary", "other"], client, {}, on_checkpoint=saved.append)
    assert client.calls == 1 and saved == [{}]


def test_single_failure_is_left_for_the_next_run(export):
    _, messages = export(ACTIVITY)
    client = StubClient(lambda u: LLMError("odd") if "article" in u else "diary")
    assert gemini.classify_messages(messages, ["diary", "other"], client, {}) == {0: "diary", 2: "diary"}


@pytest.mark.parametrize("answer, expected", [
    ("diary", "diary"), ("Diary.", "diary"), ("other", "other"), ("something else", "other"),
])
def test_category_matching(answer, expected):
    assert gemini._match_category(answer, ["diary", "other_personal", "other"]) == expected


def test_only_diary_categories_are_kept(export):
    _, messages = export(ACTIVITY)
    entries = gemini.to_assembler_entries(messages, {0: "diary", 1: "other"}, "x.html", {"diary"})
    assert [(e["role"], e["time"]) for e in entries] == [("user", "20:05:00"), ("assistant", "20:05:00")]


# ── Open WebUI ─────────────────────────────────────────────────────────────

def write_json(tmp_path, data):
    path = tmp_path / "chats.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_owui_entries(tmp_path):
    entries = parse_owui_file(write_json(tmp_path, owui_export()))
    assert len(entries) == 6
    assert entries[0]["date"] == "2026-01-05" and entries[0]["time"] == "08:10:00"
    assert not any("hidden" in e["text"] for e in entries)


def test_owui_attachments_milliseconds_and_missing_times(tmp_path):
    data = owui_export()
    messages = data[0]["chat"]["messages"]
    messages[0]["content"] = [{"type": "text", "text": "With a photo"}, {"type": "image_url"}]
    messages[2]["timestamp"] *= 1000
    del messages[4]["timestamp"]
    log = []
    entries = parse_owui_file(write_json(tmp_path, data + ["junk"]), log=log.append)
    assert len(entries) == 5
    assert entries[0]["text"] == "With a photo"
    assert entries[2]["date"] == "2026-01-05"
    assert any("1 message(s) have no usable timestamp" in line for line in log)


def test_owui_wrong_shape(tmp_path):
    assert parse_owui_file(write_json(tmp_path, {"a": 1})) == []


# ── Text diaries ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("line, expected", [
    ("5.3.2022", "2022-03-05"), ("05.03.2022: text", "2022-03-05"), ("## 2022-03-05 Sat", "2022-03-05"),
    ("30-31.12.2025:", None), ("31.2.2022", None), ("3/5/2022", None), ("met on 5.3.2022", None),
    ("5.3.", None), ("", None),
])
def test_numeric_dates_are_read_day_first(line, expected):
    assert diary.find_numeric_date(line) == expected


@pytest.fixture
def diary_file(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text(TEXT_DIARY, encoding="utf-8-sig")
    return str(path)


def answer_date(user: str) -> str:
    return "2026-01-02" if "January 2nd" in user else "NONE"


def scan(path, client, prior=None):
    return diary.scan_file(path, client, prior_checkpoint=prior)


def test_text_diary_end_to_end(diary_file):
    client = StubClient(answer_date)
    anchors = scan(diary_file, client)
    assert [a["datetime_parsed"] for a in anchors] == ["2025-12-28", "2025-12-30", "2026-01-02"]
    assert client.calls < sum(1 for line in TEXT_DIARY.splitlines() if line.strip())
    entries = diary.to_assembler_entries(
        diary.build_entries(diary.read_lines(diary_file), anchors), diary_file)
    assert [e["date"] for e in entries] == ["2025-12-28", "2025-12-30", "2026-01-02"]
    assert "grant report" in entries[1]["text"]


def test_guessed_year_is_ignored(tmp_path):
    path = tmp_path / "n.txt"
    path.write_text("Call the bank (5.3)\n", encoding="utf-8")
    assert scan(str(path), StubClient(lambda _u: "2024-03-05")) == []


def test_unreachable_model_stops_the_scan(diary_file):
    with pytest.raises(LLMUnavailableError):
        scan(diary_file, StubClient(lambda _u: LLMUnavailableError("down")))


def test_checkpoint_survives_edits_and_swapped_dates_are_corrected(diary_file, tmp_path):
    anchors = scan(diary_file, StubClient(answer_date))
    anchors[0]["datetime_parsed"] = "2025-01-01"  # an old wrong answer
    path = tmp_path / "edited.txt"
    path.write_text("A new first line\n" + TEXT_DIARY, encoding="utf-8")
    client = StubClient(lambda _u: "NONE")
    found = scan(str(path), client, anchors)
    assert [a["datetime_parsed"] for a in found] == ["2025-12-28", "2025-12-30", "2026-01-02"]
    assert found[0]["line_index"] == 1


def test_text_before_the_first_date():
    entries = diary.resolve_undated(diary.build_entries(
        ["intro\n", "5.3.2022\n"], [{"line_index": 1, "datetime_parsed": "2022-03-05"}]))
    assert entries[0]["datetime_parsed"].startswith("2022-03-04")


# ── Manifest ───────────────────────────────────────────────────────────────

def test_processed_file_is_recognised_from_another_machine(tmp_path, diary_file):
    store = ProgressStore(str(tmp_path / "cache"))
    store.mark_processed(diary_file, "old_diary", 3)
    manifest = tmp_path / "cache" / "processed_sources.json"
    data = json.loads(manifest.read_text())
    data["sources"] = {r"C:\diary\notes.txt": data["sources"][diary_file]}
    manifest.write_text(json.dumps(data))
    assert ProgressStore(str(tmp_path / "cache")).is_processed(diary_file)


def test_damaged_cache_is_ignored(tmp_path):
    (tmp_path / "processed_sources.json").write_text("{broken")
    assert not ProgressStore(str(tmp_path)).is_processed("x.txt")
