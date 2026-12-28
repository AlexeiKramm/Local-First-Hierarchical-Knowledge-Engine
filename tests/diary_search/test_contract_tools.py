"""search_diary and open_entry as an agent sees them, through the MCP server module and the CLI."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace

import pytest

import mcp_server.mcp_server as server
from diary_core.schema import SummaryUnit
from diary_search.service import SearchService
from diary_search.store import VectorStore, vectors_path_for
from diary_search.types import EmbeddingSettings
from diary_search.updater import refresh_vectors
from mcp_server.db import rebuild_fts_index, upsert_summary
from scripts import diary_cli
from tests.support.search_fakes import RAW, SETTINGS, FakeEmbedder, FakeEmbeddingServer, WordCounter, add_entry, make_diary

HUGE = "Opening words. " + "- " * 30_000 + "THE ZEPPELIN LANDED. " + "- " * 30_000  # dashes add nothing to a fake vector


class Diary:
    """A diary on disk with vectors, a fake embedding server, and the MCP module pointed at them."""

    def __init__(self, folder, embedding_server) -> None:
        self.db_path = folder / "diary.db"
        self.conn, self.ids = make_diary(self.db_path)
        self.server = embedding_server
        self.store = VectorStore(vectors_path_for(self.db_path))
        self.settings = replace(SETTINGS, api_base=embedding_server.url, query_template="{query}")

    def embed(self) -> None:
        """Bring index and vectors up to date."""
        rebuild_fts_index(self.conn)
        refresh_vectors(self.conn, self.store, self.settings, FakeEmbedder(), WordCounter())

    def use(self, monkeypatch, settings: EmbeddingSettings | None = None) -> None:
        """Point the server module at this diary."""
        service = SearchService(self.store.path, settings or self.settings)
        monkeypatch.setattr(server, "_get_db", lambda: self.conn)
        monkeypatch.setattr(server, "_get_search_service", lambda: service)

    def name(self, hit: dict) -> str:
        """Return the made-up name of a found entry."""
        plain = hit["id"].partition("@")[0]
        return next((name for name, entry_id in self.ids.items() if entry_id == plain), plain)


@pytest.fixture
def diary(tmp_path, monkeypatch):
    with FakeEmbeddingServer() as embedding_server:
        built = Diary(tmp_path, embedding_server)
        built.embed()
        built.use(monkeypatch)
        yield built
        built.conn.close()


def find(query: str = "ferry", **options) -> dict:
    return json.loads(server.search_diary(query, **options))


# ── search_diary ─────────────────────────────────────────────────────────────

def test_hybrid_is_the_default_and_the_result_is_a_short_list(diary):
    answer = find("cancelled wind")
    assert (answer["mode"], answer["searched_by"]) == ("hybrid", "hybrid")
    assert "warning" not in answer
    first = answer["results"][0]
    assert diary.name(first) == "wind"
    assert first == {"id": diary.ids["wind"], "level": "raw", "role": "user", "date": "2024-05-01",
                     "matched_by": "both", "snippet": first["snippet"]}
    assert len(first["snippet"]) <= 300
    assert diary.server.requests[-1][2]["input"] == ["cancelled wind"]


def test_meaning_mode(diary):
    answer = find("ferry cancelled wind", mode="meaning", role="user", date_from="2024", level="raw")
    assert (answer["mode"], answer["searched_by"]) == ("meaning", "meaning")
    assert {hit["matched_by"] for hit in answer["results"]} == {"meaning"}
    assert {diary.name(hit) for hit in answer["results"]} == {"wind", "storm", "bread"}


@pytest.mark.parametrize("mode", ["hybrid", "meaning"])
def test_filters_and_partial_dates(diary, mode):
    answer = find("ferry", mode=mode, date_from="2024-05", date_to="2024-05", role="assistant")
    assert [diary.name(hit) for hit in answer["results"]] == ["reply"]
    week = find("ferry", mode=mode, level="week")["results"][0]
    assert week["id"] == "week:2024-04-29" and "role" not in week
    assert len(find("ferry", mode=mode, level="summaries")["results"]) == 4


@pytest.mark.parametrize("mode", ["hybrid", "meaning"])
def test_a_server_that_is_off_means_word_search_and_a_warning(diary, monkeypatch, mode):
    diary.use(monkeypatch, replace(diary.settings, api_base="http://127.0.0.1:9"))
    answer = find("ferry", mode=mode)
    assert (answer["mode"], answer["searched_by"]) == (mode, "words")
    assert "words only" in answer["warning"]
    assert {diary.name(hit) for hit in answer["results"]} == {"old", "wind", "reply"}


def test_the_reason_is_named_when_vectors_cannot_be_used(diary, monkeypatch):
    diary.use(monkeypatch, EmbeddingSettings())
    assert "not configured" in find()["warning"] and find()["searched_by"] == "words"
    diary.use(monkeypatch, replace(diary.settings, model="another"))
    assert "model" in find()["warning"] and find()["searched_by"] == "words"
    asked = len(diary.server.requests)
    diary.store.path.unlink()
    diary.use(monkeypatch)
    assert "no vectors" in find()["warning"].lower() and find()["searched_by"] == "words"
    assert len(diary.server.requests) == asked  # no reason to ask for a query vector


def test_entries_without_vectors_are_announced(diary):
    new = add_entry(diary.conn, "2024-09-09", "user", "A ferry to the lighthouse.")
    rebuild_fts_index(diary.conn)
    answer = find("ferry lighthouse")
    # An entry in both halves ranks above it, because it can collect points in the word half only.
    assert {hit["id"]: hit["matched_by"] for hit in answer["results"]}[new] == "words"
    assert "1 " in answer["warning"]
    assert "warning" not in find("ferry", date_to="2023")


def test_new_vectors_are_seen_without_a_restart(diary):
    find()
    new = add_entry(diary.conn, "2024-09-09", "user", "A ferry to the lighthouse.")
    diary.embed()
    answer = find("lighthouse")
    assert answer["results"][0]["id"] == new and answer["results"][0]["matched_by"] == "both"
    assert "warning" not in answer


def test_vectors_and_catalog_are_kept_between_searches(diary, monkeypatch):
    find()
    loads = []
    monkeypatch.setattr(VectorStore, "load", lambda *_: loads.append(1))
    assert find()["searched_by"] == "hybrid" and loads == []


def test_a_gap_in_the_word_index_is_announced(diary):
    add_entry(diary.conn, "2024-09-09", "user", "A ferry to the lighthouse.")
    assert "index_warning" in find() and "index_warning" not in find(level="year")


@pytest.mark.parametrize(("options", "word"), [
    ({"mode": "words"}, "mode"), ({"mode": "fts"}, "mode"), ({"level": "decade"}, "level"), ({"role": "all"}, "role"),
    ({"limit": 0}, "limit"), ({"limit": 101}, "limit"), ({"date_from": "2024-13"}, "date_from"),
    ({"date_from": "2025", "date_to": "2024"}, "date_from"), ({"query": "  "}, "query"), ({"query": "x" * 2001}, "query"),
])
def test_wrong_arguments_get_a_short_error(diary, options, word):
    answer = json.loads(server.search_diary(**{"query": "ferry", **options}))
    assert word in answer["error"] and "results" not in answer and len(answer["error"]) < 300


def test_a_high_limit_works_and_a_full_list_says_there_may_be_more(diary):
    for n in range(130):
        add_entry(diary.conn, "2023-01-01", "user", f"rowing {n} " + "and so on " * 30, f"0{n // 60}:{n % 60:02d}:00")
    diary.embed()
    answer = find("rowing", limit=100)
    assert len(answer["results"]) == 100 and len(json.dumps(answer)) < 60_000
    assert "best" in answer["note"] and "search_full_text" in answer["note"]
    assert "note" not in find("bread", date_from="2024-07-20", date_to="2024-07-20")


def test_nothing_found_gives_advice(diary):
    answer = find("ferry", date_from="1999", date_to="1999")
    assert answer["results"] == [] and answer["note"]


# ── open_entry ───────────────────────────────────────────────────────────────

def test_an_id_opens_exactly_that_entry(diary):
    hit = find("grandmother")["results"][0]
    entry = json.loads(server.open_entry(hit["id"]))
    assert entry == {"id": diary.ids["bread"], "level": "raw", "date": "2024-07-20", "time": "10:00:00", "role": "user",
                     "source": "chat", "source_file": "made-up.json", "text": RAW["bread"][2]}


def test_a_summary_opens_like_get_summary(diary):
    entry = json.loads(server.open_entry("day:2024-05-01"))
    same = json.loads(server.get_summary("day", ["2024-05-01"]))[0]
    assert entry["id"] == "day:2024-05-01" and entry["level"] == "day" and entry["data"] == same["data"]


def test_a_huge_entry_opens_around_the_match_and_can_be_paged(diary):
    huge = add_entry(diary.conn, "2024-10-10", "user", HUGE)
    diary.embed()
    hit = find("zeppelin landed")["results"][0]
    assert hit["id"].startswith(huge + "@")
    entry = json.loads(server.open_entry(hit["id"]))
    assert "THE ZEPPELIN LANDED" in entry["text"] and 5_000 < len(entry["text"]) <= 20_000
    start, end = entry["shown"]
    assert HUGE[start:end] == entry["text"] and entry["total_chars"] == len(HUGE) and entry["id"] == huge

    # Following "next" reads the rest without a gap; "previous" leads to the text before.
    assert f"offset={end}" in entry["next"] and "previous" in entry
    after = json.loads(server.open_entry(huge, offset=end))
    assert after["shown"][0] == end and HUGE[end:].startswith(after["text"])

    top = json.loads(server.open_entry(huge))
    assert top["shown"][0] == 0 and "previous" not in top
    last = json.loads(server.open_entry(huge, offset=len(HUGE) - 100))
    assert last["shown"] == [len(HUGE) - 100, len(HUGE)] and "next" not in last
    small = json.loads(server.open_entry(hit["id"], window_chars=2000))
    assert "THE ZEPPELIN LANDED" in small["text"] and len(small["text"]) <= 2000
    whole = json.loads(server.open_entry(hit["id"], window_chars=0))
    assert whole["text"] == HUGE and "shown" not in whole


def test_reading_on_from_the_start_gives_the_whole_text(diary):
    huge = add_entry(diary.conn, "2024-10-10", "user", HUGE)
    text, offset = "", 0
    while offset < len(HUGE):
        page = json.loads(server.open_entry(huge, offset=offset))
        text += page["text"]
        offset = page["shown"][1]
    assert text == HUGE


def test_a_position_in_a_short_entry_changes_nothing(diary):
    assert json.loads(server.open_entry(diary.ids["bread"] + "@5"))["text"] == RAW["bread"][2]


@pytest.mark.parametrize("wrong", ["", "nope", "day:1999-01-01", "decade:2020", "@5", "abc@x", "2024-05-01"])
def test_an_unknown_id_gets_a_helpful_error(diary, wrong):
    answer = server.open_entry(wrong)
    assert answer.startswith("ERROR:") and "search_diary" in answer and len(answer) < 400


@pytest.mark.parametrize("options", [{"offset": -1}, {"window_chars": -5}, {"offset": 10_000_000}])
def test_wrong_offsets_are_refused(diary, options):
    assert server.open_entry(diary.ids["wind"], **options).startswith("ERROR:")


# ── How agents get to know the tools ─────────────────────────────────────────

def test_the_guide_separates_the_searches():
    for text in (server.mcp.instructions, server.get_diary_architecture_help()):
        assert all(name in text for name in ("search_diary", "open_entry", "search_full_text"))
    manual = server.get_diary_architecture_help()
    assert "not every match" in manual and 'mode="meaning"' in manual and "matched_by" in manual


def test_the_cli_offers_the_new_tools_and_does_not_dump_huge_entries(diary, monkeypatch, capsys):
    monkeypatch.setattr(diary_cli, "_load_server", lambda: server)
    assert diary_cli.main(["list"]) == 0
    listed = capsys.readouterr().out
    assert "search_diary(query" in listed and "open_entry(id" in listed
    assert diary_cli.main(["search_diary", '{"query": "ferry", "mode": "meaning", "limit": 2}']) == 0
    assert len(json.loads(capsys.readouterr().out)["results"]) == 2
    huge = add_entry(diary.conn, "2024-10-10", "user", HUGE)
    assert diary_cli.main(["open_entry", json.dumps({"id": huge})]) == 0
    assert len(json.loads(capsys.readouterr().out)["text"]) <= 20_000


def test_the_real_wiring_reads_settings_and_database_path(diary, monkeypatch, tmp_path):
    monkeypatch.undo()
    config = tmp_path / "ingest_config.json"
    names = ("api_base", "model", "model_sha256", "dimensions", "chunk_tokens", "overlap_tokens", "query_template")
    config.write_text(json.dumps({"embedding": {name: getattr(diary.settings, name) for name in names}}))
    monkeypatch.setattr(server, "CONFIG_FILE", config)
    monkeypatch.setattr(server, "ENV_FILE", tmp_path / "none.env")
    monkeypatch.setattr(server, "_DB_PATH", str(diary.db_path))
    monkeypatch.setattr(server, "_db_conn", None)
    monkeypatch.setattr(server, "_search_service", None)
    for name in ("API_BASE", "MODEL", "API_KEY", "TOKENIZER_FILE"):
        monkeypatch.delenv(f"EMBEDDING_{name}", raising=False)
    assert find("ferry cancelled wind")["searched_by"] == "hybrid"

    config.write_text(json.dumps({"embedding": {"chunk_tokens": "many"}}))
    monkeypatch.setattr(server, "_search_service", None)
    answer = find("ferry")
    assert answer["searched_by"] == "words" and "chunk_tokens" in answer["warning"]
    server._db_conn.close()


def test_searching_writes_nothing(diary):
    changes, revision = diary.conn.total_changes, diary.store.revision()
    find()
    find(mode="meaning")
    server.open_entry(diary.ids["wind"])
    assert diary.conn.total_changes == changes and diary.store.revision() == revision


def test_a_broken_database_is_an_error_not_an_empty_result(diary, monkeypatch):
    broken = sqlite3.connect(":memory:")
    monkeypatch.setattr(server, "_get_db", lambda: broken)
    assert "error" in find("ferry")
    assert server.open_entry("abc").startswith("ERROR:")


def test_a_summary_that_changed_since_it_was_embedded_is_not_matched_by_its_old_vector(diary):
    upsert_summary(diary.conn, SummaryUnit("year", "2024", "2024-12-31", summary="Something else entirely."))
    rebuild_fts_index(diary.conn)
    answer = find("ferry travel", mode="meaning", level="summaries")
    assert "year:2024" not in [hit["id"] for hit in answer["results"]] and "1 " in answer["warning"]
