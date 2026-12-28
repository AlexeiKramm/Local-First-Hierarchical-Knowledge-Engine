"""Embedding at the end of an ingest, and tools/update_vectors.py. Everything runs against a fake server."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

import auto_ingest
from diary_core import token_logger
from diary_search import maintenance
from diary_search.corpus import load_catalog
from diary_search.store import VectorStore
from tests.support.fake_llm import FakeLLM
from tests.support.sample_files import CHAT, TEXT_DIARY, owui_export, write_samples
from tests.support.search_fakes import FakeEmbeddingServer
from tools import update_vectors

ENV_PREFIXES = ("INGESTOR_", "ANALYZER_", "OPENROUTER_", "LLM_", "DIARY_", "EMBEDDING_")


class Run:
    """The command on made-up files in a fresh folder."""

    def __init__(self, folder, llm, embedding) -> None:
        self.folder, self.llm, self.embedding = folder, llm, embedding
        self.config_file, self.data = folder / "config.json", folder / "data"
        self.db, self.store = self.data / "diary.db", VectorStore(self.data / "diary-vectors.db")
        write_samples(self.data / "raw_data")
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.save(str(folder / "tokenizer.json"))
        self.configure()

    def configure(self, **changes) -> None:
        """Write the settings file."""
        embedding = {"api_base": self.embedding.url, "model": "fake", "dimensions": 32, "chunk_tokens": 60,
                     "overlap_tokens": 5, "tokenizer_file": str(self.folder / "tokenizer.json"), **changes}
        self.config_file.write_text(json.dumps({"embedding": embedding}))

    def __call__(self, *options: str) -> int:
        """Run auto_ingest.py."""
        return auto_ingest.main(["--data-dir", str(self.data), "--api-base", self.llm.url, *options])

    def everything(self) -> set[str]:
        """Return the ids of all entries and summaries."""
        conn = sqlite3.connect(self.db)
        try:
            return {item.id for item in load_catalog(conn)}
        finally:
            conn.close()

    def embedded(self) -> set[str]:
        """Return the ids that have vectors."""
        return set(self.store.content_keys())


@pytest.fixture
def run(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith(ENV_PREFIXES):
            monkeypatch.delenv(name)
    for name in ("RAW_DATA", "CACHE_DIR", "MERGED_JSON", "DIARY_DB"):
        monkeypatch.setattr(auto_ingest, name, getattr(auto_ingest, name))
    monkeypatch.setattr(auto_ingest, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(update_vectors, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(update_vectors, "ENV_FILE", tmp_path / "none.env")
    monkeypatch.setattr(maintenance, "RETRY_WAIT_SECONDS", 0.0)
    monkeypatch.setattr("diary_core.llm_client.RETRY_WAITS", ())
    monkeypatch.setitem(token_logger.log_api_call.__kwdefaults__, "log_path", tmp_path / "t.csv")
    with FakeLLM() as llm, FakeEmbeddingServer() as embedding:
        yield Run(tmp_path, llm, embedding)


# ── auto_ingest.py ───────────────────────────────────────────────────────────

def test_an_ingest_embeds_entries_and_summaries_once(run):
    assert run() == 0
    assert run.embedded() == run.everything() and any(item.startswith("year:") for item in run.embedded())
    run.embedding.requests.clear()
    assert run() == 0 and run.embedding.requests == []


def test_new_and_edited_entries_follow_and_old_ones_go(run):
    run()
    before = run.embedded()
    chat = [*CHAT, ("2026-01-10T09:00:00", "Bought a xylophone.", "Lovely.")]
    (run.data / "raw_data" / "chats.json").write_text(json.dumps(owui_export(chat)))
    path = run.data / "raw_data" / "old_notes.txt"
    path.write_text(TEXT_DIARY.replace("Skipped the gym.", "Skipped the gym again."), encoding="utf-8")
    os.utime(path, (1, 1))
    run.embedding.requests.clear()
    assert run() == 0
    assert run.embedded() == run.everything() != before and before - run.embedded()
    sent = "".join(text for _, _, payload in run.embedding.requests for text in payload["input"])
    assert "xylophone" in sent and "gym again" in sent


@pytest.mark.parametrize("fault", ["down", "refused", "tokenizer", "settings"])
def test_a_failing_embedding_step_does_not_fail_the_ingest(run, capsys, fault):
    if fault == "refused":
        run.embedding.replies = [503] * 50
    else:
        run.configure(**{"down": {"api_base": "http://127.0.0.1:9"}, "tokenizer": {"tokenizer_file": "missing.json"},
                         "settings": {"chunk_tokens": "many"}}[fault])
    assert run() == 0
    output = capsys.readouterr().out
    assert "next run" in output and "Done" in output
    assert any(item.startswith("year:") for item in run.everything())

    run.embedding.replies = []
    run.configure()
    assert run() == 0 and run.embedded() == run.everything()


def test_an_unexpected_error_shows_its_type_only(run, monkeypatch, capsys):
    def crash(*_args, **_kwargs):
        raise RuntimeError("private diary words")
    monkeypatch.setattr(maintenance, "refresh_vectors", crash)
    assert run() == 0
    output = capsys.readouterr().out
    assert "RuntimeError" in output and "private diary words" not in output


def test_changed_settings_never_mix_vectors(run, capsys):
    run()
    before = run.store.revision()
    run.configure(chunk_tokens=50)
    assert run() == 0
    assert "chunk_tokens" in capsys.readouterr().out and run.store.revision() == before


def test_embedding_can_be_left_out(run):
    assert run("--skip-embedding") == 0 and run.embedding.requests == [] and not run.store.path.exists()
    run.config_file.write_text("{}")
    assert run() == 0 and not run.store.path.exists()  # not configured: exactly as before


def test_entries_without_summaries_are_embedded_too(run):
    assert run("--skip-analysis") == 0
    assert run.embedded() == run.everything() and not any(":" in item for item in run.embedded())


def test_after_an_interruption_nothing_is_sent(run, monkeypatch):
    def crash(*_args):
        raise KeyboardInterrupt
    monkeypatch.setattr(auto_ingest, "run_summarization", crash)
    with pytest.raises(KeyboardInterrupt):
        run()
    assert run.embedding.requests == []


def test_status_and_dry_run_send_nothing(run, capsys):
    run("--skip-embedding")
    capsys.readouterr()
    assert run("--status") == 0 and run("--dry-run") == 0
    assert "Search by meaning: 0 of" in capsys.readouterr().out
    assert run.embedding.requests == [] and not run.store.path.exists()


# ── tools/update_vectors.py ──────────────────────────────────────────────────

def test_the_tool_catches_up_and_reports(run, capsys):
    run("--skip-embedding")
    total = len(run.everything())
    assert update_vectors.main(["--db", str(run.db), "--status"]) == 1  # incomplete
    assert f"0 of {total}" in capsys.readouterr().out and run.embedding.requests == []
    assert update_vectors.main(["--db", str(run.db)]) == 0 and run.embedded() == run.everything()
    assert update_vectors.main(["--db", str(run.db), "--status"]) == 0
    assert f"{total} of {total}" in capsys.readouterr().out


def test_the_tool_fails_loudly(run, capsys):
    run("--skip-embedding")
    run.configure(api_base="http://127.0.0.1:9")
    assert update_vectors.main(["--db", str(run.db)]) == 1
    assert update_vectors.main(["--db", str(run.folder / "missing.db")]) == 1
    assert not (run.folder / "missing.db").exists()
    run.config_file.write_text("{}")
    assert update_vectors.main(["--db", str(run.db)]) == 1
    assert "api_base" in capsys.readouterr().out


def test_a_rebuild_replaces_vectors_of_other_settings_and_only_then_the_old_file(run):
    run()
    run.configure(chunk_tokens=50)
    assert update_vectors.main(["--db", str(run.db)]) == 1
    old = run.store.revision()
    run.embedding.replies = [503] * 50
    assert update_vectors.main(["--db", str(run.db), "--rebuild"]) == 1
    assert run.store.revision() == old  # a failed rebuild leaves the old vectors in use
    run.embedding.replies = []
    assert update_vectors.main(["--db", str(run.db), "--rebuild"]) == 0
    assert run.store.fingerprint()["chunk_tokens"] == 50 and run.embedded() == run.everything()


def test_the_example_config_names_every_setting_a_user_needs():
    example = json.loads((auto_ingest.ROOT / "config" / "ingest_config.example.json").read_text())
    assert {"api_base", "model", "tokenizer_file"} <= set(example["embedding"])
    assert example["embedding"]["api_base"] == ""  # off until somebody sets it
