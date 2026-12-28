"""Additional tests for Task E: store.replace_with, rebuild continuation/reset, count_vectors, and CLI edge cases."""

from __future__ import annotations

import json
import os
import sqlite3
import threading

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

import auto_ingest
from diary_core import token_logger
from diary_search import maintenance
from diary_search.corpus import load_catalog
from diary_search.settings import load_embedding_settings
from diary_search.store import VectorStore
from diary_search.types import EmbeddingSettings, StoredChunk, VectorStoreBusyError, VectorStoreError
from tests.support.fake_llm import FakeLLM
from tests.support.sample_files import write_samples
from tests.support.search_fakes import FakeEmbeddingServer
from tools import update_vectors

ENV_PREFIXES = ("INGESTOR_", "ANALYZER_", "OPENROUTER_", "LLM_", "DIARY_", "EMBEDDING_")


@pytest.fixture
def env_run(tmp_path, monkeypatch):
    """Set up an isolated ingest + fake embedding server environment."""
    for name in list(os.environ):
        if name.startswith(ENV_PREFIXES):
            monkeypatch.delenv(name)
    for name in ("RAW_DATA", "CACHE_DIR", "MERGED_JSON", "DIARY_DB"):
        monkeypatch.setattr(auto_ingest, name, getattr(auto_ingest, name))
    config_file = tmp_path / "config.json"
    env_file = tmp_path / "test.env"
    data_dir = tmp_path / "data"
    write_samples(data_dir / "raw_data")

    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tokenizer_path))

    monkeypatch.setattr(auto_ingest, "CONFIG_FILE", config_file)
    monkeypatch.setattr(update_vectors, "CONFIG_FILE", config_file)
    monkeypatch.setattr(update_vectors, "ENV_FILE", env_file)
    monkeypatch.setattr(maintenance, "RETRY_WAIT_SECONDS", 0.0)
    monkeypatch.setattr("diary_core.llm_client.RETRY_WAITS", ())
    monkeypatch.setitem(token_logger.log_api_call.__kwdefaults__, "log_path", tmp_path / "t.csv")

    with FakeLLM() as llm, FakeEmbeddingServer() as embedding:
        def configure(**changes) -> None:
            section = {
                "api_base": embedding.url,
                "model": "fake",
                "dimensions": 32,
                "chunk_tokens": 60,
                "overlap_tokens": 5,
                "tokenizer_file": str(tokenizer_path),
                **changes,
            }
            config_file.write_text(json.dumps({"embedding": section}), encoding="utf-8")

        configure()

        def run_ingest(*options: str) -> int:
            return auto_ingest.main(["--data-dir", str(data_dir), "--api-base", llm.url, *options])

        yield {
            "folder": tmp_path,
            "data": data_dir,
            "db": data_dir / "diary.db",
            "store": VectorStore(data_dir / "diary-vectors.db"),
            "config_file": config_file,
            "env_file": env_file,
            "embedding": embedding,
            "configure": configure,
            "run_ingest": run_ingest,
            "tokenizer_path": tokenizer_path,
        }


def test_replace_with_swaps_atomically_and_cleans_staging(tmp_path):
    target = VectorStore(tmp_path / "diary-vectors.db")
    staging = VectorStore(tmp_path / "diary-vectors.db.rebuild")
    probe = np.ones(4, dtype=np.float32) / 2.0

    fp_old = EmbeddingSettings(dimensions=4, chunk_tokens=60, overlap_tokens=5).fingerprint()
    fp_new = EmbeddingSettings(dimensions=4, chunk_tokens=50, overlap_tokens=5).fingerprint()

    target.initialise(fp_old, probe)
    target.add_vectors({"h1": probe})
    target.publish([("doc1", "k1", [StoredChunk(0, 0, 5, "h1")])])

    staging.initialise(fp_new, probe)
    staging.add_vectors({"h2": probe})
    staging.publish([("doc2", "k2", [StoredChunk(0, 0, 5, "h2")])])

    target.replace_with(staging)

    assert target.fingerprint() == fp_new
    assert target.content_keys() == {"doc2": "k2"}
    assert not staging.path.exists()
    assert not (tmp_path / "diary-vectors.db.rebuild.lock").exists()


@pytest.mark.parametrize("crashed", ["target", "staging"])
def test_a_swap_after_a_crash_repairs_the_file_it_belongs_to(tmp_path, crashed):
    settings = EmbeddingSettings(dimensions=4)
    probe = np.ones(4, dtype=np.float32) / 2.0
    target, staging = VectorStore(tmp_path / "diary-vectors.db"), VectorStore(tmp_path / "diary-vectors.db.rebuild")
    for store, name in ((target, "old"), (staging, "new")):
        store.initialise(settings.fingerprint(), probe)
        store.add_vectors({name: probe})
        store.publish([(name, "key", [StoredChunk(0, 0, 5, name)])])

    # Take a snapshot in the middle of a write, as a killed process would leave it.
    hurt = target if crashed == "target" else staging
    journal_path = hurt.path.with_name(hurt.path.name + "-journal")
    conn = sqlite3.connect(hurt.path, isolation_level=None)
    conn.execute("PRAGMA cache_size = 1")
    conn.execute("BEGIN")
    conn.execute("DELETE FROM document")
    conn.executemany("INSERT INTO vector VALUES (?, ?)", [(f"x{n}", b"0" * 5000) for n in range(200)])
    half_written, journal = hurt.path.read_bytes(), journal_path.read_bytes()
    conn.execute("ROLLBACK")
    conn.close()
    hurt.path.write_bytes(half_written)
    journal_path.write_bytes(journal)

    target.replace_with(staging)
    assert target.load(settings.fingerprint()).doc_ids == ["new"]
    assert not journal_path.exists()


def test_a_busy_rebuild_file_is_not_thrown_away_but_a_damaged_one_is(tmp_path, monkeypatch):
    settings = EmbeddingSettings(dimensions=4)
    staging = VectorStore(tmp_path / "diary-vectors.db.rebuild", lock_timeout_seconds=0.1)
    staging.initialise(settings.fingerprint(), np.ones(4, dtype=np.float32) / 2.0)

    def busy(_self):
        raise VectorStoreBusyError("another process is using the vector file")

    with monkeypatch.context() as patched:
        patched.setattr(VectorStore, "fingerprint", busy)
        with pytest.raises(VectorStoreError, match="another process"):
            maintenance._prepare_rebuild_store(staging, settings)
    assert staging.fingerprint() == settings.fingerprint()

    # While somebody else writes to it, it must not be put in place of the old file either.
    target = VectorStore(tmp_path / "diary-vectors.db")
    target.initialise(settings.fingerprint(), np.ones(4, dtype=np.float32) / 2.0)
    held = threading.Event()
    release = threading.Event()

    def hold():
        with staging.locked(exclusive=True):
            held.set()
            release.wait(10)

    other_writer = threading.Thread(target=hold)
    other_writer.start()
    held.wait(10)
    try:
        with pytest.raises(VectorStoreBusyError):
            target.replace_with(staging)
    finally:
        release.set()
        other_writer.join()

    conn = sqlite3.connect(staging.path)
    with conn:
        conn.execute("UPDATE meta SET value = '[]' WHERE key = 'fingerprint'")
    conn.close()
    maintenance._prepare_rebuild_store(staging, settings)
    assert not staging.path.exists()
    staging.path.write_bytes(b"this is not a database" * 100)
    maintenance._prepare_rebuild_store(staging, settings)
    assert not staging.path.exists()


def test_a_rebuild_with_refused_texts_does_not_replace_complete_vectors(env_run, capsys):
    assert env_run["run_ingest"]() == 0
    old_revision = env_run["store"].revision()
    env_run["configure"](chunk_tokens=50)
    env_run["embedding"].replies = [200, 400, 400]  # the probe works, the first text is refused
    assert update_vectors.main(["--db", str(env_run["db"]), "--rebuild"]) == 1
    assert env_run["store"].revision() == old_revision and "old vectors stay" in capsys.readouterr().out
    assert update_vectors.main(["--db", str(env_run["db"]), "--rebuild"]) == 0
    assert env_run["store"].fingerprint()["chunk_tokens"] == 50


def test_replace_with_missing_source_and_self_noop(tmp_path):
    target = VectorStore(tmp_path / "diary-vectors.db")
    missing = VectorStore(tmp_path / "missing.db")

    with pytest.raises(VectorStoreError):
        target.replace_with(missing)

    # Replacing a store with itself is a safe no-op (no deadlock).
    target.replace_with(target)


def test_rebuild_continues_with_same_settings_and_resets_on_changed_settings(env_run):
    assert env_run["run_ingest"]() == 0
    store: VectorStore = env_run["store"]
    old_rev = store.revision()
    staging_path = store.path.with_name("diary-vectors.db.rebuild")

    # Fail partway through a rebuild (allow probe + first 2 batches, then 503).
    env_run["configure"](chunk_tokens=50)
    env_run["embedding"].replies = [200, 200, 200] + [503] * 50
    assert update_vectors.main(["--db", str(env_run["db"]), "--rebuild"]) == 1
    assert store.revision() == old_rev
    assert staging_path.exists()
    staging_store = VectorStore(staging_path)
    already_published = len(staging_store.content_keys())
    assert already_published > 0

    # A second attempt that also fails must not put the unfinished file into use either.
    env_run["embedding"].replies = [503] * 50
    assert update_vectors.main(["--db", str(env_run["db"]), "--rebuild"]) == 1
    assert store.revision() == old_rev

    # Continuing with the same settings reuses what is already in the staging file.
    env_run["embedding"].replies = []
    env_run["embedding"].requests.clear()
    assert update_vectors.main(["--db", str(env_run["db"]), "--rebuild"]) == 0
    assert not staging_path.exists()
    assert store.fingerprint()["chunk_tokens"] == 50

    # Interrupt another rebuild with chunk_tokens=45, then switch to chunk_tokens=40:
    # the staging file must be reset cleanly instead of failing with VectorSettingsMismatch.
    env_run["configure"](chunk_tokens=45)
    env_run["embedding"].replies = [200, 200] + [503] * 50
    assert update_vectors.main(["--db", str(env_run["db"]), "--rebuild"]) == 1
    assert staging_path.exists()

    env_run["configure"](chunk_tokens=40)
    env_run["embedding"].replies = []
    assert update_vectors.main(["--db", str(env_run["db"]), "--rebuild"]) == 0
    assert store.fingerprint()["chunk_tokens"] == 40
    assert not staging_path.exists()


def test_count_vectors_reports_zero_on_fingerprint_mismatch_and_errors_on_missing_db(env_run):
    assert env_run["run_ingest"]() == 0
    conn = sqlite3.connect(env_run["db"])
    try:
        total = len(load_catalog(conn))
    finally:
        conn.close()

    matching = load_embedding_settings(env_run["config_file"], None, {})
    assert maintenance.count_vectors(env_run["db"], matching) == (total, total)

    mismatched = EmbeddingSettings(
        api_base=matching.api_base,
        model=matching.model,
        dimensions=matching.dimensions,
        chunk_tokens=matching.chunk_tokens - 5,
        overlap_tokens=matching.overlap_tokens,
        tokenizer_file=matching.tokenizer_file,
    )
    assert maintenance.count_vectors(env_run["db"], mismatched) == (0, total)

    missing_db = env_run["folder"] / "does_not_exist.db"
    with pytest.raises(VectorStoreError):
        maintenance.count_vectors(missing_db, matching)
    assert not missing_db.exists()


def test_update_vectors_cli_report_redaction_and_env_file(env_run, monkeypatch, capsys):
    assert env_run["run_ingest"]("--skip-embedding") == 0
    capsys.readouterr()

    # --status and --rebuild together are rejected.
    assert update_vectors.main(["--db", str(env_run["db"]), "--status", "--rebuild"]) == 1
    capsys.readouterr()

    # Report line includes added, removed, refused, embedded, and reused counts.
    assert update_vectors.main(["--db", str(env_run["db"])]) == 0
    out = capsys.readouterr().out
    for word in ("added", "removed", "refused", "embedded", "reused"):
        assert word in out

    # Unexpected error prints only its type, never its message.
    def crash(*_args, **_kwargs):
        raise RuntimeError("secret diary text")

    monkeypatch.setattr(maintenance, "refresh_vectors", crash)
    assert update_vectors.main(["--db", str(env_run["db"])]) == 1
    out = capsys.readouterr().out
    assert "RuntimeError" in out and "secret diary text" not in out


def test_example_config_loads_cleanly_with_load_embedding_settings():
    settings = load_embedding_settings(auto_ingest.ROOT / "config" / "ingest_config.example.json", None, {})
    assert not settings.enabled
    assert settings.api_base == ""
