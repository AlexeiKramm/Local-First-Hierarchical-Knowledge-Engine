"""Extra tests for VectorStore and refresh_vectors covering edge cases beyond the contract suite."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from diary_search.store import VectorStore
from diary_search.types import EmbeddingBackendError, StoredChunk, VectorStoreError
from diary_search.updater import refresh_vectors
from tests.support.search_fakes import (
    DIMENSIONS,
    SETTINGS,
    FakeEmbedder,
    WordCounter,
    add_entry,
    fake_vector,
    make_diary,
)

FINGERPRINT = SETTINGS.fingerprint()


def test_page_size_and_little_endian_storage(tmp_path):
    """Store uses 16384-byte pages and little-endian float32 blobs."""
    store = VectorStore(tmp_path / "diary-vectors.db")
    vec = fake_vector("alpha")
    store.initialise(FINGERPRINT, fake_vector("probe"))
    store.add_vectors({"h1": vec})

    conn = sqlite3.connect(store.path)
    try:
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        raw = conn.execute("SELECT vector FROM vector WHERE text_hash = 'h1'").fetchone()[0]
    finally:
        conn.close()

    assert page_size == 16384
    assert len(raw) == DIMENSIONS * 4
    assert np.array_equal(np.frombuffer(raw, dtype="<f4"), vec)


def test_uninitialised_store_reads_and_remove_create_nothing(tmp_path):
    """Reading or removing on a missing vector file creates neither DB nor lock file."""
    store = VectorStore(tmp_path / "diary-vectors.db")
    assert store.fingerprint() is None
    assert store.revision() is None
    assert store.probe() is None
    assert store.content_keys() == {}
    assert store.vector_hashes() == set()
    store.remove(["missing"], ["keep"])
    assert not store.path.exists()
    assert not tmp_path.joinpath("diary-vectors.db.lock").exists()


def test_remove_handles_thousands_of_ids_and_keep_hashes(tmp_path):
    """Removing thousands of documents and keeping thousands of hashes avoids SQLite variable limits."""
    store = VectorStore(tmp_path / "diary-vectors.db")
    store.initialise(FINGERPRINT, fake_vector("probe"))

    vec = fake_vector("shared")
    total_docs = 1500
    store.add_vectors({f"h{i}": vec for i in range(total_docs + 1200)})
    store.publish([(f"d{i}", f"k{i}", [StoredChunk(0, 0, 5, f"h{i}")]) for i in range(total_docs)])

    drop_ids = [f"d{i}" for i in range(1200)]
    keep_hashes = [f"h{i}" for i in range(total_docs, total_docs + 1100)]
    store.remove(drop_ids, keep_hashes)

    assert len(store.content_keys()) == 300
    remaining_hashes = store.vector_hashes()
    # Remaining 300 published docs + 1100 explicitly kept hashes; the 100 unreferenced extras are pruned.
    assert len(remaining_hashes) == 1400
    assert "h0" not in remaining_hashes
    assert f"h{total_docs}" in remaining_hashes
    assert f"h{total_docs + 1150}" not in remaining_hashes


def test_load_rejects_inconsistent_chunks_or_missing_vectors(tmp_path):
    """load raises VectorStoreError if chunks reference missing vectors or documents."""
    store = VectorStore(tmp_path / "diary-vectors.db")
    store.initialise(FINGERPRINT, fake_vector("probe"))
    store.add_vectors({"h1": fake_vector("one")})
    store.publish([("d1", "k1", [StoredChunk(0, 0, 4, "h1")])])

    # Remove the vector behind the store's back to simulate corruption.
    conn = sqlite3.connect(store.path)
    try:
        with conn:
            conn.execute("DELETE FROM vector WHERE text_hash = 'h1'")
    finally:
        conn.close()

    with pytest.raises(VectorStoreError):
        store.load(FINGERPRINT)


def test_concurrent_threads_reading_and_writing_lose_nothing(tmp_path):
    """Multiple threads sharing one VectorStore path coordinate cleanly without losing data."""
    store = VectorStore(tmp_path / "diary-vectors.db")
    store.initialise(FINGERPRINT, fake_vector("probe"))

    def writer(prefix: str) -> None:
        for idx in range(20):
            h = f"{prefix}-{idx}"
            store.add_vectors({h: fake_vector(h)})
            store.publish([(h, "key", [StoredChunk(0, 0, 2, h)])])

    def reader() -> None:
        for _ in range(30):
            index = store.load(FINGERPRINT)
            assert set(index.doc_ids) == set(index.content_keys)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(writer, "t1"),
            pool.submit(writer, "t2"),
            pool.submit(reader),
        ]
        for future in futures:
            future.result(timeout=15)

    assert len(store.content_keys()) == 40


def test_batches_never_exceed_eight_chunks(tmp_path):
    """refresh_vectors never sends more than 8 chunks in a single embed_documents call."""
    conn, _ = make_diary(tmp_path / "diary.db")
    try:
        add_entry(conn, "2024-12-15", "user", " ".join(f"token{n}" for n in range(1500)))
        store = VectorStore(tmp_path / "diary-vectors.db")
        batch_sizes: list[int] = []

        class RecordingEmbedder(FakeEmbedder):
            def embed_documents(self, texts: list[str]) -> np.ndarray:
                batch_sizes.append(len(texts))
                return super().embed_documents(texts)

        refresh_vectors(conn, store, SETTINGS, RecordingEmbedder(), WordCounter())
        assert batch_sizes and max(batch_sizes) <= 8
    finally:
        conn.close()


def test_orphaned_vectors_from_crashed_deleted_entry_are_pruned(tmp_path):
    """Unpublished vectors left behind by an interrupted run are pruned if the entry is later deleted."""
    conn, _ = make_diary(tmp_path / "diary.db")
    try:
        store = VectorStore(tmp_path / "diary-vectors.db")
        refresh_vectors(conn, store, SETTINGS, FakeEmbedder(), WordCounter())
        baseline_vectors = len(store.vector_hashes())

        long_id = add_entry(conn, "2024-12-20", "user", " ".join(f"unique{n}" for n in range(1200)))
        with pytest.raises(EmbeddingBackendError):
            refresh_vectors(conn, store, SETTINGS, FakeEmbedder(fail_after=20), WordCounter())
        assert len(store.vector_hashes()) > baseline_vectors

        with conn:
            conn.execute("DELETE FROM raw_entry WHERE id = ?", (long_id,))

        report = refresh_vectors(conn, store, SETTINGS, FakeEmbedder(fail_after=0), WordCounter())
        assert report.chunks_embedded == 0
        assert len(store.vector_hashes()) == baseline_vectors
    finally:
        conn.close()


def test_blank_and_reused_entries_publish_without_embedding_server(tmp_path):
    """Blank entries and duplicate texts publish using stored vectors even when the server is off."""
    conn, _ = make_diary(tmp_path / "diary.db")
    try:
        store = VectorStore(tmp_path / "diary-vectors.db")
        refresh_vectors(conn, store, SETTINGS, FakeEmbedder(), WordCounter())

        blank_id = add_entry(conn, "2024-08-01", "user", "   \n\t ")
        dup_id = add_entry(conn, "2024-07-20", "assistant", "Baked rye bread with grandmother.")

        report = refresh_vectors(conn, store, SETTINGS, FakeEmbedder(fail_after=0), WordCounter())
        assert report.added == 2
        assert report.chunks_embedded == 0
        assert report.chunks_reused == 1
        keys = store.content_keys()
        assert blank_id in keys and dup_id in keys
    finally:
        conn.close()


def test_periodic_progress_logging_has_only_counts(tmp_path, monkeypatch):
    """Progress updates are logged roughly once a minute and contain no text, ids, or dates."""
    conn, _ = make_diary(tmp_path / "diary.db")
    try:
        add_entry(conn, "2024-12-25", "user", " ".join(f"item{n}" for n in range(600)))
        store = VectorStore(tmp_path / "diary-vectors.db")

        clock = {"now": 100.0}

        def fake_monotonic() -> float:
            clock["now"] += 35.0
            return clock["now"]

        monkeypatch.setattr("diary_search.updater.time.monotonic", fake_monotonic)

        lines: list[str] = []
        refresh_vectors(conn, store, SETTINGS, FakeEmbedder(), WordCounter(), log=lines.append)

        assert len(lines) >= 2
        for line in lines:
            for forbidden in ("ferry", "grandmother", "2024", "item0"):
                assert forbidden not in line
    finally:
        conn.close()
