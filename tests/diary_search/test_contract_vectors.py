"""The vector file and its updates: resuming, edits, removals, mixed settings, two processes at once."""

from __future__ import annotations

import multiprocessing
import os
import signal
import sqlite3
import time
from dataclasses import replace

import numpy as np
import pytest

from diary_core.schema import SummaryUnit
from diary_search.store import VectorStore, vectors_path_for
from diary_search.types import EmbeddingBackendError, StoredChunk, VectorSettingsMismatch, VectorStoreError
from diary_search.updater import refresh_vectors
from mcp_server.db import upsert_summary
from tests.support.search_fakes import (
    RAW,
    SETTINGS,
    SUMMARIES,
    FakeEmbedder,
    WordCounter,
    add_entry,
    fake_vector,
    make_diary,
)

TOTAL = len(RAW) + len(SUMMARIES)
FINGERPRINT = SETTINGS.fingerprint()


@pytest.fixture
def diary(tmp_path):
    conn, ids = make_diary(tmp_path / "diary.db")
    yield conn, ids
    conn.close()


@pytest.fixture
def store(tmp_path):
    return VectorStore(tmp_path / "diary-vectors.db")


def refresh(diary, store, embedder=None, settings=SETTINGS):
    embedder = embedder or FakeEmbedder()
    return refresh_vectors(diary[0], store, settings, embedder, WordCounter())


def finished(store) -> set[str]:
    return set(store.load(FINGERPRINT).content_keys)


def rows(store, table: str) -> int:
    conn = sqlite3.connect(store.path)
    try:
        return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


# ── Store ────────────────────────────────────────────────────────────────────

def test_the_file_lies_beside_the_real_database_even_behind_a_link(tmp_path):
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "diary.db").touch()
    (tmp_path / "diary.db").symlink_to(tmp_path / "private" / "diary.db")
    assert vectors_path_for(tmp_path / "diary.db") == tmp_path / "private" / "diary-vectors.db"


def test_reading_a_missing_file_creates_nothing(store):
    assert store.load(FINGERPRINT).doc_ids == [] and store.revision() is None and store.fingerprint() is None
    assert not store.path.exists()


def test_what_was_published_is_loaded_in_chunk_order(store):
    store.initialise(FINGERPRINT, fake_vector("probe"))
    store.add_vectors({"h1": fake_vector("one"), "h2": fake_vector("two")})
    before = store.revision()
    store.publish([("b", "key-b", [StoredChunk(0, 0, 5, "h2"), StoredChunk(1, 5, 9, "h1")]),
                   ("a", "key-a", [StoredChunk(0, 0, 3, "h1")])])
    store.publish([("blank", "key-c", [])])
    assert store.revision() != before
    index = store.load(FINGERPRINT)
    found = {(d, s, e): v for d, s, e, v in zip(index.doc_ids, index.starts, index.ends, index.matrix)}
    assert set(found) == {("a", 0, 3), ("b", 0, 5), ("b", 5, 9)}
    assert np.array_equal(found[("b", 0, 5)], fake_vector("two"))
    assert index.matrix.dtype == np.float32
    assert dict(index.content_keys) == {"a": "key-a", "b": "key-b", "blank": "key-c"}
    assert [e for d, e in zip(index.doc_ids, index.ends) if d == "b"] == [5, 9]


def test_a_document_without_all_its_vectors_cannot_be_published(store):
    store.initialise(FINGERPRINT, fake_vector("probe"))
    with pytest.raises(VectorStoreError):
        store.publish([("blank", "key", []), ("a", "key", [StoredChunk(0, 0, 3, "unknown")])])
    assert finished(store) == set()


@pytest.mark.parametrize("change", [
    {"model": "other"}, {"model_sha256": "1" * 64}, {"dimensions": 64}, {"chunk_tokens": 41}, {"overlap_tokens": 6},
    {"pooling": "mean"}, {"document_template": "x{text}"},
])
def test_other_settings_are_refused_everywhere(store, change):
    store.initialise(FINGERPRINT, fake_vector("probe"))
    other = replace(SETTINGS, **change).fingerprint()
    with pytest.raises(VectorSettingsMismatch) as caught:
        store.load(other)
    assert next(iter(change)) in str(caught.value)
    with pytest.raises(VectorSettingsMismatch):
        store.initialise(other, fake_vector("probe"))
    store.initialise(FINGERPRINT, fake_vector("probe"))  # the same settings are fine


def test_a_damaged_file_is_a_store_error(store):
    store.path.write_bytes(b"this is not a database" * 100)
    with pytest.raises(VectorStoreError):
        store.load(FINGERPRINT)


# ── Two processes ────────────────────────────────────────────────────────────

fork = multiprocessing.get_context("spawn")


def _hold(path, exclusive, ready, release):
    with VectorStore(path).locked(exclusive=exclusive):
        ready.set()
        release.wait(20)


def _write_many(path, name, count):
    store = VectorStore(path)
    for n in range(count):
        store.add_vectors({f"{name}{n}": fake_vector(f"{name}{n}")})
        store.publish([(f"{name}{n}", "key", [StoredChunk(0, 0, 1, f"{name}{n}")])])


def _die_while_writing(path, ready):
    with VectorStore(path).locked(exclusive=True):
        conn = sqlite3.connect(f"{path.as_uri()}?nolock=1", uri=True)
        conn.execute("PRAGMA cache_size = 1")
        conn.execute("BEGIN")
        conn.execute("DELETE FROM document")
        conn.executemany("INSERT INTO vector VALUES (?, ?)", [(f"x{n}", b"0" * 5000) for n in range(200)])
        ready.set()
        time.sleep(60)


@pytest.fixture
def holder(store):
    """Return a function that lets another process hold the lock."""
    running = []

    def start(exclusive: bool) -> None:
        ready, release = fork.Event(), fork.Event()
        process = fork.Process(target=_hold, args=(store.path, exclusive, ready, release))
        process.start()
        assert ready.wait(20)
        running.append((process, release))

    store.initialise(FINGERPRINT, fake_vector("probe"))
    yield start
    for process, release in running:
        release.set()
        process.join(10)


def test_a_writer_keeps_everyone_out_and_the_wait_is_limited(store, holder):
    holder(exclusive=True)
    impatient = VectorStore(store.path, lock_timeout_seconds=0.3)
    for action in (lambda: impatient.load(FINGERPRINT), lambda: impatient.add_vectors({"h": fake_vector("h")})):
        started = time.monotonic()
        with pytest.raises(VectorStoreError, match="another process"):
            action()
        assert time.monotonic() - started < 3


def test_readers_do_not_keep_each_other_out(store, holder):
    holder(exclusive=False)
    impatient = VectorStore(store.path, lock_timeout_seconds=0.3)
    assert impatient.load(FINGERPRINT).doc_ids == []
    with pytest.raises(VectorStoreError):
        impatient.add_vectors({"h": fake_vector("h")})


def test_two_writers_and_a_reader_lose_nothing(store):
    store.initialise(FINGERPRINT, fake_vector("probe"))
    writers = [fork.Process(target=_write_many, args=(store.path, name, 25)) for name in "ab"]
    for process in writers:
        process.start()
    while any(process.is_alive() for process in writers):
        index = store.load(FINGERPRINT)  # never half a document
        assert set(index.doc_ids) == set(index.content_keys)
    assert [process.exitcode for process in writers] == [0, 0]
    assert finished(store) == {f"{name}{n}" for name in "ab" for n in range(25)}


def test_a_writer_killed_half_way_changes_nothing_and_leaves_no_lock(diary, store):
    refresh(diary, store)
    before, vectors = store.load(FINGERPRINT), rows(store, "vector")
    ready = fork.Event()
    process = fork.Process(target=_die_while_writing, args=(store.path, ready))
    process.start()
    assert ready.wait(20)
    os.kill(process.pid, signal.SIGKILL)
    process.join(10)
    after = VectorStore(store.path, lock_timeout_seconds=2).load(FINGERPRINT)
    assert after.doc_ids == before.doc_ids and np.array_equal(after.matrix, before.matrix)
    assert rows(store, "vector") == vectors


# ── Updating ─────────────────────────────────────────────────────────────────

def test_everything_is_embedded_once(diary, store):
    embedder = FakeEmbedder()
    report = refresh(diary, store, embedder)
    assert (report.total, report.added, report.removed, report.refused) == (TOTAL, TOTAL, 0, 0)
    assert report.chunks_embedded > TOTAL  # the long entries have several chunks
    assert finished(store) == set(diary[1].values()) | {f"{level}:{start}" for level, start, *_ in SUMMARIES}

    again = FakeEmbedder(fail_after=0)  # nothing may be sent, so a server that is off does not matter
    report = refresh(diary, store, again)
    assert (report.added, report.chunks_embedded) == (0, 0)


def test_the_date_is_part_of_what_is_embedded(diary, store):
    embedder = FakeEmbedder()
    refresh(diary, store, embedder)
    assert "Date: 2024-07-20\nBaked rye bread with grandmother." in embedder.sent
    assert "Date: 2024-05\nA windy month with a ferry." in embedder.sent


def test_an_interrupted_update_continues_where_it_stopped(diary, store):
    whole = FakeEmbedder()
    refresh(diary, VectorStore(store.path.with_name("other.db")), whole)
    first = FakeEmbedder(fail_after=len(whole.sent) // 2)
    with pytest.raises(EmbeddingBackendError):
        refresh(diary, store, first)
    assert first.sent and finished(store) != set()
    second = FakeEmbedder()
    refresh(diary, store, second)
    assert len(finished(store)) == TOTAL
    sent = [text for text in second.sent if text in first.sent and text.startswith("Date:")]
    assert sent == []


def test_a_long_entry_is_not_started_over(diary, store):
    conn, _ = diary
    add_entry(conn, "2024-12-01", "user", " ".join(f"word{n}" for n in range(4000)))
    first = FakeEmbedder(fail_after=60)
    with pytest.raises(EmbeddingBackendError):
        refresh(diary, store, first)
    second = FakeEmbedder()
    refresh(diary, store, second)
    diary_texts = {text for text in first.sent if text.startswith("Date:")}
    assert len(diary_texts) >= 30 and not diary_texts & set(second.sent)


def test_newest_entries_come_first(diary, store):
    first = FakeEmbedder(fail_after=20)
    with pytest.raises(EmbeddingBackendError):
        refresh(diary, store, first)
    assert diary[1]["old"] not in finished(store)


def test_edited_and_removed_texts_lose_their_vectors_even_if_the_server_is_off(diary, store):
    conn, ids = diary
    refresh(diary, store)
    vectors = rows(store, "vector")
    with conn:
        conn.execute("DELETE FROM raw_entry WHERE id = ?", (ids["bread"],))
    upsert_summary(conn, SummaryUnit("day", "2024-05-01", "2024-05-01", summary="A day about a zeppelin."))
    with pytest.raises(EmbeddingBackendError):
        refresh(diary, store, FakeEmbedder(fail_after=0))
    assert ids["bread"] not in finished(store) and "day:2024-05-01" not in finished(store)
    assert rows(store, "vector") == vectors - 2

    embedder = FakeEmbedder()
    report = refresh(diary, store, embedder)
    assert [text for text in embedder.sent if text.startswith("Date:")] == ["Date: 2024-05-01\nA day about a zeppelin."]
    assert report.added == 1 and len(finished(store)) == TOTAL - 1


def test_an_edited_entry_is_embedded_again_and_shared_text_only_once(diary, store):
    conn, ids = diary
    refresh(diary, store)
    with conn:
        conn.execute("DELETE FROM raw_entry WHERE id = ?", (ids["bread"],))
    edited = add_entry(conn, "2024-07-20", "user", "Baked rye bread and a cake with grandmother.")
    copy = add_entry(conn, "2024-07-20", "assistant", "Baked rye bread and a cake with grandmother.")
    embedder = FakeEmbedder()
    report = refresh(diary, store, embedder)
    assert len([text for text in embedder.sent if text.startswith("Date:")]) == 1
    assert report.removed == 1 and report.added == 2
    assert {edited, copy} <= finished(store) and ids["bread"] not in finished(store)


def test_blank_entries_are_finished_without_a_request(diary, store):
    blank = add_entry(diary[0], "2024-08-01", "user", "  \n ")
    refresh(diary, store)
    assert blank in finished(store) and blank not in store.load(FINGERPRINT).doc_ids


def test_a_refused_text_does_not_stop_the_others(diary, store):
    report = refresh(diary, store, FakeEmbedder(refuse="grandmother"))
    assert report.refused == 1 and report.added == TOTAL - 1
    assert diary[1]["bread"] not in finished(store)
    assert refresh(diary, store).added == 1


def test_a_server_that_refuses_everything_is_given_up_soon(diary, store):
    for n in range(30):
        add_entry(diary[0], "2024-09-01", "user", f"entry number {n}", time=f"11:00:{n:02d}")
    calls = []

    class Refusing(FakeEmbedder):
        def embed_documents(self, texts):
            calls.append(len(texts))
            if any(text.startswith("Date:") for text in texts):
                self.refuse = "Date:"
            return super().embed_documents(texts)

    with pytest.raises(EmbeddingBackendError):
        refresh(diary, store, Refusing())
    assert len(calls) < 15


def test_other_settings_or_another_model_behind_the_same_name_are_refused(diary, store):
    refresh(diary, store)
    before = store.revision()
    with pytest.raises(VectorSettingsMismatch):
        refresh(diary, store, settings=replace(SETTINGS, chunk_tokens=30))
    add_entry(diary[0], "2024-08-02", "user", "Something new.")
    with pytest.raises(VectorSettingsMismatch, match="fake"):
        refresh(diary, store, FakeEmbedder(twist=3.0))
    assert len(finished(store)) == TOTAL and store.revision() == before


def test_no_text_is_stored_and_the_diary_is_not_written(diary, store):
    changes = diary[0].total_changes
    refresh(diary, store)
    assert diary[0].total_changes == changes
    raw = store.path.read_bytes()
    assert b"grandmother" not in raw and b"ferry" not in raw


def test_progress_is_reported_without_text(diary, store):
    lines: list[str] = []
    refresh_vectors(diary[0], store, SETTINGS, FakeEmbedder(), WordCounter(), log=lines.append)
    assert lines and not any(word in line for line in lines for word in ("ferry", "grandmother", "2024"))
