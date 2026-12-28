"""
diary_search/updater.py
=======================
Brings the vector file up to date with the diary database.

Reads entry text one document at a time, embeds in small batches, persists vectors after
every request, and publishes each document as soon as all its vectors are stored.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable

import numpy as np

from diary_search.chunking import make_chunks
from diary_search.corpus import load_catalog, load_text
from diary_search.store import VectorStore
from diary_search.types import (
    CatalogItem,
    Chunk,
    Embedder,
    EmbeddingBackendError,
    EmbeddingSettings,
    RefreshReport,
    StoredChunk,
    TextRefusedError,
    TokenCounter,
    VectorSettingsMismatch,
    VectorStoreError,
    date_header,
)

logger = logging.getLogger(__name__)

_EMBED_BATCH_SIZE = 8
_MAX_CONSECUTIVE_REFUSALS = 5
_PROGRESS_INTERVAL_SECONDS = 60.0
_PROBE_MIN_COSINE = 0.99
_PROBE_TEXT = "The morning train arrived at the quiet station on time."


def _emit(log: Callable[[str], None] | None, message: str) -> None:
    """Send a count-only progress line to ``log`` and the module logger."""
    logger.info("%s", message)
    if log is not None:
        log(message)


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Return cosine similarity between two 1D vectors, or 0.0 if either has zero norm."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b)) / (norm_a * norm_b)


def _verify_probe(
    store: VectorStore,
    settings: EmbeddingSettings,
    fingerprint: dict[str, object],
    stored_fp: dict[str, object] | None,
    embedder: Embedder,
) -> None:
    """Embed the fixed probe sentence and initialise or verify the store's model."""
    probe_matrix = embedder.embed_documents([_PROBE_TEXT])
    probe_vec = np.asarray(probe_matrix[0], dtype=np.float32)
    if probe_vec.shape != (settings.dimensions,):
        raise EmbeddingBackendError(
            f"embedding server returned shape {probe_vec.shape}, expected ({settings.dimensions},)"
        )

    if stored_fp is None:
        store.initialise(fingerprint, probe_vec)
        return

    stored_probe = store.probe()
    if stored_probe is None:
        raise VectorStoreError("vector store is missing its model probe")
    cosine = _cosine_similarity(stored_probe, probe_vec)
    if cosine < _PROBE_MIN_COSINE:
        raise VectorSettingsMismatch(
            f"embedding model {settings.model!r} produced incompatible vectors (probe cosine {cosine:.3f})"
        )


def refresh_vectors(
    conn: sqlite3.Connection,
    store: VectorStore,
    settings: EmbeddingSettings,
    embedder: Embedder,
    counter: TokenCounter,
    log: Callable[[str], None] | None = None,
) -> RefreshReport:
    """Bring ``store`` up to date with every entry and summary in ``conn``.

    Args:
        conn: Open diary database (read-only access).
        store: Vector store to update.
        settings: Embedding and chunking settings.
        embedder: Embedding client.
        counter: Token counter matching ``embedder``.
        log: Optional callback receiving count-only progress lines.

    Returns:
        ``RefreshReport`` summarising documents and chunks processed.

    Raises:
        VectorSettingsMismatch: If the store's fingerprint or probe does not match ``settings``.
        EmbeddingBackendError: If the server fails or refuses 5 consecutive requests.
        VectorStoreError: If the vector store cannot be read or written.
    """
    fingerprint = settings.fingerprint()
    stored_fp = store.fingerprint()
    if stored_fp is not None and stored_fp != fingerprint:
        diff = sorted(key for key in set(stored_fp) | set(fingerprint) if stored_fp.get(key) != fingerprint.get(key))
        raise VectorSettingsMismatch(f"stored vectors do not match current settings ({', '.join(diff)})")

    catalog = load_catalog(conn)
    catalog_by_id = {item.id: item for item in catalog}
    existing_keys = store.content_keys() if stored_fp is not None else {}

    if existing_keys and not catalog:
        # An interrupted ingest can leave an empty database behind. Embedding years of entries again takes hours.
        raise VectorStoreError("the diary is empty although vectors exist, so they were left alone")

    removed_ids = [
        doc_id
        for doc_id, content_key in existing_keys.items()
        if doc_id not in catalog_by_id or catalog_by_id[doc_id].content_key != content_key
    ]
    missing_items = [item for item in catalog if existing_keys.get(item.id) != item.content_key]
    missing_items.sort(key=lambda item: item.last_day, reverse=True)

    # Chunk one document at a time and retain only offsets and hashes, never text.
    pending: list[tuple[CatalogItem, list[StoredChunk]]] = []
    needed_hashes: set[str] = set()
    for item in missing_items:
        text = load_text(conn, item.id)
        if text is None:
            continue
        chunks = make_chunks(item.date, text, settings.chunk_tokens, settings.overlap_tokens, counter)
        stored_chunks = [StoredChunk(c.index, c.start, c.end, c.text_hash) for c in chunks]
        pending.append((item, stored_chunks))
        for sc in stored_chunks:
            needed_hashes.add(sc.text_hash)

    # Drop removed/edited documents and orphan vectors even if the embedding server is unreachable,
    # while keeping vectors that belong to pending (e.g. previously interrupted) documents.
    if stored_fp is not None:
        store.remove(removed_ids, needed_hashes)

    known_hashes = store.vector_hashes() if stored_fp is not None else set()
    ready_docs: list[tuple[CatalogItem, list[StoredChunk]]] = []
    to_embed_docs: list[tuple[CatalogItem, list[StoredChunk]]] = []
    for item, stored_chunks in pending:
        if all(sc.text_hash in known_hashes for sc in stored_chunks):
            ready_docs.append((item, stored_chunks))
        else:
            to_embed_docs.append((item, stored_chunks))

    unique_missing = len(needed_hashes - known_hashes)
    added = 0
    refused = 0
    chunks_embedded = 0
    chunks_reused = 0

    if unique_missing == 0:
        if ready_docs and stored_fp is not None:
            store.publish([(item.id, item.content_key, chunks) for item, chunks in ready_docs])
            added += len(ready_docs)
            chunks_reused += sum(len(chunks) for _, chunks in ready_docs)
        return RefreshReport(
            total=len(catalog),
            removed=len(removed_ids),
            added=added,
            refused=0,
            chunks_embedded=0,
            chunks_reused=chunks_reused,
        )

    _emit(log, f"Embedding {unique_missing} chunks across {len(to_embed_docs)} documents. "
               "It is safe to interrupt; the next run continues.")
    _verify_probe(store, settings, fingerprint, stored_fp, embedder)
    stored_fp = fingerprint

    if ready_docs:
        store.publish([(item.id, item.content_key, chunks) for item, chunks in ready_docs])
        added += len(ready_docs)
        chunks_reused += sum(len(chunks) for _, chunks in ready_docs)

    consecutive_refusals = 0
    last_log_time = time.monotonic()

    for item, stored_chunks in to_embed_docs:
        if all(sc.text_hash in known_hashes for sc in stored_chunks):
            store.publish([(item.id, item.content_key, stored_chunks)])
            added += 1
            chunks_reused += len(stored_chunks)
            continue

        text = load_text(conn, item.id)
        if text is None:
            continue
        header = date_header(item.date)

        doc_skipped = False
        doc_reused = 0
        chunk_pos = 0

        while chunk_pos < len(stored_chunks):
            batch: list[tuple[str, str]] = []
            while chunk_pos < len(stored_chunks) and len(batch) < _EMBED_BATCH_SIZE:
                sc = stored_chunks[chunk_pos]
                chunk_pos += 1
                if sc.text_hash in known_hashes:
                    doc_reused += 1
                    continue
                chunk = Chunk(sc.index, sc.start, sc.end, header + text[sc.start : sc.end])
                if chunk.text_hash != sc.text_hash:
                    # Another program changed the summary meanwhile. The next run sees its new text.
                    doc_skipped = True
                    break
                batch.append((sc.text_hash, chunk.text))

            if doc_skipped or not batch:
                break

            try:
                vectors = embedder.embed_documents([chunk_text for _, chunk_text in batch])
            except TextRefusedError:
                consecutive_refusals += 1
                refused += 1
                doc_skipped = True
                if consecutive_refusals >= _MAX_CONSECUTIVE_REFUSALS:
                    raise EmbeddingBackendError(
                        f"embedding server refused {_MAX_CONSECUTIVE_REFUSALS} consecutive requests"
                    ) from None
                break

            consecutive_refusals = 0
            new_vectors = {text_hash: vectors[i] for i, (text_hash, _) in enumerate(batch)}
            store.add_vectors(new_vectors)
            known_hashes.update(new_vectors)
            chunks_embedded += len(batch)

            now = time.monotonic()
            if now - last_log_time >= _PROGRESS_INTERVAL_SECONDS:
                _emit(
                    log,
                    f"Embedded {chunks_embedded} chunks ({added} documents published, {refused} refused).",
                )
                last_log_time = now

        if not doc_skipped:
            store.publish([(item.id, item.content_key, stored_chunks)])
            added += 1
            chunks_reused += doc_reused

    return RefreshReport(
        total=len(catalog),
        removed=len(removed_ids),
        added=added,
        refused=refused,
        chunks_embedded=chunks_embedded,
        chunks_reused=chunks_reused,
    )
