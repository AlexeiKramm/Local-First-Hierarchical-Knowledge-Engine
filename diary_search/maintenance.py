"""
diary_search/maintenance.py
===========================
High-level helpers for updating, rebuilding, and counting search-by-meaning vectors.

The diary database is always opened read-only (``PRAGMA query_only = ON``).
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from diary_search.chunking import load_token_counter
from diary_search.client import HttpEmbedder
from diary_search.corpus import load_catalog
from diary_search.store import VectorStore, vectors_path_for
from diary_search.types import EmbeddingSettings, RefreshReport, SemanticSearchError, VectorStoreError
from diary_search.updater import refresh_vectors
from mcp_server.db import get_db_connection

logger = logging.getLogger(__name__)

RETRY_WAIT_SECONDS = 2.0


def _resolve_tokenizer_path(tokenizer_file: str, project_root: Path) -> Path:
    """Resolve ``tokenizer_file``, treating relative paths as relative to ``project_root``."""
    if not tokenizer_file.strip():
        raise SemanticSearchError("Tokenizer file is not configured")
    path = Path(tokenizer_file)
    return path if path.is_absolute() else project_root / path


def _open_diary_readonly(db_path: Path) -> sqlite3.Connection:
    """Open an existing diary database in read-only mode without creating it."""
    path = Path(db_path)
    if not path.is_file():
        raise VectorStoreError(f"diary database not found: {path}")
    conn = get_db_connection(path)
    try:
        # Not a "file:...?mode=ro" URI: those fail on Windows network paths.
        conn.execute("PRAGMA query_only = ON")
    except sqlite3.Error as exc:
        conn.close()
        raise VectorStoreError(f"cannot open diary database read-only: {type(exc).__name__}") from exc
    return conn


def _prepare_rebuild_store(staging_store: VectorStore, settings: EmbeddingSettings) -> None:
    """Keep an existing rebuild file only if it matches ``settings``; otherwise start fresh."""
    journal_path = Path(f"{staging_store.path}-journal")
    if not staging_store.path.exists() and not journal_path.exists():
        return

    try:
        stored_fp = staging_store.fingerprint()
    except VectorStoreError as exc:
        # Start over only if the file is damaged. If it is merely busy, another rebuild is at work in it.
        if type(exc.__cause__) is not sqlite3.DatabaseError:
            raise
        stored_fp = None

    if stored_fp is not None and stored_fp == settings.fingerprint():
        return

    try:
        with staging_store.locked(exclusive=True):
            staging_store.path.unlink(missing_ok=True)
            journal_path.unlink(missing_ok=True)
    except OSError as exc:
        raise VectorStoreError(f"cannot reset rebuild vector file: {type(exc).__name__}") from exc


def format_refresh_report(report: RefreshReport) -> str:
    """Format a ``RefreshReport`` as a single count-only summary line."""
    return (
        f"{report.added} added, {report.removed} removed, {report.refused} refused "
        f"({report.chunks_embedded} chunks embedded, {report.chunks_reused} reused)"
    )


def update_vectors(
    db_path: Path,
    settings: EmbeddingSettings,
    project_root: Path,
    log: Callable[[str], None] | None,
    rebuild: bool = False,
) -> RefreshReport:
    """Bring the vector store beside ``db_path`` up to date with the diary.

    Args:
        db_path: Path to the diary SQLite database.
        settings: Validated embedding settings with ``api_base`` set.
        project_root: Repository root used to resolve relative ``tokenizer_file`` paths.
        log: Optional callback receiving count-only progress lines.
        rebuild: If True, build a fresh vector file beside the current one (continuing a
            matching interrupted rebuild if present) and swap it in only when complete.

    Returns:
        ``RefreshReport`` summarising documents and chunks processed.

    Raises:
        ValueError: If ``settings.api_base`` is not set.
        SemanticSearchError: If the tokenizer, embedding server, or vector store fails.
    """
    if not settings.enabled:
        raise ValueError("embedding.api_base is not set")

    counter = load_token_counter(_resolve_tokenizer_path(settings.tokenizer_file, project_root))
    embedder = HttpEmbedder(
        settings,
        timeout_seconds=settings.ingest_timeout_seconds,
        retry_wait_seconds=RETRY_WAIT_SECONDS,
    )
    target_store = VectorStore(vectors_path_for(db_path))

    if not rebuild:
        with closing(_open_diary_readonly(db_path)) as conn:
            return refresh_vectors(conn, target_store, settings, embedder, counter, log=log)

    staging_store = VectorStore(target_store.path.with_name(f"{target_store.path.name}.rebuild"))
    _prepare_rebuild_store(staging_store, settings)
    with closing(_open_diary_readonly(db_path)) as conn:
        report = refresh_vectors(conn, staging_store, settings, embedder, counter, log=log)
    if report.refused:
        if log is not None:
            log(f"The server refused {report.refused} texts, so the rebuild is incomplete and the old vectors stay in use.")
    elif staging_store.path.exists():
        target_store.replace_with(staging_store)
    return report


def count_vectors(db_path: Path, settings: EmbeddingSettings) -> tuple[int, int]:
    """Count entries and summaries that have usable vectors for ``settings``.

    Reads only; creates neither the diary database nor the vector store.

    Args:
        db_path: Path to the diary SQLite database.
        settings: Embedding settings whose fingerprint must match the stored vectors.

    Returns:
        Tuple ``(with_usable_vectors, total)``.

    Raises:
        VectorStoreError: If the diary database does not exist or the vector store cannot be read.
    """
    with closing(_open_diary_readonly(db_path)) as conn:
        catalog = load_catalog(conn)

    total = len(catalog)
    store = VectorStore(vectors_path_for(db_path))
    stored_fp = store.fingerprint()
    if stored_fp is None or stored_fp != settings.fingerprint():
        return 0, total

    existing_keys = store.content_keys()
    with_vectors = sum(1 for item in catalog if existing_keys.get(item.id) == item.content_key)
    return with_vectors, total
