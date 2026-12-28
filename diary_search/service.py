"""
diary_search/service.py
=======================
Stateful coordinator for ``search_diary``: caches the catalog and vector index,
falls back cleanly to word search when vectors cannot be used, and formats the
tool response.

Does not import ``numpy`` at module import time so that word search and all
older tools keep working when ``numpy`` is not installed.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

from diary_search.corpus import load_catalog, passes_filters
from diary_search.hybrid import search as run_hybrid_search
from diary_search.opening import DEFAULT_WINDOW_CHARS
from diary_search.types import (
    MAX_LIMIT,
    CatalogItem,
    EmbeddingBackendError,
    EmbeddingSettings,
    SearchedBy,
    SearchOutcome,
    SearchRequest,
    VectorIndex,
    VectorSettingsMismatch,
    VectorStoreError,
)

if TYPE_CHECKING:
    from diary_search.client import HttpEmbedder
    from diary_search.store import VectorStore

logger = logging.getLogger(__name__)


class SearchService:
    """Runs hybrid or meaning searches with caching and automatic word fallback."""

    def __init__(
        self,
        vectors_path: Path,
        settings: EmbeddingSettings,
        problem: str | None = None,
    ) -> None:
        """Initialise the service without touching disk or network.

        Args:
            vectors_path: Path to ``diary-vectors.db``.
            settings: Loaded embedding settings.
            problem: Why settings could not be read, if any; forces word-only fallback.
        """
        self._vectors_path = Path(vectors_path)
        self._settings = settings
        self._problem = problem
        self._store: VectorStore | None = None
        self._embedder: HttpEmbedder | None = None
        self._catalog_cache: tuple[tuple[int, int, int], list[CatalogItem]] | None = None
        self._index_cache: tuple[str, VectorIndex, frozenset[str]] | None = None

    def search(self, conn: sqlite3.Connection, request: SearchRequest) -> dict[str, Any]:
        """Execute a validated search request and return the response dictionary.

        Args:
            conn: Open diary database connection.
            request: Validated ``SearchRequest``.

        Returns:
            Dictionary with ``query``, ``mode``, ``searched_by``, optional ``warning`` and
            ``note``, and ``results``.

        Raises:
            sqlite3.Error: If the diary database cannot be read.
        """
        catalog = self._get_catalog(conn)
        allowed = [
            item
            for item in catalog
            if passes_filters(item, request.date_from, request.date_to, request.level, request.role)
        ]

        index: VectorIndex | None = None
        query_vector: Any = None
        fallback_reason: str | None = None

        if self._problem is not None:
            fallback_reason = self._problem
        elif not self._settings.enabled:
            fallback_reason = "embedding server is not configured"
        else:
            index, indexed_docs, fallback_reason = self._load_index()
            if fallback_reason is None and index is not None:
                if not allowed:
                    requested: SearchedBy = "meaning" if request.mode == "meaning" else "hybrid"
                    outcome = SearchOutcome([], requested, 0)
                    return self._format_response(request, outcome, warning=None)

                valid_ids = {
                    item.id for item in allowed if index.content_keys.get(item.id) == item.content_key
                }
                if not valid_ids or valid_ids.isdisjoint(indexed_docs):
                    # Avoid calling the embedding server when there are no vectors to compare against.
                    fallback_reason = (
                        "no vectors have been built yet"
                        if not indexed_docs
                        else "no vectors exist for the matching entries yet"
                    )
                else:
                    query_vector, fallback_reason = self._embed_query(request.query)

        warning: str | None
        if fallback_reason is not None:
            outcome = run_hybrid_search(conn, catalog, None, None, request)
            warning = _fallback_warning(request.mode, fallback_reason)
        else:
            outcome = run_hybrid_search(conn, catalog, index, query_vector, request)
            warning = _missing_vectors_warning(request.mode, outcome.without_vectors)

        return self._format_response(request, outcome, warning=warning)

    def _get_catalog(self, conn: sqlite3.Connection) -> list[CatalogItem]:
        """Return the cached catalog, reloading when the database changes."""
        key = (id(conn), conn.execute("PRAGMA data_version").fetchone()[0], conn.total_changes)
        if self._catalog_cache is None or self._catalog_cache[0] != key:
            self._catalog_cache = (key, load_catalog(conn))
        return self._catalog_cache[1]

    def _load_index(self) -> tuple[VectorIndex | None, frozenset[str], str | None]:
        """Load or reuse the cached vector index, returning ``(index, doc_ids, error_reason)``."""
        try:
            import numpy as _np  # noqa: F401

            from diary_search.store import VectorStore
        except ImportError:
            return None, frozenset(), "numpy is not installed"

        if self._store is None:
            self._store = VectorStore(self._vectors_path)

        try:
            revision = self._store.revision()
            if revision is None:
                self._index_cache = None
                return None, frozenset(), "no vectors have been built yet"

            if self._index_cache is not None and self._index_cache[0] == revision:
                return self._index_cache[1], self._index_cache[2], None

            index = self._store.load(self._settings.fingerprint())
            indexed_docs = frozenset(index.doc_ids)
            self._index_cache = (revision, index, indexed_docs)
            if not indexed_docs:
                return None, frozenset(), "no vectors have been built yet"
            return index, indexed_docs, None
        except (VectorSettingsMismatch, VectorStoreError) as exc:
            logger.warning("Vector index unavailable: %s", exc)
            return None, frozenset(), str(exc)

    def _embed_query(self, query: str) -> tuple[Any, str | None]:
        """Embed ``query`` via ``HttpEmbedder``, returning ``(vector, error_reason)``."""
        try:
            from diary_search.client import HttpEmbedder
        except ImportError:
            return None, "numpy is not installed"

        if self._embedder is None:
            try:
                self._embedder = HttpEmbedder(
                    self._settings,
                    timeout_seconds=self._settings.query_timeout_seconds,
                    retries=1,
                    retry_wait_seconds=0.2,
                )
            except ValueError as exc:
                return None, str(exc)

        try:
            return self._embedder.embed_query(query), None
        except EmbeddingBackendError as exc:
            logger.warning("Embedding server failed for query: %s", exc)
            return None, str(exc)

    def _format_response(
        self,
        request: SearchRequest,
        outcome: SearchOutcome,
        *,
        warning: str | None,
    ) -> dict[str, Any]:
        """Build the JSON-ready response dictionary for ``search_diary``."""
        results: list[dict[str, Any]] = []
        for hit in outcome.hits:
            item_id = f"{hit.id}@{hit.position}" if hit.length > DEFAULT_WINDOW_CHARS else hit.id
            row: dict[str, Any] = {"id": item_id, "level": hit.level}
            if hit.level == "raw":
                row["role"] = hit.role
            row["date"] = hit.date
            row["matched_by"] = hit.matched_by
            row["snippet"] = hit.snippet
            results.append(row)

        response: dict[str, Any] = {
            "query": request.query,
            "mode": request.mode,
            "searched_by": outcome.searched_by,
        }
        if warning:
            response["warning"] = warning
        note = _result_note(request, len(results))
        if note:
            response["note"] = note
        response["results"] = results
        return response


def _fallback_warning(mode: str, reason: str) -> str:
    """Explain in plain English why the search fell back to words only."""
    detail = reason.rstrip(".")
    if mode == "meaning":
        return (
            f"Meaning search could not run ({detail}), so this searched words only. "
            "Entries phrased differently are missing."
        )
    return f"Searched words only ({detail}), so entries phrased differently are missing."


def _missing_vectors_warning(mode: str, count: int) -> str | None:
    """Warn when some filtered entries have no up-to-date vectors."""
    if count <= 0:
        return None
    noun = "entry has" if count == 1 else "entries have"
    if mode == "meaning":
        return f"{count} {noun} no up-to-date vectors yet and cannot be found in meaning mode."
    return f"{count} {noun} no up-to-date vectors yet and can only be found by words here."


def _result_note(request: SearchRequest, count: int) -> str | None:
    """Build a short note when the result list is empty or hit the limit."""
    if count == 0:
        suggestions: list[str] = []
        if request.date_from or request.date_to:
            suggestions.append("drop or widen date_from/date_to")
        if request.mode == "hybrid":
            suggestions.append("try mode='meaning' or other words")
        else:
            suggestions.append("try other words or mode='hybrid'")
        if request.level == "raw":
            suggestions.append("try level='summaries'")
        else:
            suggestions.append("try level='raw'")
        suggestions.append("or use search_full_text for exact words")
        return "No matches found. Next: " + "; ".join(suggestions) + "."

    if count >= request.limit:
        return (
            f"Showing the {count} best matches, not every match. "
            f"Raise limit (up to {MAX_LIMIT}), try other words, or count every mention with search_full_text."
        )
    return None
