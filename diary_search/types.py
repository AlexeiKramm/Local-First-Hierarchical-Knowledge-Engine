"""
diary_search/types.py
=====================
Shared types of the search package.

Rule for the whole package: error messages and log lines never contain diary text, a query or a
server's reply, only types, counts and names of settings.

numpy is imported for type checking only. The word search and every older tool must keep working
on an installation that does not have numpy yet.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    import numpy as np

SUMMARY_LEVELS = ("day", "week", "month", "year")
LEVEL_FILTERS = ("raw", "summaries", *SUMMARY_LEVELS)
ROLE_FILTERS = ("both", "user", "assistant")
SEARCH_MODES = ("hybrid", "meaning")
DEFAULT_LIMIT = 10
VECTORS_FILE_NAME = "diary-vectors.db"  # beside the diary database
MAX_LIMIT = 100
SNIPPET_MAX_CHARS = 300

# Reciprocal rank fusion, with the values that were measured: 1 / (RRF_K + rank), over the best
# FUSION_DEPTH entries of each half (or `limit` entries, if that is more).
RRF_K = 60
FUSION_DEPTH = 50

# Raise this when make_chunks cuts the same text differently, so that old vectors are refused.
CHUNKER_VERSION = 1

SearchedBy = Literal["hybrid", "meaning", "words"]
MatchedBy = Literal["words", "meaning", "both"]


# ── Errors ───────────────────────────────────────────────────────────────────


class SemanticSearchError(Exception):
    """Base class. Every message is safe to show: it holds no diary text and no query."""


class EmbeddingBackendError(SemanticSearchError):
    """The embedding server could not be used, or its answer made no sense."""


class TextRefusedError(EmbeddingBackendError):
    """The server works, but refuses one particular text.

    Attributes:
        position: 0-based index of that text in the list passed to ``embed_documents``.
    """

    def __init__(self, message: str, position: int) -> None:
        """Store the message and the position."""
        super().__init__(message)
        self.position = position


class VectorSettingsMismatch(SemanticSearchError):
    """The stored vectors were made with another model or other settings."""


class VectorStoreError(SemanticSearchError):
    """The vector file could not be read or written, or another process holds it too long."""


class VectorStoreBusyError(VectorStoreError):
    """Another process or thread holds the vector file. The file itself is fine."""


# ── Settings ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class EmbeddingSettings:
    """Everything about the embedding model. The defaults are the measured winner.

    Attributes:
        api_base: Address that "/embeddings" is appended to. Empty means: no search by meaning.
        model: Model name as the server knows it.
        api_key: Sent as a Bearer token if not empty.
        model_sha256: Checksum of the model file, stored with the vectors.
        pooling: How the server turns token vectors into one, stored with the vectors.
        dimensions: Length of a vector.
        tokenizer_file: Hugging Face tokenizer.json of the model; only needed to make vectors.
            A relative path counts from the project root.
        document_template: Text with "{text}" where the chunk goes.
        query_template: Text with "{query}" where the query goes.
        chunk_tokens: Upper limit of a chunk, date header and special tokens included.
        overlap_tokens: Tokens repeated where a paragraph is too long and has to be cut.
        query_timeout_seconds: Longest wait for a query vector, loading the model included.
        ingest_timeout_seconds: Longest wait for one batch of chunks.
    """

    api_base: str = ""
    model: str = "Qwen3-Embedding-0.6B-Q8"
    api_key: str = field(default="", repr=False)
    model_sha256: str = "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
    pooling: str = "last"
    dimensions: int = 1024
    tokenizer_file: str = "data/models/qwen3-embedding-0.6b-tokenizer.json"
    document_template: str = "{text}"
    query_template: str = (
        "Instruct: Given a question about a personal diary, retrieve the diary entries that answer it\nQuery:{query}"
    )
    chunk_tokens: int = 512
    overlap_tokens: int = 61
    query_timeout_seconds: float = 60.0
    ingest_timeout_seconds: float = 600.0

    @property
    def enabled(self) -> bool:
        """True if a server is configured."""
        return bool(self.api_base)

    def fingerprint(self) -> dict[str, Any]:
        """Return the settings that decide what the stored vectors look like.

        Vectors may only be compared if these are equal. The query template is not among them:
        changing it does not make the stored vectors wrong.
        """
        return {
            "model": self.model,
            "model_sha256": self.model_sha256,
            "pooling": self.pooling,
            "dimensions": self.dimensions,
            "document_template": self.document_template,
            "chunking": "paragraph",
            "chunk_tokens": self.chunk_tokens,
            "overlap_tokens": self.overlap_tokens,
            "date_header": True,
            "chunker_version": CHUNKER_VERSION,
        }


# ── Diary content ────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class CatalogItem:
    """What a search has to know about one entry or summary before it reads any text.

    Attributes:
        id: raw_entry.id, or "<level>:<period_start>" for a summary. Same as content_fts.source_id.
        level: "raw", "day", "week", "month" or "year".
        role: "user" or "assistant" for raw entries, None for summaries.
        date: "2024-11-08", or "2024-11" and "2024" for month and year summaries.
        first_day: First day covered, always YYYY-MM-DD.
        last_day: Last day covered, always YYYY-MM-DD.
        content_key: Changes whenever the text changes. A raw entry's id is already a hash of its
            text, so it is the id itself; for a summary it is a hash.
    """

    id: str
    level: str
    role: str | None
    date: str
    first_day: str
    last_day: str
    content_key: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece of one text: ``text == date_header(date) + full_text[start:end]``."""

    index: int
    start: int
    end: int
    text: str

    @property
    def text_hash(self) -> str:
        """SHA-256 of the chunk text; equal texts share one vector."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def date_header(date: str) -> str:
    """Return the line that tells the model the date of a chunk."""
    return f"Date: {date}\n"


# ── Vectors ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """Where a chunk lies in its text, and which vector belongs to it. Holds no text."""

    index: int
    start: int
    end: int
    text_hash: str


@dataclass(frozen=True, slots=True)
class VectorIndex:
    """All vectors in memory. Row i of ``matrix`` belongs to doc_ids[i], starts[i] and ends[i].

    Attributes:
        content_keys: content_key by document id, for every finished document, including those
            without any chunk (blank texts).
    """

    doc_ids: list[str]
    starts: list[int]
    ends: list[int]
    matrix: np.ndarray
    content_keys: Mapping[str, str]


class TokenCounter(Protocol):
    """Counts tokens the way the embedding model does."""

    def count(self, text: str) -> int:
        """Return the number of tokens, special tokens included."""
        ...

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Return (start, end) character offsets of each token, special tokens excluded."""
        ...


class Embedder(Protocol):
    """Turns text into unit-length float32 vectors."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed chunk texts, applying the document template.

        Returns:
            Array (len(texts), dimensions), rows in input order.

        Raises:
            TextRefusedError: If the server refuses one of the texts.
            EmbeddingBackendError: If the server cannot be used.
        """
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one query, applying the query template. Returns shape (dimensions,)."""
        ...


@dataclass(frozen=True, slots=True)
class RefreshReport:
    """What one update of the vectors did, in documents (entries and summaries) and chunks.

    Attributes:
        total: Entries and summaries in the diary.
        removed: Documents whose vectors were dropped, because they are gone or were changed.
        added: Documents that got their vectors.
        refused: Documents skipped because the server refuses their text. Tried again next time.
        chunks_embedded: Chunks sent to the server.
        chunks_reused: Chunks whose vector was already stored.
    """

    total: int
    removed: int
    added: int
    refused: int
    chunks_embedded: int
    chunks_reused: int


# ── Searching ────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class SearchRequest:
    """One checked search. ``role`` applies to raw entries only, because summaries have none."""

    query: str
    date_from: str | None = None
    date_to: str | None = None
    level: str = "raw"
    role: str = "both"
    limit: int = DEFAULT_LIMIT
    mode: str = "hybrid"


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One entry or summary in the result list.

    Attributes:
        position: Character offset of the match in the full text: the start of the best chunk, or
            of the best word match if the entry was found by words only.
        length: Characters in the full text.
    """

    id: str
    level: str
    role: str | None
    date: str
    snippet: str
    matched_by: MatchedBy
    position: int
    length: int


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    """The hits, best first, and how they were found.

    Attributes:
        searched_by: "words" if no vectors could be used, otherwise the mode that was asked for.
        without_vectors: Entries and summaries that pass the filters but have no usable vectors,
            so that only the word half (if any) could find them.
    """

    hits: list[SearchHit]
    searched_by: SearchedBy
    without_vectors: int
