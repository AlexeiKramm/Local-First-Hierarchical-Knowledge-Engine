"""
diary_search/chunking.py
========================
Cuts texts into chunks for the embedding model: neighbouring paragraphs are packed together up to
the token limit, and only a paragraph that is too long by itself is split.

Stored vectors are found again by the hash of their chunk text. If a change here makes the same
text come out in other pieces, raise ``CHUNKER_VERSION`` in types.py.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from diary_search.types import Chunk, SemanticSearchError, TokenCounter, date_header

_PARAGRAPH_SEP_RE = re.compile(r"\r?\n[ \t]*\r?\n+")


class TokenizerCounter:
    """Counts tokens using a Hugging Face tokenizer (``tokenizers`` 0.x; 1.x reports no offsets)."""

    def __init__(self, tokenizer: Any) -> None:
        """Wrap a loaded tokenizer.

        Args:
            tokenizer: Loaded ``tokenizers.Tokenizer`` instance.
        """
        # Never truncate or pad silently when counting tokens for limit checks.
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self._tokenizer = tokenizer

    def count(self, text: str) -> int:
        """Return the number of tokens the embedding server sees, special tokens included."""
        return len(self._tokenizer.encode(text, add_special_tokens=True).ids)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Return the (start, end) character offsets of each token, special tokens excluded."""
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        return [(int(start), int(end)) for start, end in encoding.offsets]


def load_token_counter(tokenizer_file: Path) -> TokenCounter:
    """Load a ``TokenCounter`` from a Hugging Face ``tokenizer.json`` file.

    ``tokenizers`` is imported lazily here so word search and tests can run without it.

    Args:
        tokenizer_file: Path to the model's ``tokenizer.json`` file.

    Returns:
        A ``TokenizerCounter`` matching the embedding model.

    Raises:
        SemanticSearchError: If the ``tokenizers`` package or the file is missing or unreadable.
    """
    try:
        from tokenizers import Tokenizer  # type: ignore[import-untyped]
    except ImportError:
        raise SemanticSearchError("The 'tokenizers' package is not installed") from None

    path = Path(tokenizer_file)
    if not path.is_file():
        raise SemanticSearchError(f"Tokenizer file not found: {path}")

    try:
        return TokenizerCounter(Tokenizer.from_file(str(path)))
    except Exception:  # noqa: BLE001 - tokenizers' Rust binding raises plain Exception on invalid files
        raise SemanticSearchError(f"Could not load tokenizer file: {path}") from None


def make_chunks(
    date: str,
    text: str,
    chunk_tokens: int,
    overlap_tokens: int,
    counter: TokenCounter,
) -> list[Chunk]:
    """Split a diary text into paragraph-packed chunks within ``chunk_tokens``.

    Args:
        date: Entry or summary date used for the leading date header.
        text: Full text to split.
        chunk_tokens: Maximum tokens per chunk, date header and special tokens included.
        overlap_tokens: Tokens repeated when an oversized paragraph must be split.
        counter: Token counter matching the embedding model.

    Returns:
        Ordered list of non-blank chunks covering every non-whitespace character.

    Raises:
        ValueError: If token limits are invalid or too small to fit any text alongside the
            date header and special tokens.
    """
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens must be non-negative")
    if overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than chunk_tokens")

    if not text.strip():
        return []

    header = date_header(date)
    body_budget = chunk_tokens - counter.count(header)
    if body_budget <= 0:
        raise ValueError("token limit too small for date header and special tokens")

    spans = _chunk_paragraphs(text, header, counter, chunk_tokens, body_budget, overlap=overlap_tokens)
    return [
        Chunk(index=position, start=start, end=end, text=header + text[start:end])
        for position, (start, end) in enumerate(spans)
    ]


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` spans of non-blank paragraphs separated by blank lines."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _PARAGRAPH_SEP_RE.finditer(text):
        if text[pos : match.start()].strip():
            spans.append((pos, match.start()))
        pos = match.end()
    if pos < len(text) and text[pos:].strip():
        spans.append((pos, len(text)))
    return spans


def _chunk_paragraphs(
    text: str,
    header: str,
    counter: TokenCounter,
    limit: int,
    body_budget: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Pack neighbouring paragraphs up to ``limit`` and split oversized ones."""
    result: list[tuple[int, int]] = []
    group_start: int | None = None
    group_end = 0

    for p_start, p_end in _paragraph_spans(text):
        if group_start is not None:
            if counter.count(header + text[group_start:p_end]) <= limit:
                group_end = p_end
                continue
            result.append((group_start, group_end))
            group_start = None

        if counter.count(header + text[p_start:p_end]) <= limit:
            group_start = p_start
            group_end = p_end
        else:
            result.extend(_split_span(text, p_start, p_end, header, counter, limit, body_budget, overlap))

    if group_start is not None:
        result.append((group_start, group_end))
    return result


def _is_char_boundary(offsets: list[tuple[int, int]], index: int) -> bool:
    """Return True if cutting before token ``index`` does not split a character."""
    if index <= 0 or index >= len(offsets):
        return True
    return offsets[index][0] >= offsets[index - 1][1]


def _split_span(
    text: str,
    span_start: int,
    span_end: int,
    header: str,
    counter: TokenCounter,
    limit: int,
    body_budget: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Split ``text[span_start:span_end]`` into token-bounded spans."""
    span_text = text[span_start:span_end]
    if not span_text.strip():
        return []
    if counter.count(header + span_text) <= limit:
        return [(span_start, span_end)]

    raw_offsets = counter.offsets(span_text)
    if not raw_offsets:
        raise ValueError("text cannot be split into tokens")

    n = len(raw_offsets)
    spans: list[tuple[int, int]] = []

    def start_of(token: int) -> int:
        """Return where a chunk starting with this token begins, including anything before the first token."""
        skipped_prefix = token == 0 and span_text[: raw_offsets[0][0]].strip()
        return span_start + (0 if skipped_prefix else raw_offsets[token][0])

    def end_of(token: int) -> int:
        """Return where a chunk ending before this token stops.

        Tokenizers that normalise text leave characters such as separate accents
        ("a" + U+0308) outside every offset, so they are added to the chunk here.
        """
        end = raw_offsets[token - 1][1]
        gap_end = raw_offsets[token][0] if token < n else len(span_text)
        return span_start + end + len(span_text[end:gap_end].rstrip())

    idx = 0

    while idx < n:
        end_idx = min(n, idx + body_budget)
        # Never cut between BPE tokens that belong to the same Unicode character.
        while end_idx > idx and not _is_char_boundary(raw_offsets, end_idx):
            end_idx -= 1
        if end_idx == idx:
            end_idx = idx + 1
            while end_idx < n and not _is_char_boundary(raw_offsets, end_idx):
                end_idx += 1

        chunk_start = start_of(idx)
        chunk_end = end_of(end_idx)

        # Re-tokenising a slice can yield slightly more tokens than the slice of offsets.
        actual = counter.count(header + text[chunk_start:chunk_end])
        while actual > limit:
            excess = actual - limit
            candidate = max(idx + 1, end_idx - max(1, excess))
            while candidate > idx and not _is_char_boundary(raw_offsets, candidate):
                candidate -= 1
            if candidate <= idx or candidate >= end_idx:
                candidate = end_idx - 1
                while candidate > idx and not _is_char_boundary(raw_offsets, candidate):
                    candidate -= 1
            if candidate <= idx:
                raise ValueError("cannot fit single character within token limit")
            end_idx = candidate
            chunk_end = end_of(end_idx)
            actual = counter.count(header + text[chunk_start:chunk_end])

        if text[chunk_start:chunk_end].strip():
            spans.append((chunk_start, chunk_end))

        if end_idx >= n:
            break

        if overlap <= 0:
            next_idx = end_idx
        else:
            next_idx = max(idx + 1, end_idx - overlap)
            while next_idx < end_idx and not _is_char_boundary(raw_offsets, next_idx):
                next_idx += 1
            if next_idx <= idx:
                next_idx = end_idx
        idx = next_idx

    return spans
