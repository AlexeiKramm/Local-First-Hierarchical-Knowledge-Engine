"""Keyword (FTS5), vector (cosine), and hybrid (RRF) diary search."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING

from diary_search.corpus import load_text, passes_filters
from diary_search.filler import is_filler
from diary_search.types import (
    FUSION_DEPTH,
    RRF_K,
    SNIPPET_MAX_CHARS,
    CatalogItem,
    MatchedBy,
    SearchedBy,
    SearchHit,
    SearchOutcome,
    SearchRequest,
    VectorIndex,
)

if TYPE_CHECKING:
    import numpy as np

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ELLIPSIS = "..."
_EDGE_SNAP_CHARS = 24


def build_word_query(query: str) -> str:
    """Build the SQLite FTS5 prefix-OR query, leaving out common filler words.

    Args:
        query: Raw user search query.

    Returns:
        FTS5 MATCH expression quoting each kept term, or an empty string if none remain.
    """
    # Strip NUL characters before they can reach SQLite FTS5.
    words = query.replace("\x00", " ").split()
    words = [word for word in words if not is_filler(word)] or words
    return " OR ".join('"{}"*'.format(word.replace('"', '""')) for word in words)


def search(
    conn: sqlite3.Connection,
    catalog: Sequence[CatalogItem],
    index: VectorIndex | None,
    query_vector: np.ndarray | None,
    request: SearchRequest,
) -> SearchOutcome:
    """Run a filtered diary search using words, vectors, or reciprocal rank fusion.

    Args:
        conn: Open diary database containing ``content_fts``.
        catalog: Preloaded metadata for all entries and summaries.
        index: Optional in-memory vector index, or None for words-only search.
        query_vector: Optional unit-length query vector matching ``index``.
        request: Validated search query, filters, limit, and mode.

    Returns:
        Ranked hits with snippets and match offsets, plus how the search ran.
    """
    allowed = {
        item.id: item
        for item in catalog
        if passes_filters(item, request.date_from, request.date_to, request.level, request.role)
    }
    query_terms = _query_terms(request.query)

    if index is None or query_vector is None:
        without_vectors = sum(
            1 for item in allowed.values() if index is None or index.content_keys.get(item.id) != item.content_key
        )
        if not allowed:
            return SearchOutcome([], "words", 0)
        fts_ids = _search_fts(conn, request.query, set(allowed), request.limit)
        matched_by_map: dict[str, MatchedBy] = {doc_id: "words" for doc_id in fts_ids}
        hits = _build_hits(conn, fts_ids, allowed, matched_by_map, {}, query_terms)
        return SearchOutcome(hits, "words", without_vectors)

    requested_mode: SearchedBy = "meaning" if request.mode == "meaning" else "hybrid"
    if not allowed:
        return SearchOutcome([], requested_mode, 0)

    # A stored document is usable only when its content_key still matches the catalog.
    valid_ids = {doc_id for doc_id, item in allowed.items() if index.content_keys.get(doc_id) == item.content_key}
    without_vectors = len(allowed) - len(valid_ids)

    effective_depth = max(FUSION_DEPTH, request.limit)
    vec_limit = request.limit if request.mode == "meaning" else effective_depth
    vec_ids, best_chunks = _search_vectors(index, query_vector, valid_ids, vec_limit)

    if not vec_ids:
        fts_ids = _search_fts(conn, request.query, set(allowed), request.limit)
        matched_by_map = {doc_id: "words" for doc_id in fts_ids}
        hits = _build_hits(conn, fts_ids, allowed, matched_by_map, {}, query_terms)
        return SearchOutcome(hits, "words", without_vectors)

    if request.mode == "meaning":
        matched_by_map = {doc_id: "meaning" for doc_id in vec_ids}
        hits = _build_hits(conn, vec_ids, allowed, matched_by_map, best_chunks, query_terms)
        return SearchOutcome(hits, "meaning", without_vectors)

    # Hybrid mode: reciprocal rank fusion over the top effective_depth from each half.
    fts_ids = _search_fts(conn, request.query, set(allowed), effective_depth)
    rrf_scores: dict[str, float] = {}
    in_words = set(fts_ids)
    in_meaning = set(vec_ids)
    for rank, doc_id in enumerate(fts_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    for rank, doc_id in enumerate(vec_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)

    fused_ids = sorted(rrf_scores, key=lambda doc_id: (-rrf_scores[doc_id], doc_id))[: request.limit]
    matched_by_map = {}
    for doc_id in fused_ids:
        if doc_id in in_words and doc_id in in_meaning:
            matched_by_map[doc_id] = "both"
        elif doc_id in in_words:
            matched_by_map[doc_id] = "words"
        else:
            matched_by_map[doc_id] = "meaning"

    hits = _build_hits(conn, fused_ids, allowed, matched_by_map, best_chunks, query_terms)
    return SearchOutcome(hits, "hybrid", without_vectors)


def _search_fts(conn: sqlite3.Connection, query: str, allowed_ids: set[str], limit: int) -> list[str]:
    """Query SQLite FTS5 without SQL LIMIT and keep the first ``limit`` allowed ids.

    Args:
        conn: Open diary database.
        query: Raw search query.
        allowed_ids: Catalog item ids that passed the filters.
        limit: Maximum number of ids to return.

    Returns:
        Ranked document ids matching the word query.
    """
    fts_query = build_word_query(query)
    if not fts_query:
        return []

    cursor = conn.execute(
        "SELECT source_id FROM content_fts WHERE content_fts MATCH ? ORDER BY rank, source_id",
        (fts_query,),
    )
    results: list[str] = []
    seen: set[str] = set()
    for (source_id,) in cursor:
        if source_id in allowed_ids and source_id not in seen:
            seen.add(source_id)
            results.append(source_id)
            if len(results) >= limit:
                break
    return results


def _search_vectors(
    index: VectorIndex,
    query_vector: np.ndarray,
    valid_ids: set[str],
    limit: int,
) -> tuple[list[str], dict[str, tuple[int, int]]]:
    """Rank valid documents by best chunk cosine similarity and return their best chunk spans.

    Args:
        index: In-memory vector index.
        query_vector: Unit-length query vector.
        valid_ids: Filtered document ids whose stored content_key matches the catalog.
        limit: Maximum number of document ids to return.

    Returns:
        Tuple of (ranked document ids, mapping of document id to best chunk ``(start, end)``).
    """
    import numpy as np

    if not valid_ids or not index.doc_ids:
        return [], {}

    valid_chunks = [idx for idx, doc_id in enumerate(index.doc_ids) if doc_id in valid_ids]
    if not valid_chunks:
        return [], {}

    # Sort unique ids so stable argsort breaks score ties lexicographically by document id.
    unique_ids = sorted({index.doc_ids[idx] for idx in valid_chunks})
    id_to_slot = {doc_id: slot for slot, doc_id in enumerate(unique_ids)}
    valid_slots = np.fromiter(
        (id_to_slot[index.doc_ids[idx]] for idx in valid_chunks),
        dtype=np.int32,
        count=len(valid_chunks),
    )

    query_vec = np.asarray(query_vector, dtype=np.float32)
    if len(valid_chunks) == len(index.doc_ids):
        scores = index.matrix @ query_vec
    else:
        valid_idx = np.asarray(valid_chunks, dtype=np.intp)
        scores = index.matrix[valid_idx] @ query_vec

    max_scores = np.full(len(unique_ids), -np.inf, dtype=np.float32)
    np.maximum.at(max_scores, valid_slots, scores)

    order = np.argsort(-max_scores, kind="stable")
    top_slots = order[:limit]
    top_ids = [unique_ids[int(slot)] for slot in top_slots]

    target_mask = np.zeros(len(unique_ids), dtype=bool)
    target_mask[top_slots] = True
    positions = np.flatnonzero(target_mask[valid_slots])

    best_score: dict[str, float] = {}
    best_span: dict[str, tuple[int, int]] = {}
    for pos in positions:
        chunk_idx = valid_chunks[int(pos)]
        doc_id = index.doc_ids[chunk_idx]
        score = float(scores[pos])
        if doc_id not in best_score or score > best_score[doc_id]:
            best_score[doc_id] = score
            best_span[doc_id] = (index.starts[chunk_idx], index.ends[chunk_idx])

    return top_ids, best_span


def _fold_text(text: str) -> str:
    """Fold case and strip diacritics to match SQLite unicode61 remove_diacritics.

    Args:
        text: Input string.

    Returns:
        Casefolded string with combining diacritical marks removed.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.casefold()


def _query_terms(query: str) -> list[str]:
    """Extract unique folded word tokens from a query.

    Args:
        query: Raw search query.

    Returns:
        Deduplicated list of folded word tokens in appearance order.
    """
    seen: set[str] = set()
    terms: list[str] = []
    for match in _WORD_RE.finditer(query):
        folded = _fold_text(match.group(0))
        if folded and folded not in seen:
            seen.add(folded)
            terms.append(folded)
    return terms


def _best_match_span(
    line: str,
    terms: list[str],
    window_budget: int,
    original_text: str | None = None,
) -> tuple[tuple[int, int] | None, int]:
    """Find the span in ``line`` where the most distinct query prefixes meet.

    Args:
        line: Single-line text with whitespace collapsed.
        terms: Folded query terms to match as prefixes.
        window_budget: Target snippet window width in characters.
        original_text: Uncollapsed text when the match start offset in the original text is needed.

    Returns:
        Tuple of (best ``(start, end)`` span in ``line`` or None, start offset in ``original_text`` or 0).
    """
    if not terms:
        return None, 0

    hits: list[tuple[int, int, tuple[int, ...], int]] = []
    orig_iter = _WORD_RE.finditer(original_text) if original_text is not None else None
    for match in _WORD_RE.finditer(line):
        orig_start = next(orig_iter).start() if orig_iter is not None else match.start()
        folded = _fold_text(match.group(0))
        matched_indices = tuple(idx for idx, term in enumerate(terms) if folded.startswith(term))
        if matched_indices:
            hits.append((match.start(), match.end(), matched_indices, orig_start))

    if not hits:
        return None, 0

    best_distinct = 0
    best_span_len = len(line) + 1
    best_span = (hits[0][0], hits[0][1])
    best_orig_start = hits[0][3]

    right = 0
    counts: dict[int, int] = {}
    for left, (left_start, _, left_terms, left_orig_start) in enumerate(hits):
        # A hit wider than the budget is never added to the window, so step past it.
        right = max(right, left)
        while right < len(hits) and hits[right][1] - left_start <= window_budget:
            for term_idx in hits[right][2]:
                counts[term_idx] = counts.get(term_idx, 0) + 1
            right += 1

        # Always include at least the single hit at `left` even if it exceeds the budget.
        end_idx = max(left, right - 1)
        if right == left:
            distinct = len(left_terms)
            span_end = hits[left][1]
        else:
            distinct = len(counts)
            span_end = hits[end_idx][1]

        span_len = span_end - left_start
        if distinct > best_distinct or (distinct == best_distinct and span_len < best_span_len):
            best_distinct = distinct
            best_span_len = span_len
            best_span = (left_start, span_end)
            best_orig_start = left_orig_start

        if right > left:
            for term_idx in left_terms:
                remaining = counts[term_idx] - 1
                if remaining == 0:
                    del counts[term_idx]
                else:
                    counts[term_idx] = remaining

    return best_span, best_orig_start


def _extract_window(
    line: str,
    target_span: tuple[int, int] | None,
    has_before: bool,
    has_after: bool,
    max_chars: int = SNIPPET_MAX_CHARS,
) -> str:
    """Cut a single-line snippet of at most ``max_chars`` with word-boundary snapping.

    Args:
        line: Single-line text with collapsed whitespace.
        target_span: Optional ``(start, end)`` span in ``line`` to center on.
        has_before: Whether non-empty text precedes ``line`` in the full document.
        has_after: Whether non-empty text follows ``line`` in the full document.
        max_chars: Maximum character length of the returned snippet.

    Returns:
        Snippet string, with ellipses where text was omitted.
    """
    if not line:
        return ""

    prefix = _ELLIPSIS if has_before else ""
    suffix = _ELLIPSIS if has_after else ""
    if len(line) + len(prefix) + len(suffix) <= max_chars:
        return f"{prefix}{line}{suffix}"

    if target_span is None:
        win_start = 0
        avail = max_chars - len(prefix) - len(_ELLIPSIS)
        win_end = min(len(line), max(1, avail))
    else:
        span_start, span_end = target_span
        center = (span_start + span_end) // 2
        # Reserve space for ellipses on both sides when centering inside a long text.
        inner_budget = max(1, max_chars - 2 * len(_ELLIPSIS))
        win_start = max(0, center - inner_budget // 2)
        win_end = min(len(line), win_start + inner_budget)
        if win_end == len(line):
            win_start = max(0, win_end - inner_budget)
        if span_start < win_start:
            win_start = span_start
            win_end = min(len(line), win_start + inner_budget)

        # Reclaim unused ellipsis budget when flush against the start or end.
        need_left = has_before or win_start > 0
        need_right = has_after or win_end < len(line)
        avail = max(1, max_chars - (len(_ELLIPSIS) if need_left else 0) - (len(_ELLIPSIS) if need_right else 0))
        if win_end - win_start < avail:
            if win_start == 0:
                win_end = min(len(line), avail)
            elif win_end == len(line):
                win_start = max(0, len(line) - avail)

    # Avoid splitting a word at the left edge when a space is nearby.
    if win_start > 0 and line[win_start] != " " and line[win_start - 1] != " ":
        limit = min(win_end, win_start + _EDGE_SNAP_CHARS)
        if target_span is not None:
            limit = min(limit, target_span[0])
        space = line.find(" ", win_start, limit)
        if space != -1:
            win_start = space + 1
    while win_start < win_end and line[win_start] == " ":
        win_start += 1

    # Avoid splitting a word at the right edge when a space is nearby.
    if win_end < len(line) and win_end > win_start and line[win_end - 1] != " " and line[win_end] != " ":
        floor = max(win_start, win_end - _EDGE_SNAP_CHARS)
        space = line.rfind(" ", floor, win_end)
        if space > win_start:
            win_end = space
    while win_end > win_start and line[win_end - 1] == " ":
        win_end -= 1

    left_mark = _ELLIPSIS if (has_before or win_start > 0) else ""
    right_mark = _ELLIPSIS if (has_after or win_end < len(line)) else ""
    max_body = max(1, max_chars - len(left_mark) - len(right_mark))
    body = line[win_start:win_end][:max_body].rstrip()
    return f"{left_mark}{body}{right_mark}"


def _make_snippet_and_position(
    text: str,
    query_terms: list[str],
    matched_by: MatchedBy,
    chunk_span: tuple[int, int] | None,
) -> tuple[str, int]:
    """Build a single-line snippet and compute the match offset in the full text.

    Args:
        text: Full document text.
        query_terms: Folded query terms.
        matched_by: How the document matched ("words", "meaning", or "both").
        chunk_span: Best chunk ``(start, end)`` in ``text`` when matched by vectors.

    Returns:
        Tuple of (snippet string, character offset in ``text``).
    """
    window_budget = max(1, SNIPPET_MAX_CHARS - 2 * len(_ELLIPSIS))

    if matched_by in ("meaning", "both") and chunk_span is not None:
        start, end = chunk_span
        source = text[start:end]
        has_before = start > 0 and bool(text[:start].strip())
        has_after = end < len(text) and bool(text[end:].strip())
        line = " ".join(source.split())
        if matched_by == "meaning":
            return _extract_window(line, None, has_before, has_after), start
        span, _ = _best_match_span(line, query_terms, window_budget)
        return _extract_window(line, span, has_before, has_after), start

    line = " ".join(text.split())
    span, orig_start = _best_match_span(line, query_terms, window_budget, original_text=text)
    return _extract_window(line, span, False, False), orig_start


def _build_hits(
    conn: sqlite3.Connection,
    doc_ids: Sequence[str],
    allowed: dict[str, CatalogItem],
    matched_by_map: dict[str, MatchedBy],
    best_chunks: dict[str, tuple[int, int]],
    query_terms: list[str],
) -> list[SearchHit]:
    """Load texts for the winning ids and build ``SearchHit`` objects.

    Args:
        conn: Open diary database.
        doc_ids: Ranked winning document ids.
        allowed: Filtered catalog items by id.
        matched_by_map: Match source for each winning id.
        best_chunks: Best chunk ``(start, end)`` for vector-matched ids.
        query_terms: Folded query terms.

    Returns:
        List of SearchHit objects in ranked order.
    """
    hits: list[SearchHit] = []
    for doc_id in doc_ids:
        text = load_text(conn, doc_id)
        if text is None:
            continue
        item = allowed[doc_id]
        matched_by = matched_by_map[doc_id]
        snippet, position = _make_snippet_and_position(text, query_terms, matched_by, best_chunks.get(doc_id))
        hits.append(
            SearchHit(
                id=item.id,
                level=item.level,
                role=item.role,
                date=item.date,
                snippet=snippet,
                matched_by=matched_by,
                position=position,
                length=len(text),
            )
        )
    return hits
