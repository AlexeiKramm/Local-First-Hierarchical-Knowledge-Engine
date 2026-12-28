"""Extra tests for diary_search.filler and diary_search.hybrid edge cases."""

from __future__ import annotations

import numpy as np
import pytest

import diary_search.hybrid as hybrid_mod
from diary_search.corpus import load_catalog
from diary_search.hybrid import build_word_query, search
from diary_search.types import SearchRequest, VectorIndex
from mcp_server.db import rebuild_fts_index
from tests.support.search_fakes import RAW, add_entry, make_diary

QUERY_VECTOR = np.array([1.0, 0.0], dtype=np.float32)


def test_blank_text_with_matching_content_key_is_not_counted_as_missing():
    """An indexed blank entry has no chunks but is not counted in without_vectors."""
    conn, ids = make_diary(":memory:")
    try:
        blank_id = add_entry(conn, "2024-09-01", "user", "   \n\t  ")
        rebuild_fts_index(conn)
        catalog = load_catalog(conn)
        current = {item.id: item.content_key for item in catalog}

        # Blank entry is in content_keys with matching key, plus one normal entry with a chunk.
        wind_id = ids["wind"]
        index = VectorIndex(
            doc_ids=[wind_id],
            starts=[0],
            ends=[len(RAW["wind"][2])],
            matrix=np.array([[0.9, np.sqrt(1 - 0.81)]], dtype=np.float32),
            content_keys={wind_id: current[wind_id], blank_id: current[blank_id]},
        )

        # Both wind and blank pass date_from="2024-05-01", role="user"; storm and bread do not have vectors.
        outcome = search(
            conn,
            catalog,
            index,
            QUERY_VECTOR,
            SearchRequest("ferry", date_from="2024-09-01", date_to="2024-09-01", mode="meaning"),
        )
        assert outcome.without_vectors == 0
        assert outcome.searched_by == "words"
        assert outcome.hits == []

        # When blank and wind are both in range, only wind has a chunk; blank is still not counted as missing.
        outcome_both = search(
            conn,
            catalog,
            index,
            QUERY_VECTOR,
            SearchRequest("ferry", date_from="2024-05-01", date_to="2024-09-01", role="user", mode="meaning"),
        )
        # In range (user): wind (has chunk), storm (missing), bread (missing), blank (blank, not missing).
        assert outcome_both.without_vectors == 2
        assert outcome_both.searched_by == "meaning"
        assert [hit.id for hit in outcome_both.hits] == [wind_id]
    finally:
        conn.close()


@pytest.mark.parametrize("mode", ["hybrid", "meaning"])
def test_empty_filter_result_returns_requested_mode(mode: str):
    """When nothing passes the filters and vectors are available, return the asked-for mode."""
    conn, ids = make_diary(":memory:")
    try:
        catalog = load_catalog(conn)
        current = {item.id: item.content_key for item in catalog}
        wind_id = ids["wind"]
        index = VectorIndex(
            doc_ids=[wind_id],
            starts=[0],
            ends=[10],
            matrix=np.array([[1.0, 0.0]], dtype=np.float32),
            content_keys={wind_id: current[wind_id]},
        )
        outcome = search(
            conn,
            catalog,
            index,
            QUERY_VECTOR,
            SearchRequest("ferry", date_from="1990-01-01", date_to="1990-01-02", mode=mode),
        )
        assert outcome.hits == []
        assert outcome.searched_by == mode
        assert outcome.without_vectors == 0
    finally:
        conn.close()


def test_load_text_called_only_for_returned_hits(monkeypatch: pytest.MonkeyPatch):
    """Full texts are read from SQLite only for the final returned hits."""
    conn, _ = make_diary(":memory:")
    try:
        catalog = load_catalog(conn)
        loaded_ids: list[str] = []
        real_load_text = hybrid_mod.load_text

        def spy_load_text(c, item_id: str) -> str | None:
            loaded_ids.append(item_id)
            return real_load_text(c, item_id)

        monkeypatch.setattr(hybrid_mod, "load_text", spy_load_text)

        # Three entries match "ferry" (old, wind, reply), but limit=1 should load only 1 text.
        outcome = search(conn, catalog, None, None, SearchRequest("ferry", limit=1))
        assert len(outcome.hits) == 1
        assert loaded_ids == [outcome.hits[0].id]
    finally:
        conn.close()


def test_vector_ties_break_lexicographically_by_id():
    """Equal cosine similarities are ordered by ascending document id."""
    conn, ids = make_diary(":memory:")
    try:
        catalog = load_catalog(conn)
        current = {item.id: item.content_key for item in catalog}
        chosen = [ids["wind"], ids["storm"], ids["bread"]]
        # Put them in reverse lexicographical order in the index to verify sorting.
        reverse_ids = sorted(chosen, reverse=True)
        matrix = np.array([[0.8, 0.6], [0.8, 0.6], [0.8, 0.6]], dtype=np.float32)
        index = VectorIndex(
            doc_ids=reverse_ids,
            starts=[0, 0, 0],
            ends=[10, 10, 10],
            matrix=matrix,
            content_keys={doc_id: current[doc_id] for doc_id in reverse_ids},
        )
        outcome = search(conn, catalog, index, QUERY_VECTOR, SearchRequest("anything", mode="meaning"))
        assert [hit.id for hit in outcome.hits] == sorted(chosen)
    finally:
        conn.close()


def test_nul_only_and_embedded_nul_queries():
    """NUL characters are stripped and never reach FTS5."""
    assert build_word_query("\x00") == ""
    assert build_word_query("ferry\x00wind") == '"ferry"* OR "wind"*'

    conn, _ = make_diary(":memory:")
    try:
        catalog = load_catalog(conn)
        outcome = search(conn, catalog, None, None, SearchRequest("\x00"))
        assert outcome.hits == []
        assert outcome.searched_by == "words"
    finally:
        conn.close()


def test_position_for_both_uses_best_chunk_start():
    """A hit matched by both words and meaning reports the best chunk start as position."""
    conn, ids = make_diary(":memory:")
    try:
        catalog = load_catalog(conn)
        current = {item.id: item.content_key for item in catalog}
        wind_id = ids["wind"]
        index = VectorIndex(
            doc_ids=[wind_id, wind_id],
            starts=[0, 45],
            ends=[45, 120],
            matrix=np.array([[0.2, np.sqrt(1 - 0.04)], [0.95, np.sqrt(1 - 0.9025)]], dtype=np.float32),
            content_keys={wind_id: current[wind_id]},
        )
        outcome = search(conn, catalog, index, QUERY_VECTOR, SearchRequest("ferry", role="user", date_from="2024-05-01"))
        wind_hit = next(hit for hit in outcome.hits if hit.id == wind_id)
        assert wind_hit.matched_by == "both"
        assert wind_hit.position == 45
        assert wind_hit.length == len(RAW["wind"][2])
    finally:
        conn.close()
