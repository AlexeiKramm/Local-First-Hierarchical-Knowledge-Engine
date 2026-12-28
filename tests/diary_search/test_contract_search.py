"""Ranking, filters, collapsing, snippets and both modes. Vectors are chosen by hand here."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from diary_search.corpus import load_catalog
from diary_search.hybrid import build_word_query, search
from diary_search.types import MAX_LIMIT, SNIPPET_MAX_CHARS, SearchRequest, VectorIndex
from mcp_server.db import rebuild_fts_index
from tests.support.search_fakes import RAW, add_entry, make_diary

ROOT = Path(__file__).resolve().parents[2]
QUERY_VECTOR = np.array([1.0, 0.0], dtype=np.float32)


class Bench:
    """The made-up diary with a hand-made index."""

    def __init__(self) -> None:
        self.conn, self.ids = make_diary(":memory:")

    def index(self, similarity: dict[str, float], extra: list[tuple[str, int, int, float]] = (), stale: tuple = ()):
        """Give each named entry one chunk with this cosine to the query."""
        chunks = [(self.ids.get(name, name), 0, len(RAW[name][2]) if name in RAW else 10, s)
                  for name, s in similarity.items()]
        chunks += [(self.ids.get(name, name), start, end, s) for name, start, end, s in extra]
        matrix = np.array([[s, np.sqrt(1 - s * s)] for *_, s in chunks], dtype=np.float32).reshape(-1, 2)
        current = {item.id: item.content_key for item in load_catalog(self.conn)}
        keys = {doc_id: "outdated" if doc_id in stale else current.get(doc_id, "gone") for doc_id, *_ in chunks}
        return VectorIndex([c[0] for c in chunks], [c[1] for c in chunks], [c[2] for c in chunks], matrix, keys)

    def search(self, query: str, index=None, vector=QUERY_VECTOR, **options):
        """Search, and return the outcome."""
        catalog = load_catalog(self.conn)
        return search(self.conn, catalog, index, vector if index else None, SearchRequest(query, **options))

    def names(self, outcome) -> list[str]:
        """Return the names of the found entries."""
        by_id = {entry_id: name for name, entry_id in self.ids.items()}
        return [by_id.get(hit.id, hit.id) for hit in outcome.hits]


@pytest.fixture
def bench():
    built = Bench()
    yield built
    built.conn.close()


# ── Ranking ──────────────────────────────────────────────────────────────────

def test_hybrid_is_reciprocal_rank_fusion(bench):
    words = bench.names(bench.search("ferry"))
    assert words[0] == "old" and set(words) == {"old", "wind", "reply"}
    outcome = bench.search("ferry", bench.index({"storm": 0.9, "wind": 0.8}))
    scores = {"storm": 1 / 61, "wind": 1 / 62}
    for rank, name in enumerate(words, start=1):
        scores[name] = scores.get(name, 0) + 1 / (60 + rank)
    assert bench.names(outcome) == sorted(scores, key=lambda n: (-scores[n], bench.ids[n]))
    assert {n: h.matched_by for n, h in zip(bench.names(outcome), outcome.hits)} == {
        "wind": "both", "storm": "meaning", "old": "words", "reply": "words"}
    assert outcome.searched_by == "hybrid"


def test_meaning_ranks_by_vectors_only(bench):
    index = bench.index({"storm": 0.9, "bread": 0.1, "wind": 0.5})
    outcome = bench.search("ferry", index, mode="meaning")
    assert bench.names(outcome) == ["storm", "wind", "bread"]
    assert {hit.matched_by for hit in outcome.hits} == {"meaning"} and outcome.searched_by == "meaning"


@pytest.mark.parametrize("mode", ["hybrid", "meaning"])
def test_without_vectors_only_words_are_searched_and_it_says_so(bench, mode):
    for index, vector in ((None, None), (bench.index({"storm": 0.9}), None), (bench.index({}), QUERY_VECTOR)):
        outcome = search(bench.conn, load_catalog(bench.conn), index, vector, SearchRequest("ferry", mode=mode))
        assert set(bench.names(outcome)) == {"old", "wind", "reply"}
        assert outcome.searched_by == "words" and {h.matched_by for h in outcome.hits} == {"words"}


def test_vectors_exist_but_none_inside_the_filters(bench):
    outcome = bench.search("ferry", bench.index({"storm": 0.9}), mode="meaning", role="assistant")
    assert bench.names(outcome) == ["reply"] and outcome.searched_by == "words" and outcome.without_vectors == 1


def test_missing_and_outdated_vectors_are_counted_and_not_used(bench):
    everything = {name: 0.5 for name in RAW}
    assert bench.search("ferry", bench.index(everything)).without_vectors == 0
    stale = bench.index({**everything, "day:2024-05-01": 0.9}, stale=("day:2024-05-01",))
    assert bench.search("ferry", stale).without_vectors == 0  # summaries are outside this search
    outcome = bench.search("nothing", stale, level="day")
    assert outcome.without_vectors == 1 and outcome.hits == []
    assert bench.search("ferry", bench.index({"wind": 0.5}), date_from="2024-01-01").without_vectors == 3


def test_vectors_of_deleted_entries_are_ignored(bench):
    outcome = bench.search("ferry", bench.index({"gone-entry": 0.99, "storm": 0.5}), mode="meaning")
    assert bench.names(outcome) == ["storm"]


# ── Filters, for each mode ───────────────────────────────────────────────────

MODES = pytest.mark.parametrize("mode", ["hybrid", "meaning", "words"])


def filtered(bench, mode: str, index, query: str = "ferry", **options):
    """Search in a mode; "words" is the fallback without vectors."""
    if mode == "words":
        return bench.search(query, None, **options)
    return bench.search(query, index, mode=mode, **options)


@MODES
def test_filters_apply_before_ranking(bench, mode):
    # The 2022 entry is best by both measures and must not use up the only place.
    index = bench.index({"old": 0.99, "wind": 0.5, "reply": 0.4})
    outcome = filtered(bench, mode, index, date_from="2024-01-01", date_to="2024-12-31", role="user", limit=1)
    assert bench.names(outcome) == ["wind"]


@MODES
def test_a_crowd_outside_the_filters_takes_no_places(bench, mode):
    for n in range(120):
        bench.ids[f"crowd{n}"] = add_entry(bench.conn, "2021-01-01", "user", f"ferry ferry {n}", f"0{n // 60}:{n % 60:02d}:00")
    rebuild_fts_index(bench.conn)
    similarity = {f"crowd{n}": 0.99 for n in range(120)} | {"wind": 0.2}
    outcome = filtered(bench, mode, bench.index(similarity), date_from="2024-05-01", date_to="2024-05-01", role="user")
    assert bench.names(outcome) == ["wind"]


@MODES
def test_role_filter(bench, mode):
    index = bench.index({"wind": 0.9, "reply": 0.8})
    assert bench.names(filtered(bench, mode, index, role="assistant")) == ["reply"]
    assert "reply" not in bench.names(filtered(bench, mode, index, role="user"))
    assert {"wind", "reply"} <= set(bench.names(filtered(bench, mode, index, role="both")))


@MODES
@pytest.mark.parametrize(("level", "expected"), [
    ("day", {"day:2024-05-01"}), ("week", {"week:2024-04-29"}), ("month", {"month:2024-05"}), ("year", {"year:2024"}),
    ("summaries", {"day:2024-05-01", "week:2024-04-29", "month:2024-05", "year:2024"}),
])
def test_level_filter_and_no_role_for_summaries(bench, mode, level, expected):
    ids = ("day:2024-05-01", "week:2024-04-29", "month:2024-05", "year:2024")
    index = bench.index({**dict.fromkeys(ids, 0.5), "wind": 0.9})
    outcome = filtered(bench, mode, index, level=level, role="user")
    assert set(bench.names(outcome)) == expected and {hit.role for hit in outcome.hits} == {None}
    assert {hit.level for hit in outcome.hits} == {name.split(":")[0] for name in expected}


@MODES
def test_a_summary_counts_if_its_period_touches_the_range(bench, mode):
    ids = ("day:2024-05-01", "week:2024-04-29", "month:2024-05", "year:2024")
    outcome = filtered(bench, mode, bench.index(dict.fromkeys(ids, 0.5)), level="summaries",
                       date_from="2024-05-03", date_to="2024-05-04")
    assert set(bench.names(outcome)) == set(ids[1:])


@pytest.mark.parametrize("mode", ["hybrid", "meaning"])
def test_chunks_of_one_entry_collapse(bench, mode):
    length = len(RAW["wind"][2])
    extra = [("wind", start, start + 100, 0.95 - start / 10_000) for start in range(0, length - 100, 100)]
    outcome = bench.search("sea trouble", bench.index({"storm": 0.5, "bread": 0.4}, extra), mode=mode, limit=3)
    assert bench.names(outcome) == ["wind", "storm", "bread"]


@pytest.mark.parametrize("mode", ["hybrid", "meaning", "words"])
def test_the_limit_can_go_well_above_ten(bench, mode):
    names = {f"boat{n}" for n in range(130)}
    for n in range(130):
        bench.ids[f"boat{n}"] = add_entry(
            bench.conn, "2023-01-01", "user", f"rowing {n} " + "and so on " * 200, f"0{n // 60}:{n % 60:02d}:00")
    rebuild_fts_index(bench.conn)
    outcome = filtered(bench, mode, bench.index(dict.fromkeys(names, 0.5)), query="rowing", limit=MAX_LIMIT)
    assert len(outcome.hits) == MAX_LIMIT == len({hit.id for hit in outcome.hits})
    assert all(len(hit.snippet) <= SNIPPET_MAX_CHARS for hit in outcome.hits)


# ── Word half ────────────────────────────────────────────────────────────────

def test_common_words_are_left_out_unless_nothing_else_is_there():
    assert build_word_query("When did I last take the ferry?") == '"last"* OR "take"* OR "ferry?"*'
    assert build_word_query("Milloin minä olin saunassa") == '"saunassa"*'
    assert build_word_query("What’s the ferry") == '"ferry"*'
    assert build_word_query("to be or not") == '"to"* OR "be"* OR "or"* OR "not"*'
    assert build_word_query('self-care "C++" AND') == '"self-care"* OR """C++"""*'


@pytest.mark.parametrize("query", ["what's this?!", "?", 'a "quote', "NEAR( OR", "-- ;", "ferry -", "*", "a:b", "ferry\x00"])
@pytest.mark.parametrize("mode", ["hybrid", "meaning"])
def test_odd_queries_do_not_crash(bench, query, mode):
    bench.search(query, None, mode=mode)
    bench.search(query, bench.index({"wind": 0.5}), mode=mode)


# ── Results ──────────────────────────────────────────────────────────────────

def test_snippets_are_short_single_lines_around_the_match(bench):
    text = "Intro line.\n\n" + "padding words here. " * 300 + "Then the Zeppeliini\nlanded on the roof. " + "more padding. " * 300
    entry = bench.ids["air"] = add_entry(bench.conn, "2024-08-08", "user", text)
    rebuild_fts_index(bench.conn)
    hit = bench.search("zeppeliini roof").hits[0]
    assert hit.id == entry and "Zeppeliini landed on the roof" in hit.snippet
    assert len(hit.snippet) <= SNIPPET_MAX_CHARS and "\n" not in hit.snippet
    assert hit.snippet.startswith("...") and hit.snippet.endswith("...")
    assert text[hit.position:].startswith("Zeppeliini") and hit.length == len(text)


def test_position_and_snippet_follow_the_best_chunk(bench):
    text = RAW["wind"][2]
    index = bench.index({}, [("wind", 0, 45, 0.3), ("wind", 45, 104, 0.9), ("wind", 500, 600, 0.2)])
    hit = bench.search("quiet evening", index, mode="meaning").hits[0]
    assert (hit.position, hit.length) == (45, len(text))
    assert hit.snippet.strip(".").strip() in " ".join(text.split())
    assert "ferry" not in hit.snippet


def test_a_short_entry_is_shown_whole(bench):
    hit = bench.search("bread").hits[0]
    assert hit.snippet == RAW["bread"][2] and (hit.level, hit.role, hit.date) == ("raw", "user", "2024-07-20")


def test_the_word_search_works_without_numpy():
    code = (
        "import sys; sys.modules['numpy'] = None\n"
        "from mcp_server.db import get_db_connection, init_db\n"
        "from diary_search.corpus import load_catalog\n"
        "from diary_search.hybrid import search\n"
        "from diary_search.types import SearchRequest\n"
        "c = get_db_connection(':memory:'); init_db(c)\n"
        "print(search(c, load_catalog(c), None, None, SearchRequest('x')).searched_by)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert done.stdout.strip() == "words", done.stderr
