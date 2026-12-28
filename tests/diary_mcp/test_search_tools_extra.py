"""Extra unit and integration tests for diary_search.opening, diary_search.service, and MCP search tools."""

from __future__ import annotations

import asyncio
import builtins
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import TextContent

import mcp_server.mcp_server as server
from diary_search.corpus import load_catalog
from diary_search.opening import open_item, split_id
from diary_search.service import SearchService
from diary_search.store import VectorStore, vectors_path_for
from diary_search.types import EmbeddingSettings, SearchRequest, VectorStoreError
from diary_search.updater import refresh_vectors
from mcp_server.db import rebuild_fts_index
from tests.support.search_fakes import SETTINGS, FakeEmbedder, FakeEmbeddingServer, WordCounter, add_entry, make_diary

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ── split_id & open_item ─────────────────────────────────────────────────────


def test_split_id_valid_and_invalid() -> None:
    """split_id parses plain ids, summary ids, and @position suffixes."""
    assert split_id("abc123") == ("abc123", None)
    assert split_id("  abc123@0  ") == ("abc123", 0)
    assert split_id("abc@120") == ("abc", 120)
    assert split_id("day:2024-05-01") == ("day:2024-05-01", None)
    assert split_id("day:2024-05-01@42") == ("day:2024-05-01", 42)

    for bad in ("", "   ", "@10", "abc@", "abc@-1", "abc@x", "abc@1@2"):
        with pytest.raises(ValueError):
            split_id(bad)


def test_open_item_window_edge_cases(tmp_path: Path) -> None:
    """open_item handles empty entries, offset with window_chars=0, and booleans."""
    conn, ids = make_diary(tmp_path / "diary.db")
    try:
        empty_id = add_entry(conn, "2024-08-01", "user", "")
        opened = open_item(conn, empty_id, offset=0)
        assert isinstance(opened, dict)
        assert opened["text"] == "" and "shown" not in opened

        wind_id = ids["wind"]
        sliced = open_item(conn, wind_id, offset=10, window_chars=0)
        assert isinstance(sliced, dict)
        assert sliced["shown"][0] == 10 and "previous" in sliced and "next" not in sliced

        # Position beyond end of text clamps cleanly to the end of the entry.
        far = open_item(conn, f"{wind_id}@999999", window_chars=50)
        assert isinstance(far, dict)
        assert far["shown"][1] == far["total_chars"]

        assert isinstance(open_item(conn, wind_id, offset=True), str)  # type: ignore[arg-type]
        assert isinstance(open_item(conn, wind_id, window_chars=True), str)  # type: ignore[arg-type]
    finally:
        conn.close()


# ── SearchService fallbacks and caching ──────────────────────────────────────


@pytest.mark.parametrize("mode", ["hybrid", "meaning"])
def test_missing_numpy_falls_back_to_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """When numpy cannot be imported, SearchService falls back to word search with a clear warning."""
    conn, _ids = make_diary(tmp_path / "diary.db")
    try:
        service = SearchService(vectors_path_for(tmp_path / "diary.db"), SETTINGS)
        real_import = builtins.__import__

        def block_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "numpy" or name.startswith("numpy."):
                raise ImportError("No module named 'numpy'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_numpy)
        response = service.search(conn, SearchRequest("ferry", mode=mode))
        assert response["searched_by"] == "words"
        assert "numpy" in response["warning"].lower()
        assert "words only" in response["warning"].lower()
        assert len(response["results"]) == 3
    finally:
        conn.close()


def test_vector_store_error_falls_back_to_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreadable or busy vector file falls back to word search and explains why."""
    conn, _ids = make_diary(tmp_path / "diary.db")
    try:
        service = SearchService(vectors_path_for(tmp_path / "diary.db"), SETTINGS)

        def fail_revision(_self: VectorStore) -> str | None:
            raise VectorStoreError("another process is using the vector file")

        monkeypatch.setattr(VectorStore, "revision", fail_revision)
        response = service.search(conn, SearchRequest("ferry"))
        assert response["searched_by"] == "words"
        assert "another process" in response["warning"]
        assert "words only" in response["warning"].lower()
    finally:
        conn.close()


def test_no_embedding_call_when_filters_have_no_vectors(tmp_path: Path) -> None:
    """Do not contact the embedding server if no entry inside the filters has vectors."""
    with FakeEmbeddingServer() as embedding_server:
        db_path = tmp_path / "diary.db"
        conn, _ids = make_diary(db_path)
        try:
            store = VectorStore(vectors_path_for(db_path))
            settings = replace(SETTINGS, api_base=embedding_server.url, query_template="{query}")
            refresh_vectors(conn, store, settings, FakeEmbedder(), WordCounter())

            # Add an unembedded entry in 2025 and search only 2025.
            new_id = add_entry(conn, "2025-01-15", "user", "Harbor fog delayed the boat.")
            rebuild_fts_index(conn)

            service = SearchService(store.path, settings)
            asked_before = len(embedding_server.requests)
            response = service.search(
                conn, SearchRequest("harbor fog", date_from="2025-01-01", date_to="2025-12-31")
            )
            assert len(embedding_server.requests) == asked_before
            assert response["searched_by"] == "words"
            assert "no vectors" in response["warning"].lower()
            assert [hit["id"] for hit in response["results"]] == [new_id]

            # A date range with zero entries at all also skips the embedding server.
            empty = service.search(conn, SearchRequest("harbor", date_from="1990-01-01", date_to="1990-12-31"))
            assert len(embedding_server.requests) == asked_before
            assert empty["results"] == [] and "warning" not in empty and "note" in empty
        finally:
            conn.close()


def test_meaning_and_hybrid_missing_vector_warnings_differ(tmp_path: Path) -> None:
    """Partial missing vectors warn accurately for both hybrid and meaning modes."""
    with FakeEmbeddingServer() as embedding_server:
        db_path = tmp_path / "diary.db"
        conn, _ids = make_diary(db_path)
        try:
            store = VectorStore(vectors_path_for(db_path))
            settings = replace(SETTINGS, api_base=embedding_server.url, query_template="{query}")
            refresh_vectors(conn, store, settings, FakeEmbedder(), WordCounter())
            add_entry(conn, "2024-09-09", "user", "Unembedded note.")
            add_entry(conn, "2024-09-10", "user", "Second unembedded note.")
            rebuild_fts_index(conn)

            service = SearchService(store.path, settings)
            hybrid_res = service.search(conn, SearchRequest("ferry", mode="hybrid"))
            meaning_res = service.search(conn, SearchRequest("ferry", mode="meaning"))
            assert "2 entries" in hybrid_res["warning"] and "words" in hybrid_res["warning"]
            assert "2 entries" in meaning_res["warning"] and "cannot be found" in meaning_res["warning"]
        finally:
            conn.close()


# ── MCP protocol schema and no-numpy startup ─────────────────────────────────


def test_search_diary_schema_exposes_enums_and_protocol_calls_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """search_diary exposes enum values in its MCP schema and both new tools work over MCP."""
    conn, ids = make_diary(tmp_path / "diary.db")
    try:
        service = SearchService(vectors_path_for(tmp_path / "diary.db"), EmbeddingSettings())
        monkeypatch.setattr(server, "_get_db", lambda: conn)
        monkeypatch.setattr(server, "_get_search_service", lambda: service)

        async def run() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            async with create_connected_server_and_client_session(server.mcp._mcp_server) as session:
                tools = {tool.name: tool.inputSchema["properties"] for tool in (await session.list_tools()).tools}
                search_res = await session.call_tool("search_diary", {"query": "grandmother"})
                open_res = await session.call_tool("open_entry", {"id": ids["bread"]})
                search_block = search_res.content[0]
                open_block = open_res.content[0]
                assert isinstance(search_block, TextContent) and isinstance(open_block, TextContent)
                return (
                    tools["search_diary"],
                    json.loads(search_block.text),
                    json.loads(open_block.text),
                )

        props, search_data, open_data = asyncio.run(run())
        assert props["mode"]["enum"] == ["hybrid", "meaning"]
        assert props["level"]["enum"] == ["raw", "summaries", "day", "week", "month", "year"]
        assert props["role"]["enum"] == ["both", "user", "assistant"]
        assert search_data["searched_by"] == "words"
        assert search_data["results"][0]["id"] == ids["bread"]
        assert open_data["id"] == ids["bread"]
    finally:
        conn.close()


def test_server_imports_and_runs_without_numpy_or_tokenizers() -> None:
    """The MCP server module starts and runs older tools and word fallback without numpy or tokenizers."""
    code = (
        "import json, sys; "
        "sys.modules['numpy'] = None; "
        "sys.modules['tokenizers'] = None; "
        "import mcp_server.mcp_server as s; "
        "from diary_core.schema import RawEntry; "
        "from mcp_server.db import get_db_connection, init_db, rebuild_fts_index, upsert_raw_entry; "
        "conn = get_db_connection(':memory:'); "
        "init_db(conn); "
        "eid = upsert_raw_entry(conn, RawEntry('2024-05-01', '10:00:00', 'chat', 'f', 'Quiet morning walk.', 'user')); "
        "rebuild_fts_index(conn); "
        "s._get_db = lambda: conn; "
        "r = json.loads(s.search_diary('morning walk')); "
        "assert r['searched_by'] == 'words' and r['results'][0]['id'] == eid; "
        "e = json.loads(s.open_entry(eid)); "
        "assert e['text'] == 'Quiet morning walk.'; "
        "assert '>>morning<<' in s.search_full_text('morning'); "
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("damaged", ["{broken", "", "null", "[]", '{"summary": 123}'])
def test_a_damaged_summary_does_not_stop_searches(monkeypatch, damaged):
    """One bad row must cost its own summary only."""
    conn, ids = make_diary(":memory:")
    try:
        conn.execute("UPDATE summary SET data_json = ? WHERE level = 'day'", (damaged,))
        monkeypatch.setattr(server, "_get_db", lambda: conn)
        monkeypatch.setattr(server, "_unindexed_cache", None)
        service = SearchService(Path("/nonexistent/diary-vectors.db"), EmbeddingSettings())
        monkeypatch.setattr(server, "_get_search_service", lambda: service)
        answer = json.loads(server.search_diary("grandmother"))
        assert answer["results"][0]["id"] == ids["bread"]
        assert server.open_entry("day:2024-05-01").startswith("ERROR:")
    finally:
        conn.close()


def test_the_catalog_is_read_again_only_after_a_change(monkeypatch):
    """Reading the catalog on every search would cost a second on a network share."""
    conn, _ = make_diary(":memory:")
    reads = []

    def counting(connection):
        reads.append(1)
        return load_catalog(connection)

    monkeypatch.setattr("diary_search.service.load_catalog", counting)
    try:
        service = SearchService(Path("/nonexistent/diary-vectors.db"), EmbeddingSettings())
        service.search(conn, SearchRequest("ferry"))
        service.search(conn, SearchRequest("bread"))
        assert len(reads) == 1
        add_entry(conn, "2024-08-01", "user", "A new entry.")
        service.search(conn, SearchRequest("ferry"))
        assert len(reads) == 2
    finally:
        conn.close()
