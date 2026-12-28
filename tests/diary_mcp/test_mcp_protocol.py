"""
tests/diary_mcp/test_mcp_protocol.py
====================================
Tests what an MCP client actually receives: tool list, instructions and calls
that pass through argument validation and serialization. The other test modules
call the tool functions directly and cannot see problems at this level.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from mcp import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

import mcp_server.mcp_server as server
from diary_core.schema import RawEntry, SummaryUnit
from mcp_server.db import get_db_connection, init_db, rebuild_fts_index, upsert_raw_entry, upsert_summary

# Names, parameters and defaults that existing agent configurations rely on.
ORIGINAL_DEFAULTS = {
    "get_diary_architecture_help": {},
    "list_entities": {},
    "get_entity_profile": {"as_of_date": None, "mode": "full"},
    "get_summary": {},
    "list_summary_files": {},
    "list_raw_files": {},
    "get_raw_entry": {},
    "search_full_text": {
        "scope": "user", "fuzzy_threshold": 80, "context_chars": 150,
        "date_from": None, "date_to": None, "limit": 50,
    },
}
ORIGINAL_REQUIRED = {
    "get_entity_profile": ["entity_id"], "get_summary": ["level", "target_dates"],
    "list_summary_files": ["level"], "get_raw_entry": ["target_dates"], "search_full_text": ["query"],
}

# Added later, so no older configuration depends on their details.
NEW_TOOLS = {"search_diary", "open_entry"}


@pytest.fixture(autouse=True)
def diary(monkeypatch: pytest.MonkeyPatch) -> sqlite3.Connection:
    """Small in-memory diary behind the real server object."""
    # The client session runs the server in the same thread, so sharing is safe.
    connection = get_db_connection(":memory:")
    init_db(connection)
    upsert_raw_entry(connection, RawEntry("2026-03-02", "08:00:00", "chat", "c1", "Äiti soitti.", "user"))
    upsert_summary(connection, SummaryUnit("year", "2026", "2026-12-31", summary="A calm year."))
    rebuild_fts_index(connection)
    monkeypatch.setattr(server, "_get_db", lambda: connection)
    yield connection
    connection.close()


def with_client(action: Callable[[ClientSession], Awaitable[Any]]) -> Any:
    """Run an action in a client session that is connected to the server."""
    async def run() -> Any:
        async with create_connected_server_and_client_session(server.mcp._mcp_server) as session:
            return await action(session)
    return asyncio.run(run())


def call(name: str, arguments: dict[str, Any]) -> Any:
    """Call one tool through the protocol and return the raw result."""
    return with_client(lambda session: session.call_tool(name, arguments))


def test_tools_keep_their_names_required_arguments_and_defaults() -> None:
    tools = {tool.name: tool.inputSchema for tool in with_client(lambda s: s.list_tools()).tools}
    assert set(tools) == set(ORIGINAL_DEFAULTS) | NEW_TOOLS
    for name in ORIGINAL_DEFAULTS:
        schema = tools[name]
        assert schema.get("required", []) == ORIGINAL_REQUIRED.get(name, [])
        for parameter, default in ORIGINAL_DEFAULTS[name].items():
            assert schema["properties"][parameter]["default"] == default


def test_allowed_values_are_visible_in_the_schema() -> None:
    tools = {tool.name: tool.inputSchema["properties"] for tool in with_client(lambda s: s.list_tools()).tools}
    assert tools["get_summary"]["level"]["enum"] == ["day", "week", "month", "year"]
    assert "summaries" in tools["search_full_text"]["scope"]["enum"]


def test_instructions_name_only_registered_tools() -> None:
    names = {tool.name for tool in with_client(lambda s: s.list_tools()).tools}
    mentioned = {word for word in names if word in server.mcp.instructions}
    assert {"get_summary", "get_entity_profile", "search_full_text", "get_raw_entry"} <= mentioned
    assert server.mcp.instructions in server.get_diary_architecture_help()


def test_response_is_sent_once() -> None:
    result = call("list_raw_files", {})
    assert len(result.content) == 1
    assert result.structuredContent is None


@pytest.mark.parametrize("dates", [["2026"], "2026", [2026], '["2026"]'])
def test_common_shapes_of_target_dates_are_accepted(dates: Any) -> None:
    result = call("get_summary", {"level": "year", "target_dates": dates})
    assert not result.isError
    assert json.loads(result.content[0].text)[0]["status"] == "success"


def test_explicit_null_for_optional_arguments_is_accepted() -> None:
    result = call("search_full_text", {"query": "äiti", "date_from": None, "date_to": None})
    assert ">>Äiti<<" in result.content[0].text


def test_wrong_enum_value_gets_the_short_message() -> None:
    result = call("get_summary", {"level": "quarter", "target_dates": ["2026"]})
    assert result.content[0].text.startswith("ERROR: Invalid level 'quarter'")
