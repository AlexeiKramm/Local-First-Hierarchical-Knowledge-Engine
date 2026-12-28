"""
tests/diary_mcp/test_server_startup.py
======================================
Tests how the server is started: mode selection, database location, password, and
real stdio and HTTP sessions with the server running as a separate process.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

import mcp_server.mcp_server as server
from diary_core.schema import SummaryUnit
from mcp_server.auth import PASSWORD_ENV
from mcp_server.db import get_db_connection, init_db, rebuild_fts_index, upsert_summary

PASSWORD = "made-up-test-password"


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record which transport would start, without starting it."""
    calls: list[str] = []
    monkeypatch.delenv(server.DB_PATH_ENV, raising=False)
    monkeypatch.setattr(server, "_DB_PATH", server._DB_PATH)  # restored after the test
    monkeypatch.setenv(PASSWORD_ENV, PASSWORD)
    monkeypatch.setattr(server, "run_http", lambda password: calls.append("http"))
    monkeypatch.setattr(server.mcp, "run", lambda transport: calls.append(transport))
    return calls


@pytest.mark.parametrize(
    ("argv", "expected"), [([], "http"), (["--mode", "http"], "http"), (["--mode", "stdio"], "stdio")]
)
def test_mode_selects_the_transport(started: list[str], argv: list[str], expected: str) -> None:
    server.main(argv)
    assert started == [expected]


def test_unknown_mode_is_refused(started: list[str]) -> None:
    with pytest.raises(SystemExit):
        server.main(["--mode", "carrier-pigeon"])
    assert started == []


@pytest.mark.parametrize("value", [None, "", "  "])
def test_database_defaults_to_the_data_folder(value: str | None) -> None:
    assert server.resolve_db_path(value) == str(server.BASE_DIR / "diary.db")


def test_relative_database_path_counts_from_the_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "other.db").touch()
    monkeypatch.setattr(server, "BASE_DIR", tmp_path / "data")
    assert server.resolve_db_path("other.db") == str(tmp_path / "other.db")


def test_missing_database_stops_the_server_and_creates_no_file(
    started: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "typo.db"
    monkeypatch.setenv(server.DB_PATH_ENV, str(missing))
    with pytest.raises(SystemExit):
        server.main([])
    assert started == [] and not missing.exists()
    assert "does not exist" in capsys.readouterr().err


@pytest.fixture
def without_password(started: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No password in the environment, and an empty project folder without a .env file."""
    monkeypatch.delenv(PASSWORD_ENV)
    monkeypatch.setattr(server, "BASE_DIR", tmp_path / "data")
    return started


def test_http_mode_refuses_to_start_without_a_password(
    without_password: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        server.main([])
    assert stopped.value.code != 0
    assert without_password == []
    assert PASSWORD_ENV in capsys.readouterr().err


def test_http_mode_takes_the_password_from_the_project_env_file(
    without_password: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[str] = []
    monkeypatch.setattr(server, "run_http", received.append)
    (tmp_path / ".env").write_text(f"{PASSWORD_ENV}=from-the-file\n", encoding="utf-8")
    server.main([])
    assert received == ["from-the-file"]


def test_stdio_mode_needs_no_password(without_password: list[str]) -> None:
    server.main(["--mode", "stdio"])
    assert without_password == ["stdio"]


@pytest.fixture
def database(tmp_path: Path) -> Path:
    """A database file with one synthetic summary."""
    path = tmp_path / "diary.db"
    connection = get_db_connection(path)
    init_db(connection)
    upsert_summary(connection, SummaryUnit("year", "2026", "2026-12-31", summary="A calm synthetic year."))
    rebuild_fts_index(connection)
    connection.close()
    return path


async def read_year(session: ClientSession) -> tuple[int, str]:
    """Count the tools and read the synthetic summary through a connected client."""
    await session.initialize()
    tools = (await session.list_tools()).tools
    result = await session.call_tool("get_summary", {"level": "year", "target_dates": ["2026"]})
    return len(tools), json.dumps([block.model_dump(mode="json") for block in result.content])


def test_http_mode_serves_only_clients_with_the_password(database: Path, tmp_path: Path) -> None:
    """Start the real server on a free local port and connect with a real MCP client."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    script = (
        "import mcp_server.mcp_server as s; "
        f"s.HTTP_HOST, s.HTTP_PORT = '127.0.0.1', {port}; s.main(['--mode', 'http'])"
    )
    environment = os.environ | {server.DB_PATH_ENV: str(database), PASSWORD_ENV: PASSWORD}
    log_path = tmp_path / "server.log"
    url = f"http://127.0.0.1:{port}/mcp"

    async def run() -> tuple[int, str]:
        headers = {"Authorization": f"Bearer {PASSWORD}"}
        async with streamablehttp_client(url, headers=headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                return await read_year(session)

    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", script], env=environment, cwd=server.BASE_DIR.parent,
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 60
            while True:
                try:
                    refused = httpx.post(url, json={})
                    break
                except httpx.TransportError:
                    assert process.poll() is None, log_path.read_text(encoding="utf-8")
                    assert time.monotonic() < deadline, "The server did not start in time."
                    time.sleep(0.1)
            wrong = httpx.post(url, json={}, headers={"Authorization": "Bearer something-else"})
            tool_count, text = asyncio.run(asyncio.wait_for(run(), timeout=60))
        finally:
            process.terminate()
            process.wait(timeout=30)

    assert (refused.status_code, wrong.status_code) == (401, 401)
    assert refused.headers["www-authenticate"] == "Bearer"
    assert tool_count == 10
    assert "A calm synthetic year." in text
    assert PASSWORD not in log_path.read_text(encoding="utf-8")


def test_stdio_mode_serves_the_configured_database(database: Path, tmp_path: Path) -> None:
    """Start the server the way the README tells a desktop client to."""
    parameters = StdioServerParameters(
        command=sys.executable, args=[str(Path(server.__file__)), "--mode", "stdio"],
        env={server.DB_PATH_ENV: str(database)}, cwd=tmp_path,
    )

    async def run() -> tuple[int, str]:
        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            return await read_year(session)

    tool_count, text = asyncio.run(asyncio.wait_for(run(), timeout=60))
    assert tool_count == 10
    assert "A calm synthetic year." in text
