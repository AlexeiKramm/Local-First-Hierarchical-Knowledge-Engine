"""
tests/diary_mcp/test_auth.py
============================
Tests the password check of HTTP mode and where the password is read from.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from mcp_server.auth import PASSWORD_ENV, BearerAuthMiddleware, MissingPasswordError, resolve_password

PASSWORD = "made-up-test-password"
CHUNKS = [
    {"type": "http.response.start", "status": 200, "headers": []},
    {"type": "http.response.body", "body": b"one", "more_body": True},
    {"type": "http.response.body", "body": b"two"},
]


def call(scope_type: str, *authorization: bytes) -> tuple[list[str], list[dict[str, Any]]]:
    """Send one connection through the middleware to an app that streams two chunks.

    Returns:
        The connection types that reached the app, and the messages sent back.
    """
    reached: list[str] = []
    sent: list[dict[str, Any]] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        reached.append(scope["type"])
        for chunk in CHUNKS:
            await send(chunk)

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b""}

    async def send(message: Any) -> None:
        sent.append(message)

    scope: dict[str, Any] = {"type": scope_type}
    if scope_type != "lifespan":  # lifespan scopes have no headers
        scope["headers"] = [(b"host", b"x")] + [(b"authorization", value) for value in authorization]
    asyncio.run(BearerAuthMiddleware(app, PASSWORD)(scope, receive, send))
    return reached, sent


@pytest.mark.parametrize("scheme", [b"Bearer", b"bearer"])
def test_right_password_passes_the_streamed_response_through(scheme: bytes) -> None:
    assert call("http", scheme + b" " + PASSWORD.encode()) == (["http"], CHUNKS)


@pytest.mark.parametrize(
    "authorization",
    [
        [],
        [b""],
        [b"Bearer"],
        [b"Bearer "],
        [b"Bearer wrong"],
        [b"Bearer made-up-test-passwor"],
        [b"Bearer made-up-test-password2"],
        [b"Bearer \xff\xfe"],
        [b"Basic made-up-test-password"],
        [b"made-up-test-password"],
        [b"Bearer made-up-test-password", b"Bearer wrong"],
    ],
)
def test_anything_else_is_refused_without_reaching_the_app(authorization: list[bytes]) -> None:
    reached, (start, body) = call("http", *authorization)
    assert reached == []
    assert start["status"] == 401
    assert dict(start["headers"])[b"www-authenticate"] == b"Bearer"
    assert body["body"] == b'{"error": "Unauthorized"}'


def test_startup_and_shutdown_events_need_no_password() -> None:
    assert call("lifespan")[0] == ["lifespan"]


def test_websocket_without_password_is_closed() -> None:
    assert call("websocket") == ([], [{"type": "websocket.close", "code": 1008}])


def test_empty_password_is_not_accepted_as_configuration() -> None:
    with pytest.raises(ValueError):
        BearerAuthMiddleware(lambda *_: None, "")


@pytest.fixture
def env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A .env file with a password and another setting, and no password in the environment."""
    monkeypatch.delenv(PASSWORD_ENV, raising=False)
    monkeypatch.delenv("DIARY_TEST_OTHER", raising=False)
    path = tmp_path / ".env"
    path.write_text(f"DIARY_TEST_OTHER=1\n{PASSWORD_ENV}=from-the-file\n", encoding="utf-8")
    return path


def test_env_file_supplies_only_the_password(env_file: Path) -> None:
    assert resolve_password(env_file) == "from-the-file"
    assert "DIARY_TEST_OTHER" not in os.environ
    assert PASSWORD_ENV not in os.environ


def test_environment_variable_takes_priority(env_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PASSWORD_ENV, "from-the-environment")
    assert resolve_password(env_file) == "from-the-environment"


def test_blank_environment_variable_counts_as_not_set(env_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PASSWORD_ENV, "  ")
    assert resolve_password(env_file) == "from-the-file"


@pytest.mark.parametrize("content", [None, "", "OTHER=1\n", f"{PASSWORD_ENV}=\n", f"{PASSWORD_ENV}\n"])
def test_missing_password_explains_how_to_set_one(env_file: Path, content: str | None) -> None:
    if content is None:
        env_file.unlink()
    else:
        env_file.write_text(content, encoding="utf-8")
    with pytest.raises(MissingPasswordError, match=PASSWORD_ENV) as error:
        resolve_password(env_file)
    assert str(env_file) in str(error.value)
