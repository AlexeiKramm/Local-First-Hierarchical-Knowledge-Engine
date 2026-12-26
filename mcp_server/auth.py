"""
mcp_server/auth.py
==================
Password protection for HTTP mode. Stdio mode does not use this module's checks,
because there the client starts the server itself and nothing is on the network.
"""

from __future__ import annotations

import hmac
import os
from collections.abc import Awaitable, Callable, MutableMapping
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

PASSWORD_ENV = "DIARY_MCP_PASSWORD"

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class MissingPasswordError(RuntimeError):
    """HTTP mode was requested, but no password is configured."""


def resolve_password(env_file: Path) -> str:
    """Find the password for HTTP mode.

    Args:
        env_file: The project's .env file, used when the environment variable is not set.
            It does not have to exist.

    Returns:
        The password, without surrounding whitespace.

    Raises:
        MissingPasswordError: If neither place has a value. A blank value counts as not set.
    """
    password = os.environ.get(PASSWORD_ENV, "").strip()
    if not password:
        # dotenv_values() only parses the file. load_dotenv() would put every other setting
        # in it into this process as well, where they could start to have an effect.
        password = (dotenv_values(env_file, interpolate=False).get(PASSWORD_ENV) or "").strip()
    if not password:
        raise MissingPasswordError(
            f"HTTP mode needs a password. Set the environment variable {PASSWORD_ENV}, or add "
            f"a line {PASSWORD_ENV}=<password> to {env_file}. To generate one: "
            'python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )
    return password


class BearerAuthMiddleware:
    """Let a request through only if it carries `Authorization: Bearer <password>`.

    This is plain ASGI middleware: it passes `receive` and `send` on unchanged, so streamed
    responses are not buffered.
    """

    def __init__(self, app: ASGIApp, password: str) -> None:
        """Wrap an ASGI app.

        Args:
            app: The app to protect.
            password: The shared secret.

        Raises:
            ValueError: If the password is empty, which would let empty tokens in.
        """
        if not password:
            raise ValueError("The password must not be empty.")
        self._app = app
        self._password = password.encode("utf-8")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI connection."""
        # Lifespan events are startup and shutdown, sent by the web server and not by a client.
        if scope["type"] == "lifespan" or self._is_authorized(scope):
            await self._app(scope, receive, send)
        elif scope["type"] == "http":
            await _send_unauthorized(send)
        else:
            await send({"type": "websocket.close", "code": 1008})

    def _is_authorized(self, scope: Scope) -> bool:
        """Check the Authorization header of a connection."""
        values = [value for name, value in scope["headers"] if name.lower() == b"authorization"]
        if len(values) != 1:
            return False
        scheme, _, token = values[0].partition(b" ")
        # compare_digest takes the same time wherever the first difference is, so response
        # times do not help anyone guess the password piece by piece.
        return scheme.lower() == b"bearer" and hmac.compare_digest(token.strip(), self._password)


async def _send_unauthorized(send: Send) -> None:
    """Send a 401 response that does not say what was wrong with the request."""
    body = b'{"error": "Unauthorized"}'
    await send({
        "type": "http.response.start",
        "status": 401,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"www-authenticate", b"Bearer"),
        ],
    })
    await send({"type": "http.response.body", "body": body})
