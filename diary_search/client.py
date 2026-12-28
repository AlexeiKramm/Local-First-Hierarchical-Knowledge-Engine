"""
diary_search/client.py
======================
HTTP client for an OpenAI-compatible ``/embeddings`` server using ``http.client``.

Uses ``http.client`` directly so that connection and response timeouts are separate, HTTP
redirects are never followed, and proxy environment variables are ignored.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import time
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from diary_search.types import EmbeddingBackendError, EmbeddingSettings, TextRefusedError

logger = logging.getLogger(__name__)

_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_CONTENT_REFUSALS = frozenset({400, 413, 422})


def _apply_template(template: str, placeholder: str, value: str) -> str:
    """Substitute ``placeholder`` with ``value`` without interpreting braces in ``value``."""
    return template.replace(placeholder, value)


class HttpEmbedder:
    """OpenAI-compatible ``/embeddings`` client built on ``http.client``."""

    def __init__(
        self,
        settings: EmbeddingSettings,
        *,
        timeout_seconds: float,
        retries: int = 2,
        retry_wait_seconds: float = 1.0,
        batch_size: int = 8,
        connect_timeout_seconds: float = 3.0,
    ) -> None:
        """Initialise the HTTP embedding client.

        Args:
            settings: Validated embedding settings with an HTTP(S) ``api_base``.
            timeout_seconds: Maximum wait for a server reply once connected.
            retries: Number of retries after the first attempt on transient errors.
            retry_wait_seconds: Initial delay between retries; doubles after each retry.
            batch_size: Maximum texts sent in one HTTP request.
            connect_timeout_seconds: Maximum wait for the TCP/TLS connection.

        Raises:
            ValueError: If ``settings.api_base`` is not a valid HTTP(S) URL or numeric options
                are out of range.
        """
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not math.isfinite(connect_timeout_seconds) or connect_timeout_seconds <= 0:
            raise ValueError("connect_timeout_seconds must be positive")
        if retries < 0:
            raise ValueError("retries must be non-negative")
        if not math.isfinite(retry_wait_seconds) or retry_wait_seconds < 0:
            raise ValueError("retry_wait_seconds must be non-negative")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        parsed = urlsplit(settings.api_base)
        try:
            port = parsed.port
        except ValueError:
            raise ValueError("api_base must be a valid http(s) URL") from None
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
            raise ValueError("api_base must be a valid http(s) URL")

        self._settings = settings
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = port
        self._endpoint_path = f"{parsed.path.rstrip('/')}/embeddings"
        self._timeout_seconds = float(timeout_seconds)
        self._connect_timeout_seconds = float(connect_timeout_seconds)
        self._retries = retries
        self._retry_wait_seconds = float(retry_wait_seconds)
        self._batch_size = batch_size

        headers = {"Content-Type": "application/json"}
        if settings.api_key:
            headers["Authorization"] = f"Bearer {settings.api_key}"
        self._headers = headers

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed chunk texts in batches after applying ``document_template``.

        Args:
            texts: Chunk texts to embed.

        Returns:
            Unit-norm float32 array of shape ``(len(texts), dimensions)``.

        Raises:
            TextRefusedError: If the server refuses one specific text.
            EmbeddingBackendError: If the server cannot be used or returns an invalid reply.
        """
        if not texts:
            return np.empty((0, self._settings.dimensions), dtype=np.float32)

        templated = [_apply_template(self._settings.document_template, "{text}", text) for text in texts]
        batches: list[np.ndarray] = []
        for start in range(0, len(templated), self._batch_size):
            batch = templated[start : start + self._batch_size]
            batches.append(self._request_batch(batch, batch_offset=start))
        return np.vstack(batches).astype(np.float32, copy=False)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one search query after applying ``query_template``.

        Args:
            query: Search query string.

        Returns:
            Unit-norm float32 array of shape ``(dimensions,)``.

        Raises:
            EmbeddingBackendError: If the server cannot be used or returns an invalid reply.
        """
        templated = _apply_template(self._settings.query_template, "{query}", query)
        return self._request_batch([templated], batch_offset=None)[0]

    def _request_batch(self, batch: list[str], batch_offset: int | None) -> np.ndarray:
        """Send one batch, isolating the offending text on a content refusal."""
        final_status: int | None = None
        try:
            return self._send_with_retries(batch)
        except _FinalHttpError as error:
            final_status = error.status

        if final_status not in _CONTENT_REFUSALS:
            # A wrong address, redirect, or missing login says nothing about any one text.
            raise EmbeddingBackendError(f"HTTP {final_status} from embedding server") from None

        if batch_offset is None:
            raise EmbeddingBackendError(f"HTTP {final_status} from embedding server") from None

        if len(batch) == 1:
            raise TextRefusedError(f"HTTP {final_status} from embedding server", batch_offset) from None

        # Narrow down which item in the batch triggered the refusal without logging text.
        for idx, item in enumerate(batch):
            try:
                self._send_with_retries([item])
            except _FinalHttpError as single_error:
                if single_error.status in _CONTENT_REFUSALS:
                    raise TextRefusedError(
                        f"HTTP {single_error.status} from embedding server",
                        batch_offset + idx,
                    ) from None
                raise EmbeddingBackendError(f"HTTP {single_error.status} from embedding server") from None

        raise EmbeddingBackendError(f"HTTP {final_status} from embedding server") from None

    def _open_connection(self) -> http.client.HTTPConnection:
        """Create an HTTP or HTTPS connection configured with the connect timeout."""
        if self._scheme == "https":
            return http.client.HTTPSConnection(self._host, self._port, timeout=self._connect_timeout_seconds)
        return http.client.HTTPConnection(self._host, self._port, timeout=self._connect_timeout_seconds)

    def _send_once(self, body: bytes) -> tuple[int, bytes]:
        """Execute a single POST request with separate connect and response timeouts."""
        conn = self._open_connection()
        try:
            conn.connect()
            if conn.sock is not None:
                # Switch to the longer response timeout once the server is reachable.
                conn.sock.settimeout(self._timeout_seconds)
            conn.request("POST", self._endpoint_path, body=body, headers=self._headers)
            response = conn.getresponse()
            status = response.status
            if status == 200:
                raw = response.read()
            else:
                # Never retain error response bodies so server replies cannot leak into errors or logs.
                raw = b""
            return status, raw
        finally:
            conn.close()

    def _send_with_retries(self, texts: list[str]) -> np.ndarray:
        """Send one HTTP POST with retries on transient errors and validate the reply."""
        body = json.dumps({"model": self._settings.model, "input": texts}).encode("utf-8")
        last_message = "embedding request failed"

        for attempt in range(self._retries + 1):
            try:
                status, raw = self._send_once(body)
            except TimeoutError:
                # Not repeated: the wait was long already, and a search needs its answer.
                raise EmbeddingBackendError("embedding server did not answer in time") from None
            except (http.client.HTTPException, OSError):
                last_message = "embedding server connection error"
                logger.warning("embedding connection error (attempt %d/%d)", attempt + 1, self._retries + 1)
            else:
                if status == 200:
                    return self._parse_reply(raw, len(texts))
                if status in _RETRYABLE_STATUSES or 500 <= status < 600:
                    last_message = f"HTTP {status} from embedding server"
                    logger.warning(
                        "embedding server returned HTTP %d (attempt %d/%d)",
                        status,
                        attempt + 1,
                        self._retries + 1,
                    )
                else:
                    raise _FinalHttpError(status) from None

            if attempt < self._retries:
                time.sleep(self._retry_wait_seconds * (2**attempt))

        raise EmbeddingBackendError(last_message) from None

    def _parse_reply(self, raw: bytes, expected_count: int) -> np.ndarray:
        """Validate and unit-normalise the JSON embedding response."""
        try:
            payload: Any = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise EmbeddingBackendError("invalid JSON from embedding server") from None

        # OpenAI's format is {"data": [...]}. llama.cpp's own "/embeddings" address, without "/v1",
        # sends the bare list, with each vector wrapped in one more list.
        rows = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise EmbeddingBackendError("unexpected embedding reply structure") from None
        if len(rows) != expected_count:
            raise EmbeddingBackendError(f"unexpected embedding row count: {len(rows)} != {expected_count}") from None

        dims = self._settings.dimensions
        ordered: list[list[float] | None] = [None] * expected_count

        for row in rows:
            if not isinstance(row, dict):
                raise EmbeddingBackendError("unexpected embedding row type") from None
            index = row.get("index")
            if isinstance(index, bool) or not isinstance(index, int) or not (0 <= index < expected_count):
                raise EmbeddingBackendError("invalid embedding index in reply") from None
            if ordered[index] is not None:
                raise EmbeddingBackendError("duplicate embedding index in reply") from None
            embedding = row.get("embedding")
            if isinstance(embedding, list) and len(embedding) == 1 and isinstance(embedding[0], list):
                embedding = embedding[0]
            if not isinstance(embedding, list) or len(embedding) != dims:
                raise EmbeddingBackendError("unexpected embedding vector length") from None
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in embedding):
                raise EmbeddingBackendError("non-numeric embedding value in reply") from None
            ordered[index] = embedding

        if any(vec is None for vec in ordered):
            raise EmbeddingBackendError("missing embedding index in reply") from None

        matrix = np.asarray(ordered, dtype=np.float64)
        if not np.all(np.isfinite(matrix)):
            raise EmbeddingBackendError("non-finite embedding values in reply") from None

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0.0):
            raise EmbeddingBackendError("zero-norm embedding vector in reply") from None

        normalised = (matrix / norms).astype(np.float32)
        if not np.all(np.isfinite(normalised)):
            raise EmbeddingBackendError("non-finite normalised embedding values") from None
        return normalised


class _FinalHttpError(Exception):
    """Internal marker for non-retryable HTTP status codes."""

    def __init__(self, status: int) -> None:
        """Store the HTTP status code."""
        super().__init__(f"HTTP {status}")
        self.status = status
