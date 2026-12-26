"""
llm_client.py
=============
The one HTTP client for every model call in the project.

Works with any OpenAI-compatible endpoint: a local llama.cpp / llama-swap server
or a cloud API. Uses only the standard library. A client holds no connection
state, so one instance can be shared between worker threads.

This module covers transport (requests, retries, token counts). Turning the
model's text into fields is done in ``response_parser``.
"""

from __future__ import annotations

import http.client
import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

from .response_parser import SECTION_LABELS, parse_json_format, parse_section_format
from .thinking_parser import ParsedResponse, strip_thinking
from .token_logger import log_api_call

__all__ = ["SECTION_LABELS", "LLMClient", "LLMError", "LLMResponse", "LLMUnavailableError"]

logger = logging.getLogger(__name__)

# Seconds to wait before each new attempt. The length of the tuple sets the number of retries.
RETRY_WAITS: tuple[float, ...] = (5, 15)

# Busy, restarting or loading a model: worth another try. Other 4xx codes are not.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class LLMError(RuntimeError):
    """A model call failed in a way that retrying will not fix."""


class LLMUnavailableError(LLMError):
    """The server could not be reached or stayed busy through every retry."""


@dataclass
class LLMResponse:
    """The result of one completion.

    Attributes:
        parsed: Answer text and thinking trace, separated.
        structured: Fields recognised in the answer.
        raw_completion: Text exactly as returned.
        elapsed_seconds: Wall time including retries.
        input_tokens: Prompt tokens reported by the server, if any.
        output_tokens: Completion tokens reported by the server, if any.
        finish_reason: "stop", "length" (cut off at max_tokens), or None.
    """

    parsed: ParsedResponse
    structured: dict
    raw_completion: str
    elapsed_seconds: float
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    finish_reason: Optional[str] = None


class LLMClient:
    """Thin wrapper around an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        api_base: str,
        model_name: str,
        timeout: int = 600,
        api_key: Optional[str] = "",
        app_title: str = "Diary Analyzer",
        retry_waits: Optional[tuple[float, ...]] = None,
        reasoning_effort: str = "",
        sleep: Callable[[float], None] = time.sleep,
    ):
        """Create a client.

        Args:
            api_base: Server address. A trailing "/v1" is accepted and removed,
                because it is added to every request path.
            model_name: Model id to request.
            timeout: Seconds to wait for a reply.
            api_key: Bearer token, or empty for local servers.
            app_title: Name shown in OpenRouter's usage pages.
            retry_waits: Seconds to wait before each retry. Defaults to RETRY_WAITS.
            reasoning_effort: How much the model may think, such as "none", "low" or "high".
                Empty sends nothing, so the server decides.
            sleep: Injected so tests do not have to wait.
        """
        self.api_base = api_base.rstrip("/").removesuffix("/v1")
        self.model_name = model_name
        self.timeout = timeout
        self.api_key = api_key or ""
        self.app_title = app_title
        self._retry_waits = RETRY_WAITS if retry_waits is None else retry_waits
        self.reasoning_effort = reasoning_effort
        self._sleep = sleep

    def _make_headers(self) -> dict[str, str]:
        """Return request headers, with authorisation when a key is set."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            # OpenRouter attribution headers
            headers["HTTP-Referer"] = "http://localhost"
            headers["X-Title"] = self.app_title
        return headers

    # ── Transport ──────────────────────────────────────────────────────────

    def _request(self, path: str, payload: Optional[dict] = None, timeout: Optional[int] = None) -> dict:
        """Send one HTTP request and decode the JSON reply.

        Raises:
            LLMUnavailableError: Connection problem, timeout or a retryable status.
            LLMError: Any other HTTP error, or a reply that is not JSON.
        """
        request = urllib.request.Request(
            self.api_base + path,
            data=None if payload is None else json.dumps(payload).encode("utf-8"),
            headers=self._make_headers(),
            method="GET" if payload is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            message = f"API error {exc.code}: {_error_message(exc)}"
            if exc.code in RETRYABLE_STATUS:
                raise LLMUnavailableError(message) from exc
            raise LLMError(message) from exc
        except (OSError, http.client.HTTPException) as exc:
            # URLError, timeouts and dropped connections are all OSError.
            raise LLMUnavailableError(f"Cannot reach {self.api_base}: {exc}") from exc
        except ValueError as exc:
            raise LLMError(f"Server returned invalid JSON: {exc}") from exc

    def _request_with_retry(self, path: str, payload: dict) -> dict:
        """Call ``_request`` again after each configured wait while the server is unavailable."""
        for wait in self._retry_waits:
            try:
                return self._request(path, payload)
            except LLMUnavailableError as exc:
                logger.warning("%s. Trying again in %ss.", exc, wait)
                self._sleep(wait)
        return self._request(path, payload)

    # ── Models ─────────────────────────────────────────────────────────────

    def fetch_models_detailed(self) -> list[dict]:
        """Return the metadata objects from /v1/models.

        OpenRouter includes context length and pricing. Local servers may return
        only the id.

        Raises:
            LLMError: If the list cannot be fetched.
        """
        return self._request("/v1/models", timeout=min(self.timeout, 30)).get("data", [])

    def fetch_models(self) -> list[str]:
        """Return the model ids offered by the server."""
        return [m["id"] for m in self.fetch_models_detailed()]

    def test_connection(self) -> bool:
        """Return True if the server answers, otherwise raise LLMError."""
        self.fetch_models()
        return True

    # ── Completion ─────────────────────────────────────────────────────────

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.3,
        output_format: str = "section",
        estimated_input_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Send a chat completion and parse the answer.

        Args:
            system_prompt: The system message.
            user_prompt: The user message.
            max_tokens: Upper limit for the answer, thinking included.
            temperature: Sampling temperature.
            output_format: "section" for labelled text, or "json" to try JSON first.
            estimated_input_tokens: Caller's estimate, stored in the token log so the
                estimate can be compared with the real count.

        Returns:
            The parsed response.

        Raises:
            LLMUnavailableError: The server stayed unreachable through all retries.
            LLMError: The request was refused or the reply was unusable.
        """
        started = time.perf_counter()
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        data = self._request_with_retry("/v1/chat/completions", payload)
        elapsed = time.perf_counter() - started

        raw, reasoning, finish_reason = _read_choice(data)
        parsed = strip_thinking(raw)
        parsed.thinking_trace = parsed.thinking_trace or reasoning

        structured = parse_json_format(parsed.clean_text) if output_format == "json" else {}
        structured = structured or parse_section_format(parsed.clean_text)

        usage = data.get("usage") or {}
        input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
        output_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
        log_api_call(
            estimated_input_tokens=estimated_input_tokens,
            actual_input_tokens=input_tokens,
            actual_output_tokens=output_tokens,
            char_count=len(system_prompt) + 1 + len(user_prompt),
            model=self.model_name,
        )
        return LLMResponse(
            parsed=parsed,
            structured=structured,
            raw_completion=raw,
            elapsed_seconds=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
        )


def _read_choice(data: dict) -> tuple[str, Optional[str], Optional[str]]:
    """Pull answer text, separate reasoning text and finish reason out of a reply.

    Error messages name the shape of the reply, not its content, because the
    content may quote the diary and messages end up in logs.

    Raises:
        LLMError: If there is no answer text.
    """
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        detail = (data.get("error") or {}) if isinstance(data, dict) else {}
        note = detail.get("message", "") if isinstance(detail, dict) else str(detail)
        raise LLMError(f"Unexpected API response shape. {note}".strip()) from exc

    finish_reason = choice.get("finish_reason")
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    content = message.get("content")
    if not content:
        if reasoning and finish_reason == "length":
            raise LLMError("The model used all of max_tokens for thinking and gave no answer")
        raise LLMError(f"The model returned an empty answer (finish_reason={finish_reason})")
    return content, reasoning, finish_reason


def _error_message(exc: urllib.error.HTTPError) -> str:
    """Return the server's own error text, or the status phrase if there is none."""
    body = exc.read().decode("utf-8", errors="replace")
    try:
        error = json.loads(body).get("error", body)
    except (ValueError, AttributeError):
        error = body
    text = error.get("message", "") if isinstance(error, dict) else str(error)
    return (text or exc.reason or "")[:500]
