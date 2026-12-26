"""
llm_client.py
=============
Model client for the parsers: short prompt in, short text out.

Requests, retries and error handling come from the shared client in ``diary_core``.
"""
from __future__ import annotations

from typing import Optional

from diary_core import llm_client as core


class LLMClient(core.LLMClient):
    """Shared client with defaults that suit classification and date extraction."""

    def __init__(
        self,
        api_base: str = "http://localhost:8080",
        model_name: str = "local-model",
        api_key: Optional[str] = None,
        timeout: int = 60,
        **options: object,
    ):
        """Create a client. ``options`` are passed on to the shared client."""
        super().__init__(
            api_base, model_name, timeout=timeout, api_key=api_key, app_title="Diary Ingestor", **options,
        )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 20,
        temperature: float = 0.0,
    ) -> str:
        """Send a chat completion request and return the answer text.

        Raises:
            LLMUnavailableError: If the server cannot be reached.
            LLMError: If the reply is unusable.
        """
        response = super().complete(system_prompt, user_prompt, max_tokens, temperature)
        return response.parsed.clean_text

    def test_connection(self) -> str:
        """Return a short status line naming a few of the server's models.

        Raises:
            LLMError: If the server cannot be reached.
        """
        return f"OK — models: {', '.join(self.fetch_models()[:3]) or 'none listed'}"
