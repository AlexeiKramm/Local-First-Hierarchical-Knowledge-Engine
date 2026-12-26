"""Tests for diary_core/llm_client.py, run against a local fake server."""

from __future__ import annotations

import pytest

from diary_core import token_logger
from diary_core.llm_client import LLMClient, LLMError, LLMUnavailableError
from diary_ingestor.llm_client import LLMClient as IngestorClient
from tests.support.fake_llm import FakeLLM


@pytest.fixture(autouse=True)
def token_log(tmp_path, monkeypatch):
    """Keep test calls out of the real token log."""
    path = tmp_path / "tokens.csv"
    monkeypatch.setitem(token_logger.log_api_call.__kwdefaults__, "log_path", path)
    return path


def make_client(fake: FakeLLM, waits: list) -> LLMClient:
    return LLMClient(fake.url, "fake", retry_waits=(5, 15), sleep=waits.append)


def test_complete_returns_text_tokens_and_logs(token_log):
    with FakeLLM(replies=["SUMMARY: hello"]) as fake:
        response = make_client(fake, []).complete("sys", "user")
    assert response.structured == {"summary": "hello"}
    assert response.input_tokens and response.finish_reason == "stop"
    assert len(token_log.read_text().splitlines()) == 2


@pytest.mark.parametrize("status", [429, 502, 503])
def test_busy_server_is_retried(status):
    waits: list = []
    with FakeLLM(replies=[status, "SUMMARY: ok"]) as fake:
        assert make_client(fake, waits).complete("s", "u").structured["summary"] == "ok"
    assert waits == [5]


def test_gives_up_after_the_last_retry():
    waits: list = []
    with FakeLLM(replies=[503, 503, 503]) as fake:
        with pytest.raises(LLMUnavailableError, match="503"):
            make_client(fake, waits).complete("s", "u")
    assert waits == [5, 15]


def test_bad_request_is_not_retried():
    with FakeLLM(replies=[400]) as fake:
        with pytest.raises(LLMError, match="fake status 400"):
            make_client(fake, []).complete("s", "u")
        assert len(fake.calls) == 1


def test_no_server():
    with pytest.raises(LLMUnavailableError):
        LLMClient("http://127.0.0.1:9", "x", retry_waits=()).complete("s", "u")


@pytest.mark.parametrize("choice, message", [
    ({"message": {"content": None}, "finish_reason": "stop"}, "empty answer"),
    ({"message": {"content": "", "reasoning_content": "hm"}, "finish_reason": "length"}, "for thinking"),
    ({}, "Unexpected API response"),
])
def test_unusable_replies(choice, message):
    with FakeLLM(replies=[choice]) as fake:
        with pytest.raises(LLMError, match=message):
            make_client(fake, []).complete("s", "u")


def test_separate_reasoning_is_kept():
    choice = {"message": {"content": "SUMMARY: x", "reasoning_content": "because"}, "finish_reason": "stop"}
    with FakeLLM(replies=[choice]) as fake:
        assert make_client(fake, []).complete("s", "u").parsed.thinking_trace == "because"


def test_base_url_may_end_in_v1():
    assert LLMClient("http://host:1/v1/", "x").api_base == "http://host:1"


def test_ingestor_client_returns_plain_text():
    with FakeLLM(replies=["<think>x</think>other"]) as fake:
        assert IngestorClient(fake.url, "fake").complete("s", "u") == "other"


def test_token_log_creates_its_folder_and_never_fails_a_call(tmp_path):
    token_logger.log_api_call(actual_input_tokens=1, log_path=tmp_path / "logs" / "t.csv")
    assert (tmp_path / "logs" / "t.csv").exists()
    token_logger.log_api_call(actual_input_tokens=1, log_path=tmp_path)  # a folder: cannot be written
