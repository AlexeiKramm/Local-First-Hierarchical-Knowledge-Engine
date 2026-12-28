"""Extra unit tests for settings, chunking, token counter loading, and HTTP embedding client."""

from __future__ import annotations

import http.client
import json
import socket
import sys
import time
from dataclasses import replace

import numpy as np
import pytest

from diary_search.chunking import TokenizerCounter, load_token_counter, make_chunks
from diary_search.client import HttpEmbedder
from diary_search.settings import load_embedding_settings
from diary_search.types import (
    EmbeddingBackendError,
    SemanticSearchError,
    TextRefusedError,
    date_header,
)
from tests.support.search_fakes import SETTINGS, FakeEmbeddingServer, WordCounter, fake_vector

DAY = "2024-11-08"


# ── Settings ─────────────────────────────────────────────────────────────────


def test_env_file_does_not_interpolate_variables(tmp_path):
    """Values with dollar signs in .env are read literally without interpolation."""
    env_file = tmp_path / ".env"
    env_file.write_text("SECRET=expanded\nEMBEDDING_API_KEY=raw$SECRET\n", encoding="utf-8")
    settings = load_embedding_settings(tmp_path / "missing.json", env_file, {"SECRET": "from-env"})
    assert settings.api_key == "raw$SECRET"


def test_bad_setting_error_never_leaks_the_value(tmp_path):
    """Error messages name only the setting, never the rejected value."""
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"embedding": {"api_base": "ftp://private-host-name"}}), encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        load_embedding_settings(cfg, None, {})
    assert "api_base" in str(caught.value)
    assert "private-host-name" not in str(caught.value)


def test_config_file_non_object_root_and_section_are_rejected(tmp_path):
    """Non-object JSON roots and non-object embedding sections raise ValueError."""
    bad_root = tmp_path / "list.json"
    bad_root.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="list.json"):
        load_embedding_settings(bad_root, None, {})

    bad_section = tmp_path / "sec.json"
    bad_section.write_text(json.dumps({"embedding": ["not", "an", "object"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="embedding"):
        load_embedding_settings(bad_section, None, {})


def test_https_api_base_and_zero_overlap_are_accepted(tmp_path):
    """HTTPS URLs with ports/paths and zero overlap_tokens are valid."""
    cfg = tmp_path / "c.json"
    cfg.write_text(
        json.dumps({"embedding": {"api_base": "https://example.invalid:8443/v1", "overlap_tokens": 0}}),
        encoding="utf-8",
    )
    settings = load_embedding_settings(cfg, None, {})
    assert settings.api_base == "https://example.invalid:8443/v1"
    assert settings.overlap_tokens == 0


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("overlap_tokens", -1),
        ("ingest_timeout_seconds", 0),
        ("ingest_timeout_seconds", -5.0),
        ("api_base", "http:///no-host"),
        ("api_base", "http://example.invalid?q=1"),
        ("model", "   "),
        ("pooling", ""),
        ("api_key", 123),
    ],
)
def test_additional_invalid_settings_are_rejected_by_name(tmp_path, name, value):
    """Additional edge-case setting types and bounds fail naming the field."""
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"embedding": {name: value}}), encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        load_embedding_settings(cfg, None, {})


# ── Chunking & token counter ─────────────────────────────────────────────────


def test_load_token_counter_missing_file_raises_semantic_search_error(tmp_path):
    """A missing tokenizer file raises SemanticSearchError naming the file."""
    missing = tmp_path / "does-not-exist.json"
    with pytest.raises(SemanticSearchError, match="does-not-exist.json"):
        load_token_counter(missing)


def test_load_token_counter_corrupt_file_raises_semantic_search_error(tmp_path):
    """An unreadable or corrupt tokenizer file raises SemanticSearchError."""
    broken = tmp_path / "broken.json"
    broken.write_text("{not valid tokenizer json", encoding="utf-8")
    with pytest.raises(SemanticSearchError, match="broken.json"):
        load_token_counter(broken)


def test_load_token_counter_missing_package_raises_semantic_search_error(tmp_path, monkeypatch):
    """When the tokenizers package cannot be imported, SemanticSearchError names it."""
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(SemanticSearchError, match="tokenizers"):
        load_token_counter(tmp_path / "any.json")


def test_load_token_counter_with_real_tokenizer_json(tmp_path):
    """A valid Hugging Face tokenizer.json loads into TokenizerCounter and works with make_chunks."""
    from tokenizers import Tokenizer  # type: ignore[import-untyped]
    from tokenizers.models import WordLevel  # type: ignore[import-untyped]
    from tokenizers.pre_tokenizers import Whitespace  # type: ignore[import-untyped]

    vocab = {"[UNK]": 0, "Date": 1, ":": 2, "2024": 3, "-": 4, "11": 5, "08": 6, "alpha": 7, "beta": 8, "gamma": 9}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    counter = load_token_counter(tok_path)
    assert isinstance(counter, TokenizerCounter)
    assert counter.count("alpha beta") == 2
    spans = counter.offsets("alpha beta")
    assert len(spans) == 2
    assert "alpha" in "alpha beta"[spans[0][0] : spans[0][1]]
    assert "beta" in "alpha beta"[spans[1][0] : spans[1][1]]

    long_text = " ".join(["alpha", "beta", "gamma"] * 6)
    chunks = make_chunks(DAY, long_text, chunk_tokens=12, overlap_tokens=2, counter=counter)
    assert len(chunks) > 1
    assert all(counter.count(c.text) <= 12 for c in chunks)
    assert all(c.text == date_header(DAY) + long_text[c.start : c.end] for c in chunks)


def test_make_chunks_validates_bounds():
    """Invalid chunk_tokens or overlap_tokens raise ValueError."""
    counter = WordCounter()
    with pytest.raises(ValueError, match="chunk_tokens"):
        make_chunks(DAY, "hello", 0, 0, counter)
    with pytest.raises(ValueError, match="overlap_tokens"):
        make_chunks(DAY, "hello", 20, -1, counter)
    with pytest.raises(ValueError, match="overlap_tokens"):
        make_chunks(DAY, "hello", 20, 20, counter)


# ── Embedding client ─────────────────────────────────────────────────────────


@pytest.fixture
def server():
    """Run a loopback FakeEmbeddingServer for one test."""
    with FakeEmbeddingServer() as running:
        yield running


def test_single_item_refusal_and_second_batch_refusal_report_global_position(server):
    """TextRefusedError reports the 0-based index across the full input list."""
    settings = replace(SETTINGS, api_base=server.url, api_key="")
    embedder = HttpEmbedder(settings, timeout_seconds=5.0, retries=0, retry_wait_seconds=0.0, batch_size=2)

    server.replies = [413]
    with pytest.raises(TextRefusedError) as single:
        embedder.embed_documents(["only"])
    assert single.value.position == 0

    # Batch 0 ([0, 1]) succeeds; batch 1 ([2, 3]) gets 400; probing item 2 gets 200; item 3 gets 422.
    server.replies = [200, 400, 200, 422]
    with pytest.raises(TextRefusedError) as second_batch:
        embedder.embed_documents(["a", "b", "c", "d"])
    assert second_batch.value.position == 3


def test_empty_api_key_omits_authorization_header_and_root_path(server):
    """Without api_key, no Authorization header is sent and root api_base uses /embeddings."""
    settings = replace(SETTINGS, api_base=server.url, api_key="")
    embedder = HttpEmbedder(settings, timeout_seconds=5.0, retries=0, retry_wait_seconds=0.0)
    vec = embedder.embed_query("hello")
    assert np.allclose(vec, fake_vector(settings.query_template.replace("{query}", "hello")), atol=1e-5)
    path, headers, _payload = server.requests[0]
    assert path == "/embeddings"
    assert "Authorization" not in headers


def test_the_answer_format_of_llama_cpp_itself_is_understood(server):
    """Without "/v1" in the address, llama.cpp sends a bare list with nested vectors."""
    rows = [{"index": i, "embedding": [fake_vector(text).tolist()]} for i, text in enumerate(["b", "a"])]
    server.replies = [json.dumps(rows[::-1]).encode()]
    embedder = HttpEmbedder(replace(SETTINGS, api_base=server.url), timeout_seconds=5.0, retries=0)
    assert np.allclose(embedder.embed_documents(["b", "a"]), np.vstack([fake_vector("b"), fake_vector("a")]), atol=1e-5)

    two_vectors = [{"index": 0, "embedding": [[1.0] * 32, [1.0] * 32]}]  # one per token: pooling is off
    server.replies = [json.dumps(two_vectors).encode()]
    with pytest.raises(EmbeddingBackendError):
        embedder.embed_query("x")


def test_a_server_that_hangs_is_asked_only_once():
    """Repeating a request that ran into the time limit would multiply the wait."""
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        settings = replace(SETTINGS, api_base=f"http://127.0.0.1:{silent.getsockname()[1]}")
        started = time.monotonic()
        with pytest.raises(EmbeddingBackendError, match="in time"):
            HttpEmbedder(settings, timeout_seconds=0.6, retries=5, retry_wait_seconds=0.0).embed_query("x")
        assert time.monotonic() - started < 1.5


def test_rate_limit_429_is_retried(server):
    """HTTP 429 is treated as transient and retried."""
    settings = replace(SETTINGS, api_base=server.url)
    embedder = HttpEmbedder(settings, timeout_seconds=5.0, retries=1, retry_wait_seconds=0.0)
    server.replies = [429, 200]
    assert embedder.embed_query("x").shape == (32,)
    assert len(server.requests) == 2


def test_separate_connect_and_response_timeouts_are_applied(server, monkeypatch):
    """Connection opens with connect_timeout_seconds and switches to timeout_seconds after connect."""
    seen: dict[str, float | None] = {"init_timeout": None, "post_connect_timeout": None}
    real_cls = http.client.HTTPConnection

    class RecordingConnection(real_cls):
        def __init__(self, host, port=None, timeout=None, **kwargs):
            seen["init_timeout"] = timeout
            super().__init__(host, port=port, timeout=timeout, **kwargs)

        def request(self, method, url, body=None, headers=None, **kwargs):
            if self.sock is not None:
                seen["post_connect_timeout"] = self.sock.gettimeout()
            super().request(method, url, body=body, headers=headers or {}, **kwargs)

    monkeypatch.setattr(http.client, "HTTPConnection", RecordingConnection)
    settings = replace(SETTINGS, api_base=server.url)
    embedder = HttpEmbedder(
        settings,
        timeout_seconds=12.5,
        connect_timeout_seconds=1.25,
        retries=0,
        retry_wait_seconds=0.0,
    )
    assert embedder.embed_query("x").shape == (32,)
    assert seen == {"init_timeout": 1.25, "post_connect_timeout": 12.5}


def test_https_scheme_uses_https_connection(monkeypatch):
    """An https:// api_base constructs an HTTPSConnection."""
    used_https = False

    class FakeHTTPSConnection:
        def __init__(self, host, port=None, timeout=None):
            nonlocal used_https
            used_https = True
            self.sock = None

        def connect(self):
            raise OSError("no live network")

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", FakeHTTPSConnection)
    settings = replace(SETTINGS, api_base="https://example.invalid/v1")
    embedder = HttpEmbedder(settings, timeout_seconds=2.0, retries=0, retry_wait_seconds=0.0)
    with pytest.raises(EmbeddingBackendError):
        embedder.embed_query("x")
    assert used_https


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_seconds": 0.0},
        {"timeout_seconds": 1.0, "connect_timeout_seconds": 0.0},
        {"timeout_seconds": 1.0, "retries": -1},
        {"timeout_seconds": 1.0, "retry_wait_seconds": -0.5},
        {"timeout_seconds": 1.0, "batch_size": 0},
    ],
)
def test_client_rejects_invalid_options(kwargs):
    """Invalid numeric options to HttpEmbedder raise ValueError."""
    with pytest.raises(ValueError):
        HttpEmbedder(SETTINGS, **kwargs)
