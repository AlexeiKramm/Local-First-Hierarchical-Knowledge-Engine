"""Settings, chunker and embedding client."""

from __future__ import annotations

import json
import logging
import socket
import time
from dataclasses import replace

import numpy as np
import pytest

from diary_search.chunking import make_chunks
from diary_search.client import HttpEmbedder
from diary_search.settings import load_embedding_settings
from diary_search.types import EmbeddingBackendError, EmbeddingSettings, TextRefusedError, date_header
from tests.support.search_fakes import SETTINGS, FakeEmbeddingServer, WordCounter, fake_vector

DAY = "2024-11-08"


# ── Settings ─────────────────────────────────────────────────────────────────

def test_without_any_configuration_search_by_meaning_is_off(tmp_path):
    settings = load_embedding_settings(tmp_path / "none.json", tmp_path / "none.env", {})
    assert settings == EmbeddingSettings() and not settings.enabled


def test_environment_wins_over_env_file_and_that_over_the_config_file(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps({
        "analyzer": {"model": "ignored"},
        "embedding": {"api_base": "http://config", "model": "from-config", "api_key": "k1", "chunk_tokens": 256}}))
    (tmp_path / ".env").write_text("EMBEDDING_MODEL=from-env-file\nEMBEDDING_API_KEY=k2\nEMBEDDING_TOKENIZER_FILE=t.json\n")
    settings = load_embedding_settings(tmp_path / "c.json", tmp_path / ".env", {"EMBEDDING_API_KEY": "k3"})
    assert (settings.api_base, settings.model, settings.api_key) == ("http://config", "from-env-file", "k3")
    assert settings.tokenizer_file == "t.json" and settings.chunk_tokens == 256 and settings.enabled
    assert "k3" not in repr(settings)
    off = load_embedding_settings(tmp_path / "c.json", None, {"EMBEDDING_API_BASE": ""})
    assert off.enabled  # a blank variable counts as not set


@pytest.mark.parametrize(("name", "value"), [
    ("chunk_tokens", "many"), ("chunk_tokens", 0), ("overlap_tokens", 512), ("dimensions", -1), ("tokens", 5),
    ("query_timeout_seconds", 0), ("api_base", "ftp://x"), ("document_template", "no placeholder"),
    ("query_template", "no placeholder"), ("chunk_tokens", True),
])
def test_bad_settings_are_refused_by_name(tmp_path, name, value):
    (tmp_path / "c.json").write_text(json.dumps({"embedding": {name: value}}))
    with pytest.raises(ValueError, match=name):
        load_embedding_settings(tmp_path / "c.json", None, {})


def test_unreadable_config_file_is_an_error_not_a_default(tmp_path):
    (tmp_path / "c.json").write_text("{not json")
    with pytest.raises(ValueError, match="c.json"):
        load_embedding_settings(tmp_path / "c.json", None, {})


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunks_of(text: str, size: int = 40, overlap: int = 5):
    return make_chunks(DAY, text, size, overlap, WordCounter())


def check_chunks(text: str, chunks, size: int = 40) -> None:
    """Check what must hold for every text."""
    covered = set()
    for number, chunk in enumerate(chunks):
        assert chunk.index == number
        assert chunk.text == date_header(DAY) + text[chunk.start:chunk.end]
        assert WordCounter().count(chunk.text) <= size
        covered.update(range(chunk.start, chunk.end))
    assert all(position in covered for position, char in enumerate(text) if not char.isspace())


def test_short_paragraphs_are_packed_and_long_ones_cut_with_overlap():
    short = "one two three\n\nfour five six\n \nseven eight"
    assert [(c.start, c.end) for c in chunks_of(short)] == [(0, len(short))]

    long = " ".join(f"w{n}" for n in range(100))
    text = f"alpha beta\n\n{long}\n\nomega"
    chunks = chunks_of(text)
    check_chunks(text, chunks)
    assert text[chunks[0].start:chunks[0].end] == "alpha beta"
    assert text[chunks[-1].start:chunks[-1].end] == "omega"
    first, second = chunks[1], chunks[2]
    # 40 tokens minus 8 for the header leave 32 words, and the last 5 are repeated.
    assert text[first.start:first.end].split() == [f"w{n}" for n in range(32)]
    assert text[second.start:first.end].split() == [f"w{n}" for n in range(27, 32)]


@pytest.mark.parametrize("text", [
    "", "  \n\n ", "word", "ä ö å\r\n\r\nseuraava kappale", "a\u0308 " * 100, "😀 " * 90, "x" * 500, ("word " * 60 + "\n\n") * 3,
])
def test_every_character_is_covered(text):
    chunks = chunks_of(text)
    check_chunks(text, chunks)
    assert bool(chunks) == bool(text.strip())


def test_a_limit_without_room_for_text_is_refused():
    with pytest.raises(ValueError):
        chunks_of("some text", size=3, overlap=0)


# ── Embedding client ─────────────────────────────────────────────────────────

@pytest.fixture
def server():
    with FakeEmbeddingServer() as running:
        yield running


def client(server, **options) -> HttpEmbedder:
    settings = replace(SETTINGS, api_base=server.url + "/upstream/fake/", api_key="secret",
                       query_template="Q:{query}", document_template="D:{text}")
    return HttpEmbedder(settings, timeout_seconds=options.pop("timeout_seconds", 5.0), retries=options.pop("retries", 1),
                        retry_wait_seconds=0.0, **options)


def test_vectors_come_back_in_order_and_with_length_one(server):
    texts = [f"text number {n} {{query}} {{text}}" for n in range(11)]
    vectors = client(server, batch_size=4).embed_documents(texts)
    expected = np.vstack([fake_vector(f"D:{text}") for text in texts])
    assert vectors.dtype == np.float32 and np.allclose(vectors, expected, atol=1e-5)
    assert [len(payload["input"]) for _, _, payload in server.requests] == [4, 4, 3]
    path, headers, payload = server.requests[0]
    assert path == "/upstream/fake/embeddings" and payload["model"] == "fake"
    assert headers["Authorization"] == "Bearer secret"


def test_query_template_is_used(server):
    vector = client(server).embed_query("where {text}?")
    assert vector.shape == (32,) and server.requests[0][2]["input"] == ["Q:where {text}?"]


def test_no_texts_means_no_request(server):
    assert client(server).embed_documents([]).shape == (0, 32) and server.requests == []


def test_short_outage_is_retried_and_long_one_reported(server):
    server.replies = [503, 200]
    assert client(server, retries=1).embed_query("x").shape == (32,)
    server.replies = [503, 500, 503]
    with pytest.raises(EmbeddingBackendError, match="50"):
        client(server, retries=2).embed_query("x")


def test_a_refused_text_is_named_by_position(server):
    server.replies = [400, 200, 200, 400]  # the batch, then one by one until the culprit
    with pytest.raises(TextRefusedError) as caught:
        client(server, batch_size=4).embed_documents(["a", "b", "c", "d"])
    assert caught.value.position == 2


@pytest.mark.parametrize("status", [401, 403, 404, 307])
def test_a_wrong_address_or_login_blames_no_text(server, status):
    server.replies = [status] * 5
    with pytest.raises(EmbeddingBackendError) as caught:
        client(server).embed_documents(["a", "b"])
    assert not isinstance(caught.value, TextRefusedError)
    assert len(server.requests) == 1  # neither repeated nor followed


@pytest.mark.parametrize("body", [
    b"not json", b"[]", b'{"data": []}', b'{"data": [{"index": 0, "embedding": [1, 2]}]}',
    json.dumps({"data": [{"index": 0, "embedding": [0.0] * 32}]}).encode(),
    json.dumps({"data": [{"index": 5, "embedding": [1.0] * 32}]}).encode(),
    json.dumps({"data": [{"index": 0, "embedding": [float("nan")] * 32}]}).encode(),
    json.dumps({"data": [{"index": 0, "embedding": ["1"] * 32}]}).encode(),
])
def test_senseless_answers_are_refused(server, body):
    server.replies = [body] * 5
    with pytest.raises(EmbeddingBackendError):
        client(server).embed_query("x")


def test_errors_and_logs_hold_neither_text_nor_reply(server, caplog):
    caplog.set_level(logging.DEBUG)
    server.replies = [503, 503, 400]
    for _ in range(2):
        with pytest.raises(EmbeddingBackendError) as caught:
            client(server, retries=1).embed_documents(["private words"])
        assert "private" not in str(caught.value) and "secret" not in str(caught.value)
        assert caught.value.__cause__ is None
    assert "private" not in caplog.text and "secret" not in caplog.text


def test_nobody_listening_fails_fast():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    embedder = HttpEmbedder(replace(SETTINGS, api_base=f"http://127.0.0.1:{port}"), timeout_seconds=30, retries=0)
    started = time.monotonic()
    with pytest.raises(EmbeddingBackendError):
        embedder.embed_query("x")
    assert time.monotonic() - started < 5


def test_a_server_that_accepts_but_never_answers_is_given_up():
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        embedder = HttpEmbedder(
            replace(SETTINGS, api_base=f"http://127.0.0.1:{silent.getsockname()[1]}"), timeout_seconds=0.5, retries=0)
        started = time.monotonic()
        with pytest.raises(EmbeddingBackendError):
            embedder.embed_query("x")
        assert time.monotonic() - started < 5


def test_proxy_settings_are_ignored(server, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    assert client(server).embed_query("x").shape == (32,)
