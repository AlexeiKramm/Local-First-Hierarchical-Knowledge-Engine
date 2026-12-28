"""Fakes for the search tests: a small made-up diary, a deterministic embedder and a loopback server."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from diary_core.schema import RawEntry, SummaryUnit
from diary_search.types import EmbeddingBackendError, EmbeddingSettings, TextRefusedError
from mcp_server.db import get_db_connection, init_db, rebuild_fts_index, upsert_raw_entry, upsert_summary

DIMENSIONS = 32
SETTINGS = EmbeddingSettings(
    api_base="http://127.0.0.1:9", model="fake", model_sha256="0" * 64, dimensions=DIMENSIONS,
    chunk_tokens=40, overlap_tokens=5, query_timeout_seconds=2.0, ingest_timeout_seconds=5.0,
)
_WORD = re.compile(r"\w+|[^\w\s]")


class WordCounter:
    """Counts words and punctuation marks, plus one special token."""

    def count(self, text: str) -> int:
        """Return the number of tokens."""
        return len(_WORD.findall(text)) + 1

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Return the place of each token."""
        return [match.span() for match in _WORD.finditer(text)]


def fake_vector(text: str, dimensions: int = DIMENSIONS) -> np.ndarray:
    """Add up one fixed random direction per word, so texts that share words are similar."""
    total = np.zeros(dimensions)
    for word in re.findall(r"\w+", text.lower()) or [text]:
        seed = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")
        total += np.random.default_rng(seed).standard_normal(dimensions)
    return (total / np.linalg.norm(total)).astype(np.float32)


class FakeEmbedder:
    """Embeds without a server, and can fail on purpose.

    Attributes:
        sent: Every chunk text that was embedded successfully.
        fail_after: Raise EmbeddingBackendError once this many texts were embedded; None = never.
        refuse: Refuse texts that contain this string.
        twist: Added to every vector, to imitate another model behind the same name.
    """

    def __init__(self, fail_after: int | None = None, refuse: str | None = None, twist: float = 0.0) -> None:
        """Set how to fail."""
        self.sent: list[str] = []
        self.fail_after, self.refuse, self.twist = fail_after, refuse, twist

    def _vector(self, text: str) -> np.ndarray:
        vector = fake_vector(text) + self.twist * fake_vector("another model altogether")
        return (vector / np.linalg.norm(vector)).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed texts, or fail."""
        for position, text in enumerate(texts):
            if self.refuse and self.refuse in text:
                raise TextRefusedError("HTTP 400 from embedding server", position)
        if self.fail_after is not None and len(self.sent) + len(texts) > self.fail_after:
            raise EmbeddingBackendError("embedding server connection error")
        self.sent += texts
        return np.vstack([self._vector(text) for text in texts])

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query."""
        if self.fail_after == 0:
            raise EmbeddingBackendError("embedding server connection error")
        return self._vector(query)


class FakeEmbeddingServer:
    """An OpenAI-style /embeddings endpoint on loopback.

    Attributes:
        requests: (path, headers, payload) of every request.
        replies: HTTP status codes or raw bodies to answer with first, before normal answers.
    """

    def __init__(self) -> None:
        """Start serving on a free port."""
        self.requests: list[tuple[str, dict[str, str], dict]] = []
        self.replies: list[int | bytes] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                """Stay quiet."""

            def do_POST(self) -> None:
                """Answer one embedding request."""
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, dict(self.headers), payload))
                reply = outer.replies.pop(0) if outer.replies else 200
                if isinstance(reply, bytes):
                    status, body = 200, reply
                elif reply != 200:
                    status, body = reply, b'{"error": "secret diary words"}'
                else:
                    rows = [{"index": i, "embedding": (3 * fake_vector(text)).tolist()}
                            for i, text in enumerate(payload["input"])]
                    status, body = 200, json.dumps({"data": rows[::-1]}).encode()
                self.send_response(status)
                if status == 307:
                    self.send_header("Location", "http://127.0.0.1:9/elsewhere")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def __enter__(self) -> FakeEmbeddingServer:
        """Return the running server."""
        return self

    def __exit__(self, *_args: object) -> None:
        """Stop serving."""
        self._server.shutdown()
        self._server.server_close()


FILLER = "Nothing much happened after that and we went to bed early. " * 20
RAW = {
    "old": ("2022-05-01", "user", "ferry ferry ferry ferry to the island"),
    "wind": ("2024-05-01", "user", "The ferry was cancelled because of the wind. " + FILLER),
    "reply": ("2024-05-01", "assistant", "It sounds like the ferry spoiled your plans. " + FILLER),
    "storm": ("2024-06-10", "user", "Boat trip ruined by the storm. " + FILLER),
    "bread": ("2024-07-20", "user", "Baked rye bread with grandmother."),
}
SUMMARIES = [
    ("day", "2024-05-01", "2024-05-01", "A day of waiting for a ferry."),
    ("week", "2024-04-29", "2024-05-05", "The week of the ferry."),
    ("month", "2024-05", "2024-05-31", "A windy month with a ferry."),
    ("year", "2024", "2024-12-31", "A year of travel by ferry."),
]


def add_entry(conn: sqlite3.Connection, day: str, role: str, text: str, time: str = "10:00:00") -> str:
    """Add one raw entry and return its id. The search index is not updated."""
    return upsert_raw_entry(conn, RawEntry(day, time, "chat", "made-up.json", text, role))


def make_diary(path: Path | str) -> tuple[sqlite3.Connection, dict[str, str]]:
    """Create the made-up diary, with its search index.

    Returns:
        The open connection, and the entry ids by the names in ``RAW``.
    """
    conn = get_db_connection(path)
    init_db(conn)
    ids = {name: add_entry(conn, *entry) for name, entry in RAW.items()}
    for level, start, end, text in SUMMARIES:
        upsert_summary(conn, SummaryUnit(level, start, end, summary=text))
    rebuild_fts_index(conn)
    return conn, ids
