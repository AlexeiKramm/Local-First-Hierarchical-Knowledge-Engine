"""A tiny OpenAI-compatible HTTP server that stands in for a language model.

Using a real socket instead of a mock means the tests exercise the same request,
retry and parsing code that runs against llama.cpp. Every request is recorded so
a test can count calls and look at the prompts that were sent.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SECTION_NAMES = (
    "TIME_OF_DAY_TEXTURE", "PEAK_MOMENT", "NARRATIVE_THREADS", "SIGNIFICANT_DELTA",
    "PHYSIOLOGICAL_FLAGS", "RELATIONAL_MAP", "ENTITY_MENTIONS", "AVOIDANCE_SIGNALS",
    "GROWTH_MARKERS", "COPING_MECHANISMS", "VALUES_IN_TENSION",
    "SELF_PERCEPTION_SNAPSHOT", "CONTEXT_BRIDGE",
)

_LEVEL_MARKERS = (
    ("classify", "message classifier"),
    ("date", "date extraction"),
    ("notes", "PART OF ONE DAY"),
    ("year", "year-level"),
    ("month", "month-level"),
    ("week", "week-level"),
)


def good_summary(seed: str) -> str:
    """Return a complete, well-formed summary whose text depends on ``seed``."""
    tag = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:10]
    body = "\n\n".join(f"{name}:\n- filler for {name.lower()}" for name in SECTION_NAMES)
    return (
        "OVERALL_VIBE: NEUTRAL\n\n"
        "KEY_EVENTS:\n- [2026-01-05]: Walked, cooked, and read. (medium)\n\n"
        "SCALAR_METRICS:\n  ENERGY_LEVEL: 3\n  SOCIAL_CONNECTEDNESS: 2\n"
        "  FORWARD_MOMENTUM: 4\n  EMOTIONAL_VALENCE: 3\n\n"
        f"{body}\n\nSUMMARY: Synthetic summary {tag}. It has two sentences.\n\n"
        "EMOTIONAL_TONE: Even.\n\nQUESTIONS_RAISED:\n- What comes next?\n"
    )


@dataclass
class Call:
    """One recorded request."""

    kind: str
    chars: int
    prompt: str
    payload: dict


@dataclass
class FakeLLM:
    """Context manager running the fake server on a free local port.

    Attributes:
        replies: Optional queue of canned replies. An ``int`` is sent as that
            HTTP status, a ``str`` as the completion text, and a ``dict`` replaces
            the whole ``choices[0]`` object.
        category: Category returned for every classification request.
        calls: Every request received, in order.
    """

    replies: list = field(default_factory=list)
    category: str = "personal_reflection"
    calls: list[Call] = field(default_factory=list)

    def __enter__(self) -> "FakeLLM":
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                """Keep test output quiet."""

            def do_POST(self) -> None:  # noqa: N802 - name required by http.server
                size = int(self.headers["Content-Length"])
                payload = json.loads(self.rfile.read(size))
                status, body = fake._respond(payload)
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        return self

    def __exit__(self, *_exc) -> None:
        self._server.shutdown()
        self._server.server_close()

    def count(self, kind: str) -> int:
        """Return how many requests of one kind were received."""
        return sum(1 for c in self.calls if c.kind == kind)

    def _respond(self, payload: dict) -> tuple[int, dict]:
        """Record a request and work out the reply."""
        prompt = "\n".join(m["content"] for m in payload["messages"])
        kind = next((k for k, marker in _LEVEL_MARKERS if marker in prompt), "day")
        with self._lock:
            self.calls.append(Call(kind, len(prompt), prompt, payload))
            canned = self.replies.pop(0) if self.replies else None
        if isinstance(canned, int):
            return canned, {"error": {"message": f"fake status {canned}"}}
        if isinstance(canned, dict):
            return 200, {"choices": [canned]}
        text = canned if canned is not None else self._default_reply(kind, prompt)
        return 200, {
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(text) // 4},
        }

    def _default_reply(self, kind: str, prompt: str) -> str:
        """Produce a sensible answer for each kind of request."""
        if kind == "classify":
            return self.category
        if kind == "date":
            snippet = prompt.split("DIARY SNIPPET:", 1)[-1]
            found = re.search(r"\d{4}-\d{2}-\d{2}", snippet)
            return found.group() if found else "NONE"
        if kind == "notes":
            return "- [09:00] Synthetic note."
        return good_summary(prompt)
