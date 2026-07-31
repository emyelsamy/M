"""A minimal stand-in for the Messages API, so fanout can be driven end to end.

This does NOT validate anything about the real API. It validates fanout's own
plumbing: that the SDK accepts the params we build, that the beta endpoint is
routed to, that cache/usage fields round-trip into result rows, and that the
retry / refusal / resume paths behave on real HTTP.

It deliberately misbehaves in three ways so those paths get exercised:
  - the first request for a given prefix is a cache WRITE, later ones are READS
  - one record always refuses
  - one record fails with a 500 twice, then succeeds
"""

import hashlib
import json
import random
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

PREFIX_SEEN: dict[str, bool] = {}
ATTEMPTS: dict[str, int] = {}
LOCK = threading.Lock()

SENTIMENTS = ["positive", "negative", "mixed", "neutral"]
SEVERITIES = ["none", "low", "medium", "high"]
TOPICS = ["shipping", "quality", "price", "support", "fit"]


def classify(text: str) -> dict:
    """Deterministic pseudo-classification so output is stable across runs."""
    seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    return {
        "sentiment": rng.choice(SENTIMENTS),
        "topics": rng.sample(TOPICS, rng.randint(1, 2)),
        "severity": rng.choice(SEVERITIES),
        "confident": rng.random() > 0.2,
    }


def record_no(text: str) -> int:
    match = re.search(r"#(\d+)", text)
    return int(match.group(1)) if match else -1


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the demo output clean
        pass

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length) or b"{}")

        system = req.get("system") or []
        prefix_text = system[0]["text"] if system else ""
        prefix_tokens = max(1, len(prefix_text) // 4)
        user_text = req["messages"][0]["content"] if req.get("messages") else ""
        unique_tokens = max(1, len(user_text) // 4)

        if self.path.endswith("/count_tokens"):
            self._send(200, {"input_tokens": prefix_tokens + unique_tokens})
            return

        # Cache simulation, keyed on the exact prefix bytes — the same thing the
        # real API keys on. A single byte of drift here would show up as a miss.
        key = hashlib.sha256(prefix_text.encode()).hexdigest()
        cached = bool(system) and system[0].get("cache_control") is not None
        with LOCK:
            first = cached and not PREFIX_SEEN.get(key)
            if cached:
                PREFIX_SEEN[key] = True

        usage = {
            "input_tokens": unique_tokens if cached else prefix_tokens + unique_tokens,
            "output_tokens": 0,
            "cache_creation_input_tokens": prefix_tokens if first else 0,
            "cache_read_input_tokens": 0 if (first or not cached) else prefix_tokens,
        }

        # The cache pre-warm: max_tokens 0, no content back.
        if req.get("max_tokens") == 0:
            self._send(200, {
                "id": "msg_prewarm", "type": "message", "role": "assistant",
                "model": req["model"], "content": [], "stop_reason": "max_tokens",
                "stop_sequence": None, "usage": usage,
            })
            return

        n = record_no(user_text)

        # Record 7 always refuses: HTTP 200, empty content.
        if n == 7:
            self._send(200, {
                "id": "msg_refusal", "type": "message", "role": "assistant",
                "model": req["model"], "content": [], "stop_reason": "refusal",
                "stop_sequence": None,
                "stop_details": {"type": "refusal", "category": "cyber",
                                 "explanation": "declined"},
                "usage": usage,
            })
            return

        # Record 13 fails twice with a 500, then succeeds — exercises retry.
        if n == 13:
            with LOCK:
                ATTEMPTS[user_text] = ATTEMPTS.get(user_text, 0) + 1
                tries = ATTEMPTS[user_text]
            if tries <= 2:
                self._send(500, {"type": "error",
                                 "error": {"type": "api_error", "message": "overloaded"}})
                return

        text = json.dumps(classify(user_text))
        usage["output_tokens"] = max(1, len(text) // 4)
        self._send(200, {
            "id": "msg_ok", "type": "message", "role": "assistant",
            "model": req["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn", "stop_sequence": None, "usage": usage,
        })


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8787), Handler).serve_forever()
