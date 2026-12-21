"""Minimal OpenAI-compatible stub server for offline adapter tests (no model, deterministic replies).

Replies to /v1/chat/completions with a fixed final answer (no tool call), honours `n`, and
serves /v1/models. Used to exercise AgentDojo / InjecAgent / suite plumbing without a GPU.
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPLY = sys.argv[2] if len(sys.argv) > 2 else "0.9"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "stub", "object": "model"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = int(req.get("n") or 1)
        self._send({
            "id": "x", "object": "chat.completion", "created": 0, "model": req.get("model", "stub"),
            "choices": [{"index": i, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": REPLY}} for i in range(n)],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2 * n, "total_tokens": 10 + 2 * n},
        })


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
