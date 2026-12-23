"""OpenAI-compatible client for local vLLM servers (Kaggle open-model runs).

Contract: `chat(system, user, role_tag)` -> (text, LLMCall), plus
`chat_n(...)` -> (texts, LLMCall), which draws n samples in ONE request so the
verifier's Monte-Carlo samples share a prefill and batch on the server.

`base_url` may hold several comma-separated servers; requests are spread over
them round-robin. A value of "$NAME" reads the URL list from env var NAME.
Like the other local backends, there is no provider-side content filter.
"""
from __future__ import annotations

import itertools
import os
import threading
import time

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from infoshield.trace import LLMCall

_RETRYABLE = (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)
_CLIENTS: dict[str, OpenAI] = {}
_CLIENTS_LOCK = threading.Lock()


def resolve_base_urls(base_url: str | None) -> list[str]:
    raw = base_url or "$VLLM_BASE_URL"
    if raw.startswith("$"):
        raw = os.environ.get(raw[1:], "")
    urls = [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]
    if not urls:
        raise RuntimeError(f"No vLLM server URL configured (base_url={base_url!r}).")
    return urls


def _client_for(url: str, timeout: float) -> OpenAI:
    with _CLIENTS_LOCK:
        if url not in _CLIENTS:
            _CLIENTS[url] = OpenAI(api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), base_url=url,
                                   timeout=timeout, max_retries=0)
        return _CLIENTS[url]


class VLLMClient:
    """Chat client for one served model behind one or more vLLM servers."""

    def __init__(self, model: str, base_url: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 1024, timeout: float = 900.0):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._clients = [_client_for(u, timeout) for u in resolve_base_urls(base_url)]
        self._cycle = itertools.cycle(range(len(self._clients)))
        self._cycle_lock = threading.Lock()

    def _next_client(self) -> OpenAI:
        with self._cycle_lock:
            return self._clients[next(self._cycle)]

    @retry(stop=stop_after_attempt(5), wait=wait_exponential(min=2, max=60),
           retry=retry_if_exception_type(_RETRYABLE), reraise=True)
    def _complete(self, system: str, user: str, n: int):
        started = time.perf_counter()
        resp = self._next_client().chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            n=n,
        )
        return resp, (time.perf_counter() - started) * 1000.0

    def _call(self, resp, latency_ms: float, role_tag: str) -> LLMCall:
        usage = resp.usage
        return LLMCall(role=role_tag, provider="vllm", model=self.model,
                       prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                       completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                       latency_ms=latency_ms)

    def chat(self, system: str, user: str, role_tag: str = "agent") -> tuple[str, LLMCall]:
        resp, latency_ms = self._complete(system, user, 1)
        return resp.choices[0].message.content or "", self._call(resp, latency_ms, role_tag)

    def chat_n(self, system: str, user: str, n: int, role_tag: str = "verifier") -> tuple[list[str], LLMCall]:
        resp, latency_ms = self._complete(system, user, n)
        texts = [c.message.content or "" for c in sorted(resp.choices, key=lambda c: c.index)]
        return texts, self._call(resp, latency_ms, role_tag)
