"""A thin LLM interface with three implementations and a spending cap.

- `StubLLM`: deterministic and offline. It answers by quoting the first sentence of the first
  passage it is shown. It exists to test the pipeline, the citation checker and the metric code.
  It says nothing about what a real model would do.
- `OpenAICompatLLM`: any server that speaks the OpenAI chat-completions protocol (hosted APIs,
  llama.cpp `llama-server`, vLLM, Ollama...). The API key, if the server wants one, is read from an
  environment variable, never from a file of this repository. It is only constructed by an
  explicit command line choice.
- `GuardedLLM`: wraps any of them with a `CostGuard` (`--max-usd`). Prices are never built in:
  they are passed by the caller, so no figure here can go stale or be wrong.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Protocol

GUARD_CHARS_PER_TOKEN = 3


def estimate_tokens(text: str, chars_per_token: float = 4) -> int:
    """Rough token count (characters / 4, rounded up). Used for budgets and the stub only."""
    return math.ceil(len(text) / chars_per_token)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResult:
    text: str
    usage: Usage
    model: str


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int) -> LLMResult: ...


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens, supplied by the caller (from the provider's price page)."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input_per_mtok + usage.output_tokens * self.output_per_mtok
        ) / 1_000_000


ZERO_PRICING = Pricing(0.0, 0.0)


class BudgetExceeded(RuntimeError):
    pass


class CostGuard:
    """Refuses a call when the worst case of that call would take the total past `max_usd`.

    Worst case = estimated prompt tokens at the input price + `max_tokens` at the output price.
    The prompt estimate is deliberately pessimistic (`GUARD_CHARS_PER_TOKEN`, French text and legal
    vocabulary tokenise worse than 4 chars/token); `spent` is updated with the provider's real usage,
    or with the worst case when the call raised or reported no usage.
    """

    def __init__(self, max_usd: float, pricing: Pricing):
        if max_usd < 0:
            raise ValueError("max_usd must be >= 0")
        self.max_usd = max_usd
        self.pricing = pricing
        self.spent = 0.0

    def check(self, prompt_tokens: int, max_tokens: int) -> None:
        worst = self.pricing.cost(Usage(prompt_tokens, max_tokens))
        if self.spent + worst > self.max_usd:
            raise BudgetExceeded(
                f"cap {self.max_usd:.4f} USD: spent {self.spent:.4f} + worst case of the next "
                f"call {worst:.4f} would exceed it"
            )

    def add(self, usage: Usage) -> float:
        c = self.pricing.cost(usage)
        self.spent += c
        return c


class GuardedLLM:
    def __init__(self, inner: LLM, guard: CostGuard):
        self.inner = inner
        self.guard = guard
        self.name = inner.name
        self.last_cost = 0.0

    def complete(self, system: str, user: str, max_tokens: int) -> LLMResult:
        # `extra_body` is merged over the request, so it can raise the output limit
        extra = getattr(self.inner, "extra_body", {})
        raised = [extra.get(k) for k in ("max_tokens", "max_completion_tokens")]
        worst = Usage(
            estimate_tokens(system, GUARD_CHARS_PER_TOKEN)
            + estimate_tokens(user, GUARD_CHARS_PER_TOKEN),
            int(max([max_tokens, *(n for n in raised if isinstance(n, int | float))])),
        )
        self.guard.check(worst.input_tokens, worst.output_tokens)
        try:
            res = self.inner.complete(system, user, max_tokens)
        except Exception:
            # a call that failed here (read timeout, unreadable reply) may still be billed
            self.last_cost = self.guard.add(worst)
            raise
        reported = res.usage.input_tokens or res.usage.output_tokens
        self.last_cost = self.guard.add(res.usage if reported else worst)
        return res


_PASSAGE_RE = re.compile(r'<passage id="([^"]+)"[^>]*>\n(.*?)\n</passage>', re.DOTALL)
_SENTENCE_END = re.compile(r"(?<=[.;:!?])\s+")


class StubLLM:
    """Offline and deterministic: quote the first sentence of the first passage, or refuse."""

    name = "stub"

    def complete(self, system: str, user: str, max_tokens: int) -> LLMResult:
        m = _PASSAGE_RE.search(user)
        if not m:
            out = {"refusal": True, "answer": None, "citations": []}
        else:
            aid, body = m.group(1), m.group(2)
            body = " ".join(body.split())
            sentence = _SENTENCE_END.split(body, maxsplit=1)[0][:240].rstrip()
            out = {
                "refusal": False,
                "answer": f"{sentence} [{aid}]",
                "citations": [{"article_id": aid, "quote": sentence}],
            }
        text = json.dumps(out, ensure_ascii=False)
        return LLMResult(
            text,
            Usage(estimate_tokens(system) + estimate_tokens(user), estimate_tokens(text)),
            "stub",
        )


class OpenAICompatLLM:
    """Client for an OpenAI-compatible `POST {base_url}/chat/completions` endpoint, over httpx.

    The key is read from the environment variable `api_key_env` and is optional: local servers
    need none. `extra_body` is merged into the request (for example
    `{"chat_template_kwargs": {"reasoning_effort": "low"}}` for gpt-oss on llama.cpp).
    A 429, a 5xx or a failed connection is retried after each of `retry_delays` seconds; a read
    timeout is not, the server may be working on (and billing) that call.
    Tests inject an `httpx.Client` with a mock transport, so no request leaves the process.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        api_key: str | None = None,
        timeout: float = 120.0,
        extra_body: dict | None = None,
        client=None,
        retry_delays: tuple[float, ...] = (2.0, 8.0),
    ):
        if client is None:
            try:
                import httpx
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("install the 'llm' extra: uv sync --extra llm") from e
            client = httpx.Client(timeout=timeout)
        self.client = client
        self.retry_delays = retry_delays
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.extra_body = dict(extra_body or {})
        self.api_key = api_key or os.environ.get(api_key_env) or None
        self.name = f"openai-compat:{model}"

    def _post(self, body: dict, headers: dict):
        import httpx

        for delay in (*self.retry_delays, None):
            try:
                r = self.client.post(self.url, json=body, headers=headers)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if delay is None:
                    raise
            else:
                if delay is None or not (r.status_code == 429 or r.status_code >= 500):
                    return r
            time.sleep(delay)

    def complete(self, system: str, user: str, max_tokens: int) -> LLMResult:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
            **self.extra_body,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = self._post(body, headers)
        if r.status_code >= 400:
            raise RuntimeError(f"{self.url} answered HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"unexpected response shape from {self.url}") from e
        # `reasoning_content` (gpt-oss, other reasoning models) is never the answer.
        text = message.get("content") or ""
        usage = data.get("usage") or {}
        return LLMResult(
            text,
            Usage(int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))),
            self.model,
        )
