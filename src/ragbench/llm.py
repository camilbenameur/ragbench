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
from dataclasses import dataclass, replace
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

GUARD_CHARS_PER_TOKEN = 3
_OUTPUT_LIMITS = ("max_tokens", "max_completion_tokens")


def estimate_tokens(text: str, chars_per_token: float = 4) -> int:
    """Rough token count (characters / 4, rounded up). Used for budgets and the stub only."""
    return math.ceil(len(text) / chars_per_token)


def public_url(url: str) -> str:
    """`url` without user info, query or fragment, where credentials travel: safe to print."""
    u = urlsplit(url)
    return urlunsplit((u.scheme, u.netloc.rpartition("@")[2], u.path, "", ""))


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResult:
    text: str
    usage: Usage
    model: str
    usage_reported: bool = True  # False: no token counts, or counts that cannot be true
    finish_reason: str | None = None  # "length": the output was cut at the token limit


def _not_billed(e: Exception) -> Exception:
    """Mark a request that was never sent or was refused: the provider has nothing to charge for.

    A mark rather than a type of its own, so that callers and logs still see what went wrong."""
    e.not_billed = True
    return e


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


class LLMError(RuntimeError):
    """The model server answered with an HTTP error or a body that cannot be read."""


def provider_errors() -> tuple[type[Exception], ...]:
    """What a failed call to a model server raises. A request that got no answer keeps its httpx
    type, so that logs tell a refused connection from a timeout."""
    try:
        import httpx
    except ImportError:  # no `llm` extra: no server to fail
        return (LLMError,)
    return (LLMError, httpx.HTTPError, httpx.InvalidURL)


class CostGuard:
    """Refuses a call when the worst case of that call would take the total past `max_usd`.

    Worst case = estimated prompt tokens at the input price + the output limit of the request as
    sent (`extra_body` can override `max_tokens`) at the output price.
    The prompt estimate is deliberately pessimistic (`GUARD_CHARS_PER_TOKEN`, French text and legal
    vocabulary tokenise worse than 4 chars/token); `spent` is updated with the provider's real usage,
    or with that worst case when the usage is unknown (see `GuardedLLM`).
    """

    def __init__(self, max_usd: float, pricing: Pricing):
        if not max_usd >= 0:  # also refuses nan, which no total ever exceeds
            raise ValueError("max_usd must be >= 0")
        prices = (pricing.input_per_mtok, pricing.output_per_mtok)
        if not all(math.isfinite(p) and p >= 0 for p in prices):
            raise ValueError("prices must be finite and >= 0")
        self.max_usd = max_usd
        self.pricing = pricing
        self.spent = 0.0

    def check(self, prompt_tokens: int, max_tokens: int) -> float:
        worst = self.pricing.cost(Usage(prompt_tokens, max_tokens))
        if self.spent + worst > self.max_usd:
            raise BudgetExceeded(
                f"cap {self.max_usd:.4f} USD: spent {self.spent:.4f} + worst case of the next "
                f"call {worst:.4f} would exceed it"
            )
        return worst

    def add(self, usage: Usage) -> float:
        return self.charge(self.pricing.cost(usage))

    def charge(self, usd: float) -> float:
        self.spent += usd
        return usd


class GuardedLLM:
    """A call that fails after it may have reached the model, or whose answer carries no usage,
    is charged its worst case. Only failures marked by `_not_billed` are free. A 5xx that the
    client retries is charged like any other, and the cap is checked again before the retry."""

    def __init__(self, inner: LLM, guard: CostGuard):
        self.inner = inner
        self.guard = guard
        self.name = inner.name
        self.last_cost = 0.0

    def complete(self, system: str, user: str, max_tokens: int) -> LLMResult:
        priced = self.guard.pricing != ZERO_PRICING
        limit = getattr(self.inner, "output_limit", lambda n: n)(max_tokens)
        if limit is None:
            if priced:
                raise BudgetExceeded(
                    "extra_body leaves the output length unbounded: the cap cannot be enforced"
                )
            limit = max_tokens
        worst = Usage(
            estimate_tokens(system, GUARD_CHARS_PER_TOKEN)
            + estimate_tokens(user, GUARD_CHARS_PER_TOKEN),
            limit,
        )
        self.guard.check(worst.input_tokens, worst.output_tokens)
        retried = []

        def before_retry_of_a_server_error() -> None:
            retried.append(self.guard.add(worst))
            try:
                self.guard.check(worst.input_tokens, worst.output_tokens)
            except BudgetExceeded as e:
                _not_billed(e)  # that attempt is already counted
                raise

        if hasattr(self.inner, "on_server_error"):
            self.inner.on_server_error = before_retry_of_a_server_error
        try:
            res = self.inner.complete(system, user, max_tokens)
        except Exception as e:
            if not getattr(e, "not_billed", False):
                self.last_cost = self.guard.add(worst)
            raise
        if priced and not res.usage_reported:
            res = replace(res, usage=worst)
        self.last_cost = sum(retried) + self.guard.add(res.usage)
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
        self.on_server_error = None  # set by the cost guard
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.public_url = public_url(base_url).rstrip("/") + "/chat/completions"
        self.model = model
        self.extra_body = dict(extra_body or {})
        # A key read from a file or a secret often keeps its line ending. httpx refuses such a
        # header with a message that quotes it whole, so no key it would refuse may reach it.
        key = (api_key or os.environ.get(api_key_env) or "").strip()
        if not (key.isascii() and key.isprintable()):
            raise ValueError(
                "the API key holds a line break, a control character or a non-ASCII character"
            )
        self.api_key = key or None
        self.name = f"openai-compat:{model}"

    def output_limit(self, max_tokens: int) -> int | None:
        """Most output tokens the request as sent can be billed for, `extra_body` included;
        None when it cannot be told."""
        body = {"max_tokens": max_tokens, **self.extra_body}
        # A null max_tokens lifts the limit, unless max_completion_tokens sets one.
        if body["max_tokens"] is None and body.get("max_completion_tokens") is not None:
            del body["max_tokens"]
        limits = [body[k] for k in _OUTPUT_LIMITS if k in body]
        n = 1 if body.get("n") is None else body["n"]
        if not all(isinstance(x, int) and x > 0 for x in [*limits, n]):
            return None
        return max(limits) * n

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
                if r.status_code >= 500 and self.on_server_error:
                    self.on_server_error()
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
        import httpx

        try:
            r = self._post(body, headers)
        except (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.PoolTimeout,
            httpx.UnsupportedProtocol,
            httpx.InvalidURL,
        ) as e:
            e.llm_url = self.public_url
            _not_billed(e)
            raise
        except httpx.HTTPError as e:
            e.llm_url = self.public_url
            raise
        if r.status_code >= 400:
            error = LLMError(f"{self.public_url} answered HTTP {r.status_code}: {r.text[:300]}")
            raise _not_billed(error) if r.status_code < 500 else error
        try:
            data = r.json()
            # `reasoning_content` (gpt-oss, other reasoning models) is never the answer.
            text = data["choices"][0]["message"].get("content") or ""
            finish_reason = data["choices"][0].get("finish_reason")
            usage = data.get("usage") or {}
            counts = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
            used = Usage(*(int(n or 0) for n in counts))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError(f"unexpected response shape from {self.public_url}") from e
        if not isinstance(text, str):
            raise LLMError(f"unexpected response shape from {self.public_url}: content is not text")
        # A prompt is never empty: a zero or negative count is a server that does not know.
        reported = None not in counts and used.input_tokens > 0 and used.output_tokens >= 0
        return LLMResult(text, used, self.model, reported, finish_reason)
