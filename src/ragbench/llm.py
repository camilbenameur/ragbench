"""A thin LLM interface with three implementations and a spending cap.

- `StubLLM`: deterministic and offline. It answers by quoting the first sentence of the first
  passage it is shown. It exists to test the pipeline, the citation checker and the metric code.
  It says nothing about what a real model would do.
- `ProviderLLM`: the LLM provider's official SDK, API key read from the environment, never from
  a file of this repository. It is only constructed by an explicit command line choice.
- `GuardedLLM`: wraps any of them with a `CostGuard` (`--max-usd`). Prices are never built in:
  they are passed by the caller, so no figure here can go stale or be wrong.
"""

from __future__ import annotations

import json
import math
import os
import re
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
    vocabulary tokenise worse than 4 chars/token); `spent` is updated with the provider's real usage.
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
        self.guard.check(
            estimate_tokens(system, GUARD_CHARS_PER_TOKEN)
            + estimate_tokens(user, GUARD_CHARS_PER_TOKEN),
            max_tokens,
        )
        res = self.inner.complete(system, user, max_tokens)
        self.last_cost = self.guard.add(res.usage)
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


class ProviderLLM:
    """The provider's official SDK; the key comes from the environment. Tests inject a fake client, so
    the response parsing is exercised but no request to the real service ever is."""

    def __init__(
        self,
        model: str,
        api_key_env: str = "PROVIDER_API_KEY",
        api_key: str | None = None,
        client=None,
    ):
        if client is None:
            try:
                import provider_sdk
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("install the 'llm' extra: uv sync --extra llm") from e
            key = api_key or os.environ.get(api_key_env)
            if not key:
                raise RuntimeError(f"{api_key_env} is not set in the environment")
            client = provider_sdk.Client(api_key=key)
        self.client = client
        self.model = model
        self.name = f"provider:{model}"

    def complete(self, system: str, user: str, max_tokens: int) -> LLMResult:
        r = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return LLMResult(text, Usage(r.usage.input_tokens, r.usage.output_tokens), self.model)
