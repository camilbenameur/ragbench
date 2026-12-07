import json

import pytest

from ragbench.llm import (
    BudgetExceeded,
    CostGuard,
    GuardedLLM,
    LLMResult,
    Pricing,
    StubLLM,
    Usage,
    estimate_tokens,
)
from ragbench.metrics import wilson_interval


def test_pricing_is_per_million_tokens():
    p = Pricing(input_per_mtok=2.0, output_per_mtok=10.0)
    assert p.cost(Usage(1_000_000, 500_000)) == pytest.approx(7.0)


def test_stub_quotes_first_sentence_of_first_passage():
    user = 'Passages:\n<passage id="A1" ref="L. 1">\nPremiere phrase. Seconde phrase.\n</passage>\n'
    out = json.loads(StubLLM().complete("sys", user, 100).text)
    assert out["refusal"] is False
    assert out["citations"] == [{"article_id": "A1", "quote": "Premiere phrase."}]


def test_stub_refuses_without_passages_and_is_deterministic():
    a = StubLLM().complete("s", "Question: x", 10)
    b = StubLLM().complete("s", "Question: x", 10)
    assert a.text == b.text
    assert json.loads(a.text)["refusal"] is True


class Fixed:
    name = "fixed"

    def __init__(self):
        self.calls = 0

    def complete(self, system, user, max_tokens):
        self.calls += 1
        return LLMResult("{}", Usage(1000, 100), "fixed")


def test_guard_blocks_before_the_call_that_could_exceed_the_cap():
    inner = Fixed()
    prices = Pricing(1000.0, 1000.0)  # 1 USD per 1000 tokens
    g = GuardedLLM(inner, CostGuard(max_usd=1.5, pricing=prices))
    prompt = "x" * 400  # ~100 tokens: worst case of one call = (100 + 500) tokens = 0.6 USD
    g.complete("", prompt, 500)  # real usage 1100 tokens = 1.1 USD
    with pytest.raises(BudgetExceeded):
        g.complete("", prompt, 500)  # 1.1 spent + 0.6 worst case = 1.7 > 1.5
    assert inner.calls == 1


def test_guard_allows_calls_under_the_cap():
    inner = Fixed()
    g = GuardedLLM(inner, CostGuard(10.0, Pricing(1.0, 1.0)))
    for _ in range(3):
        g.complete("", "hello", 10)
    assert inner.calls == 3
    assert g.guard.spent == pytest.approx(3 * 1100 / 1e6)


def test_estimate_tokens_rounds_up():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcde") == 2


def test_wilson_interval():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.31  # known value: 0/10 -> [0, 0.278]
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and 0.69 < lo < 0.75
    assert wilson_interval(0, 0)[0] != wilson_interval(0, 0)[0]  # nan


class _Block:
    def __init__(self, type_, text=""):
        self.type, self.text = type_, text


class _FakeMessages:
    def __init__(self, reply):
        self.reply, self.kwargs = reply, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.reply


class _FakeClient:
    def __init__(self, reply):
        self.messages = _FakeMessages(reply)


def test_provider_client_sends_system_and_user_separately_and_reads_text_and_usage():
    from types import SimpleNamespace

    from ragbench.llm import ProviderLLM

    reply = SimpleNamespace(
        content=[_Block("thinking", "ignored"), _Block("text", '{"a": '), _Block("text", "1}")],
        usage=SimpleNamespace(input_tokens=12, output_tokens=5),
    )
    client = _FakeClient(reply)
    llm = ProviderLLM("some-model", client=client)
    res = llm.complete("SYS", "USER", 99)
    assert res.text == '{"a": 1}' and res.usage == Usage(12, 5) and res.model == "some-model"
    assert client.messages.kwargs == {
        "model": "some-model",
        "max_tokens": 99,
        "system": "SYS",
        "messages": [{"role": "user", "content": "USER"}],
    }
    assert llm.name == "provider:some-model"


def test_provider_without_a_key_in_the_environment_fails_before_any_request(monkeypatch):
    from ragbench.llm import ProviderLLM

    pytest.importorskip("provider_sdk")
    monkeypatch.delenv("PROVIDER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        ProviderLLM("m")


def test_guard_estimate_is_more_pessimistic_than_the_plain_estimate():
    text = "x" * 300
    assert estimate_tokens(text, 3) > estimate_tokens(text)
