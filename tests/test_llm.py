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


def _llm(handler, **kw):
    import httpx

    from ragbench.llm import OpenAICompatLLM

    client = httpx.Client(transport=httpx.MockTransport(handler))
    kw.setdefault("retry_delays", (0, 0))
    return OpenAICompatLLM("http://127.0.0.1:18080/v1/", "some-model", client=client, **kw)


def _reply(content, usage=None, **message):
    return {
        "choices": [{"message": {"role": "assistant", "content": content, **message}}],
        "usage": usage or {"prompt_tokens": 12, "completion_tokens": 5},
    }


def test_openai_compat_request_shape_and_response_parsing(monkeypatch):
    import httpx

    monkeypatch.setenv("MY_KEY", "k-123")
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_reply('{"a": 1}'))

    llm = _llm(handler, api_key_env="MY_KEY", extra_body={"chat_template_kwargs": {"x": "low"}})
    res = llm.complete("SYS", "USER", 99)
    assert res.text == '{"a": 1}' and res.usage == Usage(12, 5) and res.model == "some-model"
    assert seen["url"] == "http://127.0.0.1:18080/v1/chat/completions"
    assert seen["auth"] == "Bearer k-123"
    assert seen["body"]["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER"},
    ]
    assert seen["body"]["max_tokens"] == 99 and seen["body"]["model"] == "some-model"
    assert seen["body"]["chat_template_kwargs"] == {"x": "low"}
    assert llm.name == "openai-compat:some-model"


def test_openai_compat_needs_no_key_for_a_local_server(monkeypatch):
    import httpx

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=_reply("ok"))

    _llm(handler).complete("s", "u", 5)
    assert seen["auth"] is None


def test_empty_content_with_reasoning_is_an_empty_answer_not_a_crash():
    import httpx

    llm = _llm(lambda r: httpx.Response(200, json=_reply("", reasoning_content="thinking...")))
    assert llm.complete("s", "u", 5).text == ""
    llm = _llm(lambda r: httpx.Response(200, json=_reply(None, reasoning_content="thinking...")))
    assert llm.complete("s", "u", 5).text == ""


def test_http_error_and_bad_shape_raise_runtime_error():
    import httpx

    with pytest.raises(RuntimeError, match="HTTP 500"):
        _llm(lambda r: httpx.Response(500, text="boom")).complete("s", "u", 5)
    with pytest.raises(RuntimeError, match="unexpected response"):
        _llm(lambda r: httpx.Response(200, json={"choices": []})).complete("s", "u", 5)


def test_openai_compat_behind_the_cost_guard_uses_real_usage():
    import httpx

    llm = _llm(
        lambda r: httpx.Response(
            200, json=_reply("x", usage={"prompt_tokens": 1000, "completion_tokens": 100})
        )
    )
    g = GuardedLLM(llm, CostGuard(10.0, Pricing(1000.0, 1000.0)))
    g.complete("", "hello", 10)
    assert g.guard.spent == pytest.approx(1.1)


def test_guard_estimate_is_more_pessimistic_than_the_plain_estimate():
    text = "x" * 300
    assert estimate_tokens(text, 3) > estimate_tokens(text)


PER_KTOKEN = Pricing(1000.0, 1000.0)  # 1 USD per 1000 tokens
PROMPT = "x" * 300  # 100 tokens for the guard: with max_tokens=500 the worst case is 0.6 USD


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_guard_counts_a_larger_output_limit_set_in_extra_body(field):
    import httpx

    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json=_reply("x"))

    g = GuardedLLM(_llm(handler, extra_body={field: 20000}), CostGuard(1.0, PER_KTOKEN))
    with pytest.raises(BudgetExceeded):
        g.complete("", PROMPT, 500)
    assert sent == []


def test_guard_charges_the_worst_case_when_the_call_raises():
    import httpx

    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    g = GuardedLLM(_llm(handler), CostGuard(1.0, PER_KTOKEN))
    with pytest.raises(httpx.ReadTimeout):
        g.complete("", PROMPT, 500)
    assert g.guard.spent == pytest.approx(0.6)
    with pytest.raises(BudgetExceeded):
        g.complete("", PROMPT, 500)


def test_guard_charges_the_worst_case_when_no_usage_is_reported():
    import httpx

    body = {"choices": [{"message": {"content": "x"}}]}
    g = GuardedLLM(_llm(lambda r: httpx.Response(200, json=body)), CostGuard(1.0, PER_KTOKEN))
    g.complete("", PROMPT, 500)
    assert g.guard.spent == pytest.approx(0.6) and g.last_cost == pytest.approx(0.6)


def _scripted(*steps):
    """A server that plays `steps` (status codes or httpx error names), then repeats the last one."""
    import httpx

    seen = []

    def handler(request):
        step = steps[min(len(seen), len(steps) - 1)]
        seen.append(step)
        if isinstance(step, str):
            raise getattr(httpx, step)("boom", request=request)
        return httpx.Response(step, json=_reply("ok") if step == 200 else {})

    return handler, seen


@pytest.mark.parametrize("first", [429, 503, "ConnectError", "ConnectTimeout"])
def test_a_transient_failure_is_retried(first):
    handler, seen = _scripted(first, 200)
    assert _llm(handler).complete("s", "u", 5).text == "ok"
    assert seen == [first, 200]


def test_retries_are_bounded_and_wait_between_attempts(monkeypatch):
    slept = []
    monkeypatch.setattr("ragbench.llm.time.sleep", slept.append)
    handler, seen = _scripted(503)
    with pytest.raises(RuntimeError, match="HTTP 503"):
        _llm(handler, retry_delays=(1, 3)).complete("s", "u", 5)
    assert len(seen) == 3 and slept == [1, 3]


@pytest.mark.parametrize("failure", [400, "ReadTimeout"])
def test_a_client_error_or_a_read_timeout_is_not_retried(failure):
    import httpx

    handler, seen = _scripted(failure)
    with pytest.raises((RuntimeError, httpx.ReadTimeout)):
        _llm(handler).complete("s", "u", 5)
    assert seen == [failure]
