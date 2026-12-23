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


def _capped(handler, max_usd=10.0):
    return GuardedLLM(_llm(handler), CostGuard(max_usd, Pricing(1000.0, 1000.0)))


def _raises(exc):
    def handler(request):
        raise exc("simulated", request=request)

    return handler


WORST_OF_HELLO = (2 + 100) * 1000 / 1e6  # "hello" is 2 guard tokens, max_tokens = 100


@pytest.mark.parametrize(
    "failure", ["ReadTimeout", "RemoteProtocolError", "500", "not json", "shape"]
)
def test_a_call_that_may_have_been_billed_is_charged_the_worst_case(failure):
    import httpx

    responses = {"500": (500, "boom"), "not json": (200, "<html>"), "shape": (200, "{}")}
    if failure in responses:
        status, text = responses[failure]
        g = _capped(lambda r: httpx.Response(status, text=text))
    else:
        g = _capped(_raises(getattr(httpx, failure)))
    with pytest.raises((RuntimeError, ValueError, httpx.HTTPError)):
        g.complete("", "hello", 100)
    assert g.guard.spent == pytest.approx(WORST_OF_HELLO)


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 12}])
def test_an_answer_without_usage_is_charged_the_worst_case(usage):
    import httpx

    body = _reply("x")
    body["usage"] = usage
    g = _capped(lambda r: httpx.Response(200, json=body))
    assert g.complete("", "hello", 100).text == "x"
    assert g.guard.spent == pytest.approx(WORST_OF_HELLO)


@pytest.mark.parametrize("failure", ["400", "429", "ConnectError", "ConnectTimeout"])
def test_a_refused_request_is_not_charged(failure):
    import httpx

    if failure.isdigit():
        g = _capped(lambda r: httpx.Response(int(failure), text="no"))
        expected = RuntimeError
    else:
        expected = getattr(httpx, failure)
        g = _capped(_raises(expected))
    with pytest.raises(expected) as caught:
        g.complete("", "hello", 100)
    assert type(caught.value) is expected  # callers and logs see the failure itself
    assert g.guard.spent == 0.0


def test_timeouts_alone_reach_the_cap():
    import httpx

    sent = []

    def handler(request):
        sent.append(1)
        raise httpx.ReadTimeout("simulated", request=request)

    g = _capped(handler, max_usd=WORST_OF_HELLO * 2.5)
    for _ in range(2):
        with pytest.raises(httpx.ReadTimeout):
            g.complete("", "hello", 100)
    with pytest.raises(BudgetExceeded):
        g.complete("", "hello", 100)
    assert len(sent) == 2
