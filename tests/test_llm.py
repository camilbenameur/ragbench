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


@pytest.mark.parametrize("system, user", [("x" * 9000, ""), ("", "x" * 9000)])
def test_the_cap_counts_the_prompt(system, user):
    inner = Fixed()
    g = GuardedLLM(inner, CostGuard(2.5, Pricing(1000.0, 1000.0)))  # 1 USD per 1000 tokens
    with pytest.raises(BudgetExceeded):
        g.complete(system, user, 1)  # ~3000 prompt tokens, 1 output token
    assert inner.calls == 0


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


@pytest.mark.parametrize("finish_reason", ["length", "stop"])
def test_an_answer_cut_at_the_token_limit_says_so(finish_reason):
    import httpx

    from ragbench.answer import AskConfig, answer_from_context
    from ragbench.obslog import RequestLog

    body = _reply("", reasoning_content="thinking...")
    body["choices"][0]["finish_reason"] = finish_reason
    llm = _llm(lambda r: httpx.Response(200, json=body))
    passages = [{"article_id": "A", "source": "s", "text": "Le texte."}]
    a = answer_from_context("Question ?", passages, 1.0, llm, AskConfig(), RequestLog(None, "ask"))
    assert a.status == "malformed_output"
    assert any("max_tokens" in p for p in a.problems) is (finish_reason == "length")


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


def test_guard_counts_the_output_limit_that_extra_body_sends():
    import httpx

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=_reply("x"))

    # 700 tokens at 100 USD per million fit under 1 USD, the 50,000 sent by extra_body do not
    for extra in ({"max_tokens": 50000}, {"max_completion_tokens": 50000}, {"n": 80}):
        g = GuardedLLM(_llm(handler, extra_body=extra), CostGuard(1.0, Pricing(0.0, 100.0)))
        with pytest.raises(BudgetExceeded):
            g.complete("s", "u", 700)
    g = GuardedLLM(
        _llm(handler, extra_body={"max_tokens": None}), CostGuard(1.0, Pricing(0.0, 1.0))
    )
    with pytest.raises(BudgetExceeded, match="unbounded"):
        g.complete("s", "u", 700)
    assert calls == []
    free = GuardedLLM(
        _llm(handler, extra_body={"max_tokens": -1}), CostGuard(1.0, Pricing(0.0, 0.0))
    )
    free.complete("s", "u", 700)
    assert len(calls) == 1


def test_guard_charges_the_worst_case_when_the_reply_has_no_usage():
    import httpx

    body = {"choices": [{"message": {"content": "x"}}]}
    llm = _llm(lambda r: httpx.Response(200, json=body))
    g = GuardedLLM(llm, CostGuard(1.0, Pricing(0.0, 1000.0)))  # 0.7 USD per worst-case call
    res = g.complete("s", "u", 700)
    assert g.guard.spent == pytest.approx(0.7) and res.usage.output_tokens == 700
    with pytest.raises(BudgetExceeded):
        g.complete("s", "u", 700)


def _priced(handler, cap=10.0, **kw):
    return GuardedLLM(_llm(handler, **kw), CostGuard(cap, Pricing(1000.0, 1000.0)))


def test_a_reply_without_usage_is_charged_at_its_worst_case():
    import httpx

    reply = {"choices": [{"message": {"content": "x"}}]}
    g = _priced(lambda r: httpx.Response(200, json=reply))
    g.complete("", "x" * 300, 500)  # 100 estimated prompt tokens + 500 = 0.6 USD
    assert g.guard.spent == pytest.approx(0.6)


@pytest.mark.parametrize("failure", ["timeout", "bad shape"])
def test_a_call_that_may_be_billed_but_fails_is_charged(failure):
    import httpx

    def handler(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, text="not json")

    g = _priced(handler)
    with pytest.raises((RuntimeError, httpx.ReadTimeout)):
        g.complete("", "x" * 300, 500)
    assert g.guard.spent == pytest.approx(0.6)


def test_a_refused_or_unsent_call_is_not_charged():
    import httpx

    def unreachable(request):
        raise httpx.ConnectError("refused", request=request)

    for handler, error in (
        (unreachable, httpx.ConnectError),
        (lambda r: httpx.Response(401, text="no"), RuntimeError),
    ):
        g = _priced(handler)
        with pytest.raises(error):
            g.complete("", "x" * 300, 500)
        assert g.guard.spent == 0


@pytest.mark.parametrize("key", ["max_tokens", "max_completion_tokens"])
def test_the_cap_counts_the_output_limit_set_in_extra_body(key):
    import httpx

    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json=_reply("x"))

    g = _priced(handler, cap=1.0, extra_body={key: 100_000})
    with pytest.raises(BudgetExceeded):
        g.complete("", "hello", 10)
    assert sent == []


@pytest.mark.parametrize(
    "cap, price", [(float("nan"), 1.0), (1.0, -1.0), (1.0, float("nan")), (1.0, float("inf"))]
)
def test_the_guard_refuses_a_cap_or_a_price_that_cannot_cap(cap, price):
    with pytest.raises(ValueError):
        CostGuard(cap, Pricing(price, 1.0))


@pytest.mark.parametrize("key", ["sk-A\r", "sk-A\r\n", "sk-A ", "\nsk-A"])
def test_a_key_is_sent_without_the_line_ending_it_came_with(key, monkeypatch):
    import httpx

    monkeypatch.setenv("MY_KEY", key)
    seen = []

    def handler(request):
        seen.append(request.headers["authorization"])
        return httpx.Response(200, json=_reply("x"))

    _llm(handler, api_key_env="MY_KEY").complete("s", "u", 5)
    assert seen == ["Bearer sk-A"]


@pytest.mark.parametrize("key", ["sk-S3cr\net", "sk-S3cr\x00et", "sk-S3cr\u00e9t"])
def test_a_key_that_no_header_can_carry_is_refused_without_quoting_it(key):
    with pytest.raises(ValueError, match="API key") as e:
        _llm(None, api_key=key)
    assert "S3cr" not in str(e.value)


def test_error_messages_do_not_carry_the_password_of_the_url():
    import httpx

    from ragbench.llm import OpenAICompatLLM

    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401, text="no")))
    llm = OpenAICompatLLM("https://bench:S3cretPass@proxy.example/v1", "m", client=client)
    with pytest.raises(
        RuntimeError, match="proxy.example/v1/chat/completions answered HTTP 401"
    ) as e:
        llm.complete("s", "u", 5)
    assert "S3cretPass" not in str(e.value)


def _capped(handler, max_usd=10.0):
    llm = _llm(handler, retry_delays=())  # one attempt per call: retries are tested below
    return GuardedLLM(llm, CostGuard(max_usd, Pricing(1000.0, 1000.0)))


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


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"prompt_tokens": 12},
        {"prompt_tokens": 0, "completion_tokens": 0},
        {"prompt_tokens": -500, "completion_tokens": 5},
        {"prompt_tokens": 12, "completion_tokens": -500},
    ],
)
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

    from ragbench.llm import LLMError

    if failure.isdigit():
        g = _capped(lambda r: httpx.Response(int(failure), text="no"))
        expected = LLMError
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


@pytest.mark.parametrize("second, spent", [(200, 0.6 + 0.017), (503, 1.8)])
def test_each_retried_server_error_counts_against_the_cap(second, spent):
    handler, seen = _scripted(503, second)
    g = GuardedLLM(_llm(handler), CostGuard(10.0, PER_KTOKEN))
    if second == 200:
        g.complete("", PROMPT, 500)
        assert g.last_cost == pytest.approx(g.guard.spent)
    else:
        with pytest.raises(RuntimeError, match="HTTP 503"):
            g.complete("", PROMPT, 500)
    assert g.guard.spent == pytest.approx(spent)


def test_the_cap_stops_the_retries_of_a_server_error():
    handler, seen = _scripted(503)
    g = GuardedLLM(_llm(handler), CostGuard(1.0, PER_KTOKEN))  # one worst case of 0.6 fits, not two
    with pytest.raises(BudgetExceeded):
        g.complete("", PROMPT, 500)
    assert seen == [503] and g.guard.spent == pytest.approx(0.6)


@pytest.mark.parametrize(
    "extra", [{"max_tokens": 20000}, {"max_completion_tokens": 20000}, {"n": 40}]
)
def test_guard_counts_the_output_limit_that_extra_body_really_sends(extra):
    import httpx

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=_reply("x"))

    # 700 output tokens at 10 USD per million is 0.007 USD, under the cap; 20000 is not.
    g = GuardedLLM(_llm(handler, extra_body=extra), CostGuard(0.02, Pricing(10.0, 10.0)))
    with pytest.raises(BudgetExceeded):
        g.complete("s", "u", 700)
    assert calls == []


def test_guard_charges_the_worst_case_when_the_response_has_no_usage():
    import httpx

    reply = {"choices": [{"message": {"content": "x"}}]}
    g = GuardedLLM(
        _llm(lambda r: httpx.Response(200, json=reply)), CostGuard(10.0, Pricing(1000.0, 1000.0))
    )
    g.complete("", "x" * 300, 100)  # 100 prompt tokens estimated + 100 of output
    assert g.guard.spent == pytest.approx(0.2)
    assert g.last_cost == pytest.approx(0.2)


def test_guard_charges_the_worst_case_when_the_request_times_out():
    import httpx

    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    g = GuardedLLM(_llm(handler), CostGuard(10.0, Pricing(1000.0, 1000.0)))
    with pytest.raises(httpx.ReadTimeout, match="timed out"):
        g.complete("", "x" * 300, 100)
    assert g.guard.spent == pytest.approx(0.2)
