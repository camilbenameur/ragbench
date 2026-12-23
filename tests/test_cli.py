import argparse
import json
import logging

import pytest

from ragbench import answer_eval, cli, llm
from ragbench.embed import HashEmbedder
from ragbench.llm import BudgetExceeded, LLMResult, Usage
from ragbench.retrieve import Retriever


def args(**over):
    base = {
        "provider": "openai-compat",
        "base_url": "http://127.0.0.1:1/v1",
        "model": "m",
        "api_key_env": "OPENAI_API_KEY",
        "timeout": 5.0,
        "extra_body": None,
        "max_usd": None,
        "price_in": 0.0,
        "price_out": 0.0,
        "accept_paid_calls": False,
        "key_from_secrets_manager": False,
    }
    return argparse.Namespace(**{**base, **over})


class FakeProvider:
    name = "fake"
    calls = 0
    kwargs: dict = {}

    def __init__(self, base_url, model, **kw):
        FakeProvider.calls = 0
        FakeProvider.kwargs = kw

    def complete(self, system, user, max_tokens):
        FakeProvider.calls += 1
        return LLMResult("{}", Usage(10, 10), "fake")


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(llm, "OpenAICompatLLM", FakeProvider)
    return FakeProvider


def test_stub_provider_needs_no_flag():
    model, pricing = cli._make_llm(args(provider="stub"))
    assert model.name == "stub" and pricing.input_per_mtok == 0


@pytest.mark.parametrize("over", [{"base_url": None}, {"model": None}])
def test_openai_compat_needs_a_url_and_a_model(over):
    with pytest.raises(SystemExit, match="needs"):
        cli._make_llm(args(**over))


@pytest.mark.parametrize(
    "over",
    [
        {"price_in": 1.0, "max_usd": 1.0},  # a cap but no explicit opt-in
        {"price_out": 1.0, "accept_paid_calls": True},  # an opt-in but no cap
        {"price_in": 1.0, "price_out": 1.0},  # neither
    ],
)
def test_paid_prices_need_the_opt_in_and_a_cap(over, provider):
    with pytest.raises(SystemExit, match="--accept-paid-calls"):
        cli._make_llm(args(**over))
    assert provider.calls == 0


def test_a_cap_without_any_price_is_refused(provider):
    with pytest.raises(SystemExit, match="--price-in"):
        cli._make_llm(args(max_usd=0.01, accept_paid_calls=True))


@pytest.mark.parametrize(
    "extra",
    [
        '{"max_tokens": 2e4}',
        '{"max_tokens": "20000"}',
        '{"max_tokens": null}',
        '{"max_tokens": -1}',
        '{"max_completion_tokens": 2e4}',
        '{"n": 40.0}',
    ],
)
def test_a_cap_refuses_an_output_limit_it_cannot_count(extra, provider):
    paid = {"price_in": 1.0, "price_out": 1.0, "max_usd": 1.0, "accept_paid_calls": True}
    with pytest.raises(SystemExit, match="--max-usd cannot bound"):
        cli._make_llm(args(**paid, extra_body=extra))


def test_a_cap_accepts_a_null_max_tokens_replaced_by_max_completion_tokens(provider):
    paid = {"price_in": 1.0, "price_out": 1.0, "max_usd": 1.0, "accept_paid_calls": True}
    cli._make_llm(args(**paid, extra_body='{"max_tokens": null, "max_completion_tokens": 500}'))


def test_the_cap_reaches_the_guard_and_blocks_the_call_before_it_is_made(provider):
    model, _ = cli._make_llm(
        args(price_in=1000.0, price_out=1000.0, max_usd=0.001, accept_paid_calls=True)
    )
    with pytest.raises(BudgetExceeded):
        model.complete("system", "user " * 100, 1000)
    assert provider.calls == 0


def test_a_free_local_model_has_no_cap(provider):
    model, pricing = cli._make_llm(args())
    model.complete("system", "user", 100)
    assert provider.calls == 1 and pricing.output_per_mtok == 0


def test_extra_body_must_be_a_json_object(provider):
    for bad in ("{not json", "[1, 2]"):
        with pytest.raises(SystemExit, match="--extra-body"):
            cli._make_llm(args(extra_body=bad))
    cli._make_llm(args(extra_body='{"chat_template_kwargs": {"reasoning_effort": "low"}}'))
    assert provider.kwargs["extra_body"] == {"chat_template_kwargs": {"reasoning_effort": "low"}}


def test_generation_settings_record_the_server_and_never_a_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    a = args(
        extra_body='{"chat_template_kwargs": {"reasoning_effort": "low"}}',
        passages=5,
        min_evidence=0.87,
    )
    s = cli.generation_settings(a)
    assert s["base_url"] == "http://127.0.0.1:1/v1" and s["model"] == "m"
    assert s["extra_body"] == {"chat_template_kwargs": {"reasoning_effort": "low"}}
    assert s["min_evidence"] == 0.87
    assert "sk-secret-value" not in str(s) and "key" not in " ".join(s)


@pytest.mark.parametrize("over", [{"max_usd": 1.0}, {"max_usd": 0.0}, {"accept_paid_calls": True}])
def test_a_cap_or_an_opt_in_without_a_price_is_refused(over, provider):
    with pytest.raises(SystemExit, match="need --price-in or --price-out"):
        cli._make_llm(args(**over))


def test_generation_settings_drop_credentials_from_the_url_and_the_extra_body():
    a = args(
        base_url="https://bench:S3cretPass@proxy.example:8443/v1?token=S3cretToken",
        extra_body='{"max_tokens": 900, "api_key": "S3cretKey", "h": {"Authorization": "S3cret"}}',
        passages=5,
        min_evidence=0.87,
    )
    s = cli.generation_settings(a)
    assert s["base_url"] == "https://proxy.example:8443/v1"
    assert s["extra_body"]["max_tokens"] == 900
    assert "S3cret" not in str(s)


@pytest.mark.parametrize("flags, logged", [([], False), (["--log-text"], True)])
def test_the_access_log_keeps_the_question_only_with_log_text(flags, logged, monkeypatch, capsys):
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    access = logging.getLogger("uvicorn.access")

    def one_request(app, **kw):
        uvicorn.Config(app, **kw)  # applies uvicorn's logging configuration, as `run` does
        line = '%s - "%s %s HTTP/%s" %d'
        access.info(line, "127.0.0.1:5", "GET", "/search?q=mon+licenciement", "1.1", 200)

    monkeypatch.setattr(uvicorn, "run", one_request)
    monkeypatch.setattr(cli, "_retriever", lambda a: None)
    before = list(access.filters)
    try:
        assert cli.main(["serve", *flags]) == 0
        out = capsys.readouterr().out
        assert "GET /search" in out and ("licenciement" in out) is logged
    finally:
        access.filters[:] = before
        access.handlers[:] = []


def test_a_failed_live_run_keeps_the_answers_already_recorded(
    tmp_path, monkeypatch, indexed_conn, passages
):
    class FailsOnTheSecondCall:
        name = "fails-second"
        calls = 0

        def complete(self, system, user, max_tokens):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("HTTP 503")
            return LLMResult("{}", Usage(10, 10), self.name)

    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "passages.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in passages)
    )
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        "".join(
            json.dumps(
                {
                    "id": qid,
                    "question": "durée légale du travail",
                    "expected_ids": ["A1"],
                    "answerable": True,
                    "author": "human",
                    "split": "test",
                }
            )
            + "\n"
            for qid in ("q1", "q2")
        )
    )
    model = FailsOnTheSecondCall()
    monkeypatch.setattr(cli, "_make_llm", lambda a: (model, llm.ZERO_PRICING))
    monkeypatch.setattr(cli, "_retriever", lambda a: Retriever(indexed_conn, HashEmbedder()))
    out = tmp_path / "records.jsonl"
    out.write_text('{"id": "from an older run"}\n')
    with pytest.raises(RuntimeError, match="503"):
        cli.main(
            ["--data", str(tmp_path), "answer-eval", "--questions", str(questions)]
            + ["--min-evidence", "-1", "--record", str(out), "--out", str(tmp_path / "reports")]
        )
    partial = out.with_name("records.jsonl.partial")
    assert [r["id"] for r in answer_eval.read_records(partial)] == ["q1"]
    assert out.read_text() == '{"id": "from an older run"}\n'  # the older run is left alone
