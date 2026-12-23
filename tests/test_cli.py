import argparse
import json

import pytest

from ragbench import cli, llm, retrieve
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


def test_eval_command_honours_split_and_modes(on_test_db):
    run, questions, tmp = on_test_db
    out = tmp / "res"
    code = run("eval", "--questions", questions, "--split", "test", "--modes", "lexical,hybrid",
               "--bootstrap", 50, "--out", out)  # fmt: skip
    assert code == 0
    report = json.loads(next(out.glob("*.json")).read_text())
    assert report["n_questions"] == 1 and report["publishable"] is True
    assert list(report["summary"]) == ["lexical", "hybrid"]
    assert report["summary"]["lexical"]["recall@1"]["mean"] == 1.0


def test_retrieve_command_honours_mode_and_passages(on_test_db, indexed_conn):
    run, questions, tmp = on_test_db
    out = tmp / "contexts.jsonl"
    # words that match two articles, so that the three modes have something to disagree on
    line = json.loads(questions.read_text().splitlines()[0])
    line["question"] = "salarié travail effectif"
    questions.write_text(json.dumps(line) + "\n")
    for mode in retrieve.MODES:
        code = run("retrieve", "--questions", questions, "--mode", mode, "--passages", 2,
                   "--out", out)  # fmt: skip
        assert code == 0
        record = json.loads(out.read_text())
        hits = Retriever(indexed_conn, HashEmbedder()).search(line["question"], mode, 2)
        assert record["mode"] == mode
        assert [p["article_id"] for p in record["passages"]] == [h.article_id for h in hits]


def test_ask_command_applies_the_gate_it_is_given(on_test_db, capsys):
    run, _, _ = on_test_db
    question = "durée légale du travail effectif"
    assert run("ask", "--min-evidence", 2, question) == 0  # no cosine reaches 2
    assert json.loads(capsys.readouterr().out)["status"] == "refused_no_evidence"
    assert run("ask", "--min-evidence", -1, question) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "answered"
