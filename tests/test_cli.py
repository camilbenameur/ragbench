import argparse

import pytest

from ragbench import cli, llm
from ragbench.llm import BudgetExceeded, LLMResult, Usage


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


@pytest.mark.parametrize(
    "modes, embedder, reranker",
    [
        (["lexical", "bm25"], False, False),
        (["vector"], True, False),
        (["lexical", "hybrid"], True, False),
        (["hybrid-bm25"], True, False),
        (["bm25-rerank"], False, True),
        (["bm25", "vector-rerank"], True, True),
    ],
)
def test_only_the_models_that_the_modes_need_are_loaded(monkeypatch, modes, embedder, reranker):
    from ragbench import db

    monkeypatch.setattr(db, "connect", lambda data: None)
    a = argparse.Namespace(
        data=None, fake_embedder=True, threads=None, rrf_k=60, bm25_k1=1.5, bm25_b=0.5
    )
    r = cli._retriever(a, modes)
    assert (r.embedder is not None, r.reranker is not None) == (embedder, reranker)
    assert (r.bm25_k1, r.bm25_b) == (1.5, 0.5)


def test_an_unknown_mode_is_refused_before_any_model_is_loaded():
    with pytest.raises(ValueError, match="unknown mode 'magic'"):
        cli._retriever(argparse.Namespace(), ["vector", "magic"])


def test_index_bm25_only_needs_neither_passage_file_nor_embeddings(
    monkeypatch, tmp_path, indexed_conn
):
    from ragbench import db, retrieve

    before = retrieve.bm25(indexed_conn, "préavis de licenciement")
    indexed_conn.execute("DROP TABLE bm25_postings, bm25_terms")
    monkeypatch.setattr(db, "connect", lambda data: indexed_conn)
    try:
        assert cli.main(["--data", str(tmp_path), "index", "--bm25-only"]) == 0
        assert retrieve.bm25(indexed_conn, "préavis de licenciement") == before != []
    finally:
        db.build_bm25(indexed_conn)  # the database is shared with the other tests
