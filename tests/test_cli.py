import argparse
import json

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
        data=None, fake_embedder=True, threads=None, rrf_k=60, bm25_k1=1.5, bm25_b=0.5,
        candidates=50, rerank_depth=7,
    )  # fmt: skip
    r = cli._retriever(a, modes)
    assert (r.embedder is not None, r.reranker is not None) == (embedder, reranker)
    assert (r.bm25_k1, r.bm25_b, r.candidates, r.rerank_depth) == (1.5, 0.5, 50, 7)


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


@pytest.mark.parametrize(
    "mode, reranker", [("hybrid-bm25-rerank", "overlap-test-reranker"), ("hybrid-bm25", None)]
)
def test_eval_passes_the_retrieval_options_and_records_the_reranker(
    monkeypatch, tmp_path, indexed_conn, passages, mode, reranker
):
    from ragbench import db

    monkeypatch.setattr(db, "connect", lambda data: indexed_conn)
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "passages.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in passages)
    )
    questions = tmp_path / "q.jsonl"
    question = {
        "id": "d1", "question": "préavis de licenciement", "expected_ids": ["A3"],
        "answerable": True, "author": "draft-dev", "split": "dev",
    }  # fmt: skip
    questions.write_text(json.dumps(question) + "\n")
    argv = [
        "--data", str(tmp_path), "--lock", str(tmp_path / "none.json"), "eval",
        "--questions", str(questions), "--modes", mode, "--out", str(tmp_path / "out"),
        "--fake-embedder", "--candidates", "4", "--rerank-depth", "2", "--bootstrap", "50",
        "--bm25-k1", "1.5", "--bm25-b", "0.5",
    ]  # fmt: skip
    assert cli.main(argv) == 0
    (report,) = (tmp_path / "out").glob("*.json")
    r = json.loads(report.read_text())
    assert r["candidates"] == 4
    assert (r["bm25_k1"], r["bm25_b"]) == (1.5, 0.5)
    assert (r["reranker"], r["reranker_revision"]) == (reranker, None)
    assert r["rerank_depth"] == (2 if reranker else None)
    ranked = r["per_question"][mode][0]["top10"]
    assert len(ranked) == (2 if reranker else 4)  # one passage per article in the fixtures


@pytest.mark.parametrize(
    "argv",
    [
        ["search", "préavis", "--rerank-depth", "0"],
        ["search", "préavis", "--rerank-depth", "-1"],
        ["search", "préavis", "--candidates", "0"],
        ["eval", "--candidates", "-1"],
    ],
)
def test_a_depth_or_a_candidate_count_below_one_is_refused(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2 and "must be at least 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["ask", "préavis", "--rerank-depth", "5"],
        ["ask", "préavis", "--bm25-k1", "1.5"],
        ["answer-eval", "--bm25-b", "0.5"],
        ["serve", "--rerank-depth", "5"],
    ],
)
def test_a_command_refuses_the_options_that_none_of_its_modes_can_use(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("flags, modes", [([], ["hybrid"]), (["--lexical-only"], ["lexical"])])
def test_serve_loads_the_models_of_one_mode(monkeypatch, flags, modes):
    import uvicorn

    loaded = []
    monkeypatch.setattr(cli, "_retriever", lambda args, m: loaded.append((m, args.bm25_k1)))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    assert cli.main(["serve", "--bm25-k1", "1.5", *flags]) == 0
    assert loaded == [(modes, 1.5)]


@pytest.mark.parametrize("mode", ["bm25", "hybrid-bm25-rerank"])
def test_search_loads_the_models_of_the_mode_it_was_given(monkeypatch, indexed_conn, mode, capsys):
    from ragbench import db

    loaded = []
    build = cli._retriever

    def spy(args, modes):
        loaded.append(list(modes))
        return build(args, modes)

    monkeypatch.setattr(db, "connect", lambda data: indexed_conn)
    monkeypatch.setattr(cli, "_retriever", spy)
    assert cli.main(["search", "préavis", "--mode", mode, "--fake-embedder"]) == 0
    assert loaded == [[mode]] and "A3" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["lexical", "bm25"])
def test_retrieve_scores_the_evidence_in_a_mode_without_vectors(
    monkeypatch, tmp_path, indexed_conn, mode
):
    from ragbench import db

    monkeypatch.setattr(db, "connect", lambda data: indexed_conn)
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "passages.jsonl").write_text('{"article_id": "A3"}\n')
    questions = tmp_path / "q.jsonl"
    question = {
        "id": "d1", "question": "préavis de licenciement", "expected_ids": ["A3"],
        "answerable": True, "author": "draft-dev", "split": "dev",
    }  # fmt: skip
    questions.write_text(json.dumps(question) + "\n")
    out = tmp_path / "contexts.jsonl"
    argv = [
        "--data", str(tmp_path), "retrieve", "--questions", str(questions), "--mode", mode,
        "--out", str(out), "--fake-embedder",
    ]  # fmt: skip
    assert cli.main(argv) == 0
    record = json.loads(out.read_text())
    assert record["mode"] == mode and record["evidence_score"] is not None


def test_index_bm25_only_without_passages_says_to_index_first(
    monkeypatch, tmp_path, indexed_conn, capsys
):
    from ragbench import db, retrieve

    monkeypatch.setattr(db, "connect", lambda data: indexed_conn)
    indexed_conn.execute("CREATE SCHEMA no_index")
    try:
        indexed_conn.execute("SET search_path = no_index")
        assert cli.main(["--data", str(tmp_path), "index", "--bm25-only"]) == 1
        assert "run `ragbench index` first" in capsys.readouterr().err
        with pytest.raises(retrieve.NoBM25, match="run `ragbench index`$"):
            retrieve.bm25(indexed_conn, "préavis")
    finally:
        indexed_conn.execute("RESET search_path")
        indexed_conn.execute("DROP SCHEMA no_index")
