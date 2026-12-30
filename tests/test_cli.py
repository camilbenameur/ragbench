import argparse
import json
import logging

import pytest

from ragbench import answer_eval, cli, llm, retrieve
from ragbench.embed import HashEmbedder
from ragbench.llm import BudgetExceeded, LLMResult, Usage
from ragbench.rerank import OverlapReranker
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


def test_stub_provider_needs_no_flag_and_says_that_no_model_is_called(capsys):
    model, pricing = cli._make_llm(args(provider="stub", base_url=None, model=None))
    assert model.name == "stub" and pricing.input_per_mtok == 0
    out, err = capsys.readouterr()
    assert "offline stub" in err and out == ""


@pytest.mark.parametrize(
    "flag, over",
    [
        ("--base-url", {"base_url": "http://127.0.0.1:1/v1"}),
        ("--model", {"model": "m"}),
        ("--extra-body", {"extra_body": "{}"}),
        ("--price-in", {"price_in": 1.0}),
        ("--price-out", {"price_out": 1.0}),
        ("--max-usd", {"max_usd": 0.0}),
        ("--accept-paid-calls", {"accept_paid_calls": True}),
        ("--key-from-secrets-manager", {"key_from_secrets_manager": True}),
    ],
)
def test_the_stub_refuses_the_options_of_a_model_server(flag, over):
    with pytest.raises(SystemExit, match=f"{flag} given without --provider openai-compat"):
        cli._make_llm(args(**{"provider": "stub", "base_url": None, "model": None, **over}))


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


PAID_FLAGS = [
    "--provider", "openai-compat", "--base-url", "http://127.0.0.1:1/v1", "--model", "m",
    "--price-in", "1000", "--price-out", "2000", "--max-usd", "10", "--accept-paid-calls",
]  # fmt: skip
PAID_COST = (10 * 1000 + 10 * 2000) / 1e6  # what `FakeProvider` reports: 10 tokens each way


def test_answer_records_the_cost_of_a_paid_call(tmp_path, provider):
    out = answered(tmp_path, [context(evidence=0.95)], *PAID_FLAGS)
    assert json.loads(out.read_text())["cost_usd_est"] == pytest.approx(PAID_COST)


def test_ask_reports_the_cost_of_a_paid_call(on_test_db, provider, capsys):
    run, _, _ = on_test_db
    assert run("ask", *PAID_FLAGS, "--min-evidence", -1, "durée légale du travail") == 0
    assert json.loads(capsys.readouterr().out)["cost_usd_est"] == pytest.approx(PAID_COST)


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


def test_a_key_that_cannot_be_sent_stops_the_command_without_printing_it(monkeypatch):
    pytest.importorskip("httpx")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-S3cr\net")
    with pytest.raises(SystemExit, match="API key") as e:
        cli._make_llm(args())
    assert "S3cr" not in str(e.value)


@pytest.mark.parametrize(
    "url",
    [
        "localhost:8080/v1",
        "bench:S3cretPass@proxy.example/v1",
        "http:/bench:S3cretPass@proxy.example/v1",
        "http://bench:S3cretPass#1@proxy.example/v1",
        "http://:8080/v1",
    ],
)
def test_a_base_url_that_cannot_be_called_is_refused_without_repeating_it(url, provider):
    with pytest.raises(SystemExit, match="--base-url must be an http") as e:
        cli._make_llm(args(base_url=url))
    assert "S3cret" not in str(e.value)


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
    monkeypatch.setattr(cli, "_retriever", lambda a, modes: None)
    before = list(access.filters)
    access.filters[:] = []  # an earlier `serve` in this process leaves its filter behind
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
        r = Retriever(indexed_conn, HashEmbedder(), reranker=OverlapReranker())
        hits = r.search(line["question"], mode, 2)
        assert record["mode"] == mode
        assert [p["article_id"] for p in record["passages"]] == [h.article_id for h in hits]


def test_retrieve_command_sends_only_the_questions_of_the_asked_split(on_test_db):
    run, questions, tmp = on_test_db
    out = tmp / "contexts.jsonl"
    assert run("retrieve", "--questions", questions, "--split", "dev", "--out", out) == 0
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["d1"]


def test_ask_command_applies_the_gate_it_is_given(on_test_db, capsys):
    run, _, _ = on_test_db
    question = "durée légale du travail effectif"
    assert run("ask", "--min-evidence", 2, question) == 0  # no cosine reaches 2
    assert json.loads(capsys.readouterr().out)["status"] == "refused_no_evidence"
    assert run("ask", "--min-evidence", -1, question) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "answered"


PASSAGE = {"article_id": "A1", "source": "code-du-travail", "text": "Le texte exact de la loi."}


def context(qid="q1", evidence=0.85, split="test", passages=1):
    return {
        "id": qid,
        "question": "Quelle est la durée légale ?",
        "answerable": True,
        "expected_ids": ["A1"],
        "author": "human",
        "split": split,
        "evidence_score": evidence,
        "passages": [PASSAGE] * passages,
    }


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def answered(tmp_path, contexts, *flags, name="answers.jsonl"):
    """Run `answer` with the stub on these contexts; return the answers file."""
    out = tmp_path / name
    ctx = jsonl(tmp_path / f"ctx-{name}", contexts)
    assert cli.main(["answer", "--contexts", str(ctx), "--out", str(out), *flags]) == 0
    return out


def replay(tmp_path, records, *flags):
    """Run `answer-eval --recorded`; return the exit code and the report (None if none)."""
    out = tmp_path / "report"
    rc = cli.main(["answer-eval", "--recorded", str(records), "--out", str(out), *flags])
    reports = list(out.glob("*.json"))
    return rc, json.loads(reports[0].read_text()) if reports else None


@pytest.mark.parametrize("gate,evidence", [(0.80, 0.85), (0.90, 0.92)])
def test_replay_uses_the_gate_stored_in_the_records(tmp_path, gate, evidence):
    records = answered(tmp_path, [context(evidence=evidence)], "--min-evidence", str(gate))
    rc, report = replay(tmp_path, records)
    assert rc == 0 and report["min_evidence"] == gate
    assert report["status_counts"]["answered"] == 1 and "gate_override" not in report


def test_replay_of_a_high_gate_recording_does_not_ask_to_record_again(tmp_path):
    records = answered(tmp_path, [context(evidence=0.88)], "--min-evidence", "0.9")
    rc, report = replay(tmp_path, records)
    assert rc == 0 and report["status_counts"]["refused_no_evidence"] == 1


def test_an_explicit_gate_wins_on_replay_and_the_report_says_so(tmp_path, capsys):
    records = answered(tmp_path, [context(evidence=0.85)], "--min-evidence", "0.8")
    capsys.readouterr()
    rc, report = replay(tmp_path, records, "--min-evidence", "0.87")
    assert rc == 0 and report["min_evidence"] == 0.87
    assert report["status_counts"]["refused_no_evidence"] == 1
    assert "recorded with: 0.8" in report["gate_override"]
    assert "evidence gate set by --min-evidence 0.87" in capsys.readouterr().out


def test_replay_of_records_without_settings_uses_the_default_gate(tmp_path):
    records = answered(tmp_path, [context()])
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    for r in rows:
        del r["generation"]
    rc, report = replay(tmp_path, jsonl(tmp_path / "old.jsonl", rows))
    assert rc == 0 and report["min_evidence"] == 0.87


def test_replay_of_mixed_gates_asks_for_the_flag(tmp_path, capsys):
    low = answered(tmp_path, [context("q1")], "--min-evidence", "0.8", name="low.jsonl")
    high = answered(tmp_path, [context("q2", evidence=0.95)], name="high.jsonl")
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(low.read_text() + high.read_text())
    assert replay(tmp_path, mixed) == (2, None)
    assert "pass --min-evidence" in capsys.readouterr().err
    rc, report = replay(tmp_path, mixed, "--min-evidence", "0.8")
    assert rc == 0 and report["status_counts"]["answered"] == 2


def test_a_live_answer_eval_without_the_flag_gates_at_the_default(tmp_path, monkeypatch):
    from ragbench import answer_eval as ae

    seen = {}

    def run_live(questions, retriever, llm, cfg, sink, generation, on_record=None):
        seen.update(cfg=cfg.min_evidence, generation=generation["min_evidence"])
        return []

    monkeypatch.setattr(cli, "_retriever", lambda args: None)
    monkeypatch.setattr(ae, "run_live", run_live)
    (tmp_path / "processed").mkdir()
    jsonl(tmp_path / "processed" / "passages.jsonl", [{"article_id": "A1"}])
    q = {k: v for k, v in context().items() if k not in ("evidence_score", "passages")}
    questions = jsonl(tmp_path / "q.jsonl", [q])
    argv = ["--data", str(tmp_path), "answer-eval", "--questions", str(questions)]
    assert cli.main([*argv, "--out", str(tmp_path / "report")]) == 0
    assert seen == {"cfg": 0.87, "generation": 0.87}


@pytest.mark.parametrize(
    "held,asked,recorded,warned", [(5, 10, 5, True), (9, 5, 5, False), (5, 5, 5, False)]
)
def test_answer_records_no_more_passages_than_the_contexts_hold(
    tmp_path, capsys, held, asked, recorded, warned
):
    contexts = [context("q1", passages=held), context("q2", passages=1)]
    out = answered(tmp_path, contexts, "--passages", str(asked))
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["generation"]["passages"] for r in records] == [recorded, recorded]
    assert len(records[0]["passages"]) == recorded
    assert ("warning: --passages" in capsys.readouterr().err) is warned


def test_replay_keeps_only_the_asked_split(tmp_path, capsys):
    records = answered(tmp_path, [context("t1"), context("d1", split="dev")])
    rc, report = replay(tmp_path, records, "--split", "dev")
    assert rc == 0 and report["n_questions"] == 1
    assert [s["id"] for s in report["per_question"]] == ["d1"]


def test_replay_with_nothing_left_in_the_split_fails(tmp_path, capsys):
    records = answered(tmp_path, [context("t1")])
    assert replay(tmp_path, records, "--split", "dev") == (1, None)
    assert "no question to evaluate" in capsys.readouterr().err


def test_replay_refuses_record_instead_of_ignoring_it(tmp_path, capsys):
    records = answered(tmp_path, [context()])
    copy = tmp_path / "copy.jsonl"
    assert replay(tmp_path, records, "--record", str(copy)) == (2, None)
    assert "--record" in capsys.readouterr().err and not copy.exists()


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
        data=None, fake_embedder=True, threads=None, rrf_k=17, bm25_k1=1.5, bm25_b=0.5,
        candidates=50, rerank_depth=7,
    )  # fmt: skip
    r = cli._retriever(a, modes)
    assert (r.embedder is not None, r.reranker is not None) == (embedder, reranker)
    assert (r.rrf_k, r.bm25_k1, r.bm25_b, r.candidates, r.rerank_depth) == (17, 1.5, 0.5, 50, 7)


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


@pytest.mark.parametrize("command", ["eval", "answer-eval"])
@pytest.mark.parametrize("tag", ["openai/gpt-oss-20b", "openai\\gpt"])
def test_a_tag_that_cannot_be_in_a_file_name_is_refused_before_any_work(
    command, tag, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "_retriever", lambda *a: pytest.fail("work started"))
    monkeypatch.setattr(cli, "_make_llm", lambda a: pytest.fail("work started"))
    with pytest.raises(SystemExit) as e:
        cli.main([command, "--tag", tag])
    assert e.value.code == 2 and "without / or" in capsys.readouterr().err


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


@pytest.mark.parametrize(
    "mode, own",
    [("hybrid", {}), ("bm25-rerank", {"bm25_k1": 1.5, "bm25_b": 0.5, "rerank_depth": 2,
                                      "reranker": "overlap-test-reranker",
                                      "reranker_revision": None})],
)  # fmt: skip
def test_answers_keep_the_retrieval_settings_that_chose_their_passages(
    on_test_db, indexed_conn, capsys, mode, own
):
    from ragbench import db

    run, questions, tmp = on_test_db
    contexts = tmp / "contexts.jsonl"
    options = ["--mode", mode, "--candidates", 4, "--rrf-k", 7, "--out", contexts]
    if own:
        options += ["--bm25-k1", 1.5, "--bm25-b", 0.5, "--rerank-depth", 2]
    assert run("retrieve", "--questions", questions, *options) == 0
    used = {"mode": mode, "candidates": 4, "rrf_k": 7, **own}
    used["index"] = db.index_provenance(indexed_conn)
    records = answered(tmp, [json.loads(line) for line in contexts.read_text().splitlines()])
    assert [json.loads(line)["retrieval"] for line in records.read_text().splitlines()] == [
        used
    ] * 2
    capsys.readouterr()
    rc, report = replay(tmp, records)
    assert rc == 0 and report["retrieval"] == [used]
    assert f"- retrieval settings: {json.dumps(used, sort_keys=True)}" in capsys.readouterr().out


def test_a_live_answer_eval_records_its_retrieval_settings(on_test_db):
    run, questions, tmp = on_test_db
    record, out = tmp / "run.jsonl", tmp / "reports"
    options = ["--candidates", 3, "--rrf-k", 1, "--record", record, "--out", out]
    assert run("answer-eval", "--questions", questions, *options) == 0
    kept = [json.loads(line)["retrieval"] for line in record.read_text().splitlines()]
    assert [(k["mode"], k["candidates"], k["rrf_k"]) for k in kept] == [("hybrid", 3, 1)] * 2
    assert json.loads(next(out.glob("*.json")).read_text())["retrieval"] == kept[:1]


def test_records_without_retrieval_settings_replay_without_the_line(tmp_path, capsys):
    records = answered(tmp_path, [context()])
    capsys.readouterr()
    rc, report = replay(tmp_path, records)
    assert rc == 0 and "retrieval" not in report
    assert "retrieval settings" not in capsys.readouterr().out


@pytest.fixture
def numbered(indexed_conn):
    """A temporary table that hides `passages`, holding one article per number."""
    numbers = ["7.3", "73", "5.7", "57", "12.3", "2.", "L. 3121-27", "R*1422-1"]
    indexed_conn.execute(
        "CREATE TEMP TABLE passages (article_id text, source text, display_num text)"
    )
    try:
        for n in numbers:
            indexed_conn.execute("INSERT INTO passages VALUES (%s, 'x', %s)", (f"id {n}", n))
        yield indexed_conn
    finally:
        indexed_conn.execute("DROP TABLE pg_temp.passages")


@pytest.mark.parametrize(
    "ref, found",
    [
        ("7.3", ["7.3"]),
        ("73", ["73"]),
        ("57", ["57"]),
        ("1.23", []),  # does not exist; without its dot it reads as 12.3
        ("2", ["2."]),
        ("L. 3121-27", ["L. 3121-27"]),
        ("L.3121-27", ["L. 3121-27"]),
        ("l3121-27", ["L. 3121-27"]),
        ("L. 3121-27.", ["L. 3121-27"]),
        ("r*1422-1", ["R*1422-1"]),
        ("R.*1422-1", ["R*1422-1"]),
        ("id 73", ["73"]),
    ],
)
def test_a_citation_number_keeps_its_dots(numbered, ref, found):
    assert [r[2] for r in cli._resolve(numbered, ref)] == found


def test_more_candidates_than_pgvector_takes_are_refused_for_vector_modes_only(on_test_db, capsys):
    run, _, _ = on_test_db
    with pytest.raises(SystemExit, match="--candidates 1001: a vector search takes at most 1000"):
        run("search", "--mode", "hybrid", "--candidates", 1001, "préavis")
    assert run("search", "--mode", "hybrid", "--candidates", 1000, "préavis") == 0
    assert run("search", "--mode", "lexical", "--candidates", 2000, "préavis") == 0
    assert "A3" in capsys.readouterr().out
