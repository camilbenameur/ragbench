import json
import subprocess
import time

import pytest

from ragbench import answer_eval, cli, evaluate
from ragbench.questions import Question
from ragbench.retrieve import Retriever


def test_score_ranking_exact_values():
    ranked = ["x", "a", "b", "y", "c"]
    s = evaluate.score_ranking(ranked, ["a", "c"])
    assert s == {"recall@1": 0.0, "recall@5": 1.0, "recall@10": 1.0, "mrr@10": 0.5}
    far = [f"n{i}" for i in range(6)] + ["a"]  # the expected article is 7th
    s = evaluate.score_ranking(far, ["a"])
    assert s["recall@5"] == 0.0 and s["recall@10"] == 1.0 and s["mrr@10"] == pytest.approx(1 / 7)
    beyond = [f"n{i}" for i in range(10)] + ["a"]  # 11th: outside every cutoff
    assert set(evaluate.score_ranking(beyond, ["a"]).values()) == {0.0}


def rows(values, ids=("q1", "q2", "q3", "q4")):
    ids = ids[: len(values)]
    return [
        {"id": i, "latency_ms": 1.0, **{m: v for m in evaluate.METRIC_NAMES}}
        for i, v in zip(ids, values, strict=True)
    ]


def test_paired_difference_has_the_sign_of_a_minus_b_and_lies_in_its_interval():
    per_mode = {"lexical": rows([0, 0, 1, 0]), "vector": rows([1, 1, 1, 1])}
    summary, pairs = evaluate.summarise(per_mode, n_boot=500)
    assert summary["lexical"]["recall@5"]["mean"] == 0.25
    assert summary["vector"]["recall@5"]["mean"] == 1.0
    p = next(p for p in pairs if p["metric"] == "recall@5")
    assert (p["a"], p["b"], p["n"]) == ("lexical", "vector", 4)
    assert p["diff_a_minus_b"] == pytest.approx(-0.75)  # lexical is worse: negative
    lo, hi = p["ci95"]
    assert lo <= p["diff_a_minus_b"] <= hi and hi < 0  # the interval excludes 0, same sign
    swapped = next(
        p
        for p in evaluate.summarise(
            {"lexical": per_mode["vector"], "vector": per_mode["lexical"]}, 500
        )[1]
        if p["metric"] == "recall@5"
    )
    assert swapped["diff_a_minus_b"] == pytest.approx(0.75)


def test_pairs_use_only_questions_scored_in_both_modes():
    per_mode = {
        "lexical": rows([1, 0], ("q1", "q2")),
        "vector": rows([1, 1, 1], ("q1", "q2", "q3")),
    }
    _, pairs = evaluate.summarise(per_mode, n_boot=100)
    assert {p["n"] for p in pairs} == {2}


def test_modes_outside_the_published_three_are_paired_too():
    per_mode = {"vector": rows([1, 0]), "another-mode": rows([1, 1])}
    _, pairs = evaluate.summarise(per_mode, n_boot=100)
    assert {(p["a"], p["b"]) for p in pairs} == {("vector", "another-mode")}


def test_the_order_of_the_modes_asked_for_does_not_flip_the_differences():
    per_mode = {"bm25": rows([1, 1]), "lexical": rows([1, 0])}
    _, pairs = evaluate.summarise(per_mode, n_boot=100)
    first = pairs[0]
    assert (first["a"], first["b"], first["diff_a_minus_b"]) == ("lexical", "bm25", -0.5)


def test_the_report_records_the_bm25_parameters():
    meta = {"embedding_model": "x", "rrf_k": 60, "candidates": 100, "bm25_k1": 1.2, "bm25_b": 0.75}
    rep = evaluate.build_report([q("llm-drafted", "test")], {"bm25": rows([1])}, meta, n_boot=50)
    assert "BM25 k1 = 1.2, b = 0.75" in evaluate.render_markdown(rep)


def test_the_report_names_the_reranker_its_revision_and_its_depth():
    rep = evaluate.build_report([q("llm-drafted", "test")], {"bm25": rows([1])}, {}, n_boot=50)
    rep.update(embedding_model="x", rrf_k=60, candidates=100)
    rep.update(reranker=None, reranker_revision=None, rerank_depth=None)
    assert "reranker" not in evaluate.render_markdown(rep)
    rep.update(reranker="ce", reranker_revision="a" * 40, rerank_depth=30)
    assert "- reranker: ce @ aaaaaaaaaaaa; depth = 30 passages" in evaluate.render_markdown(rep)


def q(author, split):
    return Question("x1", "une question ?", ["A"], True, author, split)


@pytest.mark.parametrize(
    "author, split",
    [("llm-drafted", "dev"), ("draft-dev", "test"), ("draft-dev", "dev")],
)
def test_either_dev_marker_makes_a_retrieval_report_unpublishable(author, split):
    per_mode = {"lexical": rows([1, 0, 1, 1])}
    rep = evaluate.build_report([q(author, split)], per_mode, {}, n_boot=50)
    assert rep["publishable"] is False


def test_a_retrieval_report_with_nothing_scored_is_valid_json_and_renders_n_a(tmp_path):
    meta = {"embedding_model": "n/a", "rrf_k": 60, "candidates": 100}
    rep = evaluate.build_report([], {"lexical": [], "vector": []}, meta, n_boot=50)
    j, m = evaluate.write_report(rep, tmp_path)
    json.loads(j.read_text(), parse_constant=lambda c: pytest.fail(f"{c} is not JSON"))
    assert "n/a / n/a" in m.read_text()


def test_a_test_split_report_is_publishable():
    rep = evaluate.build_report([q("llm-drafted", "test")], {"lexical": rows([1])}, {}, n_boot=50)
    assert rep["publishable"] is True


REFUSAL = '{"refusal": true, "answer": null, "citations": []}'


@pytest.mark.parametrize(
    "author, split", [("llm-drafted", "dev"), ("draft-dev", "test"), ("draft-dev", "dev")]
)
def test_either_dev_marker_makes_an_answer_report_unpublishable(author, split):
    record = {
        "id": "x1", "question": "q ?", "answerable": True, "expected_ids": ["A"],
        "author": author, "split": split, "evidence_score": 0.95,
        "passages": [{"article_id": "A", "text": "texte"}], "raw_output": REFUSAL, "llm": "x",
        "tokens_in": 1, "tokens_out": 1, "cost_usd_est": 0.0,
    }  # fmt: skip
    assert answer_eval.build_report([record], 0.5, {})["publishable"] is False


def test_the_cold_first_query_is_not_timed():
    class Slow:
        candidates = 10

        def __init__(self):
            self.calls = 0

        def search(self, query, mode, limit):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.3)  # the cold start
            return []

    r = Slow()
    questions = [
        Question(f"q{i}", "une question ?", ["A"], True, "human", "test") for i in range(3)
    ]
    out = evaluate.run_mode(r, questions, "lexical")
    assert r.calls == 4 and len(out) == 3
    assert max(row["latency_ms"] for row in out) < 100


def test_machine_info_names_the_cpu_and_the_report_prints_it():
    m = evaluate.machine_info()
    assert m["cpu_count"] and m["platform"] and m["cpu"]
    rep = evaluate.build_report(
        [q("llm-drafted", "test")], {"lexical": rows([1])}, {"machine": m}, n_boot=50
    )
    rep.update(embedding_model="x", rrf_k=60, candidates=100)
    assert "machine:" in evaluate.render_markdown(rep)


def test_eval_records_the_postgresql_and_pgvector_versions(
    indexed_conn, passages, tmp_path, monkeypatch
):
    """The planner, hence the use of the approximate index, depends on the server version."""
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "passages.jsonl").write_text("".join(json.dumps(p) + "\n" for p in passages))
    questions = tmp_path / "questions.jsonl"
    question = {
        "id": "q1", "question": "durée légale du travail", "expected_ids": ["A1"],
        "answerable": True, "author": "human", "split": "test",
    }  # fmt: skip
    questions.write_text(json.dumps(question) + "\n")
    monkeypatch.setattr(cli, "_retriever", lambda args, modes: Retriever(indexed_conn))
    out = tmp_path / "results"
    argv = ["--data", str(tmp_path), "eval", "--questions", str(questions), "--modes", "lexical"]
    assert cli.main([*argv, "--out", str(out), "--bootstrap", "10"]) == 0

    (server,) = indexed_conn.execute("SHOW server_version").fetchone()
    (pgvector,) = indexed_conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    report = json.loads(next(out.glob("*.json")).read_text())
    assert report["database"] == {"postgresql": server, "pgvector": pgvector}
    text = next(out.glob("*.md")).read_text()
    assert f"- database: PostgreSQL {server}, pgvector {pgvector}" in text


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    hermetic = ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=no-hooks"]
    command = ["git", "-C", str(repo), *identity, *hermetic, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A repository that stands for the one holding the package, run from another repository."""
    repos = []
    for name in ("code", "elsewhere"):
        repo = tmp_path / name
        repo.mkdir()
        git(repo, "init", "-q")
        (repo / "evaluate.py").write_text(name)
        git(repo, "add", "evaluate.py")
        git(repo, "commit", "-q", "-m", name)
        repos.append(repo)
    monkeypatch.setattr(evaluate, "__file__", str(repos[0] / "evaluate.py"))
    monkeypatch.chdir(repos[1])
    return repos[0]


def test_the_commit_is_that_of_the_package_and_says_when_it_was_modified(checkout):
    head = git(checkout, "rev-parse", "--short", "HEAD")
    assert evaluate.git_commit() == head
    (checkout / "evaluate.py").write_text("modified")
    assert evaluate.git_commit() == f"{head}-dirty"


@pytest.mark.parametrize("command", ["eval", "answer-eval"])
def test_a_report_names_the_commit_of_the_start_of_the_run(
    checkout, on_test_db, monkeypatch, command
):
    run, questions, tmp = on_test_db
    head = git(checkout, "rev-parse", "--short", "HEAD")
    name = "run_mode" if command == "eval" else "run_live"
    module = evaluate if command == "eval" else answer_eval
    real = getattr(module, name)

    def commits_during_the_run(*args):
        git(checkout, "commit", "-q", "--allow-empty", "-m", "during the run")
        return real(*args)

    monkeypatch.setattr(module, name, commits_during_the_run)
    options = ["--modes", "lexical", "--bootstrap", 10] if command == "eval" else []
    out = tmp / "reports"
    assert run(command, "--questions", questions, "--out", out, *options) == 0
    assert json.loads(next(out.glob("*.json")).read_text())["git_commit"] == head
