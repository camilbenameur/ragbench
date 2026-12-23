"""The published results and question files: what the README says must match what is committed."""

import json
from collections import Counter
from pathlib import Path

import pytest

from ragbench import answer_eval as ae
from ragbench import evaluate as ev
from ragbench import questions as qm
from ragbench.retrieve import MODES

ROOT = Path(__file__).parent.parent
EVALS = ROOT / "evals"
README = (ROOT / "README.md").read_text()
RECORDED = EVALS / "recorded" / "test-gpt-oss-20b.jsonl"
ANSWERS_REPORT = EVALS / "results" / "2026-12-07-202721-answers-test-gpt-oss-20b.json"
RETRIEVAL_REPORT = EVALS / "results" / "2026-12-07-184014-test.json"
DEV_REPORT = EVALS / "results" / "2026-12-23-235931-dev.json"
PASSAGES = ROOT / "data" / "processed" / "passages.jsonl"
# Kinds of the dev questions after the first ten; each note starts with its kind.
DEV_KINDS = (
    "single-fact lookup",
    "multi-passage synthesis",
    "unanswerable",
    "version or option",
    "worded unlike the source",
)


def test_replaying_the_recorded_answers_gives_the_published_figures():
    res = ae.score_records(ae.read_records(RECORDED), min_evidence=0.87)
    a, u = res["answerable"], res["unanswerable"]
    assert (res["n_answerable"], res["n_unanswerable"]) == (45, 15)
    assert a["answered"]["k"] == 28
    assert a["answered_and_cites_expected"]["k"] == 24
    by_status = [p["status"] for p in res["per_question"] if p["answerable"]]
    assert by_status.count("refused_no_evidence") == 5 and by_status.count("refused_by_model") == 3
    assert a["false_refusal"]["k"] == 8
    assert a["citation_check_failed"]["k"] == 9
    assert u["correct_refusal"]["k"] == 15 and u["correct_refusal"]["n"] == 15
    for text in (
        "28 of 45",
        "24 of 45",
        "8 of 45",
        "9 of 45",
        "15 of 15",
        "5 by the evidence gate, 3 by the model",
    ):
        assert text in README


def test_the_committed_answers_report_is_what_the_replay_produces():
    report = json.loads(ANSWERS_REPORT.read_text())
    res = ae.score_records(ae.read_records(RECORDED), report["min_evidence"])
    for key in ("status_counts", "answerable", "unanswerable", "per_question"):
        assert res[key] == report[key], key
    assert report["publishable"] is True


def test_the_readme_retrieval_table_matches_the_committed_report():
    summary = json.loads(RETRIEVAL_REPORT.read_text())["summary"]
    for mode, e in summary.items():
        row = next(line for line in README.splitlines() if line.startswith(f"| {mode} |"))
        for metric in ("recall@5", "recall@10", "mrr@10"):
            lo, hi = e[metric]["ci95"]
            assert f"{e[metric]['mean']:.2f} [{lo:.2f}, {hi:.2f}]" in row, (mode, metric)


def test_the_published_question_files_are_valid_and_do_not_overlap():
    test = qm.load(EVALS / "questions.jsonl")
    dev = qm.load(EVALS / "dev.jsonl")
    assert len(test) == 60 and sum(q.answerable for q in test) == 45
    assert len(dev) == 45
    assert {q.split for q in test} == {"test"} and {q.split for q in dev} == {"dev"}
    ids = [q.id for q in test + dev]
    assert len(ids) == len(set(ids))
    assert not {q.question for q in test} & {q.question for q in dev}
    expected = lambda qs: {i for q in qs for i in q.expected_ids}  # noqa: E731
    assert not expected(test) & expected(dev)  # the threshold was read off dev only


def test_the_dev_questions_added_after_the_first_ten_are_balanced_by_kind():
    added = qm.load(EVALS / "dev.jsonl")[10:]
    assert Counter(q.notes.split(":")[0] for q in added) == dict.fromkeys(DEV_KINDS, 7)
    assert all(q.answerable != q.notes.startswith("unanswerable:") for q in added)
    assert {q.author for q in added} == {"draft-dev"}
    assert [q.id for q in added] == [f"dev{n:03d}" for n in range(11, 46)]
    assert len({q.question for q in added}) == len(added)


def test_the_committed_dev_report_scores_every_mode_on_the_current_dev_set():
    report = json.loads(DEV_REPORT.read_text())
    assert report["publishable"] is False and report["split_filter"] == "dev"
    assert set(report["per_question"]) == set(report["summary"]) == set(MODES)
    expected = {q.id: q.expected_ids for q in qm.load(EVALS / "dev.jsonl") if q.answerable}
    for mode, rows in report["per_question"].items():
        assert [r["id"] for r in rows] == list(expected), mode
        for r in rows:
            scores = ev.score_ranking(r["top10"], expected[r["id"]])
            assert {m: r[m] for m in scores} == scores, (mode, r["id"])


def test_what_the_readme_says_of_the_dev_run_holds_in_the_dev_report():
    section = README.split("## Development comparison")[1].split("\n## ")[0]
    assert DEV_REPORT.with_suffix(".md").name in section
    assert "not a published result" in section
    pairs = json.loads(DEV_REPORT.read_text())["paired_differences"]

    def gap(a, b, metric):
        """95% interval of a minus b, whichever way round the report lists the pair."""
        for p in pairs:
            if p["metric"] == metric and (p["a"], p["b"]) == (a, b):
                return p["ci95"]
            if p["metric"] == metric and (p["a"], p["b"]) == (b, a):
                return [-p["ci95"][1], -p["ci95"][0]]
        raise KeyError((a, b, metric))

    def apart(a, b, metric):
        lo, hi = gap(a, b, metric)
        return lo > 0 or hi < 0

    # every other mode above the ts_rank baseline on recall@5; BM25 above it on all four
    assert all(gap(m, "lexical", "recall@5")[0] > 0 for m in MODES if m != "lexical")
    assert all(gap("bm25", "lexical", m)[0] > 0 for m in ev.METRIC_NAMES)
    # BM25, alone or fused, cannot be told apart from the published modes on recall@5
    for new in ("bm25", "hybrid-bm25"):
        assert not any(apart(new, old, "recall@5") for old in ("vector", "hybrid")), new
    assert not any(apart("hybrid-bm25", "hybrid", m) for m in ev.METRIC_NAMES)
    # the reranker moves the baseline, and no other first stage on recall@5 or MRR@10
    assert gap("lexical-rerank", "lexical", "recall@5")[0] > 0
    assert gap("lexical-rerank", "lexical", "mrr@10")[0] > 0
    for first in ("vector", "hybrid", "bm25", "hybrid-bm25"):
        for m in ("recall@5", "mrr@10"):
            assert not apart(f"{first}-rerank", first, m), (first, m)


@pytest.mark.skipif(not PASSAGES.exists(), reason="needs `ragbench parse` (the corpus)")
def test_every_expected_article_exists_in_the_corpus():
    known = {json.loads(line)["article_id"] for line in PASSAGES.open()}
    for name in ("questions.jsonl", "dev.jsonl"):
        qm.load(EVALS / name, known)
