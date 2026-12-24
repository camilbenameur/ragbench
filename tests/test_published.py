"""The published results and question files: what the README says must match what is committed."""

import json
import random
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from ragbench import answer_eval as ae
from ragbench import evaluate as ev
from ragbench import metrics
from ragbench import questions as qm

ROOT = Path(__file__).parent.parent
EVALS = ROOT / "evals"
README = (ROOT / "README.md").read_text()
RECORDED = EVALS / "recorded" / "test-gpt-oss-20b.jsonl"
ANSWERS_REPORT = EVALS / "results" / "2026-12-24-024821-answers-test-gpt-oss-20b.json"
RETRIEVAL_REPORT = EVALS / "results" / "2026-12-07-184014-test.json"
DEV_REPORT = EVALS / "results" / "2026-12-23-235931-dev.json"
# The dev report is a snapshot: the questions and the modes of that run, not the current ones.
DEV_REPORT_QUESTIONS = EVALS / "results" / "2026-12-23-235931-dev-questions.jsonl"
FIRST_STAGES = ("lexical", "vector", "hybrid", "bm25", "hybrid-bm25")
DEV_REPORT_MODES = (*FIRST_STAGES, *(f"{m}-rerank" for m in FIRST_STAGES))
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
    assert a["answered"]["k"] == 29
    assert a["answered_and_cites_expected"]["k"] == 25
    by_status = [p["status"] for p in res["per_question"] if p["answerable"]]
    assert by_status.count("refused_no_evidence") == 5 and by_status.count("refused_by_model") == 3
    assert a["false_refusal"]["k"] == 8
    assert a["citation_check_failed"]["k"] == 8
    assert u["correct_refusal"]["k"] == 15 and u["correct_refusal"]["n"] == 15
    for text in (
        "29 of 45 [0.50, 0.77]",
        "25 of 45 [0.41, 0.69]",
        "| Answerable, refused (5 by the evidence gate, 3 by the model) | 8 of 45 |",
        "| Answerable, withheld by the citation checker | 8 of 45 |",
        "16 answerable questions without an answer",
        "15 of 15",
        "16 answerable questions without an answer",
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


def test_every_replaced_target_is_declared_and_counted():
    drawn = json.loads((EVALS / "targets.json").read_text())["targets"]
    candidates = {"test-" + t["slot"]: t["candidates"] for t in drawn}
    replaced = 0
    for q in qm.load(EVALS / "questions.jsonl"):
        if not q.answerable:
            continue
        order = candidates[q.id]
        used = next(i for i, c in enumerate(order) if c in q.expected_ids)
        replaced += used > 0
        assert ("Replaced target" in q.notes) == (used > 0), q.id
        assert all(c in q.notes for c in order[:used]), q.id
    assert f"the {replaced} replacements" in (EVALS / "README.md").read_text()


def test_the_dev_questions_added_after_the_first_ten_are_balanced_by_kind():
    added = qm.load(EVALS / "dev.jsonl")[10:]
    assert Counter(q.notes.split(":")[0] for q in added) == dict.fromkeys(DEV_KINDS, 7)
    assert all(q.answerable != q.notes.startswith("unanswerable:") for q in added)
    assert {q.author for q in added} == {"draft-dev"}
    assert [q.id for q in added] == [f"dev{n:03d}" for n in range(11, 46)]
    assert len({q.question for q in added}) == len(added)


@cache
def _draws(n: int, n_boot: int, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    return np.array([[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)])


def _bootstrap_with_numpy(a, b, n_boot=10000, alpha=0.05, seed=0):
    d = np.asarray(a, float) if b is None else np.subtract(a, b)
    means = np.sort(d[_draws(len(d), n_boot, seed)].mean(axis=1))
    lo, hi = int(n_boot * alpha / 2), min(n_boot - 1, int(n_boot * (1 - alpha / 2)))
    return float(means[lo]), float(means[hi])


@pytest.fixture
def fast_bootstrap(monkeypatch):
    """`metrics.paired_bootstrap_ci` with the same resamples, computed in one array operation: a
    whole report has hundreds of intervals."""
    monkeypatch.setattr(metrics, "paired_bootstrap_ci", _bootstrap_with_numpy)


def _rounded(x):
    """Floats to 9 decimals, so that a platform difference in the last bit is not a failure."""
    if isinstance(x, float):
        return round(x, 9)
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_rounded(v) for v in x]
    return x


def _expected_in_the_dev_report() -> dict:
    return {q.id: q.expected_ids for q in qm.load(DEV_REPORT_QUESTIONS) if q.answerable}


def test_the_rows_of_the_dev_report_score_as_recorded():
    report = json.loads(DEV_REPORT.read_text())
    assert report["publishable"] is False and report["split_filter"] == "dev"
    assert set(report["per_question"]) == set(report["summary"]) == set(DEV_REPORT_MODES)
    expected = _expected_in_the_dev_report()
    assert len(expected) == 36
    for mode, rows in report["per_question"].items():
        assert [r["id"] for r in rows] == list(expected), mode
        for r in rows:
            scores = ev.score_ranking(r["top10"], expected[r["id"]])
            assert {m: r[m] for m in scores} == scores, (mode, r["id"])


def test_the_means_intervals_and_text_of_the_dev_report_follow_from_its_rows(fast_bootstrap):
    report = json.loads(DEV_REPORT.read_text())
    summary, pairs = ev.summarise(report["per_question"])
    assert _rounded(summary) == _rounded(report["summary"])
    assert _rounded(pairs) == _rounded(report["paired_differences"])
    assert ev.render_markdown(report) == DEV_REPORT.with_suffix(".md").read_text()


def _gap(pairs, a, b, metric):
    """95% interval of a minus b, whichever way round the pairs list the two modes."""
    for p in pairs:
        if p["metric"] == metric and (p["a"], p["b"]) == (a, b):
            return p["ci95"]
        if p["metric"] == metric and (p["a"], p["b"]) == (b, a):
            return [-p["ci95"][1], -p["ci95"][0]]
    raise KeyError((a, b, metric))


def test_the_claims_of_the_readme_on_the_dev_run_hold_in_the_dev_report(fast_bootstrap):
    section = README.split("## Development comparison")[1].split("\n## ")[0]
    assert DEV_REPORT.with_suffix(".md").name in section
    for text in (
        "not a published result",
        "All nine other modes did better than `lexical`",
        "only six of the nine still do on recall@5 (not `vector`, `bm25` or `hybrid-bm25`)",
        "`bm25` only on recall@1 and MRR@10",
        "could not be told apart from `vector` or `hybrid` on recall@5",
        "nor `hybrid-bm25` from `hybrid` on any metric",
        "The reranker improved `lexical` on recall@5 and MRR@10",
        "it made no measurable difference on either",
        "nothing here argues for turning the reranker on",
    ):
        assert text in section, text
    report = json.loads(DEV_REPORT.read_text())
    pairs = report["paired_differences"]

    def apart(a, b, metric):
        lo, hi = _gap(pairs, a, b, metric)
        return lo > 0 or hi < 0

    # every other mode above the ts_rank baseline on recall@5; BM25 above it on all four
    others = [m for m in DEV_REPORT_MODES if m != "lexical"]
    assert all(_gap(pairs, m, "lexical", "recall@5")[0] > 0 for m in others)
    assert all(_gap(pairs, "bm25", "lexical", m)[0] > 0 for m in ev.METRIC_NAMES)
    # the same without the eight answerable questions written to debug the pipeline
    later_ids = {q.id for q in qm.load(DEV_REPORT_QUESTIONS)[10:]}
    later = {
        m: [r for r in rows if r["id"] in later_ids] for m, rows in report["per_question"].items()
    }
    summary, later_pairs = ev.summarise(later)
    assert summary["lexical"]["n"] == 28
    behind = [m for m in others if not _gap(later_pairs, m, "lexical", "recall@5")[0] > 0]
    assert behind == ["vector", "bm25", "hybrid-bm25"]
    above = [m for m in ev.METRIC_NAMES if _gap(later_pairs, "bm25", "lexical", m)[0] > 0]
    assert above == ["recall@1", "mrr@10"]
    # BM25, alone or fused, cannot be told apart from the published modes on recall@5
    for new in ("bm25", "hybrid-bm25"):
        assert not any(apart(new, old, "recall@5") for old in ("vector", "hybrid")), new
    assert not any(apart("hybrid-bm25", "hybrid", m) for m in ev.METRIC_NAMES)
    # the reranker moves the baseline, and no other first stage on recall@5 or MRR@10
    assert _gap(pairs, "lexical-rerank", "lexical", "recall@5")[0] > 0
    assert _gap(pairs, "lexical-rerank", "lexical", "mrr@10")[0] > 0
    for first in ("vector", "hybrid", "bm25", "hybrid-bm25"):
        for m in ("recall@5", "mrr@10"):
            assert not apart(f"{first}-rerank", first, m), (first, m)


def test_the_fast_bootstrap_of_these_tests_gives_the_intervals_of_the_harness():
    a, b = [1.0, 0.5, 0.0, 0.25, 1.0], [0.0, 0.5, 1.0, 0.0, 0.5]
    for second in (None, b):
        fast = _bootstrap_with_numpy(a, second, n_boot=500)
        assert fast == pytest.approx(metrics.paired_bootstrap_ci(a, second, n_boot=500))


@pytest.mark.skipif(not PASSAGES.exists(), reason="needs `ragbench parse` (the corpus)")
def test_every_expected_article_exists_in_the_corpus():
    known = {json.loads(line)["article_id"] for line in PASSAGES.open()}
    for name in ("questions.jsonl", "dev.jsonl"):
        qm.load(EVALS / name, known)
