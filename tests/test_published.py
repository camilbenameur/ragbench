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
README = (ROOT / "README.md").read_text(encoding="utf-8")
RECORDED = EVALS / "recorded" / "test-gpt-oss-20b.jsonl"
ANSWERS_REPORT = EVALS / "results" / "2026-12-24-024821-answers-test-gpt-oss-20b.json"
RETRIEVAL_REPORT = EVALS / "results" / "2026-12-24-184129-test.json"
FIRST_RETRIEVAL_REPORT = EVALS / "results" / "2026-12-07-184014-test.json"
DEV_REPORT = EVALS / "results" / "2026-12-24-193000-dev.json"
# The questions the dev run was scored on: `dev.jsonl` may be corrected later.
DEV_REPORT_QUESTIONS = EVALS / "results" / "2026-12-24-193000-dev-questions.jsonl"
FIRST_STAGES = ("lexical", "vector", "hybrid", "bm25", "hybrid-bm25")
REPORT_MODES = (*FIRST_STAGES, *(f"{m}-rerank" for m in FIRST_STAGES))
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
    assert set(summary) == set(REPORT_MODES)
    assert RETRIEVAL_REPORT.with_suffix(".md").name in README
    for mode, e in summary.items():
        (row,) = [line for line in README.splitlines() if line.startswith(f"| {mode} |")]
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


REPORTS = pytest.mark.parametrize(
    "path, questions, split, n",
    [
        (RETRIEVAL_REPORT, EVALS / "questions.jsonl", "test", 45),
        (DEV_REPORT, DEV_REPORT_QUESTIONS, "dev", 36),
    ],
    ids=["test", "dev"],
)


@REPORTS
def test_the_rows_of_a_retrieval_report_score_as_recorded(path, questions, split, n):
    report = json.loads(path.read_text())
    assert report["split_filter"] == split and report["publishable"] is (split == "test")
    assert set(report["per_question"]) == set(report["summary"]) == set(REPORT_MODES)
    expected = {q.id: q.expected_ids for q in qm.load(questions) if q.answerable}
    assert len(expected) == n
    for mode, rows in report["per_question"].items():
        assert [r["id"] for r in rows] == list(expected), mode
        for r in rows:
            scores = ev.score_ranking(r["top10"], expected[r["id"]])
            assert {m: r[m] for m in scores} == scores, (mode, r["id"])


@REPORTS
def test_the_means_intervals_and_text_of_a_retrieval_report_follow_from_its_rows(
    path, questions, split, n, fast_bootstrap
):
    report = json.loads(path.read_text())
    summary, pairs = ev.summarise(report["per_question"])
    assert _rounded(summary) == _rounded(report["summary"])
    assert _rounded(pairs) == _rounded(report["paired_differences"])
    assert ev.render_markdown(report) == path.with_suffix(".md").read_text()


def test_both_retrieval_reports_were_made_on_the_same_index_with_the_same_settings():
    test, dev = (json.loads(p.read_text()) for p in (RETRIEVAL_REPORT, DEV_REPORT))
    for key in (
        "git_commit",
        "index",
        "corpus",
        "database",
        "rrf_k",
        "candidates",
        "bm25_k1",
        "bm25_b",
        "reranker_revision",
        "rerank_depth",
    ):
        assert test[key] == dev[key], key
    # the conditions of the runs, as the README states them
    n_pairs = len(test["paired_differences"])
    for text in (
        f"{test['n_questions']}-question test set ({test['n_answerable']} answerable questions",
        f"measured on {test['created'][:10]} at commit `{test['git_commit']}`",
        f"the embedded PostgreSQL {test['database']['postgresql']}",
        f"the development set ({dev['n_answerable']} answerable questions)",
        f"the {n_pairs} paired intervals of the report ({n_pairs // 4} pairs of modes, 4 metrics)",
        *(
            f"](evals/results/{p.stem}.md)"
            for p in (RETRIEVAL_REPORT, FIRST_RETRIEVAL_REPORT, DEV_REPORT)
        ),
    ):
        assert text in README, text


def _gap(pairs, a, b, metric):
    """95% interval of a minus b, whichever way round the pairs list the two modes."""
    for p in pairs:
        if p["metric"] == metric and (p["a"], p["b"]) == (a, b):
            return p["ci95"]
        if p["metric"] == metric and (p["a"], p["b"]) == (b, a):
            return [-p["ci95"][1], -p["ci95"][0]]
    raise KeyError((a, b, metric))


def _apart(pairs, a, b, metric):
    lo, hi = _gap(pairs, a, b, metric)
    return lo > 0 or hi < 0


def test_the_claims_of_the_readme_on_the_test_set_hold_in_the_report():
    section = README.split("## Results")[1].split("Answers from gpt-oss-20b")[0]
    for text in (
        "The nine other modes beat `lexical` on these three metrics",
        "for 8 of the 19 paraphrased questions, against 14 for `vector`",
        "`vector`, `hybrid` and `hybrid-bm25` cannot be told apart on any metric",
        "`hybrid-bm25` has the highest recall@5",
        "is behind `hybrid` and `hybrid-bm25` on MRR@10, and behind `hybrid-bm25` on recall@5",
        "`hybrid` stays the default",
        "improves `lexical` on every metric and `bm25` on recall@1 and MRR@10",
        "After `vector`, `hybrid` or `hybrid-bm25` it makes no measurable difference",
        "on a CPU it makes a question take at least ten times longer",
        "for none of the three does a paired interval exclude 0",
    ):
        assert text in section, text
    report = json.loads(RETRIEVAL_REPORT.read_text())
    rows, summary, pairs = (report[k] for k in ("per_question", "summary", "paired_differences"))
    shown = ("recall@5", "recall@10", "mrr@10")
    others = [m for m in REPORT_MODES if m != "lexical"]
    assert all(_gap(pairs, m, "lexical", k)[0] > 0 for m in others for k in shown)
    paraphrased = {
        q.id
        for q in qm.load(EVALS / "questions.jsonl")
        if q.answerable and "paraphrase" in q.notes.split(";")[0].split(".")[0]
    }
    assert len(paraphrased) == 19
    found = {
        m: sum(r["recall@5"] > 0 for r in rows[m] if r["id"] in paraphrased)
        for m in ("lexical", "vector")
    }
    assert found == {"lexical": 8, "vector": 14}
    for a, b in (("vector", "hybrid"), ("vector", "hybrid-bm25"), ("hybrid", "hybrid-bm25")):
        assert not any(_apart(pairs, a, b, k) for k in ev.METRIC_NAMES), (a, b)
    assert max(summary, key=lambda m: summary[m]["recall@5"]["mean"]) == "hybrid-bm25"
    assert all(_gap(pairs, m, "bm25", "mrr@10")[0] > 0 for m in ("hybrid", "hybrid-bm25"))
    assert all(_gap(pairs, "lexical-rerank", "lexical", k)[0] > 0 for k in ev.METRIC_NAMES)
    helped = [k for k in ev.METRIC_NAMES if _gap(pairs, "bm25-rerank", "bm25", k)[0] > 0]
    assert helped == ["recall@1", "mrr@10"]
    for first in ("vector", "hybrid", "hybrid-bm25"):
        assert not any(_apart(pairs, f"{first}-rerank", first, k) for k in ev.METRIC_NAMES)
    assert _gap(pairs, "hybrid-bm25", "bm25", "recall@5")[0] > 0
    medians = {m: e["latency_ms_p50"] for m, e in summary.items()}
    with_reranker = [ms for m, ms in medians.items() if m.endswith("-rerank")]
    without = [ms for m, ms in medians.items() if not m.endswith("-rerank")]
    assert min(with_reranker) > 10 * max(without)


def test_the_three_modes_measured_twice_did_not_move_measurably(fast_bootstrap):
    old, new = (
        json.loads(p.read_text())["per_question"]
        for p in (FIRST_RETRIEVAL_REPORT, RETRIEVAL_REPORT)
    )
    assert set(old) == {"lexical", "vector", "hybrid"}
    for mode in old:
        before = {r["id"]: r for r in old[mode]}
        assert [r["id"] for r in new[mode]] == list(before)
        for k in ev.METRIC_NAMES:
            lo, hi = metrics.paired_bootstrap_ci(
                [r[k] for r in new[mode]], [before[r["id"]][k] for r in new[mode]]
            )
            assert lo <= 0 <= hi, (mode, k)


def test_the_claims_of_the_readme_on_the_dev_run_hold_in_the_dev_report():
    section = README.split("## Development comparison")[1].split("\n## ")[0]
    assert DEV_REPORT.with_suffix(".md").name in section
    for text in (
        "not a published result",
        "`hybrid-bm25` could not be told apart from `hybrid` on any metric",
        "the reranker improved `lexical` on recall@5 and MRR@10",
        "Unlike on the test set, `vector` could not be told apart from `lexical`",
        "the reranker did not measurably improve `bm25`",
        "most modes were not measurably ahead of `lexical` on recall@10",
        "`hybrid-bm25` was ahead of `vector` on MRR@10",
        "`bm25` was not measurably behind `hybrid` or `hybrid-bm25`",
    ):
        assert text in section, text
    pairs = json.loads(DEV_REPORT.read_text())["paired_differences"]
    assert not any(_apart(pairs, "hybrid-bm25", "hybrid", k) for k in ev.METRIC_NAMES)
    assert all(_gap(pairs, "lexical-rerank", "lexical", k)[0] > 0 for k in ("recall@5", "mrr@10"))
    for a, b in (("vector", "lexical"), ("bm25-rerank", "bm25")):
        assert not any(_apart(pairs, a, b, k) for k in ev.METRIC_NAMES), (a, b)
    others = [m for m in REPORT_MODES if m != "lexical"]
    # a bound that is exactly 0 is stored as -3e-18: it does not put a mode ahead
    ahead = [m for m in others if _gap(pairs, m, "lexical", "recall@10")[0] > 1e-12]
    assert len(ahead) < len(others) / 2
    assert _gap(pairs, "hybrid-bm25", "vector", "mrr@10")[0] > 0
    for better in ("hybrid", "hybrid-bm25"):
        assert all(_gap(pairs, better, "bm25", k)[0] <= 0 for k in ev.METRIC_NAMES), better


def test_the_fast_bootstrap_of_these_tests_gives_the_intervals_of_the_harness():
    a, b = [1.0, 0.5, 0.0, 0.25, 1.0], [0.0, 0.5, 1.0, 0.0, 0.5]
    for second in (None, b):
        fast = _bootstrap_with_numpy(a, second, n_boot=500)
        assert fast == pytest.approx(metrics.paired_bootstrap_ci(a, second, n_boot=500))


@pytest.mark.skipif(not PASSAGES.exists(), reason="needs `ragbench parse` (the corpus)")
def test_every_expected_article_exists_in_the_corpus():
    passages = [json.loads(line)["article_id"] for line in PASSAGES.open(encoding="utf-8")]
    assert f"on the {len(passages):,} passages the parser builds" in README
    known = set(passages)
    for name in ("questions.jsonl", "dev.jsonl"):
        qm.load(EVALS / name, known)
