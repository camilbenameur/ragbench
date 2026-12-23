"""The published results and question files: what the README says must match what is committed."""

import json
from pathlib import Path

import pytest

from ragbench import answer_eval as ae
from ragbench import questions as qm

ROOT = Path(__file__).parent.parent
EVALS = ROOT / "evals"
README = (ROOT / "README.md").read_text()
RECORDED = EVALS / "recorded" / "test-gpt-oss-20b.jsonl"
ANSWERS_REPORT = EVALS / "results" / "2026-12-23-193442-answers-test-gpt-oss-20b.json"
RETRIEVAL_REPORT = EVALS / "results" / "2026-12-07-184014-test.json"
PASSAGES = ROOT / "data" / "processed" / "passages.jsonl"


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
    assert len(dev) == 10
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


@pytest.mark.skipif(not PASSAGES.exists(), reason="needs `ragbench parse` (the corpus)")
def test_every_expected_article_exists_in_the_corpus():
    known = {json.loads(line)["article_id"] for line in PASSAGES.open()}
    for name in ("questions.jsonl", "dev.jsonl"):
        qm.load(EVALS / name, known)
