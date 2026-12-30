import copy
import json
from pathlib import Path

import pytest

from ragbench import answer_eval as ae

RECORDED = Path(__file__).parent.parent / "evals" / "recorded" / "dev-stub.jsonl"


def rec(qid, answerable, expected, raw, passages=None, evidence=0.95, author="human", split="test"):
    return {
        "id": qid, "question": "q ?", "answerable": answerable, "expected_ids": expected,
        "author": author, "split": split, "evidence_score": evidence,
        "passages": passages if passages is not None else [{"article_id": "A", "text": "Le texte exact de la loi."}],
        "raw_output": raw, "llm": "x", "tokens_in": 10, "tokens_out": 5, "cost_usd_est": 0.5,
    }  # fmt: skip


GOOD = json.dumps(
    {
        "refusal": False,
        "answer": "ok [A]",
        "citations": [{"article_id": "A", "quote": "Le texte exact de la loi."}],
    }
)
REFUSAL = json.dumps({"refusal": True, "answer": None, "citations": []})
FAKE = json.dumps(
    {
        "refusal": False,
        "answer": "ok",
        "citations": [{"article_id": "A", "quote": "un texte inventé ici"}],
    }
)


def test_scoring_each_status_by_hand():
    records = [
        rec("a1", True, ["A"], GOOD),  # answered, cites expected
        rec("a2", True, ["B"], GOOD),  # answered, cites the wrong article
        rec("a3", True, ["A"], REFUSAL),  # false refusal
        rec("a4", True, ["A"], FAKE),  # withheld by the checker
        rec("a5", True, ["A"], GOOD, evidence=0.1),  # gate refusal
        rec("u1", False, [], REFUSAL),  # correct refusal
        rec("u2", False, [], GOOD),  # answered anyway
        rec("u3", False, [], None, evidence=0.2),  # correct refusal by the gate
    ]
    r = ae.score_records(records, min_evidence=0.5)
    assert r["status_counts"] == {
        "answered": 3,
        "refused_no_evidence": 2,
        "refused_by_model": 2,
        "citation_check_failed": 1,
        "malformed_output": 0,
    }
    a, u = r["answerable"], r["unanswerable"]
    assert (a["answered"]["k"], a["answered"]["n"]) == (2, 5)
    assert a["answered_and_cites_expected"]["k"] == 1
    assert a["false_refusal"]["k"] == 2
    assert a["citation_check_failed"]["k"] == 1
    assert (u["correct_refusal"]["k"], u["correct_refusal"]["n"]) == (2, 3)
    assert u["answered_anyway"]["k"] == 1


def test_changing_the_threshold_changes_the_gate_only():
    records = [rec("a1", True, ["A"], GOOD, evidence=0.8)]
    assert ae.score_records(records, 0.7)["status_counts"]["answered"] == 1
    assert ae.score_records(records, 0.9)["status_counts"]["refused_no_evidence"] == 1


def test_report_flags_dev_and_stub_as_not_publishable():
    r = ae.build_report([rec("d1", True, ["A"], GOOD, author="draft-dev", split="dev")], 0.5, {})
    assert r["publishable"] is False
    assert "NOT PUBLISHABLE" in ae.render_markdown(r)
    r2 = ae.build_report([rec("h1", True, ["A"], GOOD)], 0.5, {})  # llm "x": not the stub
    assert r2["publishable"] is True and r2["cost_usd_est"] == 0.5


def test_a_stub_run_on_test_questions_is_not_publishable():
    r = ae.build_report([{**rec("h1", True, ["A"], GOOD), "llm": "stub"}], 0.5, {})
    assert r["publishable"] is False
    assert "stub" in r["not_publishable_reason"]
    assert "NOT PUBLISHABLE" in ae.render_markdown(r)


def test_a_live_run_records_the_annotation_of_each_question(on_test_db):
    run, questions, tmp = on_test_db
    record = tmp / "records.jsonl"
    annotation = {"answerable": False, "expected_ids": [], "author": "human", "split": "test"}
    questions.write_text(
        json.dumps({"id": "u1", "question": "recette de la tarte aux pommes", "notes": "", **annotation})
        + "\n"
    )  # fmt: skip
    code = run("answer-eval", "--questions", questions, "--min-evidence", 2, "--record", record,
               "--out", tmp / "res")  # fmt: skip
    assert code == 0
    (r,) = ae.read_records(record)
    assert {k: r[k] for k in ("id", "llm", *annotation)} == {
        "id": "u1",
        "llm": "stub",
        **annotation,
    }
    report = json.loads(next((tmp / "res").glob("*.json")).read_text())
    assert report["unanswerable"]["correct_refusal"]["k"] == 1


def test_no_unanswerable_question_gives_n_a_not_a_crash():
    r = ae.build_report([rec("a1", True, ["A"], GOOD)], 0.5, {})
    assert "n/a" in ae.render_markdown(r)


@pytest.mark.parametrize("answerable", [True, False])
def test_a_report_with_one_kind_of_question_only_is_valid_json(answerable, tmp_path):
    r = ae.build_report([rec("x1", answerable, ["A"] if answerable else [], REFUSAL)], 0.5, {})
    j, _ = ae.write_report(r, tmp_path)
    json.loads(j.read_text(), parse_constant=lambda c: pytest.fail(f"{c} is not JSON"))


def test_recorded_dev_run_replays_to_the_same_counts():
    """Re-scores the recorded stub answers. This tests the metric and checker code, not a model."""
    records = ae.read_records(RECORDED)
    r = ae.score_records(records, min_evidence=0.87)
    assert r["n_answerable"] == 8 and r["n_unanswerable"] == 2
    assert r["status_counts"]["answered"] == 8
    assert r["unanswerable"]["correct_refusal"]["k"] == 2
    assert r["answerable"]["citation_check_failed"]["k"] == 0


def test_tampering_with_a_recorded_quote_is_detected():
    records = ae.read_records(RECORDED)
    bad = copy.deepcopy(records)
    for r in bad:
        if r["raw_output"] and not json.loads(r["raw_output"])["refusal"]:
            out = json.loads(r["raw_output"])
            out["citations"][0]["quote"] = "phrase qui ne figure dans aucun passage"
            r["raw_output"] = json.dumps(out)
    res = ae.score_records(bad, 0.87)
    assert res["status_counts"]["citation_check_failed"] == 8
    assert res["status_counts"]["answered"] == 0


def test_records_round_trip(tmp_path):
    records = [rec("a1", True, ["A"], GOOD)]
    p = tmp_path / "r" / "x.jsonl"
    ae.write_records(records, p)
    assert ae.read_records(p) == records


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_a_record_holding_a_unicode_line_separator_reads_back(separator, tmp_path):
    records = [rec("a1", True, ["A"], f"avant{separator}après")]
    p = tmp_path / "x.jsonl"
    ae.write_records(records, p)
    assert ae.read_records(p) == records


def test_replay_at_a_lower_threshold_than_recorded_is_refused_not_silently_scored():
    rec = {
        "id": "q1",
        "answerable": True,
        "expected_ids": ["A"],
        "evidence_score": 0.80,
        "passages": [{"article_id": "A", "text": "x"}],
        "raw_output": None,
    }
    assert ae.score_record(rec, 0.87)["status"] == "refused_no_evidence"
    with pytest.raises(ValueError, match="record again"):
        ae.score_record(rec, 0.70)


def test_report_names_the_code_commit_the_source_and_the_generation_settings():
    gen = {"provider": "openai-compat", "base_url": "http://127.0.0.1:8080/v1", "model": "m"}
    r = rec("a1", True, ["A"], GOOD) | {"generation": gen}
    rep = ae.build_report([r], 0.5, {"source": "recorded: evals/recorded/x.jsonl"})
    assert rep["generation"] == [gen] and "git_commit" in rep
    text = ae.render_markdown(rep)
    assert "evals/recorded/x.jsonl" in text and '"base_url": "http://127.0.0.1:8080/v1"' in text
    assert "code commit:" in text


def test_recordings_without_settings_say_so():
    rep = ae.build_report([rec("a1", True, ["A"], GOOD)], 0.5, {})
    assert rep["generation"] is None
    assert "generation settings: not recorded" in ae.render_markdown(rep)
