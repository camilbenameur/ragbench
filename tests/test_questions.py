import json

import pytest

from ragbench import questions as qm
from ragbench.questions import Question, QuestionError


def good(**kw):
    q = {
        "id": "q1", "question": "Quelle est la durée légale du travail ?",
        "expected_ids": ["A1"], "answerable": True, "author": "human", "split": "test", "notes": "",
    }  # fmt: skip
    q.update(kw)
    return q


def test_valid_question():
    assert qm.validate(good(), {"A1"}).id == "q1"


@pytest.mark.parametrize(
    "change,fragment",
    [
        ({"expected_ids": []}, "needs expected_ids"),
        ({"answerable": False}, "must have empty"),
        ({"author": "bot"}, "author"),
        ({"split": "val"}, "split"),
        ({"author": "draft-dev", "split": "test"}, "draft-dev"),
        ({"expected_ids": ["A1", "A1"]}, "duplicate"),
        ({"expected_ids": ["ZZ"]}, "not in the corpus"),
        ({"question": "?"}, "too short"),
        ({"answerable": "yes"}, "true or false"),
    ],
)
def test_invalid_question(change, fragment):
    with pytest.raises(QuestionError, match=fragment):
        qm.validate(good(**change), {"A1"})


def test_missing_and_unknown_fields():
    q = good()
    del q["split"]
    with pytest.raises(QuestionError, match="missing"):
        qm.validate(q)
    with pytest.raises(QuestionError, match="unknown"):
        qm.validate(good(extra=1))


def test_unanswerable_ok():
    assert not qm.validate(good(expected_ids=[], answerable=False)).answerable


def test_load_reports_line_and_duplicates(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text(json.dumps(good()) + "\n" + json.dumps(good()) + "\n")
    with pytest.raises(QuestionError, match=r"q.jsonl:2: duplicate id"):
        qm.load(f)
    f.write_text(json.dumps(good()) + "\n{not json\n")
    with pytest.raises(QuestionError, match=r"q.jsonl:2"):
        qm.load(f)


def test_append_and_next_id(tmp_path):
    f = tmp_path / "sub" / "q.jsonl"
    assert qm.next_id(f) == "q001"
    qm.append(f, Question("q001", "Une question assez longue ?", ["A1"], True, "human", "test"))
    assert qm.next_id(f) == "q002"
    with pytest.raises(QuestionError, match="already exists"):
        qm.append(f, Question("q001", "Une autre question ?", ["A1"], True, "human", "test"))
    assert len(qm.load(f)) == 1


def test_append_to_a_file_with_no_final_newline(tmp_path):
    p = tmp_path / "q.jsonl"
    first = Question("q001", "Une première question ?", ["A"], True, "human", "test")
    p.write_text(json.dumps(first.to_json(), ensure_ascii=False), encoding="utf-8")
    qm.append(p, Question("q002", "Une seconde question ?", ["B"], True, "human", "test"))
    assert [q.id for q in qm.load(p)] == ["q001", "q002"]


def test_next_id_does_not_reuse_an_id_after_a_line_was_removed(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text("".join(json.dumps(good(id=i)) + "\n" for i in ("q001", "q003", "test-x-09")))
    assert qm.next_id(f) == "q004"
    assert qm.next_id(f, "dev") == "dev001"


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_a_question_holding_a_unicode_line_separator_reads_back(separator, tmp_path):
    path = tmp_path / "q.jsonl"
    text = f"Quelle durée{separator}légale ?"
    qm.append(path, qm.Question("q001", text, ["A"], True, "human", "test"))
    assert [q.question for q in qm.load(path)] == [text]
