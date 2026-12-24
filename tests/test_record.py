"""`answer-eval --record` keeps what was already answered when a run stops half way."""

import json

import pytest

from ragbench import answer_eval as ae
from ragbench import cli, llm
from ragbench.retrieve import Retriever


@pytest.fixture
def command(tmp_path, passages, indexed_conn, monkeypatch):
    """Arguments of a live `answer-eval --record` run on three questions, and the record path."""
    from ragbench.embed import HashEmbedder

    proc = tmp_path / "processed"
    proc.mkdir()
    (proc / "passages.jsonl").write_text("".join(json.dumps(p) + "\n" for p in passages))
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"q{i}",
                    "question": "durée légale du travail",
                    "expected_ids": ["A1"],
                    "answerable": True,
                    "author": "human",
                    "split": "test",
                }
            )
            + "\n"
            for i in range(3)
        )
    )
    monkeypatch.setattr(cli, "_retriever", lambda args: Retriever(indexed_conn, HashEmbedder()))
    record = tmp_path / "rec" / "run.jsonl"
    argv = ["--data", str(tmp_path), "answer-eval", "--questions", str(questions)]
    argv += ["--min-evidence", "-1", "--out", str(tmp_path / "out"), "--record", str(record)]
    return argv, record


def test_a_run_that_stops_half_way_keeps_its_answers_apart(command, monkeypatch):
    argv, record = command
    real = llm.StubLLM.complete
    calls = []

    def third_call_fails(self, *a):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("answered HTTP 500")
        return real(self, *a)

    monkeypatch.setattr(llm.StubLLM, "complete", third_call_fails)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        cli.main(argv)
    assert not record.exists()  # nothing that could be replayed as a full run
    partial = record.with_name("run.jsonl.partial")
    assert [r["id"] for r in ae.read_records(partial)] == ["q0", "q1"]


def test_a_complete_run_leaves_only_the_record(command):
    argv, record = command
    assert cli.main(argv) == 0
    assert [r["id"] for r in ae.read_records(record)] == ["q0", "q1", "q2"]
    assert list(record.parent.iterdir()) == [record]
