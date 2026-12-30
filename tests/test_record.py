"""A run that stops half way keeps what it did apart, and leaves the previous file alone."""

import json
import os
from pathlib import Path

import pytest

from ragbench import answer_eval as ae
from ragbench import cli, llm
from ragbench.embed import HashEmbedder
from ragbench.retrieve import Retriever


@pytest.fixture
def command(tmp_path, passages, indexed_conn, monkeypatch):
    """Arguments of a live `answer-eval --record` run on three questions, and the record path."""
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


def failing_on_call(monkeypatch, cls, name, n):
    real = getattr(cls, name)
    calls = []

    def fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == n:
            raise RuntimeError("answered HTTP 500")
        return real(*args, **kwargs)

    monkeypatch.setattr(cls, name, fails)


@pytest.mark.parametrize("name", ["retrieve", "answer"])
def test_a_failed_rerun_leaves_the_previous_file_as_it_was(
    command, monkeypatch, indexed_conn, name
):
    argv, record = command
    data, questions = argv[1], argv[4]
    contexts, answers = record.with_name("contexts.jsonl"), record.with_name("answers.jsonl")
    retrieve = ["--data", data, "retrieve", "--questions", questions, "--out", str(contexts)]
    answer = ["answer", "--contexts", str(contexts), "--min-evidence", "-1", "--out", str(answers)]
    monkeypatch.setattr(cli, "_retriever", lambda a, m: Retriever(indexed_conn, HashEmbedder()))
    assert cli.main(retrieve) == 0 and cli.main(answer) == 0
    rerun, out = (retrieve, contexts) if name == "retrieve" else (answer, answers)
    before = out.read_text()
    if name == "retrieve":
        failing_on_call(monkeypatch, Retriever, "rank", 5)  # two rankers per question
    else:
        failing_on_call(monkeypatch, llm.StubLLM, "complete", 3)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        cli.main(rerun)
    assert out.read_text() == before
    assert [r["id"] for r in ae.read_records(out.with_name(out.name + ".partial"))] == ["q0", "q1"]


def test_an_output_that_is_not_a_file_is_written_to_directly(tmp_path):
    with ae.recording(Path(os.devnull)) as add:  # no `/dev/null.partial` to create
        add({"id": "q0"})
    target, link = tmp_path / "target.jsonl", tmp_path / "link.jsonl"
    try:
        link.symlink_to(target)
    except OSError:  # Windows without the right to create links
        pytest.skip("links cannot be made here")
    ae.write_records([{"id": "q0"}], link)
    assert link.is_symlink() and ae.read_records(target) == [{"id": "q0"}]
