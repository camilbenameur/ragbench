import argparse
import json

import pytest

from ragbench import cli, llm
from ragbench.llm import BudgetExceeded, LLMResult, Usage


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


def test_stub_provider_needs_no_flag():
    model, pricing = cli._make_llm(args(provider="stub"))
    assert model.name == "stub" and pricing.input_per_mtok == 0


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

    def run_live(questions, retriever, llm, cfg, sink, generation):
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
