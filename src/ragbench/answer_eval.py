"""Generation-side evaluation: citation validity and abstention, from recordable records.

A *record* holds everything needed to re-score an answer without retrieval or an LLM: the
question, its annotation, the retrieved passages, the evidence score and the raw model output.
`score_records` re-runs the gate and the citation checker on records, so the same code scores a
live run and a replay. A replay of records written by `StubLLM` tests this code, not any model.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import metrics
from .answer import REFUSED, STATUSES, AskConfig, ask, decide
from .evaluate import git_commit
from .llm import LLM
from .obslog import StructuredLog
from .questions import Question
from .retrieve import Retriever


def make_record(q: Question, a, llm_name: str) -> dict:
    return {
        "id": q.id,
        "question": q.question,
        "answerable": q.answerable,
        "expected_ids": q.expected_ids,
        "author": q.author,
        "split": q.split,
        **answer_fields(a, llm_name),
    }


def answer_fields(a, llm_name: str) -> dict:
    """The part of a record that comes from the generation step."""
    return {
        "evidence_score": a.evidence_score,
        "passages": a.passages,
        "raw_output": a.raw_output,
        "llm": llm_name,
        "tokens_in": a.usage.input_tokens,
        "tokens_out": a.usage.output_tokens,
        "cost_usd_est": a.cost_usd_est,
    }


def run_live(
    questions: list[Question],
    retriever: Retriever,
    llm: LLM,
    cfg: AskConfig,
    sink: StructuredLog | None = None,
    generation: dict | None = None,
    on_record: Callable[[dict], None] | None = None,
) -> list[dict]:
    retrieval = retriever.settings(cfg.mode)
    out = []
    for q in questions:
        a = ask(q.question, retriever, llm, cfg, sink, route="answer-eval")
        rec = make_record(q, a, llm.name)
        rec["retrieval"] = retrieval
        if generation:
            rec["generation"] = generation
        if on_record:
            on_record(rec)
        out.append(rec)
    return out


def score_record(rec: dict, min_evidence: float) -> dict:
    ev = rec["evidence_score"]
    if not rec["passages"] or ev is None or ev < min_evidence:
        status, parsed, problems = "refused_no_evidence", None, []
    elif rec["raw_output"] is None:
        # the recording gate refused (no model call) at a higher threshold than the one asked now
        raise ValueError(
            f"{rec['id']}: no model output was recorded (the gate refused it when recording, "
            f"evidence {ev:.3f}); a threshold of {min_evidence} cannot be replayed, record again"
        )
    else:
        status, parsed, problems = decide(rec["raw_output"], rec["passages"])
    cited = [c["article_id"] for c in parsed.citations] if status == "answered" and parsed else []
    return {
        "id": rec["id"],
        "answerable": rec["answerable"],
        "status": status,
        "problems": problems,
        "cites_expected": bool(set(cited) & set(rec["expected_ids"])),
    }


def _rate(k: int, n: int) -> dict:
    interval = [metrics.none_if_nan(x) for x in metrics.wilson_interval(k, n)]
    return {"k": k, "n": n, "rate": (k / n) if n else None, "wilson95": interval}


def score_records(records: list[dict], min_evidence: float) -> dict:
    scored = [score_record(r, min_evidence) for r in records]
    ans = [s for s in scored if s["answerable"]]
    unans = [s for s in scored if not s["answerable"]]
    count = {st: sum(s["status"] == st for s in scored) for st in STATUSES}
    return {
        "min_evidence": min_evidence,
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "status_counts": count,
        "answerable": {
            "answered": _rate(sum(s["status"] == "answered" for s in ans), len(ans)),
            "false_refusal": _rate(sum(s["status"] in REFUSED for s in ans), len(ans)),
            "answered_and_cites_expected": _rate(
                sum(s["status"] == "answered" and s["cites_expected"] for s in ans), len(ans)
            ),
            "citation_check_failed": _rate(
                sum(s["status"] == "citation_check_failed" for s in ans), len(ans)
            ),
        },
        "unanswerable": {
            "correct_refusal": _rate(sum(s["status"] in REFUSED for s in unans), len(unans)),
            "answered_anyway": _rate(sum(s["status"] == "answered" for s in unans), len(unans)),
        },
        "per_question": scored,
    }


def build_report(records: list[dict], min_evidence: float, meta: dict) -> dict:
    res = score_records(records, min_evidence)
    generation = [
        g for g in {json.dumps(r.get("generation"), sort_keys=True) for r in records} if g != "null"
    ]
    retrieval = sorted(
        {json.dumps(r["retrieval"], sort_keys=True) for r in records if r.get("retrieval")}
    )
    drafts = [r["id"] for r in records if r["author"] == "draft-dev" or r["split"] == "dev"]
    llms = sorted({r["llm"] for r in records})
    stub = llms == ["stub"]
    reasons = []
    if drafts:
        reasons.append(f"{len(drafts)} question(s) are dev/draft-dev, a tiny sample")
    if stub:
        reasons.append("the LLM is the offline stub: this tests the code, not a model")
    return {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        **meta,
        "llms": llms,
        "generation": [json.loads(g) for g in generation] or None,
        **({"retrieval": [json.loads(s) for s in retrieval]} if retrieval else {}),
        "n_questions": len(records),
        "tokens_in": sum(r["tokens_in"] for r in records),
        "tokens_out": sum(r["tokens_out"] for r in records),
        "cost_usd_est": round(sum(r["cost_usd_est"] for r in records), 6),
        "publishable": not reasons,
        "not_publishable_reason": "; ".join(reasons) or None,
        **res,
    }


def _pct(x: dict) -> str:
    if x["n"] == 0:
        return "n/a (no question)"
    lo, hi = x["wilson95"]
    return f"{x['k']}/{x['n']} = {x['rate']:.3f} [{lo:.3f}, {hi:.3f}]"


def render_markdown(r: dict) -> str:
    L = [f"# Generation evaluation, {r['created']}", ""]
    if not r["publishable"]:
        L += [f"**NOT PUBLISHABLE.** {r['not_publishable_reason']}.", ""]
    a, u = r["answerable"], r["unanswerable"]
    L += [
        f"- LLM: {', '.join(r['llms'])}; evidence gate: best cosine >= {r['min_evidence']}; "
        f"code commit: {r.get('git_commit')}",
        f"- source: {r.get('source', 'n/a')}",
        *([f"- evidence gate set by {r['gate_override']}"] if r.get("gate_override") else []),
        *(
            [f"- generation settings: {json.dumps(g, sort_keys=True)}" for g in r["generation"]]
            if r.get("generation")
            else ["- generation settings: not recorded"]
        ),
        *[
            f"- retrieval settings: {json.dumps(s, sort_keys=True)}"
            for s in r.get("retrieval") or []
        ],
        f"- questions: {r['n_questions']} ({r['n_answerable']} answerable, "
        f"{r['n_unanswerable']} unanswerable); estimated cost {r['cost_usd_est']} USD "
        f"({r['tokens_in']} tokens in, {r['tokens_out']} out)",
        "- intervals: Wilson 95%",
        "",
        "| measure | value |",
        "|---|---|",
        f"| answerable: answered with checked citations | {_pct(a['answered'])} |",
        f"| answerable: answered and cites an expected article | {_pct(a['answered_and_cites_expected'])} |",
        f"| answerable: refused (false refusal) | {_pct(a['false_refusal'])} |",
        f"| answerable: answer withheld by the citation checker | {_pct(a['citation_check_failed'])} |",
        f"| unanswerable: refused (correct refusal) | {_pct(u['correct_refusal'])} |",
        f"| unanswerable: answered anyway | {_pct(u['answered_anyway'])} |",
        "",
        "Status counts: " + ", ".join(f"{k}={v}" for k, v in r["status_counts"].items()),
        "",
        "Citation checking verifies provenance (cited ids and quotes come from the retrieved "
        "passages). It does not verify that the quote supports the claim.",
        "",
    ]
    return "\n".join(L)


def _file_to_replace(path: Path) -> Path | None:
    """The file that a finished run replaces: `path`, or what the link `path` points to.

    None when `path` must be written to directly: a device, a pipe, or a stream of the process
    such as `/dev/stdout`, whose file the shell holds open.
    """
    for _ in range(40):  # a loop of links ends in None, and `open` reports it
        parent = Path(os.path.realpath(path.parent))
        if parent.is_relative_to("/proc") or parent == Path("/dev/fd"):
            return None
        if not path.is_symlink():
            return path if path.is_file() or not path.exists() else None
        path = parent / os.readlink(path)
    return None


@contextmanager
def recording(path: Path) -> Iterator[Callable[[dict], None]]:
    """Yield a function that appends one record to `<path>.partial` at once.

    The file takes the name `path` only if the block ends without an error, so the answers of an
    interrupted run are kept but are not mistaken for a full run. For a link to a file, this
    applies to the file it points to, and the link stays. A device, a pipe or `/dev/stdout` is
    written to directly: there is no file to replace.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    target = _file_to_replace(path)
    partial = path if target is None else target.with_name(target.name + ".partial")
    with partial.open("w", encoding="utf-8") as f:

        def add(rec: dict) -> None:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        yield add
    if target is not None:
        partial.replace(target)


def write_records(records: list[dict], path: Path) -> None:
    with recording(path) as add:
        for r in records:
            add(r)


def read_records(path: Path) -> list[dict]:
    # line by line: `splitlines` also cuts at U+2028, U+2029 and U+0085, which JSON leaves as is
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_report(report: dict, out_dir: Path, tag: str = "") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now().strftime('%Y-%m-%d-%H%M%S')}-answers{'-' + tag if tag else ''}"
    j, m = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    j.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    m.write_text(render_markdown(report), encoding="utf-8")
    return j, m
