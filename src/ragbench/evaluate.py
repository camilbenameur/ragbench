"""Evaluation harness: run questions through each retrieval mode, score, write a dated report."""

from __future__ import annotations

import itertools
import json
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

from . import metrics
from .questions import Question
from .retrieve import MODES, Retriever, to_articles

KS = (1, 5, 10)
METRIC_NAMES = [*(f"recall@{k}" for k in KS), "mrr@10"]


def score_ranking(ranked: list[str], expected: list[str]) -> dict[str, float]:
    s = {f"recall@{k}": metrics.recall_at_k(ranked, expected, k) for k in KS}
    s["mrr@10"] = metrics.reciprocal_rank(ranked, expected, 10)
    return s


def machine_info() -> dict:
    """Where the latencies were measured: CPU model (when the OS says), cores, OS, Python."""
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next(
                (line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), cpu
            )
    except OSError:
        pass
    return {
        "cpu": cpu or "unknown",
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def database_info(conn) -> dict:
    """PostgreSQL and pgvector versions: whether a query uses the approximate HNSW index, and so
    what it returns, depends on the server."""
    (server,) = conn.execute("SHOW server_version").fetchone()
    (pgvector,) = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    return {"postgresql": server, "pgvector": pgvector}


def run_mode(retriever: Retriever, questions: list[Question], mode: str) -> list[dict]:
    """One record per answerable question: scores, latency (query embedding included).

    One untimed query runs first, so the first question does not pay for the cold start of the
    database cache or of the embedding model.
    """
    rows = []
    answerable = [q for q in questions if q.answerable]
    if answerable:
        retriever.search(answerable[0].question, mode, limit=retriever.candidates)
    for q in answerable:
        t0 = time.perf_counter()
        hits = retriever.search(q.question, mode, limit=retriever.candidates)
        ms = (time.perf_counter() - t0) * 1000
        ranked = to_articles(hits)
        rows.append(
            {
                "id": q.id,
                "latency_ms": ms,
                "top10": ranked[:10],
                **score_ranking(ranked, q.expected_ids),
            }
        )
    return rows


def summarise(
    per_mode: dict[str, list[dict]], n_boot: int = 10000, seed: int = 0
) -> tuple[dict, list[dict]]:
    """Per-mode means with bootstrap intervals, and paired differences between modes."""
    summary: dict[str, dict] = {}
    for mode, rows in per_mode.items():
        lat = [r["latency_ms"] for r in rows]
        entry: dict = {
            "n": len(rows),
            "latency_ms_p50": metrics.none_if_nan(metrics.percentile(lat, 50)),
            "latency_ms_p95": metrics.none_if_nan(metrics.percentile(lat, 95)),
        }
        for m in METRIC_NAMES:
            vals = [r[m] for r in rows]
            ci = [metrics.none_if_nan(x) for x in metrics.bootstrap_ci(vals, n_boot, seed=seed)]
            entry[m] = {"mean": statistics.fmean(vals) if vals else None, "ci95": ci}
        summary[mode] = entry
    pairs = []
    # Known modes in the order of MODES, so that the order of `--modes` does not flip a sign.
    order = [m for m in MODES if m in per_mode] + [m for m in per_mode if m not in MODES]
    for a, b in itertools.combinations(order, 2):
        ra = {r["id"]: r for r in per_mode[a]}
        rb = {r["id"]: r for r in per_mode[b]}
        ids = sorted(ra.keys() & rb.keys())
        for m in METRIC_NAMES:
            xa = [ra[i][m] for i in ids]
            xb = [rb[i][m] for i in ids]
            lo, hi = metrics.paired_bootstrap_ci(xa, xb, n_boot, seed=seed)
            diff = (statistics.fmean(xa) - statistics.fmean(xb)) if ids else None
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "metric": m,
                    "n": len(ids),
                    "diff_a_minus_b": diff,
                    "ci95": [metrics.none_if_nan(lo), metrics.none_if_nan(hi)],
                }
            )
    return summary, pairs


def git_commit() -> str | None:
    """Short commit of the checkout that holds this package, with `-dirty` when a tracked file is
    modified; None outside a repository. The directory the command runs in plays no part."""
    package = str(Path(__file__).parent)
    command = ["git", "-C", package, "describe", "--always", "--dirty", "--exclude", "*"]
    try:
        out = subprocess.run(command, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_report(
    questions: list[Question],
    per_mode: dict[str, list[dict]],
    meta: dict,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict:
    summary, pairs = summarise(per_mode, n_boot, seed)
    draft = [q.id for q in questions if q.author == "draft-dev" or q.split == "dev"]
    return {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        **meta,
        "n_questions": len(questions),
        "n_answerable": sum(q.answerable for q in questions),
        "n_unanswerable_excluded": sum(not q.answerable for q in questions),
        "bootstrap": {"resamples": n_boot, "seed": seed, "paired": True},
        "publishable": not draft,
        "not_publishable_reason": (
            f"{len(draft)} question(s) are dev/draft-dev (tiny sample): "
            "figures have no statistical value and must not be quoted"
            if draft
            else None
        ),
        "summary": summary,
        "paired_differences": pairs,
        "per_question": per_mode,
    }


def _fmt(x: float | None, spec: str = ".3f") -> str:
    return "n/a" if x is None else format(x, spec)


def render_markdown(r: dict) -> str:
    L = [f"# Retrieval evaluation, {r['created']}", ""]
    if not r["publishable"]:
        L += [f"**NOT PUBLISHABLE.** {r['not_publishable_reason']}.", ""]
    L += [
        f"- questions: {r['n_questions']} ({r['n_answerable']} answerable scored; "
        f"{r['n_unanswerable_excluded']} unanswerable excluded from retrieval metrics)",
        f"- embedding model: {r['embedding_model']}"
        + (f" @ {r['embedding_revision'][:12]}" if r.get("embedding_revision") else "")
        + f"; RRF k = {r['rrf_k']}; "
        f"candidates per ranker = {r['candidates']}",
        *([f"- BM25 k1 = {r['bm25_k1']}, b = {r['bm25_b']}"] if "bm25_k1" in r else []),
        *(
            [
                f"- reranker: {r['reranker']} @ {(r.get('reranker_revision') or 'n/a')[:12]}; "
                f"depth = {r['rerank_depth']} passages"
            ]
            if r.get("reranker")
            else []
        ),
        f"- corpus lock: {r.get('corpus', 'n/a')}; code commit: {r['git_commit']}",
    ]
    if r.get("machine"):
        m = r["machine"]
        L.append(f"- machine: {m['cpu']}, {m['cpu_count']} logical CPUs, {m['platform']}")
    if r.get("database"):
        d = r["database"]
        L.append(f"- database: PostgreSQL {d['postgresql']}, pgvector {d['pgvector']}")
    L += [
        f"- metrics at article level (passages collapsed to articles); bootstrap "
        f"{r['bootstrap']['resamples']} paired resamples of questions, 95% percentile interval",
        "",
        "| mode | " + " | ".join(METRIC_NAMES) + " | latency p50 / p95 (ms) |",
        "|---|" + "---|" * (len(METRIC_NAMES) + 1),
    ]
    for mode, e in r["summary"].items():
        cells = [
            f"{_fmt(e[m]['mean'])} [{_fmt(e[m]['ci95'][0])}, {_fmt(e[m]['ci95'][1])}]"
            for m in METRIC_NAMES
        ]
        L.append(
            f"| {mode} | "
            + " | ".join(cells)
            + f" | {_fmt(e['latency_ms_p50'], '.1f')} / {_fmt(e['latency_ms_p95'], '.1f')} |"
        )
    L += [
        "",
        "Latency covers the whole query (query embedding included for the vector and hybrid modes).",
        "",
    ]
    L += [
        "## Paired differences (a minus b)",
        "",
        "| a | b | metric | diff | 95% interval |",
        "|---|---|---|---|---|",
    ]
    for p in r["paired_differences"]:
        L.append(
            f"| {p['a']} | {p['b']} | {p['metric']} | {_fmt(p['diff_a_minus_b'], '+.3f')} | "
            f"[{_fmt(p['ci95'][0], '+.3f')}, {_fmt(p['ci95'][1], '+.3f')}] |"
        )
    L += ["", "An interval that contains 0 means the data cannot tell the two modes apart.", ""]
    return "\n".join(L)


def write_report(report: dict, out_dir: Path, tag: str = "") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    stem = f"{stamp}{'-' + tag if tag else ''}"
    j, m = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    j.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    m.write_text(render_markdown(report), encoding="utf-8")
    return j, m
