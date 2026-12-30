"""Command line: fetch, parse, embed, index, search, questions, eval, retrieve, answer, ask, serve."""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import urlsplit

from . import embed as embed_mod
from . import fetch as fetch_mod
from . import questions as qmod
from . import rerank as rerank_mod
from . import retrieve as retrieve_mod
from .chunk import chunk_all
from .parse import load_articles

DEFAULT_LOCK = Path("corpus.lock.json")
DEFAULT_DATA = Path("data")
DEFAULT_QUESTIONS = Path("evals/questions.jsonl")
DEFAULT_RESULTS = Path("evals/results")


def positive_int(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def report_tag(text: str) -> str:
    """A `--tag` ends the name of the report files: refused before the run, not at the write."""
    if "/" in text or "\\" in text:
        raise argparse.ArgumentTypeError(f"is part of a file name, without / or \\: got {text!r}")
    return text


def corpus_stats(articles, passages) -> dict:
    tokens = sorted(p.n_tokens for p in passages)
    by_source = Counter(a.source for a in articles)
    return {
        "articles": len(articles),
        "articles_by_source": dict(by_source),
        "passages": len(passages),
        "passages_by_source": dict(Counter(p.source for p in passages)),
        "articles_split_in_several_passages": sum(
            1 for p in passages if p.part == 0 and p.n_parts > 1
        ),
        "passage_tokens_median": statistics.median(tokens) if tokens else 0,
        "passage_tokens_p99": tokens[int(len(tokens) * 0.99) - 1] if tokens else 0,
        "passage_tokens_max": tokens[-1] if tokens else 0,
        "token_counter": "approx (ceil(chars/4))",
        "articles_with_table": sum(1 for a in articles if a.extra.get("has_table")),
    }


def cmd_fetch(args) -> int:
    lock = fetch_mod.fetch_all(args.data, args.lock, registry_check=not args.no_registry_check)
    for e in lock["sources"]:
        print(f"{e['key']}: {e['package']}@{e['version']} json_sha256={e['json_sha256']}")
    print(f"manifest written to {args.lock}")
    return 0


def cmd_parse(args) -> int:
    problems = fetch_mod.verify_corpus(args.data, args.lock)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    articles = load_articles(args.data, lock)
    passages = chunk_all(articles, max_tokens=args.max_tokens)
    out = args.data / "processed"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "articles.jsonl").open("w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a.to_json(), ensure_ascii=False) + "\n")
    with (out / "passages.jsonl").open("w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p.to_json(), ensure_ascii=False) + "\n")
    stats = corpus_stats(articles, passages)
    stats["max_tokens"] = args.max_tokens
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


def _passages_path(args) -> Path:
    return args.data / "processed" / "passages.jsonl"


def _cache_dir(args) -> Path:
    return args.data / "embeddings"


def cmd_embed(args) -> int:
    if args.merge:
        out = embed_mod.merge_shards(_passages_path(args), _cache_dir(args), args.merge)
        print(f"merged {args.merge} shards into {out}")
        return 0
    i, n = (int(x) for x in args.shard.split("/"))
    i -= 1  # the command line is 1-based (same as crun's {i}); the cache is 0-based
    embedder = embed_mod.E5Embedder(threads=args.threads)
    t0 = time.perf_counter()
    out = embed_mod.embed_shard(_passages_path(args), _cache_dir(args), i, n, embedder)
    print(f"shard {i + 1}/{n} -> {out} in {time.perf_counter() - t0:.0f}s")
    passages = embed_mod.load_passages(_passages_path(args))
    lo, hi = embed_mod.shard_bounds(len(passages), i, n)
    cut = embedder.count_cut([p["embed_text"] for p in passages[lo:hi]])
    if cut:
        print(
            f"warning: {cut} of {hi - lo} passages exceed {embedder.max_length} tokens; "
            "their end is not in the vector",
            file=sys.stderr,
        )
    if n == 1:
        out = embed_mod.merge_shards(_passages_path(args), _cache_dir(args), n)
        print(f"merged 1 shard into {out}")
    return 0


def cmd_index(args) -> int:
    from . import db

    if args.bm25_only:
        conn = db.connect(args.data)
        if conn.execute("SELECT to_regclass('passages')").fetchone()[0] is None:
            print("no `passages` table here: run `ragbench index` first", file=sys.stderr)
            return 1
        db.build_bm25(conn)
        print("rebuilt the BM25 tables from the indexed passages")
        return 0
    passages = embed_mod.load_passages(_passages_path(args))
    emb = embed_mod.load_cache(_passages_path(args), _cache_dir(args))
    conn = db.connect(args.data)
    t0 = time.perf_counter()
    db.build_index(conn, passages, emb, embed_mod.cache_provenance(_cache_dir(args)))
    print(f"indexed {len(passages)} passages in {time.perf_counter() - t0:.0f}s")
    return 0


def _retriever(args, modes: Iterable[str] = ("hybrid",)):
    """A retriever holding only the models that `modes` need (`hybrid` is what `ask` uses)."""
    from . import db

    specs = [retrieve_mod.mode_spec(m) for m in modes]
    emb = reranker = None
    if any("vector" in s.rankers for s in specs):
        if args.candidates > retrieve_mod.MAX_VECTOR_CANDIDATES:
            raise SystemExit(
                f"--candidates {args.candidates}: a vector search takes at most "
                f"{retrieve_mod.MAX_VECTOR_CANDIDATES}, the limit of pgvector's hnsw.ef_search"
            )
        emb = (
            embed_mod.HashEmbedder()
            if args.fake_embedder
            else embed_mod.E5Embedder(threads=args.threads)
        )
    if any(s.rerank for s in specs):
        reranker = (
            rerank_mod.OverlapReranker()
            if args.fake_embedder
            else rerank_mod.CrossEncoderReranker(threads=args.threads)
        )
    return retrieve_mod.Retriever(
        db.connect(args.data),
        emb,
        rrf_k=args.rrf_k,
        candidates=args.candidates,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        reranker=reranker,
        rerank_depth=args.rerank_depth,
    )


def _print_hits(hits, n: int = 10) -> None:
    for h in hits[:n]:
        cite = f"{h.display_num or '-'}"
        print(f"{h.article_id}  [{h.source}] {cite}  score={h.score:.4f}")
        print(f"    {' > '.join(h.path[-2:])}")
        print(f"    {h.text[:140].replace(chr(10), ' ')}")


def cmd_search(args) -> int:
    r = _retriever(args, [args.mode])
    _print_hits(r.search(" ".join(args.words), args.mode, limit=args.limit), args.limit)
    return 0


def _resolve(conn, ref: str) -> list[tuple]:
    """Article id or citation number ('L. 3121-27', 'l3121-27') -> matching (id, source, num).

    Spaces, case and a final dot do not count, nor the dot after the L, R or D of the Code. Every
    other dot does: in the Syntec agreement, 7.3 and 73 are two articles.
    """
    norm = re.sub(r"^([lrd])\.", r"\1", "".join(ref.split()).lower()).rstrip(".")
    number = r"rtrim(regexp_replace(lower(replace(display_num, ' ', '')), '^([lrd])\.', '\1'), '.')"
    return conn.execute(
        "SELECT DISTINCT article_id, source, display_num FROM passages "
        f"WHERE article_id = %s OR {number} = %s ORDER BY 1",
        (ref, norm),
    ).fetchall()


def cmd_questions(args) -> int:
    from . import db

    if args.qcmd == "check":
        ids = {
            json.loads(line)["article_id"]
            for line in (args.data / "processed" / "passages.jsonl").open(encoding="utf-8")
        }
        qs = qmod.load(args.file, ids)
        print(f"{args.file}: {len(qs)} questions OK")
        return 0
    conn = db.connect(args.data)
    if args.qcmd == "search":
        from .retrieve import lexical

        _print_hits(lexical(conn, " ".join(args.words), args.limit), args.limit)
        return 0
    if args.qcmd == "show":
        rows = _resolve(conn, args.ref)
        if not rows:
            print(f"no article matches {args.ref!r}", file=sys.stderr)
            return 1
        for aid, source, num in rows:
            parts = conn.execute(
                "SELECT part, n_parts, path, text, url FROM passages WHERE article_id = %s ORDER BY part",
                (aid,),
            ).fetchall()
            print(f"== {aid}  [{source}] {num or '-'}  ({parts[0][1]} passage(s))")
            print(f"   {' > '.join(parts[0][2])}")
            print(f"   {parts[0][4]}")
            for _, _, _, text, _ in parts:
                print(f"\n{text}\n")
        return 0
    if args.qcmd == "add":
        expected: list[str] = []
        for ref in args.expect or []:
            rows = _resolve(conn, ref)
            if len(rows) != 1:
                print(
                    f"{ref!r} matches {len(rows)} articles: {[r[0] for r in rows]}", file=sys.stderr
                )
                return 1
            expected.append(rows[0][0])
        qid = args.id or qmod.next_id(args.file, "dev" if args.author == "draft-dev" else "q")
        q = qmod.Question(
            qid,
            args.question,
            expected,
            not args.unanswerable,
            args.author,
            args.split,
            args.notes or "",
        )
        ids = {r[0] for r in conn.execute("SELECT DISTINCT article_id FROM passages").fetchall()}
        qmod.append(args.file, q, ids)
        print(f"added {qid} to {args.file}")
        return 0
    return 2


def _index_mismatch(built: dict, passages_path: Path, embedder) -> str | None:
    """Why an index with this provenance cannot be scored with these passages and this model."""
    if built["passages_sha256"] != embed_mod.file_sha256(passages_path):
        return f"the index was not built from {passages_path}; run `ragbench index`"
    if embedder is None:  # lexical only: the vectors are not read
        return None
    if built["model"] != embedder.name:
        return f"the index holds vectors of {built['model']}, not of {embedder.name}"
    revision = getattr(embedder, "revision", None)
    if built["revision"] and revision and built["revision"] != revision:
        return f"the index holds vectors of revision {built['revision']}, not of {revision}"
    return None


def cmd_eval(args) -> int:
    from . import db
    from . import evaluate as ev

    ids = {json.loads(line)["article_id"] for line in _passages_path(args).open(encoding="utf-8")}
    qs = qmod.load(args.questions, ids)
    if args.split:
        qs = [q for q in qs if q.split == args.split]
    if not qs:
        print("no question to evaluate", file=sys.stderr)
        return 1
    modes = args.modes.split(",")
    # the code and the corpus of this run, read before a commit or a `fetch` can change them
    commit = ev.git_commit()
    lock = json.loads(args.lock.read_text(encoding="utf-8")) if args.lock.exists() else {}
    r = _retriever(args, modes)
    built = db.index_provenance(r.conn)
    if built is None:
        print("warning: the index records no provenance; run `ragbench index`", file=sys.stderr)
    elif problem := _index_mismatch(built, _passages_path(args), r.embedder):
        print(problem, file=sys.stderr)
        return 1
    elif r.embedder and not built["revision"]:
        print("warning: the index records no model revision", file=sys.stderr)
    per_mode = {m: ev.run_mode(r, qs, m) for m in modes}
    corpus = ", ".join(f"{e['package']}@{e['version']}" for e in lock.get("sources", [])) or "n/a"
    meta = {
        "git_commit": commit,
        "embedding_model": r.embedder.name if r.embedder else "n/a",
        "embedding_revision": getattr(r.embedder, "revision", None),
        "rrf_k": r.rrf_k,
        "candidates": r.candidates,
        "bm25_k1": r.bm25_k1,
        "bm25_b": r.bm25_b,
        "reranker": r.reranker.name if r.reranker else None,
        "reranker_revision": getattr(r.reranker, "revision", None),
        "rerank_depth": r.rerank_depth if r.reranker else None,
        "corpus": corpus,
        "index": built,
        "questions_file": str(args.questions),
        "split_filter": args.split,
        "machine": ev.machine_info(),
        "database": ev.database_info(r.conn),
    }
    report = ev.build_report(qs, per_mode, meta, n_boot=args.bootstrap)
    j, m = ev.write_report(report, args.out, args.tag)
    print(ev.render_markdown(report))
    print(f"wrote {j} and {m}")
    _upload_reports(args, j, m)
    return 0


def _uncountable_limits(extra: dict) -> list[str]:
    """Output limits in `--extra-body` from which the spending cap cannot bound a call."""
    keys = ("max_tokens", "max_completion_tokens", "n")
    bad = [
        k for k in keys if extra.get(k) is not None and not (type(extra[k]) is int and extra[k] > 0)
    ]
    # A null max_tokens lifts the limit, unless max_completion_tokens sets one.
    if extra.get("max_tokens", 0) is None and extra.get("max_completion_tokens") is None:
        bad.append("max_tokens")
    return bad


def _is_http_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises for a port that is not a number
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname)


def _make_llm(args):
    """`--provider stub` (default, offline) or `--provider openai-compat` (any OpenAI-compatible
    chat-completions endpoint). Prices default to 0 (local models); a priced run needs a cap."""
    from .llm import CostGuard, GuardedLLM, OpenAICompatLLM, Pricing, StubLLM

    if args.provider == "stub":
        options = {
            "--base-url": args.base_url is not None,
            "--model": args.model is not None,
            "--extra-body": args.extra_body is not None,
            "--price-in": args.price_in != 0,
            "--price-out": args.price_out != 0,
            "--max-usd": args.max_usd is not None,
            "--accept-paid-calls": args.accept_paid_calls,
            "--key-from-secrets-manager": args.key_from_secrets_manager,
        }
        if given := [flag for flag, used in options.items() if used]:
            raise SystemExit(
                f"{', '.join(given)} given without --provider openai-compat: "
                "the default stub calls no model"
            )
        print(
            "no model is configured: the answers come from the offline stub, which quotes the "
            "first passage (--provider openai-compat asks a model)",
            file=sys.stderr,
        )
        return StubLLM(), Pricing(0.0, 0.0)
    missing = [n for n, v in [("--base-url", args.base_url), ("--model", args.model)] if not v]
    if missing:
        raise SystemExit(f"--provider openai-compat needs {' and '.join(missing)}")
    if not _is_http_url(args.base_url):
        # the value is not repeated: without its scheme, `public_url` cannot find a password in it
        raise SystemExit("--base-url must be an http:// or https:// URL with a host name")
    pricing = Pricing(args.price_in, args.price_out)
    priced = bool(pricing.input_per_mtok or pricing.output_per_mtok)
    if priced and (args.max_usd is None or not args.accept_paid_calls):
        raise SystemExit(
            "non-zero prices mean paid calls: pass --accept-paid-calls and a hard cap --max-usd"
        )
    if not priced and (args.max_usd is not None or args.accept_paid_calls):
        raise SystemExit(
            "--max-usd and --accept-paid-calls need --price-in or --price-out: "
            "without a price the cap never applies"
        )
    try:
        extra = json.loads(args.extra_body) if args.extra_body else {}
    except json.JSONDecodeError as e:
        raise SystemExit(f"--extra-body is not valid JSON: {e}") from e
    if not isinstance(extra, dict):
        raise SystemExit("--extra-body must be a JSON object")
    if args.max_usd is not None and (bad := _uncountable_limits(extra)):
        raise SystemExit(
            f"--max-usd cannot bound a call: give {', '.join(bad)} in --extra-body as a "
            "positive whole number, or leave it out"
        )
    key = None
    if args.key_from_secrets_manager:
        from . import aws

        key = aws.get_llm_key(aws.AwsConfig.from_env())
    try:
        inner = OpenAICompatLLM(
            args.base_url,
            args.model,
            api_key_env=args.api_key_env,
            api_key=key,
            timeout=args.timeout,
            extra_body=extra,
        )
    except ValueError as e:
        raise SystemExit(str(e)) from e
    cap = args.max_usd if args.max_usd is not None else float("inf")
    return GuardedLLM(inner, CostGuard(cap, pricing)), pricing


SECRET_BODY_KEYS = {"api_key", "authorization"}  # exact names: `max_tokens` is not a secret


def _redact(value):
    if isinstance(value, dict):
        return {
            k: "[redacted]" if k.lower() in SECRET_BODY_KEYS else _redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def generation_settings(args) -> dict:
    """How the answers were produced, to be stored with them. Never includes a key."""
    from .llm import public_url

    return {
        "provider": args.provider,
        "base_url": public_url(args.base_url) if args.provider != "stub" else None,
        "model": args.model if args.provider != "stub" else None,
        "extra_body": _redact(json.loads(args.extra_body)) if args.extra_body else None,
        "passages": args.passages,
        "min_evidence": args.min_evidence,
        "price_in": args.price_in,
        "price_out": args.price_out,
    }


def _ask_config(args, pricing):
    from .answer import AskConfig

    return AskConfig(n_passages=args.passages, min_evidence=args.min_evidence, pricing=pricing)


def _sink(args):
    from .obslog import StructuredLog

    mirrors = []
    if getattr(args, "log_to_dynamodb", False):
        from . import aws

        mirrors.append(aws.DynamoRequestLog(aws.AwsConfig.from_env()))
    if not args.log and not mirrors:
        return None
    return StructuredLog(args.log, log_text=args.log_text, mirrors=mirrors)


def _upload_reports(args, *paths: Path) -> None:
    if not getattr(args, "upload_reports", False):
        return
    from . import aws

    cfg = aws.AwsConfig.from_env()
    for p in paths:
        print(f"uploaded {p} to s3://{cfg.reports_bucket}/{aws.push_report(cfg, p)}")


def cmd_retrieve(args) -> int:
    """Retrieval only: write the passages and the evidence score of each question to a JSONL file."""
    from .answer import hit_to_passage, retrieve_with_evidence
    from .answer_eval import recording

    ids = {json.loads(line)["article_id"] for line in _passages_path(args).open(encoding="utf-8")}
    qs = qmod.load(args.questions, ids)
    if args.split:
        qs = [q for q in qs if q.split == args.split]
    if not qs:
        print("no question to retrieve for", file=sys.stderr)
        return 1
    r = _retriever(args, [args.mode, "vector"])  # the evidence score needs the vector side
    retrieval = r.settings(args.mode)
    with recording(args.out) as add:
        for q in qs:
            hits, evidence = retrieve_with_evidence(r, q.question, args.passages, args.mode)
            rec = {
                "id": q.id,
                "question": q.question,
                "answerable": q.answerable,
                "expected_ids": q.expected_ids,
                "author": q.author,
                "split": q.split,
                "mode": args.mode,
                "evidence_score": evidence,
                "passages": [hit_to_passage(h) for h in hits],
                "retrieval": retrieval,
            }
            add(rec)
    print(f"wrote {len(qs)} contexts to {args.out}")
    return 0


def cmd_answer(args) -> int:
    """Generation only, from contexts written by `retrieve`: gate, model, citation check."""
    from .answer import AskConfig, answer_from_context
    from .answer_eval import answer_fields, recording
    from .obslog import RequestLog, question_fingerprint

    contexts = [json.loads(line) for line in args.contexts.open(encoding="utf-8") if line.strip()]
    if not contexts:
        print("no context to answer", file=sys.stderr)
        return 1
    llm, pricing = _make_llm(args)
    cfg = AskConfig(n_passages=args.passages, min_evidence=args.min_evidence, pricing=pricing)
    generation = generation_settings(args)
    # `retrieve` may have written fewer passages than asked: record what can have been sent
    held = max(len(c["passages"]) for c in contexts)
    if held < args.passages:
        print(
            f"warning: --passages {args.passages} but no context holds more than {held};"
            f" recording passages={held}",
            file=sys.stderr,
        )
        generation["passages"] = held
    sink = _sink(args)
    counts: Counter = Counter()
    with recording(args.out) as add:
        for c in contexts:
            log = RequestLog(sink, "answer")
            log.set(**question_fingerprint(c["question"]), llm=llm.name)
            if sink and sink.log_text:
                log.set(question=c["question"])
            a = answer_from_context(
                c["question"], c["passages"][: args.passages], c["evidence_score"], llm, cfg, log
            )
            a.request_id = log.request_id
            log.set(status=a.status, evidence_score=a.evidence_score)
            log.close()
            rec = {**c, **answer_fields(a, llm.name), "generation": generation}
            rec.update(status=a.status, answer=a.answer, citations=a.citations, problems=a.problems)
            add(rec)
            counts[a.status] += 1
    n = len(contexts)
    refused = counts["refused_no_evidence"] + counts["refused_by_model"]
    print(f"{n} questions -> {args.out}")
    print(f"  answered, citations valid:  {counts['answered']}")
    print(f"  abstained:                  {refused}")
    print(f"  citation check failed:      {counts['citation_check_failed']}")
    print(f"  malformed output:           {counts['malformed_output']}")
    return 0


def cmd_ask(args) -> int:
    from .answer import ask

    llm, pricing = _make_llm(args)
    r = _retriever(args)
    a = ask(" ".join(args.words), r, llm, _ask_config(args, pricing), _sink(args))
    print(json.dumps(a.to_json(), indent=2, ensure_ascii=False))
    return 0


def cmd_answer_eval(args) -> int:
    from . import answer_eval as ae
    from .answer import DEFAULT_MIN_EVIDENCE
    from .evaluate import git_commit

    if args.recorded:
        if args.record:
            print("--record is for live runs, it cannot be used with --recorded", file=sys.stderr)
            return 2
        records = ae.read_records(args.recorded)
        if args.split:
            records = [r for r in records if r["split"] == args.split]
        if not records:
            print("no question to evaluate", file=sys.stderr)
            return 1
        meta = {"source": f"recorded: {args.recorded}"}
        # the gate each record was made with; records without settings used the default
        gates = {
            (r.get("generation") or {}).get("min_evidence", DEFAULT_MIN_EVIDENCE) for r in records
        }
        if args.min_evidence is not None:
            settings = [r.get("generation") or {} for r in records]
            recorded = {g["min_evidence"] for g in settings if "min_evidence" in g}
            meta["gate_override"] = (
                f"--min-evidence {args.min_evidence} at replay (recorded with: "
                f"{', '.join(map(str, sorted(recorded))) or 'not recorded'})"
            )
        elif len(gates) > 1:
            print(
                f"records were made with different gates ({', '.join(map(str, sorted(gates)))}):"
                " pass --min-evidence",
                file=sys.stderr,
            )
            return 2
        else:
            args.min_evidence = gates.pop()
    else:
        if args.min_evidence is None:
            args.min_evidence = DEFAULT_MIN_EVIDENCE
        ids = {
            json.loads(line)["article_id"] for line in _passages_path(args).open(encoding="utf-8")
        }
        qs = qmod.load(args.questions, ids)
        if args.split:
            qs = [q for q in qs if q.split == args.split]
        if not qs:
            print("no question to evaluate", file=sys.stderr)
            return 1
        commit = git_commit()  # the code that runs: a commit made during the run is not it
        llm, pricing = _make_llm(args)
        r = _retriever(args)
        with ae.recording(args.record) if args.record else nullcontext() as add:
            records = ae.run_live(
                qs, r, llm, _ask_config(args, pricing), _sink(args), generation_settings(args), add
            )
        meta = {"source": f"live: {args.questions}", "git_commit": commit}
        if args.record:
            print(f"wrote {args.record}")
    report = ae.build_report(records, args.min_evidence, meta)
    j, m = ae.write_report(report, args.out, args.tag)
    print(ae.render_markdown(report))
    print(f"wrote {j} and {m}")
    _upload_reports(args, j, m)
    return 0


def _drop_query_string(record: logging.LogRecord) -> bool:
    """Filter for uvicorn's access log: the query string of `/search?q=...` is the question."""
    client, method, path, *rest = record.args
    record.args = (client, method, path.partition("?")[0], *rest)
    return True


def cmd_serve(args) -> int:
    import uvicorn

    from . import db
    from .api import create_app

    llm, pricing = _make_llm(args)
    modes = ["lexical"] if args.lexical_only else ["hybrid"]
    app = create_app(
        _retriever(args, modes),
        llm,
        _ask_config(args, pricing),
        _sink(args),
        connect=lambda: db.connect(args.data),
    )
    if not args.log_text:
        logging.getLogger("uvicorn.access").addFilter(_drop_query_string)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_aws(args) -> int:
    from . import aws

    cfg = aws.AwsConfig.from_env()
    if args.acmd == "check":
        r = aws.check(cfg)
        if r["ok"]:
            r["queues"] = aws.queue_depths(cfg)
        print(json.dumps(r, indent=2))
        return 0 if r["ok"] else 1
    if args.acmd == "push-snapshot":
        m = aws.push_snapshot(cfg, args.data, args.lock)
        print(json.dumps(m, indent=2))
        return 0
    if args.acmd == "pull-snapshot":
        m = aws.pull_snapshot(cfg, args.prefix, args.dest)
        print(f"{len(m['files'])} files verified into {args.dest}")
        return 0
    if args.acmd == "push-report":
        for p in args.files:
            print(f"s3://{cfg.reports_bucket}/{aws.push_report(cfg, p)}")
        return 0
    if args.acmd == "enqueue-embed":
        prefix = args.snapshot or aws.snapshot_prefix(_passages_path(args))
        tasks = [aws.embed_task(prefix, i, args.shards, args.embedder) for i in range(args.shards)]
        print(f"enqueued {aws.enqueue(cfg, tasks)} tasks for snapshot {prefix}")
        return 0
    if args.acmd == "worker":
        args.workdir.mkdir(parents=True, exist_ok=True)
        embedders = {
            "hash": embed_mod.HashEmbedder,
            "e5": lambda: embed_mod.E5Embedder(threads=args.threads),
        }
        handler = aws.make_embed_handler(cfg, args.workdir, embedders)
        stats = aws.run_worker(
            cfg,
            handler,
            stop_when_empty=not args.forever,
            max_tasks=args.max_tasks,
            retry_delay_s=args.retry_delay,
        )
        print(json.dumps(stats))
        return 0 if stats["failed"] == 0 else 1
    if args.acmd == "get-request":
        item = aws.get_request(cfg, args.request_id)
        print(json.dumps(item, indent=2, default=str) if item else "not found")
        return 0 if item else 1
    if args.acmd == "check-secret":
        n = len(aws.get_llm_key(cfg))
        print(f"secret {cfg.secret_name} readable ({n} characters; value not printed)")
        return 0
    return 2


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ragbench")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download and verify the pinned corpus")
    f.add_argument("--no-registry-check", action="store_true")
    f.set_defaults(func=cmd_fetch)
    q = sub.add_parser("parse", help="parse and chunk the corpus into data/processed")
    q.add_argument("--max-tokens", type=int, default=400)
    q.set_defaults(func=cmd_parse)

    def retrieval_opts(sp, bm25=True, rerank=True):
        """Options of the retriever. A command only offers those that one of its modes can use."""
        sp.add_argument("--rrf-k", type=int, default=retrieve_mod.DEFAULT_RRF_K)
        if bm25:
            sp.add_argument("--bm25-k1", type=float, default=retrieve_mod.DEFAULT_BM25_K1)
            sp.add_argument("--bm25-b", type=float, default=retrieve_mod.DEFAULT_BM25_B)
        sp.add_argument(
            "--candidates",
            type=positive_int,
            default=retrieve_mod.DEFAULT_CANDIDATES,
            help="passages taken from each first-stage ranker",
        )
        if rerank:
            sp.add_argument(
                "--rerank-depth",
                type=positive_int,
                default=retrieve_mod.DEFAULT_RERANK_DEPTH,
                help="passages read by the cross-encoder in the *-rerank modes",
            )
        sp.add_argument("--threads", type=int, default=None)
        sp.add_argument("--fake-embedder", action="store_true", help=argparse.SUPPRESS)
        sp.set_defaults(
            bm25_k1=retrieve_mod.DEFAULT_BM25_K1,
            bm25_b=retrieve_mod.DEFAULT_BM25_B,
            rerank_depth=retrieve_mod.DEFAULT_RERANK_DEPTH,
        )

    e = sub.add_parser("embed", help="compute passage embeddings (one shard, or merge shards)")
    e.add_argument("--shard", default="1/1", help="i/n, i from 1 to n")
    e.add_argument("--merge", type=int, metavar="N_SHARDS", help="merge N shard files")
    e.add_argument("--threads", type=int, default=None)
    e.set_defaults(func=cmd_embed)
    ix = sub.add_parser("index", help="load passages and embeddings into Postgres, build indexes")
    ix.add_argument(
        "--bm25-only",
        action="store_true",
        help="only rebuild the BM25 tables of a database that already holds the passages",
    )
    ix.set_defaults(func=cmd_index)
    s_ = sub.add_parser("search", help="search passages in one retrieval mode")
    s_.add_argument("words", nargs="+")
    s_.add_argument("--mode", choices=list(retrieve_mod.MODES), default="hybrid")
    s_.add_argument("--limit", type=int, default=10)
    retrieval_opts(s_)
    s_.set_defaults(func=cmd_search)
    qq = sub.add_parser("questions", help="tools for writing the evaluation question set")
    qq.add_argument("--file", type=Path, default=DEFAULT_QUESTIONS)
    qs_ = qq.add_subparsers(dest="qcmd", required=True)
    a = qs_.add_parser("search", help="find articles by words")
    a.add_argument("words", nargs="+")
    a.add_argument("--limit", type=int, default=10)
    a = qs_.add_parser("show", help="print an article by id or citation number")
    a.add_argument("ref")
    a = qs_.add_parser("add", help="append a question with its expected articles")
    a.add_argument("--question", required=True)
    a.add_argument("--expect", nargs="*", help="article ids or citation numbers")
    a.add_argument("--unanswerable", action="store_true")
    a.add_argument("--author", choices=list(qmod.AUTHORS), default="human")
    a.add_argument("--split", choices=list(qmod.SPLITS), default="test")
    a.add_argument("--notes")
    a.add_argument("--id")
    qs_.add_parser("check", help="validate the question file against the corpus")
    qq.set_defaults(func=cmd_questions)
    ev_ = sub.add_parser("eval", help="score the retrieval modes on a question file")
    ev_.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ev_.add_argument("--modes", default="lexical,vector,hybrid")
    ev_.add_argument("--split", choices=list(qmod.SPLITS))
    ev_.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    ev_.add_argument("--tag", type=report_tag, default="")
    ev_.add_argument("--bootstrap", type=int, default=10000)
    ev_.add_argument("--upload-reports", action="store_true", help="also upload to the S3 emulator")
    retrieval_opts(ev_)
    ev_.set_defaults(func=cmd_eval)

    def llm_opts(sp):
        sp.add_argument(
            "--provider",
            choices=["stub", "openai-compat"],
            default="stub",
            help="stub (default): no model is called, the first passage is quoted; "
            "openai-compat: ask the server at --base-url",
        )
        sp.add_argument("--base-url", help="openai-compat: e.g. http://127.0.0.1:8080/v1")
        sp.add_argument("--model", help="openai-compat: model name sent in the request")
        sp.add_argument(
            "--api-key-env",
            default="OPENAI_API_KEY",
            help="openai-compat: environment variable holding the key (optional for local servers)",
        )
        sp.add_argument("--timeout", type=float, default=120.0, help="seconds per request")
        sp.add_argument(
            "--extra-body",
            help='openai-compat: JSON merged into the request, e.g. \'{"chat_template_kwargs": {"reasoning_effort": "low"}}\'',
        )
        sp.add_argument("--price-in", type=float, default=0.0, help="USD per million input tokens")
        sp.add_argument(
            "--price-out", type=float, default=0.0, help="USD per million output tokens"
        )
        sp.add_argument(
            "--max-usd",
            type=float,
            help="hard spending cap (needed if prices > 0, refused without them)",
        )
        sp.add_argument("--accept-paid-calls", action="store_true")
        sp.add_argument("--passages", type=int, default=5)
        sp.add_argument("--min-evidence", type=float, default=0.87)
        sp.add_argument("--log", type=Path, help="structured log (JSONL), one line per request")
        sp.add_argument("--log-text", action="store_true", help="also log the question text")
        sp.add_argument(
            "--key-from-secrets-manager",
            action="store_true",
            help="read the API key from the emulator's Secrets Manager",
        )

    def generation_opts(sp, bm25=False):
        # No reranker here: `ask` and `answer-eval` run `hybrid`, and `serve` loads none.
        retrieval_opts(sp, bm25=bm25, rerank=False)
        llm_opts(sp)
        sp.add_argument(
            "--log-to-dynamodb",
            action="store_true",
            help="also write each request log to the DynamoDB table (local emulator, AWS_ENDPOINT_URL)",
        )

    rt = sub.add_parser("retrieve", help="retrieve passages for a question file, write contexts")
    rt.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    rt.add_argument("--split", choices=list(qmod.SPLITS))
    rt.add_argument("--mode", choices=list(retrieve_mod.MODES), default="hybrid")
    rt.add_argument("--passages", type=int, default=5)
    rt.add_argument("--out", type=Path, required=True, help="contexts file (JSONL)")
    retrieval_opts(rt)
    rt.set_defaults(func=cmd_retrieve)
    an = sub.add_parser("answer", help="answer from contexts written by `retrieve`, no database")
    an.add_argument("--contexts", type=Path, required=True)
    an.add_argument("--out", type=Path, required=True, help="answers file (JSONL)")
    llm_opts(an)
    an.set_defaults(func=cmd_answer)
    ak = sub.add_parser("ask", help="answer one question with checked citations")
    ak.add_argument("words", nargs="+")
    generation_opts(ak)
    ak.set_defaults(func=cmd_ask)
    ae_ = sub.add_parser("answer-eval", help="citation validity and abstention on a question file")
    ae_.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ae_.add_argument("--split", choices=list(qmod.SPLITS))
    ae_.add_argument(
        "--recorded", type=Path, help="re-score recorded answers, no retrieval, no LLM"
    )
    ae_.add_argument("--record", type=Path, help="write the records of a live run here")
    ae_.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    ae_.add_argument("--tag", type=report_tag, default="")
    ae_.add_argument("--upload-reports", action="store_true", help="also upload to the S3 emulator")
    generation_opts(ae_)
    # None = not given: a replay then uses the gate stored in the records
    ae_.set_defaults(func=cmd_answer_eval, min_evidence=None)
    sv = sub.add_parser("serve", help="run the HTTP API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument(
        "--lexical-only",
        action="store_true",
        help="load no embedding model: only /search with mode=lexical or bm25 works, the rest answers 503",
    )
    generation_opts(sv, bm25=True)  # /search takes mode=bm25 and hybrid-bm25
    sv.set_defaults(func=cmd_serve)
    aw = sub.add_parser("aws", help="local-emulator storage and queue (needs AWS_ENDPOINT_URL)")
    aws_sub = aw.add_subparsers(dest="acmd", required=True)
    aws_sub.add_parser("check", help="do the Terraform-created resources exist? queue depths")
    aws_sub.add_parser("push-snapshot", help="upload the processed corpus and lock file to S3")
    a = aws_sub.add_parser("pull-snapshot", help="download a snapshot and verify its hashes")
    a.add_argument("prefix")
    a.add_argument("--dest", type=Path, required=True)
    a = aws_sub.add_parser("push-report", help="upload evaluation reports to S3")
    a.add_argument("files", nargs="+", type=Path)
    a = aws_sub.add_parser("enqueue-embed", help="put one embedding task per shard on the queue")
    a.add_argument("--shards", type=int, required=True)
    a.add_argument("--embedder", choices=["e5", "hash"], default="e5")
    a.add_argument("--snapshot", help="snapshot prefix (default: derived from passages.jsonl)")
    a = aws_sub.add_parser("worker", help="consume embedding tasks, push shards to S3")
    a.add_argument("--workdir", type=Path, default=Path("data/worker"))
    a.add_argument(
        "--forever", action="store_true", help="keep polling instead of stopping when empty"
    )
    a.add_argument("--max-tasks", type=int)
    a.add_argument(
        "--retry-delay", type=int, default=30, help="seconds before a failed task returns"
    )
    a.add_argument("--threads", type=int, default=None)
    a = aws_sub.add_parser("get-request", help="read one request log item from DynamoDB")
    a.add_argument("request_id")
    aws_sub.add_parser("check-secret", help="check that the LLM key secret is readable")
    aw.set_defaults(func=cmd_aws)
    args = p.parse_args(argv)
    try:
        return args.func(args)
    except Exception as e:
        from .aws import AwsConfigError

        if isinstance(e, AwsConfigError):
            print(f"error: {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    raise SystemExit(main())
