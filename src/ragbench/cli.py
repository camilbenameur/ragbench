"""Command line: `ragbench fetch` then `ragbench parse`."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from . import fetch as fetch_mod
from .chunk import chunk_all
from .parse import load_articles

DEFAULT_LOCK = Path("corpus.lock.json")
DEFAULT_DATA = Path("data")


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
    lock = json.loads(args.lock.read_text())
    articles = load_articles(args.data, lock)
    passages = chunk_all(articles, max_tokens=args.max_tokens)
    out = args.data / "processed"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "articles.jsonl").open("w") as f:
        for a in articles:
            f.write(json.dumps(a.to_json(), ensure_ascii=False) + "\n")
    with (out / "passages.jsonl").open("w") as f:
        for p in passages:
            f.write(json.dumps(p.to_json(), ensure_ascii=False) + "\n")
    stats = corpus_stats(articles, passages)
    stats["max_tokens"] = args.max_tokens
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    return 0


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
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
