# ragbench

Question answering with citations over the French Labour Code (Code du travail) and the Syntec
collective agreement (IDCC 1486), where the **retrieval is measured**: lexical vs vector vs hybrid.

**Status: prototype.** Steps 1 and 2 are done: corpus, parsing, embeddings, three retrieval modes, evaluation
harness. There is no generation yet and **no publishable result**: the only measurement so far is on a
10-question dev set written by the tooling author, which has no statistical value (see below). The real
60-question set is to be written by hand.

| Retrieval mode | recall@5 | MRR | latency p50 / p95 |
|---|---|---|---|
| lexical | pending (real set) | pending | pending |
| vector | pending (real set) | pending | pending |
| hybrid (RRF) | pending (real set) | pending | pending |

Smoke run on the dev set (8 answerable questions, written by the tooling author, **not publishable**,
`evals/results/*-dev.md`): recall@5 was 0.750 (lexical), 0.875 (vector) and 0.875 (hybrid). The paired
bootstrap intervals all contain 0 except where both modes were identical: the data cannot rank the modes.
The one question quoting an article number ("L. 3121-27") was missed by all three modes.

## What exists today

- `ragbench fetch`: downloads two pinned npm tarballs (`@socialgouv/legi-data@2.583.0`,
  `@socialgouv/kali-data@3.538.0`), checks their sha512 against the pin and against the npm
  registry, extracts only the two JSON files needed and writes `corpus.lock.json`
  (versions, hashes, date). The corpus itself is never committed.
- `ragbench parse`: refuses to run if the raw files do not match the lock, then writes
  `data/processed/{articles,passages}.jsonl` and `stats.json`.
  - in-force articles only, with `LEGIARTI` / `KALIARTI` ids, citation number (`L. 3121-27`),
    section path and cleaned text;
  - HTML tables are rewritten as self-contained lines: each row of the ETAM classification grid
    carries both its position and its coefficient (`... : Position 3.1, Coefficient 400`);
  - one passage per article; long articles are cut near 400 tokens on paragraph boundaries,
    with one paragraph of overlap and the introductory sentence repeated before list items.

- `ragbench embed`: multilingual-e5-small on CPU (`query: ` / `passage: ` prefixes), sharded
  (`--shard i/n`, then `--merge n`), cached in `data/embeddings` and tied to the hash of `passages.jsonl`.
- `ragbench index`: loads passages and vectors into PostgreSQL + pgvector (`vector(384)`, generated
  `tsvector` with the `french` configuration, HNSW and GIN indexes). `DATABASE_URL` selects a normal
  Postgres; without it an embedded Postgres (`pgserver`) is started in `data/pgdata`.
- Retrieval modes: `lexical` (`ts_rank`, any query word may match), `vector` (cosine), `hybrid`
  (reciprocal rank fusion of the two, `--rrf-k`, default 60). Passages are collapsed to articles for scoring.
- `ragbench questions search | show | add | check`: tools to write the question set quickly
  (`--file` goes before the subcommand). Format and validation in `evals/README.md`.
- `ragbench eval`: recall@1/5/10, MRR@10, latency p50/p95, paired bootstrap between modes, dated JSON
  and Markdown reports in `evals/results/`; any report that includes dev questions is stamped NOT PUBLISHABLE.

```
uv sync --extra embed
uv run ragbench fetch      # ~35 MB download, verified
uv run ragbench parse
uv run ragbench embed --shard 1/4 --threads 2   # ... for 1..4, about 20 min each on 2 cores
uv run ragbench embed --merge 4
uv run ragbench index
uv run ragbench eval --questions evals/dev.jsonl --tag dev
uv run pytest              # small fixtures, embedded Postgres, no corpus or model needed
```

## Corpus numbers (measured with the pinned lock, 2026-12-07)

| | Code du travail | Syntec | Total |
|---|---|---|---|
| in-force articles kept | 11 482 | 1 091 | 12 573 |
| passages (max 400 tokens) | 12 520 | 1 869 | 14 389 |

16 Syntec articles in force have an empty text and are dropped. 854 articles are split into
several passages. Token counts use a character-based estimate (about 4 characters per token),
not the embedding model's tokenizer; median passage 118, p99 394.

## What this does not show

- Nothing publishable about retrieval quality yet: the dev set has 8 answerable questions, written by the
  tooling author, so the figures above carry no statistical weight. Latency was measured on a shared,
  loaded 8-core CPU machine with the model loaded in-process; it is not a benchmark.
- Article numbers in a question ("L. 3121-27") are not handled specially: the one dev question that
  relies on one failed in every mode.
- The token budget is an estimate; passages may differ slightly under a real tokenizer.
- The parsing of classification tables was checked on the ETAM grid only, not by hand on every
  table of the agreement.
- Salary grids of old amendments are still in force in the data; "as of date" questions need care.
- This is not legal advice. The texts are frozen at the dates in `corpus.lock.json`.

## Data and licences

Code: MIT. Data: contains information published by the DILA on Legifrance (LEGI and KALI
open-data bases) under the Licence Ouverte / Open Licence (Etalab). Source: DILA / Legifrance,
via the SocialGouv `legi-data` and `kali-data` npm packages (Apache-2.0, labelled experimental
and for internal use by their authors). Data last updated upstream: 2026-12-03 (Code du travail
extract) as recorded in `corpus.lock.json`; fetched 2026-12-07.
