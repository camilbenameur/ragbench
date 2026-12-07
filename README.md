# ragbench

Question answering with citations over the French Labour Code (Code du travail) and the Syntec
collective agreement (IDCC 1486), where the **retrieval is measured**: lexical vs vector vs hybrid.

**Status: prototype.** Step 1 of 9 is done (corpus fetch, parsing, chunking). There is no retrieval,
no generation and no evaluation result yet; the results table below is intentionally empty.

| Retrieval mode | recall@5 | MRR | latency p50 / p95 |
|---|---|---|---|
| lexical | pending | pending | pending |
| vector | pending | pending | pending |
| hybrid (RRF) | pending | pending | pending |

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

```
uv sync
uv run ragbench fetch      # ~35 MB download, verified
uv run ragbench parse
uv run pytest              # unit tests run on small fixtures, no corpus needed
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

- Nothing about retrieval quality yet: no question set, no metrics.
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
