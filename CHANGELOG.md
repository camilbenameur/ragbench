# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- 35 dev questions (45 in all), balanced over five kinds and drafted by an LLM from the corpus.
  They are for development only and no result is published from them.
- Retrieval modes `bm25` (Okapi BM25 in SQL over the indexed lexemes, k1 = 1.2, b = 0.75) and
  `hybrid-bm25` (BM25 and vector, fused with RRF). `ragbench index` builds the BM25 tables
  (`--bm25-only` adds them to an existing index without embeddings), and the retrieval report
  records k1 and b. Nothing was tuned, and no result is published for these modes.
- A `-rerank` mode for each of the five first stages: the cross-encoder
  `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (pinned revision, safetensors, float32, CPU)
  reorders the best 30 passages (`--rerank-depth`) and the rest is dropped. Its weights are only
  downloaded when such a mode is asked for. `--candidates` sets how many passages each first-stage
  ranker returns, and the retrieval report records the reranker, its revision and the depth. No
  result is published for these modes.

### Fixed
- Lexical search stemmed the question twice (`salarié` became `salar`, which matches nothing), so
  some query words were lost. The committed reports of 2026-12-07 (retrieval and answers) were
  obtained with the old query, which `lexical` and `hybrid` no longer use.

## [0.1.0]

First tagged version.

### Added
- Cited question answering over French labour law, with an evidence gate that refuses a question
  when the best cosine similarity between it and the retrieved passages is below the threshold.
- Three retrieval modes (lexical, vector, hybrid with reciprocal rank fusion) and a retrieval
  evaluation with paired confidence intervals (`evals/results/2026-12-07-184014-test.*`).
- An answer evaluation with gpt-oss-20b on hybrid retrieval
  (`evals/results/2026-12-07-202721-answers-test-gpt-oss-20b.*`).
- A locked, hashed requirements export for the demo VM, and Terraform checked against a local AWS
  emulator in CI.

### Changed
- CI installs with `uv sync --locked`, pins its actions by commit SHA and the uv version, and runs
  with read-only `contents` permission.
- The README describes only what the code and the committed reports show.

### Not included
- No reranker, no BM25 (lexical search is plain `ts_rank`), a small dev set, no `inspect_ai` scorer.
