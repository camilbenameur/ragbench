# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- The citation checker reads every hyphen and dash as "-", and checks article numbers written in
  lower case, in a list or with a star ("R*1422-1"). Re-scoring the recorded gpt-oss-20b answers
  gives 29 of 45 answered (25 citing an expected article) instead of 28 (24):
  `evals/results/2026-12-23-193442-answers-test-gpt-oss-20b.*`.

## [0.1.0]

First tagged version.

### Added
- Cited question answering over French labour law, with an evidence gate that refuses a question
  when the closest passage found by vector search has a cosine similarity to it below the
  threshold (that passage is not necessarily one of those shown to the model).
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
