# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- The citation checker now reads article numbers typed with a Unicode hyphen or dash, a lowercase letter or
  extra spaces. Replaying the recorded gpt-oss-20b answers: 29 of 45 answered (was 28), 25 citing an expected
  article (was 24), 8 withheld (was 9).
- `--max-usd` or `--accept-paid-calls` without `--price-in` or `--price-out` is refused: the cap would
  never apply.
- The spending cap counts a call at its worst case when the server reports no usage or the reply times
  out, uses the output limit set by `--extra-body`, and refuses a nan cap or a negative or non-finite price.
- `pull-snapshot` and the embedding worker only accept a `snapshots/<hash>` prefix and the file names a
  snapshot holds, so a manifest cannot write outside the destination directory.
- Credentials in `--base-url` (user info, query) and `api_key` or `authorization` in `--extra-body` are no
  longer written to records, reports or error messages.
- `serve` no longer writes the query string of `/search` (the question) to the access log unless `--log-text`
  is set.
- The `aws` commands ignore `HTTP_PROXY` for the loopback emulator.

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
