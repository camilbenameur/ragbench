# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
After upgrading, run `ragbench parse`, `embed` and `index` again: the passages have changed and
older shards and caches are refused. The retrieval figures of 0.1.0 were not measured again.

- Lexical search stemmed the query words twice, so that many of them matched nothing.
- The Code du travail is read from its HTML field, which keeps paragraphs, lists and tables, and
  table rows cut into a new passage keep their introducing sentence.
- Articles whose repeal or amendment is scheduled for a later date are part of the corpus.
- Tables: `rowspan` is honoured and no text cell is dropped.
- `--max-usd` also covers a limit raised through `--extra-body` and replies without token counts.
- Reports write `null` instead of `NaN`; `questions add` no longer breaks a file that has no final
  newline.
- The citation checker reads every hyphen and dash as "-", and checks article numbers written in
  lower case, in a list or with a star ("R*1422-1"). Re-scoring the recorded gpt-oss-20b answers
  gives 29 of 45 answered (25 citing an expected article) instead of 28 (24):
  `evals/results/2026-12-23-193442-answers-test-gpt-oss-20b.*`.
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
