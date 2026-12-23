# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

After upgrading, run `ragbench parse`, `embed` and `index` again: the passages have changed, and
older shards and caches are refused. The retrieval figures of 0.1.0 were not measured again.

### Changed
- Python 3.13 and later are refused (`pgserver` has no wheel for them) and `.python-version` pins
  3.12. `pgserver` is not installed on ARM Linux: set `DATABASE_URL` there.
- The embedded Postgres stops when the last process using it exits.
- `--max-usd` or `--accept-paid-calls` without a price is refused, as is an output limit in
  `--extra-body` that the cap cannot count.
- `eval` refuses an index built from other passages or another model. `embed --merge` refuses
  shards of other inputs. `embed` with a single shard merges it at once.
- `answer-eval --record` writes to `<file>.partial` and renames it once the run has finished.
- A replay uses the evidence gate stored in the records.
- A request for an answer retries a 429, a 5xx or a failed connection twice, after 2 s and 8 s.
- `POST /ask` answers 502 when the model server fails.

### Fixed
- Lexical search stemmed the query words twice, so that many of them matched nothing.
- The Code du travail is read from its HTML field, which keeps paragraphs, lists and tables, and
  table rows cut into a new passage keep their introducing sentence.
- Articles whose repeal or amendment is scheduled for a later date are part of the corpus.
- Tables: `rowspan` is honoured and no text cell is dropped.
- The citation checker reads every hyphen and dash as "-", and checks article numbers written in
  lower case, with extra spaces, in a list or with a star ("R*1422-1"). Re-scoring the recorded
  gpt-oss-20b answers gives 29 of 45 answered (25 citing an expected article, 8 withheld) instead
  of 28 (24, 9).
- The spending cap counts a call at its worst case when it may have been billed and no usage is
  known, counts each retried server error, and uses the output limit that `--extra-body` sets.
- A rebuild of the index replaces the previous one only once it is complete.
- The API reopens a lost database connection, and no longer holds its lock while writing the log of
  a search. The DynamoDB log mirror gives up after one short attempt.
- A task that runs longer than the queue's visibility timeout is no longer delivered twice.
- Text files are read and written as UTF-8 whatever the locale.
- Reports write `null` instead of `NaN`, and the retrieval report records the PostgreSQL and
  pgvector versions.
- `questions add` no longer breaks a file that has no final newline, nor reuses an id.
- The package and the API report version 0.1.0, and the Docker image installs the `llm` extra.

### Security
- `pull-snapshot` and the embedding worker only accept a `snapshots/<hash>` prefix and the file
  names a snapshot holds, so a manifest cannot write outside the destination directory.
- Credentials in `--base-url` (user info, query) and `api_key` or `authorization` in
  `--extra-body` are no longer written to records, reports or error messages.
- `serve` no longer writes the query string of `/search` (the question) to the access log unless
  `--log-text` is set.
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
