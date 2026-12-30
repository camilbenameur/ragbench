# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

After upgrading, run `ragbench parse`, `embed` and `index` again: the passages have changed, and
older shards and caches are refused. The retrieval figures were measured again on the new passages.
The recorded answers were not generated again.

### Added
- 35 dev questions (45 in all), balanced over five kinds and drafted by an LLM from the corpus.
  They are for development only and no result is published from them.
- Retrieval measured for all ten modes on the test set, once and with the default settings
  (`evals/results/2026-12-24-184129-test.*`): these figures replace those of 0.1.0 in the README.
  `lexical`, `vector` and `hybrid` did not move measurably. `hybrid-bm25` cannot be told apart
  from `vector` or `hybrid`; the reranker helps the `lexical` and `bm25` first stages only, at a
  high CPU cost. `hybrid` stays the default. The same run on the dev questions is not publishable
  (`evals/results/2026-12-24-193000-dev.*`).
- Retrieval modes `bm25` (Okapi BM25 in SQL over the indexed lexemes, k1 = 1.2, b = 0.75) and
  `hybrid-bm25` (BM25 and vector, fused with RRF). `ragbench index` builds the BM25 tables
  (`--bm25-only` adds them to an existing index without embeddings), and the retrieval report
  records k1 and b. A BM25 search of an index whose tables are missing or older than its passages
  is refused (503 from the API). Nothing was tuned.
- A `-rerank` mode for each of the five first stages: the cross-encoder
  `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (pinned revision, safetensors, float32, CPU)
  reorders the best 30 passages (`--rerank-depth`, at least 1) and the rest is dropped. Its weights
  are only downloaded when such a mode is asked for. `--candidates` sets how many passages each
  first-stage ranker returns, and the retrieval report records the reranker, its revision and the
  depth. `ragbench serve` loads no reranker and answers 503 to these modes.

### Changed
- Python 3.13 and later are refused (`pgserver` has no wheel for them) and `.python-version` pins
  3.12. `pgserver` is not installed on ARM Linux: set `DATABASE_URL` there.
- The embedded Postgres stops when the last process using it exits normally (Ctrl+C included); a
  killed process leaves it running, and later ones no longer stop it until
  `data/pgdata/.handle_pids.json` is deleted.
- `--max-usd` or `--accept-paid-calls` without a price is refused, as is an output limit in
  `--extra-body` that the cap cannot count.
- `eval` refuses an index built from other passages or another model. `embed --merge` refuses
  shards of other inputs. `embed` with a single shard merges it at once.
- `answer-eval --record`, `retrieve --out` and `answer --out` write to `<file>.partial` and rename
  it once the run has finished, so a run that fails leaves the previous file as it was. For a link
  to a file, both names are those of that file, and the link stays.
- A replay uses the evidence gate stored in the records.
- Without `--provider openai-compat`, the offline stub says on stderr that no model is called, and
  the options of a model server (`--base-url`, `--model`, prices, a cap...) are refused instead of
  being ignored.
- A request for an answer retries a 429, a 5xx or a failed connection twice, after 2 s and 8 s.
- `POST /ask` answers 502 when the model server fails.

### Fixed
- Lexical search stemmed the query words twice (`salarié` became `salar`, which matches nothing),
  so that many of them matched nothing. The committed reports of 2026-12-07 (retrieval and
  answers) were obtained with the old query, which `lexical` and `hybrid` no longer use.
- Lexical and BM25 search find an article typed "L.3121-27" or "L3121-27".
- The README said vector search goes through the HNSW index. On the embedded PostgreSQL 16.2 the
  query scans the table, so the search there is exact. PostgreSQL 17.12 does use the index.
- The Code du travail is read from its HTML field, which keeps paragraphs, lists and tables, and
  table rows cut into a new passage keep their introducing sentence.
- Articles whose repeal or amendment is scheduled for a later date are part of the corpus.
- Tables: `rowspan` is honoured and no text cell is dropped.
- The citation checker reads every hyphen and dash as "-", and checks article numbers written in
  lower case, with extra spaces, in a list or with a star ("R*1422-1"). Re-scoring the recorded
  gpt-oss-20b answers gives 29 of 45 answered (25 citing an expected article, 8 withheld) instead
  of 28 (24, 9).
- The citation checker also sees Labour Code numbers whose first part has fewer than four digits,
  when their letter is written ("R. 23-112-99", "L. 122-14-3"), so an invented one no longer passes.
- The citation checker also sees an article id in the answer text that has a digit missing or
  extra.
- A citation returned by `ask`, `answer` and `/ask` holds `article_id` and `quote` only: other keys
  written by the model were passed on as part of a checked answer.
- Before `ragbench index` has run, `/search`, `/ask` and `/healthz` answer 503 and say what to run,
  instead of a 500 or "database unavailable".
- A `malformed_output` answer that the server cut at the token limit says so in its problems, and
  names the option that raises the limit.
- A recording or a question file that holds U+2028, U+2029 or U+0085 is read back.
- The spending cap counts a call at its worst case when it may have been billed and no usage is
  known, counts each retried server error, and uses the output limit that `--extra-body` sets.
- Token counts of zero for the prompt, or below zero, count as no usage: a priced call is then
  charged its worst case instead of nothing.
- A rebuild of the index, BM25 tables included, replaces the previous one only once it is
  complete.
- The API reopens a lost database connection, and no longer holds its lock while writing the log of
  a search. The DynamoDB log mirror gives up after one short attempt.
- A task that runs longer than the queue's visibility timeout is no longer delivered twice.
- Text files are read and written as UTF-8 whatever the locale.
- A bootstrap bound that is exactly 0 is written as 0, not as `-0.000`, so a tie no longer reads as
  a difference.
- Reports write `null` instead of `NaN`, and the retrieval report records the PostgreSQL and
  pgvector versions.
- The commit named in a report is that of the checkout holding the package, whatever the current
  directory, with `-dirty` when a tracked file is modified, and `eval` and a live `answer-eval`
  read it when they start.
- `retrieve` and a live `answer-eval` store the retrieval settings with each record (mode,
  candidates, RRF k, BM25 and rerank settings, what the index was built from), and the answers
  report shows them.
- `questions add` no longer breaks a file that has no final newline, nor reuses an id.
- `eval` and `answer-eval` refuse a `--tag` with a slash or a backslash before they start, instead
  of failing when they write the report, after every question has run.
- A `--base-url` without `http://` or `https://` is refused at start-up. It used to fail at the
  first answer, and a password in it was written to logs and records.
- When the embedded Postgres does not start in a path with a space, the error says so and what to
  do.
- `--candidates` above 1000 is refused at the start for the modes that search vectors, instead of
  failing at the first query.
- `questions show` and `questions add --expect` keep the dots of a number: 7.3 is no longer
  confused with 73, and a number that does not exist is not taken for another one.
- The package and the API report version 0.1.0, and the Docker image installs the `llm` extra.

### Security
- `pull-snapshot` and the embedding worker only accept a `snapshots/<hash>` prefix and the file
  names a snapshot holds, so a manifest cannot write outside the destination directory.
- Credentials in `--base-url` (user info, query) and `api_key` or `authorization` in
  `--extra-body` are no longer written to records, reports or error messages.
- `serve` no longer writes the query string of `/search` (the question) to the access log unless
  `--log-text` is set.
- The `aws` commands ignore `HTTP_PROXY` for the loopback emulator.
- An API key is sent without the spaces or line ending around it, and one that holds a line break,
  a control character or a non-ASCII character is refused at start-up. httpx used to refuse such a
  header with a message that quoted the key, in the server log and in the CLI traceback.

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
