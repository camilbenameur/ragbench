# ragbench

Question answering with citations over the French Labour Code (Code du travail) and the Syntec
collective agreement (IDCC 1486), where the **retrieval is measured**: lexical vs vector vs hybrid.

**Status: prototype.** Done: corpus, parsing, embeddings, three retrieval modes, evaluation harness,
cited answers with a programmatic citation checker, abstention, an HTTP API, Docker files (unrun), Terraform tested against a local AWS emulator (see "Infrastructure"). The only LLM
used so far is an offline stub, so **no publishable result**: the only measurement so far is on a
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
- `ragbench ask`, `ragbench answer-eval`, `ragbench serve`: generation, see "Answers with citations" below.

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

## Answers with citations

Flow (`src/ragbench/answer.py`): hybrid retrieval, then an **evidence gate**, then the LLM, then a
**citation check** by program.

- Gate: if the best cosine similarity of the vector side is under `--min-evidence` (default 0.87), the
  system refuses without calling the LLM. 0.87 is **uncalibrated**: on the dev set the best cosine was
  0.886 to 0.908 for the 8 answerable questions and 0.820 and 0.853 for the 2 unanswerable ones, so the
  value sits between them by construction. Two negatives calibrate nothing; tune it on the dev split,
  freeze it, then run the real set once.
- Prompt: passages are escaped and given as quoted data; the system prompt says they are never
  instructions. The model must answer in JSON with citations `{article_id, quote}`, or refuse.
- Checker: each cited id must be one of the retrieved articles; each quote must appear (whitespace,
  case and apostrophe normalised) in the text retrieved for that article; any article id written in the
  answer text must be a retrieved one; an answer with no citation is rejected. A failing answer is
  withheld (`citation_check_failed`). Statuses: `answered`, `refused_no_evidence`, `refused_by_model`,
  `citation_check_failed`, `malformed_output`.
- LLM interface (`llm.py`): `StubLLM` (offline, deterministic, quotes the first sentence of the first
  passage) and `ProviderLLM` (the provider's official SDK, key read from the environment). Provider mode
  needs `--accept-paid-calls --model --price-in --price-out --max-usd`; prices are never built in, and a
  guard refuses any call whose worst case would pass the cap. **No paid campaign has been run.**
- Structured log (`--log file.jsonl`): one JSON line per request with the steps (retrieve, gate, generate,
  verify), latencies, tokens and estimated cost. It is a plain structured log, not distributed tracing.
  The question text is not logged unless `--log-text` is given.
- `ragbench answer-eval`: correct refusal on unanswerable questions, false refusal and citation validity on
  answerable ones, Wilson 95% intervals. `--record f.jsonl` stores the retrieved passages and raw outputs;
  `--recorded f.jsonl` re-scores them with no retrieval and no LLM. That replay is what CI runs
  (`evals/recorded/dev-stub.jsonl`): it tests the gate, checker and metric code, **not a model**.
- API: `ragbench serve` (127.0.0.1:8000): `GET /healthz`, `GET /search?q=&mode=&limit=`,
  `POST /ask {"question": "..."}`. Requests are served one at a time (one connection, one model).
- `docker-compose.yml` (pgvector + api) and `Dockerfile`: written but **never built or run**, Docker is not
  available in the development environment. Their structure is checked by a test, nothing more.
  The CI workflow is written but has not run on GitHub; its Postgres step was only imitated locally by
  pointing `DATABASE_URL` at the embedded server.

Stub run on the dev set (10 questions, **not publishable**, `evals/results/*-answers-dev-stub.md`): all 8
answerable questions were answered with valid citations (the stub always quotes a retrieved passage, so this
is expected), only 4 of 8 cited an expected article, and both unanswerable questions were refused by the gate.

## Infrastructure

**Terraform tested against a local AWS emulator (Floci); never applied to a real AWS account.**

`infra/terraform` describes the cloud side of the project: two S3 buckets (corpus snapshots, evaluation
reports), an SQS ingestion queue with a dead-letter queue, a DynamoDB table for the request log (with a TTL),
a Secrets Manager secret for the LLM provider key (a placeholder value), an IAM role with a least-privilege
policy, and a CloudWatch log group. The provider points every service at a configurable endpoint, uses fixed
fake credentials, and the `endpoint` variable only accepts loopback URLs, so a plan cannot reach AWS.

The Python code uses these resources for real (`src/ragbench/aws.py`, boto3), through `ragbench aws ...`:

| Command | What it does |
|---|---|
| `aws push-snapshot` / `pull-snapshot` | upload the processed corpus under a prefix derived from its hash (a second push uploads nothing); download and check every hash |
| `aws push-report`, `eval --upload-reports` | evaluation reports to the reports bucket |
| `aws enqueue-embed --shards N` / `aws worker` | one SQS task per embedding shard; a worker pulls the passages, embeds its shard, pushes it back to S3; a failing task is redelivered, then moved to the dead-letter queue |
| `serve --log-to-dynamodb`, `ask --log-to-dynamodb` | the structured log is also written to DynamoDB (a failure there never fails a request) |
| `--key-from-secrets-manager` | provider mode reads its key from Secrets Manager |
| `aws check` | every Terraform resource exists, queue depths (operator command: needs `Describe*`/`GetQueueAttributes` rights the runtime role does not have) |

The code refuses to run unless `AWS_ENDPOINT_URL` is a loopback address. Resource names are derived from the
same prefix as the Terraform; a test checks that the two agree.

```
scripts/install-tools.sh all     # Terraform + Floci, no sudo: sha256 checked, HashiCorp GPG key pinned, Floci Sigstore identity checked
scripts/floci.sh up              # emulator on 127.0.0.1:4566, memory storage, EC2 service off
scripts/infra-test.sh            # fmt, validate, plan, apply, second plan must be empty   (--destroy to tear down)
AWS_ENDPOINT_URL=http://127.0.0.1:4566 uv run pytest -m integration
```

Tests: `tests/test_aws.py` (moto, in process, part of the default run) and `tests/integration/` (against Floci
after `terraform apply`, excluded by default). The CI job `infra` runs the same sequence on GitHub Actions
(written, **not yet run there**).

### Demo deployment on a small ARM server (`deploy/vm`)

`deploy/vm/{provision,up,down,status,terraform}.sh` run the emulator, PostgreSQL with pgvector (PostgreSQL 18
from conda-forge, installed in user space, unix socket only) and the API in lexical-only mode as plain user
processes: `nice 15`, first choice of the OOM killer, loopback only, nothing starts at boot, no root, no
Docker. `sync.sh` copies the sources, the data and the checksum-verified emulator binary. That machine's SSH
daemon refuses port forwarding, so Terraform is installed on the machine itself (`terraform.sh`) and applied
to the emulator running next to it, rather than through a tunnel.

Measured on 2026-12-07 (aarch64, 4 cores shared with another workload, so timings are indicative only):

| Check | Result |
|---|---|
| default test suite (moto in process, embedded Postgres) | 132 passed, 1 skipped (needs the optional LLM SDK), 18 s, 2026-12-07 after the review |
| `scripts/infra-test.sh` on the development machine | 15 resources created, second plan empty, 15 destroyed |
| `terraform.sh` on the ARM machine (emulator linux-arm64) | 15 resources created, second plan empty; whole script 2 min 4 s |
| integration tests (`-m integration`), development machine | 5 passed, 7 s |
| integration tests, ARM machine | 5 passed, 2.8 s |
| index load on the ARM machine | 14 389 passages in 13 s |
| API on the ARM machine | `/healthz` ok, lexical `/search` ok and logged to DynamoDB, vector/hybrid and `/ask` answer 503 as designed |
| resident memory (emulator / PostgreSQL / API) | 333 MB / 26 MB / 87 MB |

The CI job has not run on GitHub, and no Docker image was built or run anywhere.

### What the infrastructure does not show

- No real AWS: Floci is a third-party emulator (MIT, young, no support). Terraform passing against it does not
  prove it would apply on AWS (quotas, eventual consistency, provider-version behaviour differ).
- IAM is **not enforced** by the emulator, so the least-privilege policy is written but unverified: no
  request was ever denied by it. A test only checks that every runtime boto3 call of `aws.py` is granted
  and nothing else is. There is no VPC, load balancer, NAT, ECS or RDS; PostgreSQL is outside the
  emulator, and the API is an ordinary process.
- CloudWatch Logs: the log group is created but the code does not write to it.
- The secret holds a placeholder; no real key has ever been stored or used.
- The queue is at-least-once; the embedding handler is idempotent for a deterministic embedder, and the
  integration tests use the hash embedder, not the real model.
- The ARM deployment serves lexical search only (no embedding model there), is a demo, is not monitored, and
  was stopped after the checks above.

## Corpus numbers (measured with the pinned lock, 2026-12-07)

| | Code du travail | Syntec | Total |
|---|---|---|---|
| in-force articles kept | 11 482 | 1 091 | 12 573 |
| passages (max 400 tokens) | 12 520 | 1 869 | 14 389 |

16 Syntec articles in force have an empty text and are dropped. 854 articles are split into
several passages. Token counts use a character-based estimate (about 4 characters per token),
not the embedding model's tokenizer; median passage 118, p99 394.

## What this does not show

- No real LLM has been run. The stub's numbers measure the pipeline, not answer quality. How often a real
  model refuses wrongly, cites wrongly or follows an injected instruction is unmeasured.
- The citation checker checks provenance (ids and quotes come from the retrieved passages), not that a
  quote supports the claim. A hostile passage that is itself retrieved can be quoted validly; the
  injection tests cover forged markup and a model that cites something never retrieved, not model robustness.
- The evidence threshold was read off the same 10 dev questions it separates.

- Nothing publishable about retrieval quality yet: the dev set has 8 answerable questions, written by the
  tooling author, so the figures above carry no statistical weight. Latency was measured on a shared,
  loaded 8-core CPU machine with the model loaded in-process; it is not a benchmark.
- Article numbers in a question ("L. 3121-27") are not handled specially: the one dev question that
  relies on one failed in every mode.
- **Author bias.** The 60 questions are written by one person who has read the corpus and knows the
  vocabulary of the articles: questions tend to echo article wording, which flatters lexical search, and
  the choice of "hard" cases (paraphrase, article number, coefficient) is subjective. One author, no
  second annotator, no agreement measure. Expected article ids are judged by the same person.
- **Possible contamination.** MTEB-French contains a public Syntec retrieval set (100 questions over 90
  articles of the same agreement, published in 2024). Embedding models trained after that date may have
  seen it; whether the e5 model used here did is not verified. None of those questions are used here, but
  the agreement's text itself is public and likely in many pre-training corpora, so a good vector score
  is not proof of generalisation.
- **Statistics.** Three pairwise comparisons on four metrics are reported with no multiple-comparison
  correction; with 60 questions the intervals will be wide. The bootstrap resamples questions only (not
  the choice of index parameters). p95 latency on a few dozen queries is a rough figure.
- **Checker limits.** A quote of at least 10 characters that really appears in a retrieved passage is
  accepted even if it is generic and does not support the claim; the checker also does not read what the
  answer says about a cited article. Article numbers written in the answer must appear in retrieved text.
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
