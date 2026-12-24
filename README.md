# ragbench

[![ci](https://github.com/camilbenameur/ragbench/actions/workflows/ci.yml/badge.svg)](https://github.com/camilbenameur/ragbench/actions/workflows/ci.yml)

<p align="center"><img src="docs/hero.png" alt="ragbench: measured retrieval, checked citations over French labour law"></p>

**Cited question answering over French labour law, with retrieval you can measure.**

- Corpus: the Code du travail and the Syntec collective agreement (Licence Ouverte), fetched from pinned, hash-checked npm packages.
- Retrieval: lexical (PostgreSQL `tsvector`, `french`), BM25 (in SQL over the same lexemes), vector (cosine similarity in pgvector, `multilingual-e5-small`), either lexical ranking fused with vector (reciprocal rank fusion), and an optional cross-encoder reranker. Model weights are pinned to a Hugging Face revision.
- Measured: recall@k, MRR and latency per mode with a paired bootstrap; citation validity and abstention for answers.
- Infrastructure: a FastAPI service and Terraform for AWS, tested against a local AWS emulator.

## Results

The retrieval figures and the recorded answers below date from 2026-12-07. The code has changed since in ways that alter what is retrieved, and they have not been measured again: lexical query words are no longer stemmed twice (`salarié` became `salar`, which matches nothing), the Code du travail is read with its paragraphs, lists and tables, table text is no longer lost or shifted, and articles with a repeal scheduled for later are included (14,657 passages instead of 14,389).

Retrieval on the 60-question test set (45 answerable questions; article level; 95% bootstrap intervals), run with three modes. The current code may not reproduce any of the three rows, and it has not been run on this set:

| Mode | recall@5 | recall@10 | MRR@10 | latency p50 / p95 (ms) |
|---|---|---|---|---|
| lexical | 0.55 [0.41, 0.70] | 0.65 [0.51, 0.78] | 0.44 [0.31, 0.57] | 126 / 598 |
| vector | 0.79 [0.68, 0.90] | 0.85 [0.75, 0.94] | 0.68 [0.56, 0.79] | 331 / 902 |
| hybrid | 0.77 [0.65, 0.88] | 0.86 [0.76, 0.96] | 0.69 [0.57, 0.81] | 493 / 1265 |

Vector and hybrid beat lexical on every metric (paired intervals exclude 0); vector and hybrid cannot be told apart on 45 questions. Lexical search mostly misses paraphrases: it puts an expected article in the top 5 for 6 of the 19 paraphrased questions, against 14 for vector. Hybrid costs about 50% more time than vector for no measurable gain on this set. The latencies are those of the published run: no query was warmed up (the first one took 18 s in lexical mode and 1.4 s in vector mode, and is counted) and the report does not name the machine. Lexical there was meant to be plain `ts_rank` over all query words OR-ed, with no BM25 or length normalisation, and RRF's `k` (60) and the candidate count (100) were not tuned, so "beats lexical" is a statement about that baseline. BM25 and the reranker did not exist yet. Full report: [evals/results/2026-12-07-184014-test.md](evals/results/2026-12-07-184014-test.md).

Answers from gpt-oss-20b (open weights), served through an OpenAI-compatible endpoint, on hybrid retrieval as it was then (old lexical query, old corpus). The evidence gate is set at 0.87 and looks at the closest passage that vector search finds, whatever the retrieval mode: when its cosine similarity to the question is below the threshold, the question is refused without calling the model. That passage is not necessarily one of those shown to the model.

| Measure | Result |
|---|---|
| Answerable, answered with checked citations | 29 of 45 [0.50, 0.77] |
| Answerable, citing an expected article | 25 of 45 [0.41, 0.69] |
| Answerable, refused (5 by the evidence gate, 3 by the model) | 8 of 45 |
| Answerable, withheld by the citation checker | 8 of 45 |
| Unanswerable, correctly refused | 15 of 15 [0.80, 1.00] |

The system never answered a question the corpus cannot answer, at the price of 16 answerable questions without an answer. The run was made with llama.cpp, MXFP4 weights, a 4-core ARM CPU and reasoning effort low; those settings are not recorded in the committed files, which name only the model, so the figures can be replayed but a fresh run would not be identical. Runs recorded from now on store their generation settings with the answers. The figures are those of the answers recorded on 2026-12-07, re-scored on 2026-12-24 with no model call, with a citation checker that now treats all hyphens and dashes as the same character (one quote was wrongly rejected before). Report: [evals/results/2026-12-24-024821-answers-test-gpt-oss-20b.md](evals/results/2026-12-24-024821-answers-test-gpt-oss-20b.md) (first scoring: [2026-12-07](evals/results/2026-12-07-202721-answers-test-gpt-oss-20b.md)); the raw answers replay with `ragbench answer-eval --recorded evals/recorded/test-gpt-oss-20b.jsonl`.

### Example

A real record of the run above (`test-code-L-07`, `evals/recorded/test-gpt-oss-20b.jsonl`): the five hybrid hits were L. 3243-3, D. 3323-16, 7.3 (Syntec), R. 2263-5 and 2 (Syntec), and the evidence score was 0.873.

```
Q: J'ai signé mon bulletin de paie sans rien dire pendant des mois, mais je m'aperçois qu'une
   prime de la convention collective ne m'a jamais été versée. Mon accord tacite sur la fiche
   de paie m'empêche-t-il de la réclamer ?
A: Non, votre acceptation tacite du bulletin de paie ne vous empêche pas de réclamer la prime
   prévue par la convention collective. Selon l'article L. 3243-3 du Code du travail, [...]
   citation: LEGIARTI000019017587 (L. 3243-3) "L'acceptation sans protestation ni réserve d'un
   bulletin de paie par le travailleur ne peut valoir de sa part renonciation au paiement de
   tout ou partie du salaire [...]"   -> the quote is found in that passage: answer kept
```

A question the corpus cannot answer (`test-unans-01`, "Quel est le montant horaire brut du SMIC en vigueur actuellement ?") scored 0.860 and was refused by the gate without calling the model.

## Architecture

![Architecture: fetch, parse and embed feed PostgreSQL with pgvector, tsvector and BM25 tables; retrieve, answer and FastAPI serve from it; an eval harness and Terraform sit alongside](docs/architecture.svg)

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12 (`.python-version` makes uv pick it; the embedded Postgres, `pgserver`, has no wheel for 3.13 or newer), network access for the first run, and about 2 GB of disk (corpus, the 470 MB embedding model, and PyTorch for CPU). The first `-rerank` search downloads the reranker, another 470 MB. The embedded Postgres ships for x86_64 Linux, macOS and x86_64 Windows; on ARM Linux (Docker on Apple Silicon included) it is not installed, so set `DATABASE_URL`. The `embed` extra does not install on an Intel Mac (no PyTorch wheel), and needs macOS 14 or newer on Apple Silicon. Embedding the 14,657 passages on a CPU is the slow step and no timing is recorded here: split it with `--shard i/n`.

```bash
uv sync --extra embed --extra api --extra llm
uv run ragbench fetch                    # ~35 MB, sha512-verified
uv run ragbench parse
uv run ragbench embed                    # CPU; split with --shard i/n, then --merge n
uv run ragbench index                    # embedded Postgres, or set DATABASE_URL (this replaces `passages` and the BM25 tables)
uv run ragbench search "durée légale du travail" --mode hybrid
uv run pytest                            # no corpus or model needed; embedded Postgres, or TEST_DATABASE_URL
```

The embedded Postgres in `data/pgdata` stops when the last command using it exits normally, Ctrl+C included. A command ended by SIGTERM (`kill`) leaves it running.

Answers come from any OpenAI-compatible chat-completions server. Retrieval and generation are separate steps, so they can run on different machines (the example reads the 45 dev questions):

```bash
uv run ragbench retrieve --questions evals/dev.jsonl --mode hybrid --out contexts.jsonl
uv run ragbench answer --contexts contexts.jsonl --out answers.jsonl \
  --provider openai-compat --base-url http://127.0.0.1:8080/v1 --model <model> \
  --extra-body '{"chat_template_kwargs": {"reasoning_effort": "low"}}'
```

`answer` applies the evidence gate and the citation check, then prints how many questions were answered with valid citations, abstained, or failed the check. The key is read from `OPENAI_API_KEY` (change it with `--api-key-env`; local servers need none). Prices default to 0; non-zero prices require `--accept-paid-calls` and `--max-usd`, a hard cap enforced before each call (a call that comes back without token usage, or times out waiting for the reply, counts for its worst case); `--max-usd` or `--accept-paid-calls` without a price is refused. `ragbench ask` and `ragbench serve` take the same options.

The tests rebuild the `passages` table, so they never read `DATABASE_URL`: `TEST_DATABASE_URL` points them at a disposable database (they refuse one that already holds other passages), and without it they use an embedded Postgres.

## Evaluation

A mode is `lexical`, `bm25`, `vector`, `hybrid` (lexical and vector) or `hybrid-bm25`, each also with `-rerank` after its name: the cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` then reorders the best 30 passages and the rest is dropped. `ask` uses `hybrid`; `ragbench serve` loads no reranker, so its `/search` answers 503 to the `-rerank` modes.

`ragbench eval` scores the modes of `--modes` (default `lexical,vector,hybrid`) on a question file: recall@1/5/10, MRR@10, p50/p95 latency, and a paired bootstrap on the differences between modes. `ragbench answer-eval` scores citation validity, correct refusal and false refusal with Wilson intervals; `--recorded` re-scores saved answers with no retrieval and no model.

The test set (`evals/questions.jsonl`) has 45 questions written from articles drawn at random with a fixed seed and 15 questions the corpus cannot answer. How it was built: [evals/README.md](evals/README.md).

## Development comparison

This section is a dated snapshot, not a description of the current system. The run was made on 2026-12-23 at commit `6ec8a91`, on the corpus as the parser built it then (14,389 passages). The parser has changed since (more articles; paragraphs, lists and tables kept), it now builds 14,657 passages, and the run has not been redone on them.

All ten modes were also run on the development set (36 answerable questions), with no constant tuned before or after. This is not a published result, so no score from it is quoted here; the report, stamped "NOT PUBLISHABLE", is [evals/results/2026-12-23-235931-dev.md](evals/results/2026-12-23-235931-dev.md). What it showed, going by 95% paired intervals without correction for multiple comparisons:

- All nine other modes did better than `lexical` (`ts_rank`) on recall@5, and `bm25` did better than it on all four metrics. Part of that does not hold without the eight answerable questions first written to debug the pipeline, a smaller sample too: on the 28 added later, only six of the nine still do on recall@5 (not `vector`, `bm25` or `hybrid-bm25`), and `bm25` only on recall@1 and MRR@10.
- `bm25` and `hybrid-bm25` could not be told apart from `vector` or `hybrid` on recall@5, nor `hybrid-bm25` from `hybrid` on any metric.
- The reranker improved `lexical` on recall@5 and MRR@10. After any of the four other first stages it made no measurable difference on either.
- The reranker is costly on a CPU: `hybrid-rerank` takes tens of CPU seconds a question where `hybrid` takes a few at most. No exact figure is given: informal timings moved a lot with the load of the machine. The latency columns of the report were taken on a loaded machine too and cannot compare modes.

So `hybrid` stays the default and nothing here argues for turning the reranker on. With 36 questions, "cannot be told apart" does not mean "equal".

## Infrastructure

`infra/terraform` defines 15 AWS resources: nine main objects (two S3 buckets, an SQS queue with a dead-letter queue, a DynamoDB table, a Secrets Manager secret, an IAM role and policy, and a CloudWatch log group) and six that configure them (bucket versioning, two public-access blocks, the dead-letter redrive policy, the secret's version and the policy attachment). `ragbench aws ...` uses them (snapshots, embedding workers, request log) except the log group, which is provisioned but never written to. Everything is tested against the Floci emulator; the Terraform provider and the Python code both refuse non-loopback endpoints. `Dockerfile` and `docker-compose.yml` have not been built or run (their headers say so); only their structure is tested. `deploy/vm/` holds the scripts of the author's own ARM demo VM, not a supported install path.

The commands below are for Linux. `install-tools.sh` puts Terraform in `~/.local/bin`, which must be on `PATH`, and replaces a `terraform` of another version there; set `BIN_DIR` to install it elsewhere, and put that directory first on `PATH`.

```bash
scripts/install-tools.sh all && scripts/floci.sh up && scripts/infra-test.sh   # fmt, validate, apply, empty second plan
AWS_ENDPOINT_URL=http://127.0.0.1:4566 uv run pytest -m integration
```

## Limits

- The evidence gate's threshold (`--min-evidence`, 0.87) was read off the first 10 dev questions and is not calibrated. One of them (`dev010`) asks the same thing as one of the 15 unanswerable test questions (`test-unans-08`), so that correct refusal is not independent of the gate.
- Passages are sized with an estimate of 4 characters per token. Some, mostly tables, are longer than the 512 tokens the embedding model reads: their end is missing from the vector (lexical search still indexes it). `ragbench embed` reports how many.
- The citation checker verifies provenance (ids and quotes come from the retrieved passages), not that a quote supports the claim.
- The test questions were drafted by an LLM from the target article, not written by users or lawyers; the review steps are described in [evals/README.md](evals/README.md) but are not reproducible from this repository. Extra expected articles on 8 Syntec questions may have been found with the lexical search that is being scored.
- Answers come from one open-weight model in one run; a larger or hosted model was not tried.
- BM25, `hybrid-bm25` and the reranker have not been run on the test set.
- On the embedded PostgreSQL 16.2, the HNSW index is built but the vector query does not use it, because it breaks ties by passage id: `EXPLAIN` shows a sequential scan, so vector search is exact there. On PostgreSQL 17.12 (CI and `docker-compose.yml` use version 17) the planner does use the index and sorts the ties afterwards, so the search is approximate there.
- The retrieval baselines are simple (see above), the published report's 12 paired intervals are reported without correction for multiple comparisons, and the corpus includes the Syntec agreement, which public retrieval benchmarks may also use: overlap with the embedding model's training data was not checked.
- Terraform has never been applied to real AWS, and the emulator does not enforce IAM. This is not legal advice.

## License

Code: MIT. Corpus: information published by the DILA on Legifrance (LEGI and KALI open-data bases) under the Licence Ouverte / Open Licence (Etalab), obtained through the SocialGouv `legi-data` and `kali-data` npm packages. Pinned versions and hashes are in `corpus.lock.json`.
