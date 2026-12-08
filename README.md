# ragbench

[![ci](https://github.com/camilbenameur/ragbench/actions/workflows/ci.yml/badge.svg)](https://github.com/camilbenameur/ragbench/actions/workflows/ci.yml)

<p align="center"><img src="docs/hero.png" alt="ragbench: measured retrieval, checked citations over French labour law"></p>

**Cited question answering over French labour law, with retrieval you can measure.**

- Corpus: the Code du travail and the Syntec collective agreement (Licence Ouverte), fetched from pinned, hash-checked npm packages.
- Retrieval: lexical (PostgreSQL `tsvector`, `french`), vector (pgvector HNSW, `multilingual-e5-small`) and hybrid (reciprocal rank fusion).
- Measured: recall@k, MRR and latency per mode with a paired bootstrap; citation validity and abstention for answers.
- Infrastructure: a FastAPI service and Terraform for AWS, tested against a local AWS emulator.

## Results

Retrieval on the 60-question test set (45 answerable questions; article level; 95% bootstrap intervals):

| Mode | recall@5 | recall@10 | MRR@10 |
|---|---|---|---|
| lexical | 0.55 [0.41, 0.70] | 0.65 [0.51, 0.78] | 0.44 [0.31, 0.57] |
| vector | 0.79 [0.68, 0.90] | 0.85 [0.75, 0.94] | 0.68 [0.56, 0.79] |
| hybrid | 0.77 [0.65, 0.88] | 0.86 [0.76, 0.96] | 0.69 [0.57, 0.81] |

Vector and hybrid beat lexical on every metric (paired intervals exclude 0); vector and hybrid cannot be told apart on 45 questions. Lexical search mostly misses paraphrases: it puts an expected article in the top 5 for 6 of the 19 paraphrased questions, against 14 for vector. Full report: [evals/results/2026-12-07-184014-test.md](evals/results/2026-12-07-184014-test.md).

Answers from gpt-oss-20b (open weights, MXFP4, llama.cpp on a 4-core ARM CPU, reasoning effort low), on hybrid retrieval with the evidence gate at 0.87:

| Measure | Result |
|---|---|
| Answerable, answered with checked citations | 28 of 45 [0.48, 0.75] |
| Answerable, citing an expected article | 24 of 45 [0.39, 0.67] |
| Answerable, refused (5 by the evidence gate, 3 by the model) | 8 of 45 |
| Answerable, withheld by the citation checker | 9 of 45 |
| Unanswerable, correctly refused | 15 of 15 [0.80, 1.00] |

The system never answered a question the corpus cannot answer, at the price of 17 answerable questions without an answer. Report: [evals/results/2026-12-07-202721-answers-test-gpt-oss-20b.md](evals/results/2026-12-07-202721-answers-test-gpt-oss-20b.md); the raw answers replay with `ragbench answer-eval --recorded evals/recorded/test-gpt-oss-20b.jsonl`.

## Architecture

![Architecture: fetch, parse and embed feed PostgreSQL with pgvector and tsvector indexes; retrieve, answer and FastAPI serve from it; an eval harness and Terraform sit alongside](docs/architecture.svg)

## Quickstart

```bash
uv sync --extra embed --extra api --extra llm
uv run ragbench fetch                    # ~35 MB, sha512-verified
uv run ragbench parse
uv run ragbench embed --shard 1/1 && uv run ragbench embed --merge 1   # CPU; shard with --shard i/n to split
uv run ragbench index                    # embedded Postgres, or set DATABASE_URL
uv run ragbench search "durée légale du travail" --mode hybrid
uv run pytest                            # no corpus or model needed; embedded Postgres, or TEST_DATABASE_URL
```

Answers come from any OpenAI-compatible chat-completions server. Retrieval and generation are separate steps, so they can run on different machines:

```bash
uv run ragbench retrieve --questions evals/dev.jsonl --mode hybrid --out contexts.jsonl
uv run ragbench answer --contexts contexts.jsonl --out answers.jsonl \
  --provider openai-compat --base-url http://127.0.0.1:8080/v1 --model <model> \
  --extra-body '{"chat_template_kwargs": {"reasoning_effort": "low"}}'
```

`answer` applies the evidence gate and the citation check, then prints how many questions were answered with valid citations, abstained, or failed the check. The key is read from `OPENAI_API_KEY` (change it with `--api-key-env`; local servers need none). Prices default to 0; non-zero prices require `--accept-paid-calls` and `--max-usd`, a hard cap enforced before each call. `ragbench ask` and `ragbench serve` take the same options.

The tests rebuild the `passages` table, so they never read `DATABASE_URL`: `TEST_DATABASE_URL` points them at a disposable database (they refuse one that already holds other passages), and without it they use an embedded Postgres.

## Evaluation

`ragbench eval` scores the three modes on a question file: recall@1/5/10, MRR@10, p50/p95 latency, and a paired bootstrap on the differences between modes. `ragbench answer-eval` scores citation validity, correct refusal and false refusal with Wilson intervals; `--recorded` re-scores saved answers with no retrieval and no model.

The test set (`evals/questions.jsonl`) has 45 questions written from articles drawn at random with a fixed seed and 15 questions the corpus cannot answer. How it was built: [evals/README.md](evals/README.md).

## Infrastructure

`infra/terraform` defines 15 AWS resources: two S3 buckets, an SQS queue with a dead-letter queue, a DynamoDB table, a Secrets Manager secret, an IAM role and policy, and a CloudWatch log group. `ragbench aws ...` uses them (snapshots, embedding workers, request log). Everything is tested against the Floci emulator; the Terraform provider and the Python code both refuse non-loopback endpoints.

```bash
scripts/install-tools.sh all && scripts/floci.sh up && scripts/infra-test.sh   # fmt, validate, apply, empty second plan
AWS_ENDPOINT_URL=http://127.0.0.1:4566 uv run pytest -m integration
```

## Limits

- The evidence threshold (`--min-evidence`, 0.87) was read off the 10 dev questions and is not calibrated.
- The citation checker verifies provenance (ids and quotes come from the retrieved passages), not that a quote supports the claim.
- The test questions were drafted by an LLM from the target article and checked against the text, not written by users or lawyers.
- Answers come from one open-weight model in one run; a larger or hosted model was not tried.
- Terraform has never been applied to real AWS, and the emulator does not enforce IAM. This is not legal advice.

## License

Code: MIT. Corpus: information published by the DILA on Legifrance (LEGI and KALI open-data bases) under the Licence Ouverte / Open Licence (Etalab), obtained through the SocialGouv `legi-data` and `kali-data` npm packages. Pinned versions and hashes are in `corpus.lock.json`.
