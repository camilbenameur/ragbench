# ragbench

[![ci](https://github.com/camilbenameur/ragbench/actions/workflows/ci.yml/badge.svg)](https://github.com/camilbenameur/ragbench/actions/workflows/ci.yml)

<p align="center"><img src="docs/hero.png" alt="ragbench: measured retrieval, checked citations over French labour law"></p>

**Cited question answering over French labour law, with retrieval you can measure.**

- Corpus: the Code du travail and the Syntec collective agreement (Licence Ouverte), fetched from pinned, hash-checked npm packages.
- Retrieval: lexical (PostgreSQL `tsvector`, `french`), vector (pgvector HNSW, `multilingual-e5-small`) and hybrid (reciprocal rank fusion).
- Measured: recall@k, MRR and latency per mode with a paired bootstrap; citation validity and abstention for answers.
- Infrastructure: a FastAPI service and Terraform for AWS, tested against a local AWS emulator.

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
uv run pytest                            # no corpus or model needed
```

Answers come from any OpenAI-compatible chat-completions server. Retrieval and generation are separate steps, so they can run on different machines:

```bash
uv run ragbench retrieve --questions evals/dev.jsonl --mode hybrid --out contexts.jsonl
uv run ragbench answer --contexts contexts.jsonl --out answers.jsonl \
  --provider openai-compat --base-url http://127.0.0.1:8080/v1 --model <model> \
  --extra-body '{"chat_template_kwargs": {"reasoning_effort": "low"}}'
```

`answer` applies the evidence gate and the citation check, then prints how many questions were answered with valid citations, abstained, or failed the check. The key is read from `OPENAI_API_KEY` (change it with `--api-key-env`; local servers need none). Prices default to 0; non-zero prices require `--accept-paid-calls` and `--max-usd`, a hard cap enforced before each call. `ragbench ask` and `ragbench serve` take the same options.

## Evaluation

`ragbench eval` scores the three modes on a question file: recall@1/5/10, MRR@10, p50/p95 latency, and a paired bootstrap on the differences between modes. `ragbench answer-eval` scores citation validity, correct refusal and false refusal with Wilson intervals; `--recorded` re-scores saved answers with no retrieval and no model.

The 60-question hand-written test set is in progress. Only a 10-question dev set exists today (`evals/dev.jsonl`), used to debug the pipeline; reports that include it are stamped not publishable, and no retrieval figures are claimed here. Format and rules: [evals/README.md](evals/README.md).

## Infrastructure

`infra/terraform` defines 15 AWS resources: two S3 buckets, an SQS queue with a dead-letter queue, a DynamoDB table, a Secrets Manager secret, an IAM role and policy, and a CloudWatch log group. `ragbench aws ...` uses them (snapshots, embedding workers, request log). Everything is tested against the Floci emulator; the Terraform provider and the Python code both refuse non-loopback endpoints.

```bash
scripts/install-tools.sh all && scripts/floci.sh up && scripts/infra-test.sh   # fmt, validate, apply, empty second plan
AWS_ENDPOINT_URL=http://127.0.0.1:4566 uv run pytest -m integration
```

## Limits

- The evidence threshold (`--min-evidence`, 0.87) was read off the 10 dev questions and is not calibrated.
- The citation checker verifies provenance (ids and quotes come from the retrieved passages), not that a quote supports the claim.
- Answer quality with a real model has not been measured yet.
- Terraform has never been applied to real AWS, and the emulator does not enforce IAM. This is not legal advice.

## License

Code: MIT. Corpus: information published by the DILA on Legifrance (LEGI and KALI open-data bases) under the Licence Ouverte / Open Licence (Etalab), obtained through the SocialGouv `legi-data` and `kali-data` npm packages. Pinned versions and hashes are in `corpus.lock.json`.
