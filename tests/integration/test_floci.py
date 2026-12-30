"""Runs against a local emulator after `terraform apply` (see README, "Infrastructure").

    scripts/floci.sh up && scripts/infra-test.sh
    AWS_ENDPOINT_URL=http://127.0.0.1:4566 uv run pytest -m integration tests/integration

Skipped when the emulator does not answer, except when `CI` is set: they fail then. These tests show
that the code and the Terraform agree and that the operations work on Floci; they say nothing about
real AWS.
"""

import json
import os
import uuid

import pytest

pytest.importorskip("boto3")

from ragbench import aws  # noqa: E402
from ragbench.embed import HashEmbedder  # noqa: E402
from ragbench.obslog import StructuredLog  # noqa: E402

pytestmark = pytest.mark.integration


def require_resources(status: dict) -> None:
    """Skip without a usable emulator, but fail when `CI` is set: there the job has just applied
    the Terraform, so a failed check is a defect (same rule as `pgtest.open_test_db`)."""
    if status["ok"]:
        return
    message = f"emulator or Terraform resources not available: {status}"
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture(scope="module")
def cfg():
    os.environ.setdefault("AWS_ENDPOINT_URL", "http://127.0.0.1:4566")
    c = aws.AwsConfig.from_env()
    require_resources(aws.check(c))
    return c


def test_every_terraform_resource_exists(cfg):
    r = aws.check(cfg)
    assert r["ok"], r


def test_snapshot_report_and_embedding_tasks_round_trip(cfg, tmp_path, passages):
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    # a unique snapshot per run, so repeated runs do not see each other's objects
    rows = [dict(p, embed_text=f"{p['embed_text']} {uuid.uuid4().hex}") for p in passages]
    (proc / "passages.jsonl").write_text("\n".join(json.dumps(p) for p in rows) + "\n")
    (proc / "articles.jsonl").write_text("{}\n")
    (proc / "stats.json").write_text("{}\n")
    lock = tmp_path / "corpus.lock.json"
    lock.write_text("{}\n")

    m = aws.push_snapshot(cfg, tmp_path / "data", lock)
    assert aws.push_snapshot(cfg, tmp_path / "data", lock)["uploaded"] == []
    back = tmp_path / "back"
    aws.pull_snapshot(cfg, m["prefix"], back)
    assert (back / "passages.jsonl").read_bytes() == (proc / "passages.jsonl").read_bytes()

    report = tmp_path / "r.md"
    report.write_text("# integration\n")
    key = aws.push_report(cfg, report)
    assert key.startswith("reports/") and key.endswith("/r.md")

    aws.enqueue(cfg, [aws.embed_task(m["prefix"], i, 2, "hash") for i in range(2)])
    handler = aws.make_embed_handler(cfg, tmp_path / "w", {"hash": HashEmbedder})
    stats = aws.run_worker(cfg, handler, wait_s=1, log=lambda _m: None)
    assert stats["failed"] == 0 and stats["done"] >= 2
    s3 = aws.client(cfg, "s3")
    for i in range(2):
        s3.head_object(
            Bucket=cfg.corpus_bucket,
            Key=f"{m['prefix']}/embeddings/hash/shard-{i:03d}-of-002.npy",
        )


def test_a_poison_task_ends_in_the_dead_letter_queue(cfg):
    before = aws.queue_depths(cfg)["dlq"]["visible"]
    aws.enqueue(cfg, [{"v": 1, "task": "poison", "id": uuid.uuid4().hex}])

    def refuse(_task):
        raise RuntimeError("cannot handle")

    # three deliveries, then the next receive moves it (retry delay 0: no waiting)
    for _ in range(3):
        s = aws.run_worker(cfg, refuse, wait_s=1, retry_delay_s=0, max_tasks=1, log=lambda _m: None)
        assert s["failed"] == 1
    aws.run_worker(cfg, refuse, wait_s=1, log=lambda _m: None)
    after = aws.queue_depths(cfg)["dlq"]["visible"]
    assert after == before + 1


def test_request_log_goes_to_dynamodb(cfg, tmp_path):
    sink = StructuredLog(None, mirrors=[aws.DynamoRequestLog(cfg, ttl_days=1)])
    rl = sink.request("ask")
    with rl.step("generate", tokens_in=7, tokens_out=3, cost_usd_est=0.0):
        pass
    rl.set(status="answered", min_evidence=0.87)
    rec = rl.close()
    item = aws.get_request(cfg, rec["request_id"])
    assert item and item["status"] == "answered" and item["tokens_in"] == 7
    assert float(item["min_evidence"]) == pytest.approx(0.87)


def test_the_llm_key_secret_is_readable_and_is_only_a_placeholder(cfg):
    assert aws.get_llm_key(cfg).startswith("placeholder")
