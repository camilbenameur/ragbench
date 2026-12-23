"""AWS-shaped storage and messaging, meant to run against a local emulator.

This module talks to S3, SQS, DynamoDB and Secrets Manager through boto3. It is written for the
Terraform in `infra/terraform` applied to a local emulator (Floci). It refuses to run unless
`AWS_ENDPOINT_URL` points at a loopback address, so it cannot reach a real AWS account by accident;
that guard is a design choice of this prototype, not a feature of AWS.

Resource names follow the Terraform locals: `ragbench-<env>-corpus`, `-reports`, `-ingest`,
`-ingest-dlq`, `-requests` and the secret `ragbench-<env>/llm-api-key`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlparse

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
SNAPSHOT_FILES = {
    "passages.jsonl": ("processed", "passages.jsonl"),
    "articles.jsonl": ("processed", "articles.jsonl"),
    "stats.json": ("processed", "stats.json"),
}
SNAPSHOT_PREFIX_RE = re.compile(r"snapshots/[0-9a-f]{12}")  # what `snapshot_prefix` produces
TASK_VERSION = 1


class AwsConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class AwsConfig:
    endpoint: str
    region: str
    env: str
    corpus_bucket: str
    reports_bucket: str
    queue_name: str
    dlq_name: str
    table: str
    secret_name: str

    @classmethod
    def from_env(cls, environ: dict | None = None) -> AwsConfig:
        e = os.environ if environ is None else environ
        endpoint = e.get("AWS_ENDPOINT_URL", "").strip()
        if not endpoint:
            raise AwsConfigError(
                "AWS_ENDPOINT_URL is not set. This prototype only talks to a local emulator, e.g. "
                "AWS_ENDPOINT_URL=http://127.0.0.1:4566 (see scripts/floci.sh)."
            )
        host = urlparse(endpoint).hostname
        if host not in LOOPBACK_HOSTS:
            raise AwsConfigError(
                f"AWS_ENDPOINT_URL host {host!r} is not a loopback address; refusing to run. "
                "Use an SSH tunnel to reach an emulator on another machine."
            )
        env = e.get("RAGBENCH_ENV", "local")
        prefix = f"ragbench-{env}"
        return cls(
            endpoint=endpoint,
            region=e.get("AWS_DEFAULT_REGION") or e.get("AWS_REGION") or "eu-west-3",
            env=env,
            corpus_bucket=e.get("RAGBENCH_CORPUS_BUCKET", f"{prefix}-corpus"),
            reports_bucket=e.get("RAGBENCH_REPORTS_BUCKET", f"{prefix}-reports"),
            queue_name=e.get("RAGBENCH_QUEUE", f"{prefix}-ingest"),
            dlq_name=e.get("RAGBENCH_DLQ", f"{prefix}-ingest-dlq"),
            table=e.get("RAGBENCH_TABLE", f"{prefix}-requests"),
            secret_name=e.get("RAGBENCH_SECRET", f"{prefix}/llm-api-key"),
        )


def client(cfg: AwsConfig, service: str, **overrides):
    """A boto3 client for the emulator; `overrides` replaces the default botocore settings."""
    import boto3
    from botocore.config import Config

    # The emulator ignores credentials; fixed fake ones keep a real profile from being picked up.
    return boto3.client(
        service,
        endpoint_url=cfg.endpoint,
        region_name=cfg.region,
        aws_access_key_id="test",
        aws_secret_access_key="test",
        config=Config(
            **{
                "retries": {"max_attempts": 3, "mode": "standard"},
                "connect_timeout": 5,
                "read_timeout": 30,
                "s3": {"addressing_style": "path"},
                "proxies": {},  # loopback endpoint: HTTP_PROXY must not receive these requests
                **overrides,
            }
        ),
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------------------------ S3


def _head_sha(s3, bucket: str, key: str) -> str | None:
    from botocore.exceptions import ClientError

    try:
        meta = s3.head_object(Bucket=bucket, Key=key).get("Metadata", {})
    except ClientError as e:
        if e.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    return meta.get("sha256")


def put_file(s3, bucket: str, key: str, path: Path, content_type: str | None = None) -> bool:
    """Upload `path` unless the object already holds the same bytes. Returns True if uploaded."""
    digest = sha256_file(path)
    if _head_sha(s3, bucket, key) == digest:
        return False
    extra = {"ContentType": content_type} if content_type else {}
    s3.put_object(
        Bucket=bucket, Key=key, Body=Path(path).read_bytes(), Metadata={"sha256": digest}, **extra
    )
    return True


def snapshot_prefix(passages_path: Path) -> str:
    return f"snapshots/{sha256_file(passages_path)[:12]}"


def push_snapshot(cfg: AwsConfig, data_dir: Path, lock_path: Path, s3=None) -> dict:
    """Upload the processed corpus (passages, articles, stats) and the lock file, plus a manifest.

    The prefix is derived from the hash of `passages.jsonl`, so the same corpus always lands in
    the same place and a re-run uploads nothing.
    """
    s3 = s3 or client(cfg, "s3")
    data_dir = Path(data_dir)
    files = {name: data_dir.joinpath(*parts) for name, parts in SNAPSHOT_FILES.items()}
    files["corpus.lock.json"] = Path(lock_path)
    for p in files.values():
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run `ragbench fetch` and `ragbench parse`")
    prefix = snapshot_prefix(files["passages.jsonl"])
    manifest = {
        "prefix": prefix,
        "files": {
            n: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for n, p in files.items()
        },
    }
    uploaded = []
    for name, p in files.items():
        if put_file(s3, cfg.corpus_bucket, f"{prefix}/{name}", p):
            uploaded.append(name)
    body = json.dumps(manifest, indent=2, sort_keys=True).encode()
    s3.put_object(
        Bucket=cfg.corpus_bucket,
        Key=f"{prefix}/manifest.json",
        Body=body,
        ContentType="application/json",
        Metadata={"sha256": sha256_bytes(body)},
    )
    manifest["uploaded"] = uploaded
    return manifest


def pull_snapshot(cfg: AwsConfig, prefix: str, dest: Path, names=None, s3=None) -> dict:
    """Download a snapshot into `dest` and check every file against the manifest hashes."""
    s3 = s3 or client(cfg, "s3")
    prefix = prefix.strip("/")
    if not SNAPSHOT_PREFIX_RE.fullmatch(prefix):
        raise ValueError(f"{prefix!r} is not a snapshot prefix (snapshots/<12 hex digits>)")
    manifest = json.loads(
        s3.get_object(Bucket=cfg.corpus_bucket, Key=f"{prefix}/manifest.json")["Body"].read()
    )
    # The names become paths under `dest`, so only the ones `push_snapshot` writes are accepted.
    unknown = sorted(set(manifest["files"]) - {*SNAPSHOT_FILES, "corpus.lock.json"})
    if unknown:
        raise ValueError(f"{prefix}/manifest.json names unexpected files: {unknown}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, info in manifest["files"].items():
        if names and name not in names:
            continue
        data = s3.get_object(Bucket=cfg.corpus_bucket, Key=f"{prefix}/{name}")["Body"].read()
        if sha256_bytes(data) != info["sha256"]:
            raise ValueError(f"{prefix}/{name} does not match the manifest hash")
        (dest / name).write_bytes(data)
    return manifest


def push_report(cfg: AwsConfig, path: Path, s3=None, today: str | None = None) -> str:
    """Upload an evaluation report under reports/<date>/<name>. Returns the key."""
    s3 = s3 or client(cfg, "s3")
    path = Path(path)
    day = today or datetime.now(UTC).strftime("%Y-%m-%d")
    key = f"reports/{day}/{path.name}"
    ctype = {".json": "application/json", ".md": "text/markdown"}.get(path.suffix)
    put_file(s3, cfg.reports_bucket, key, path, ctype)
    return key


# ------------------------------------------------------------------------------------ SQS


def queue_url(cfg: AwsConfig, name: str | None = None, sqs=None) -> str:
    sqs = sqs or client(cfg, "sqs")
    return sqs.get_queue_url(QueueName=name or cfg.queue_name)["QueueUrl"]


def embed_task(prefix: str, shard: int, n_shards: int, embedder: str) -> dict:
    return {
        "v": TASK_VERSION,
        "task": "embed_shard",
        "snapshot": prefix,
        "shard": shard,
        "of": n_shards,
        "embedder": embedder,
    }


def enqueue(cfg: AwsConfig, tasks: list[dict], sqs=None) -> int:
    sqs = sqs or client(cfg, "sqs")
    url = queue_url(cfg, sqs=sqs)
    for i in range(0, len(tasks), 10):
        batch = tasks[i : i + 10]
        r = sqs.send_message_batch(
            QueueUrl=url,
            Entries=[{"Id": str(j), "MessageBody": json.dumps(t)} for j, t in enumerate(batch)],
        )
        if r.get("Failed"):
            raise RuntimeError(f"SQS refused {len(r['Failed'])} task(s): {r['Failed']}")
    return len(tasks)


def queue_depths(cfg: AwsConfig, sqs=None) -> dict:
    sqs = sqs or client(cfg, "sqs")
    out = {}
    for label, name in (("queue", cfg.queue_name), ("dlq", cfg.dlq_name)):
        a = sqs.get_queue_attributes(
            QueueUrl=queue_url(cfg, name, sqs),
            AttributeNames=[
                "ApproximateNumberOfMessages",
                "ApproximateNumberOfMessagesNotVisible",
            ],
        )["Attributes"]
        out[label] = {
            "visible": int(a["ApproximateNumberOfMessages"]),
            "in_flight": int(a["ApproximateNumberOfMessagesNotVisible"]),
        }
    return out


def parse_task(body: str) -> dict:
    try:
        task = json.loads(body)
    except json.JSONDecodeError as e:
        raise ValueError(f"task is not JSON: {e}") from e
    if not isinstance(task, dict) or task.get("v") != TASK_VERSION or "task" not in task:
        raise ValueError("task has no known version or no task name")
    return task


@contextmanager
def _kept_invisible(sqs, url: str, receipt: str, visibility_s: int, log):
    """Keep extending the message's visibility while the block runs, so it is not delivered twice.

    The thread is joined on exit: a late extension cannot override what the caller does next.
    """
    done = threading.Event()

    def beat() -> None:
        while True:
            try:
                sqs.change_message_visibility(
                    QueueUrl=url, ReceiptHandle=receipt, VisibilityTimeout=visibility_s
                )
            except Exception as e:  # the task goes on; at worst it is delivered again
                log(f"could not extend a running task's visibility: {type(e).__name__}: {e}")
            if done.wait(visibility_s / 3):
                return

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def run_worker(
    cfg: AwsConfig,
    handler: Callable[[dict], None],
    *,
    stop_when_empty: bool = True,
    max_tasks: int | None = None,
    retry_delay_s: int = 30,
    wait_s: int = 2,
    visibility_s: int = 300,
    sqs=None,
    log=lambda msg: print(msg, file=sys.stderr),
) -> dict:
    """Consume ingestion tasks. A task is deleted only after its handler returned.

    While the handler runs, the message stays invisible: its visibility is set to `visibility_s`
    again every third of that time. A refused delete or visibility change is logged, not fatal.
    On failure the message is left on the queue with a short visibility delay, so SQS redelivers
    it; after the queue's maxReceiveCount deliveries SQS moves it to the dead-letter queue (the
    redrive policy lives in the Terraform, not here). Handlers must be idempotent: SQS standard
    queues deliver at least once.
    """
    sqs = sqs or client(cfg, "sqs")
    url = queue_url(cfg, sqs=sqs)
    stats = {"done": 0, "failed": 0}
    while max_tasks is None or stats["done"] + stats["failed"] < max_tasks:
        r = sqs.receive_message(
            QueueUrl=url,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=wait_s,
            AttributeNames=["ApproximateReceiveCount"],
        )
        msgs = r.get("Messages", [])
        if not msgs:
            if stop_when_empty:
                break
            continue
        m = msgs[0]
        t0 = time.perf_counter()
        receipt = m["ReceiptHandle"]
        try:
            task = parse_task(m["Body"])
            with _kept_invisible(sqs, url, receipt, visibility_s, log):
                handler(task)
        except Exception as e:  # a bad task must not stop the worker
            stats["failed"] += 1
            n = m.get("Attributes", {}).get("ApproximateReceiveCount", "?")
            log(f"task failed (delivery {n}): {type(e).__name__}: {e}")
            try:
                sqs.change_message_visibility(
                    QueueUrl=url, ReceiptHandle=receipt, VisibilityTimeout=retry_delay_s
                )
            except Exception as refused:
                log(f"could not shorten the retry delay: {type(refused).__name__}: {refused}")
            continue
        stats["done"] += 1
        log(f"task done in {time.perf_counter() - t0:.2f}s: {task}")
        try:
            sqs.delete_message(QueueUrl=url, ReceiptHandle=receipt)
        except Exception as e:
            log(f"done but not deleted, it will be delivered again: {type(e).__name__}: {e}")
    return stats


def make_embed_handler(cfg: AwsConfig, workdir: Path, embedders: dict, s3=None):
    """Handler for `embed_shard` tasks: pull the passages, embed one shard, push it to S3.

    `embedders` maps a name found in the task to a zero-argument factory. Re-running a task
    overwrites the same object with the same bytes (for a deterministic embedder).
    """
    from . import embed as embed_mod

    s3 = s3 or client(cfg, "s3")
    loaded: dict = {}

    def handle(task: dict) -> None:
        if task["task"] != "embed_shard":
            raise ValueError(f"unknown task {task['task']!r}")
        name = task.get("embedder")
        if name not in embedders:
            raise ValueError(f"unknown embedder {name!r}; known: {sorted(embedders)}")
        prefix = task["snapshot"]
        shard, n = int(task["shard"]), int(task["of"])
        local = Path(workdir) / prefix.replace("/", "_")
        pull_snapshot(cfg, prefix, local, names={"passages.jsonl"}, s3=s3)
        if name not in loaded:
            loaded[name] = embedders[name]()
        out = embed_mod.embed_shard(
            local / "passages.jsonl", local / "emb" / name, shard, n, loaded[name]
        )
        types = {".npy": "application/octet-stream", ".json": "application/json"}
        for f in (out, out.with_suffix(".json")):  # the merge needs the sidecar
            key = f"{prefix}/embeddings/{name}/{f.name}"
            put_file(s3, cfg.corpus_bucket, key, f, types[f.suffix])

    return handle


# ------------------------------------------------------------------------------------ DynamoDB


def to_dynamo(value):
    """JSON-compatible value -> DynamoDB-safe value (floats become Decimal, None is dropped)."""
    if isinstance(value, float):
        return Decimal(repr(value))
    if isinstance(value, dict):
        return {k: to_dynamo(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [to_dynamo(v) for v in value if v is not None]
    return value


class DynamoRequestLog:
    """Mirror of the structured log: one DynamoDB item per request, expiring by TTL.

    A failure to write is reported once on stderr and counted; it never fails the request.
    The client gives up after one short attempt, because the request being logged waits for it.
    """

    def __init__(self, cfg: AwsConfig, ttl_days: int = 7, ddb=None):
        self.table_name = cfg.table
        self.ttl_s = ttl_days * 86400
        self.ddb = ddb or client(
            cfg,
            "dynamodb",
            retries={"total_max_attempts": 1, "mode": "standard"},
            connect_timeout=1,
            read_timeout=2,
        )
        self.failures = 0

    def write(self, record: dict) -> None:
        item = to_dynamo(dict(record))
        item["expires_at"] = int(time.time()) + self.ttl_s
        try:
            from boto3.dynamodb.types import TypeSerializer

            ser = TypeSerializer()
            self.ddb.put_item(
                TableName=self.table_name, Item={k: ser.serialize(v) for k, v in item.items()}
            )
        except Exception as e:
            self.failures += 1
            if self.failures == 1:
                print(f"request log to DynamoDB failed: {type(e).__name__}: {e}", file=sys.stderr)


def get_request(cfg: AwsConfig, request_id: str, ddb=None) -> dict | None:
    from boto3.dynamodb.types import TypeDeserializer

    ddb = ddb or client(cfg, "dynamodb")
    r = ddb.get_item(TableName=cfg.table, Key={"request_id": {"S": request_id}})
    if "Item" not in r:
        return None
    de = TypeDeserializer()
    return {k: de.deserialize(v) for k, v in r["Item"].items()}


# ------------------------------------------------------------------------------------ Secrets


def get_llm_key(cfg: AwsConfig, sm=None) -> str:
    """Read the LLM provider key from Secrets Manager. The value is never printed by this module."""
    sm = sm or client(cfg, "secretsmanager")
    value = sm.get_secret_value(SecretId=cfg.secret_name).get("SecretString")
    if not value:
        raise AwsConfigError(f"secret {cfg.secret_name} has no string value")
    return value


# ------------------------------------------------------------------------------------ Status


def check(cfg: AwsConfig, clients: dict | None = None) -> dict:
    """Does each resource the Terraform creates exist? Returns {name: True/False or error}."""
    from botocore.exceptions import ClientError

    out: dict = {"endpoint": cfg.endpoint, "region": cfg.region}

    def probe(label, fn):
        try:
            fn()
            out[label] = True
        except ClientError as e:
            out[label] = e.response["Error"]["Code"]
        except Exception as e:
            out[label] = f"{type(e).__name__}"

    clients = clients or {}
    s3, sqs, ddb, sm = (
        clients.get(s) or client(cfg, s) for s in ("s3", "sqs", "dynamodb", "secretsmanager")
    )
    probe("corpus_bucket", lambda: s3.head_bucket(Bucket=cfg.corpus_bucket))
    probe("reports_bucket", lambda: s3.head_bucket(Bucket=cfg.reports_bucket))
    probe("queue", lambda: queue_url(cfg, sqs=sqs))
    probe("dlq", lambda: queue_url(cfg, cfg.dlq_name, sqs))
    probe("table", lambda: ddb.describe_table(TableName=cfg.table))
    probe("secret", lambda: sm.describe_secret(SecretId=cfg.secret_name))
    out["ok"] = all(v is True for k, v in out.items() if k not in {"endpoint", "region"})
    return out
