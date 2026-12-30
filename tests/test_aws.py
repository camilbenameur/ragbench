"""Unit tests with moto (in-process mock). They exercise the code paths, not the emulator and not
real AWS; `tests/integration` runs the same operations against Floci after `terraform apply`."""

import hashlib
import io
import json
import socket
import threading
import time
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from ragbench import aws  # noqa: E402
from ragbench.embed import HashEmbedder  # noqa: E402
from ragbench.obslog import StructuredLog  # noqa: E402

REGION = "eu-west-3"
ENV = {"AWS_ENDPOINT_URL": "http://127.0.0.1:4566"}
RESOURCES = ("corpus_bucket", "reports_bucket", "queue", "dlq", "table", "secret")


@pytest.fixture
def cfg():
    return aws.AwsConfig.from_env(ENV)


@pytest.fixture
def cloud(cfg, monkeypatch):
    """Mock AWS with the resources the Terraform creates."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    with moto.mock_aws():
        s3 = boto3.client("s3", region_name=REGION)
        sqs = boto3.client("sqs", region_name=REGION)
        ddb = boto3.client("dynamodb", region_name=REGION)
        sm = boto3.client("secretsmanager", region_name=REGION)
        for b in (cfg.corpus_bucket, cfg.reports_bucket):
            s3.create_bucket(Bucket=b, CreateBucketConfiguration={"LocationConstraint": REGION})
        dlq = sqs.create_queue(QueueName=cfg.dlq_name)["QueueUrl"]
        dlq_arn = sqs.get_queue_attributes(QueueUrl=dlq, AttributeNames=["QueueArn"])["Attributes"][
            "QueueArn"
        ]
        sqs.create_queue(
            QueueName=cfg.queue_name,
            Attributes={
                "VisibilityTimeout": "30",
                "RedrivePolicy": json.dumps({"deadLetterTargetArn": dlq_arn, "maxReceiveCount": 3}),
            },
        )
        ddb.create_table(
            TableName=cfg.table,
            KeySchema=[{"AttributeName": "request_id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "request_id", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        sm.create_secret(Name=cfg.secret_name, SecretString="placeholder-not-a-real-key")
        yield {"s3": s3, "sqs": sqs, "dynamodb": ddb, "secretsmanager": sm}


# ---------------------------------------------------------------- configuration guard


def test_config_requires_an_endpoint():
    with pytest.raises(aws.AwsConfigError, match="AWS_ENDPOINT_URL is not set"):
        aws.AwsConfig.from_env({})


@pytest.mark.parametrize(
    "url", ["https://s3.eu-west-3.amazonaws.com", "http://10.0.0.5:4566", "http://example.com"]
)
def test_config_refuses_non_loopback_endpoints(url):
    with pytest.raises(aws.AwsConfigError, match="not a loopback"):
        aws.AwsConfig.from_env({"AWS_ENDPOINT_URL": url})


def test_config_names_follow_the_terraform_locals():
    c = aws.AwsConfig.from_env({**ENV, "RAGBENCH_ENV": "demo"})
    assert c.corpus_bucket == "ragbench-demo-corpus"
    assert c.queue_name == "ragbench-demo-ingest" and c.dlq_name == "ragbench-demo-ingest-dlq"
    assert c.table == "ragbench-demo-requests" and c.secret_name == "ragbench-demo/llm-api-key"


def test_terraform_and_code_agree_on_names():
    """The names the code derives must be the ones main.tf builds from its own prefix."""
    tf = (Path(__file__).parent.parent / "infra/terraform/main.tf").read_text()
    for suffix in ("-corpus", "-reports", "-ingest-dlq", "-ingest", "-requests"):
        assert f'"${{local.prefix}}{suffix}"' in tf
    assert '"${local.prefix}/llm-api-key"' in tf
    assert 'prefix = "ragbench-${var.env}"' in tf


# ---------------------------------------------------------------- S3


@pytest.fixture
def data_dir(tmp_path, passages):
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    (proc / "passages.jsonl").write_text("\n".join(json.dumps(p) for p in passages) + "\n")
    (proc / "articles.jsonl").write_text('{"article_id": "A1"}\n')
    (proc / "stats.json").write_text("{}\n")
    lock = tmp_path / "corpus.lock.json"
    lock.write_text('{"sources": []}\n')
    return tmp_path / "data", lock


def test_snapshot_round_trip_and_idempotence(cfg, cloud, data_dir, tmp_path):
    data, lock = data_dir
    m1 = aws.push_snapshot(cfg, data, lock, s3=cloud["s3"])
    assert sorted(m1["uploaded"]) == sorted(m1["files"])
    m2 = aws.push_snapshot(cfg, data, lock, s3=cloud["s3"])
    assert m2["uploaded"] == []  # same bytes: nothing sent again
    out = tmp_path / "pulled"
    aws.pull_snapshot(cfg, m1["prefix"], out, s3=cloud["s3"])
    assert (out / "passages.jsonl").read_bytes() == (data / "processed/passages.jsonl").read_bytes()


def test_pull_rejects_a_tampered_object(cfg, cloud, data_dir, tmp_path):
    data, lock = data_dir
    m = aws.push_snapshot(cfg, data, lock, s3=cloud["s3"])
    cloud["s3"].put_object(
        Bucket=cfg.corpus_bucket, Key=f"{m['prefix']}/passages.jsonl", Body=b"tampered"
    )
    with pytest.raises(ValueError, match="does not match the manifest"):
        aws.pull_snapshot(cfg, m["prefix"], tmp_path / "o", s3=cloud["s3"])


def test_push_snapshot_needs_the_processed_files(cfg, cloud, tmp_path):
    with pytest.raises(FileNotFoundError, match="ragbench parse"):
        aws.push_snapshot(cfg, tmp_path, tmp_path / "lock.json", s3=cloud["s3"])


def test_push_report(cfg, cloud, tmp_path):
    f = tmp_path / "20261207-dev.md"
    f.write_text("# report\n")
    key = aws.push_report(cfg, f, s3=cloud["s3"], today="2026-12-07")
    assert key == "reports/2026-12-07/20261207-dev.md"
    got = cloud["s3"].get_object(Bucket=cfg.reports_bucket, Key=key)
    assert got["Body"].read() == b"# report\n" and got["ContentType"] == "text/markdown"


# ---------------------------------------------------------------- SQS worker


def test_embed_tasks_are_consumed_and_shards_land_in_s3(cfg, cloud, data_dir, tmp_path):
    data, lock = data_dir
    m = aws.push_snapshot(cfg, data, lock, s3=cloud["s3"])
    tasks = [aws.embed_task(m["prefix"], i, 2, "hash") for i in range(2)]
    assert aws.enqueue(cfg, tasks, sqs=cloud["sqs"]) == 2
    handler = aws.make_embed_handler(cfg, tmp_path / "w", {"hash": HashEmbedder}, s3=cloud["s3"])
    stats = aws.run_worker(cfg, handler, sqs=cloud["sqs"], wait_s=0, log=lambda _m: None)
    assert stats == {"done": 2, "failed": 0}
    d = aws.queue_depths(cfg, sqs=cloud["sqs"])
    assert d["queue"]["visible"] == 0 and d["dlq"]["visible"] == 0
    rows = 0
    for i in range(2):
        key = f"{m['prefix']}/embeddings/hash/shard-{i:03d}-of-002.npy"
        body = cloud["s3"].get_object(Bucket=cfg.corpus_bucket, Key=key)["Body"].read()
        (tmp_path / f"s{i}.npy").write_bytes(body)
        rows += np.load(tmp_path / f"s{i}.npy").shape[0]
        side = cloud["s3"].get_object(Bucket=cfg.corpus_bucket, Key=key[:-4] + ".json")
        sha = json.loads(side["Body"].read())["passages_sha256"]
        assert sha == hashlib.sha256((data / "processed/passages.jsonl").read_bytes()).hexdigest()
    assert rows == sum(1 for _ in (data / "processed/passages.jsonl").open())


def test_bad_tasks_reach_the_dead_letter_queue_after_max_receives(cfg, cloud, tmp_path):
    sqs = cloud["sqs"]
    url = aws.queue_url(cfg, sqs=sqs)
    sqs.send_message(QueueUrl=url, MessageBody="not json")
    sqs.send_message(
        QueueUrl=url, MessageBody=json.dumps(aws.embed_task("snapshots/none", 0, 1, "nope"))
    )
    handler = aws.make_embed_handler(cfg, tmp_path, {"hash": HashEmbedder}, s3=cloud["s3"])
    logs: list[str] = []
    stats = aws.run_worker(
        cfg, handler, sqs=sqs, wait_s=0, retry_delay_s=0, log=logs.append, max_tasks=6
    )
    assert stats == {"done": 0, "failed": 6}  # 2 tasks x 3 deliveries
    # the redrive happens on the next receive, which finds the queue empty
    assert aws.run_worker(cfg, handler, sqs=sqs, wait_s=0, log=logs.append)["done"] == 0
    d = aws.queue_depths(cfg, sqs=sqs)
    assert d["queue"]["visible"] == 0
    assert d["dlq"]["visible"] == 2
    assert any("not JSON" in line for line in logs)


def test_a_failed_task_is_not_deleted(cfg, cloud):
    sqs = cloud["sqs"]
    url = aws.queue_url(cfg, sqs=sqs)
    sqs.send_message(QueueUrl=url, MessageBody=json.dumps(aws.embed_task("p", 0, 1, "hash")))

    def boom(_task):
        raise RuntimeError("boom")

    stats = aws.run_worker(cfg, boom, sqs=sqs, wait_s=0, retry_delay_s=60, log=lambda _m: None)
    assert stats == {"done": 0, "failed": 1}
    d = aws.queue_depths(cfg, sqs=sqs)
    assert d["queue"]["visible"] + d["queue"]["in_flight"] == 1  # still there, delayed


def test_a_long_task_is_not_delivered_to_a_second_worker(cfg, cloud):
    sqs = cloud["sqs"]
    url = aws.queue_url(cfg, sqs=sqs)
    sqs.set_queue_attributes(QueueUrl=url, Attributes={"VisibilityTimeout": "2"})
    sqs.send_message(QueueUrl=url, MessageBody=json.dumps(aws.embed_task("p", 0, 1, "hash")))
    redelivered = []

    def slow(_task):
        time.sleep(3)  # longer than the visibility timeout
        redelivered.extend(sqs.receive_message(QueueUrl=url).get("Messages", []))

    stats = aws.run_worker(
        cfg, slow, sqs=sqs, wait_s=0, visibility_s=2, max_tasks=1, log=lambda _m: None
    )
    assert redelivered == []
    assert stats == {"done": 1, "failed": 0}


class Stale:
    """An SQS client whose receipt handle has expired: every write on the message is refused."""

    def __init__(self, sqs):
        self.sqs = sqs

    def __getattr__(self, name):
        return getattr(self.sqs, name)

    def _refuse(self, **_kw):
        raise RuntimeError("ReceiptHandleIsInvalid")

    delete_message = change_message_visibility = _refuse


@pytest.mark.parametrize("fails", [False, True])
def test_a_stale_receipt_handle_does_not_stop_the_worker(cfg, cloud, fails):
    sqs = cloud["sqs"]
    url = aws.queue_url(cfg, sqs=sqs)
    for i in range(2):
        sqs.send_message(QueueUrl=url, MessageBody=json.dumps(aws.embed_task("p", i, 2, "hash")))

    def handler(_task):
        if fails:
            raise ValueError("boom")

    logs: list[str] = []
    stats = aws.run_worker(cfg, handler, sqs=Stale(sqs), wait_s=0, max_tasks=2, log=logs.append)
    assert stats == ({"done": 0, "failed": 2} if fails else {"done": 2, "failed": 0})
    assert any("ReceiptHandleIsInvalid" in line for line in logs)


def test_parse_task_requires_version_and_name():
    assert aws.parse_task('{"v": 1, "task": "embed_shard"}')["task"] == "embed_shard"
    for bad in ('{"task": "x"}', "[]", '{"v": 2, "task": "x"}'):
        with pytest.raises(ValueError):
            aws.parse_task(bad)


# ---------------------------------------------------------------- DynamoDB


def test_to_dynamo_converts_floats_and_drops_none():
    out = aws.to_dynamo({"a": 1.5, "b": None, "c": [0.25, None, {"d": 2.0}], "e": "x", "f": 3})
    assert out == {
        "a": Decimal("1.5"),
        "c": [Decimal("0.25"), {"d": Decimal("2.0")}],
        "e": "x",
        "f": 3,
    }


def test_request_log_mirror_writes_and_reads_back(cfg, cloud, tmp_path):
    mirror = aws.DynamoRequestLog(cfg, ttl_days=1, ddb=cloud["dynamodb"])
    sink = StructuredLog(tmp_path / "l.jsonl", mirrors=[mirror])
    rl = sink.request("ask")
    with rl.step("retrieve", mode="hybrid", tokens_in=10):
        pass
    rl.set(question_len=12, status="answered")
    rec = rl.close()
    item = aws.get_request(cfg, rec["request_id"], ddb=cloud["dynamodb"])
    assert item["route"] == "ask" and item["status"] == "answered"
    assert item["steps"][0]["step"] == "retrieve" and item["tokens_in"] == 10
    assert abs(float(item["expires_at"]) - (time.time() + 86400)) < 60  # ttl_days=1, from now
    assert (tmp_path / "l.jsonl").read_text().count("\n") == 1  # the file log still works


def test_a_failing_mirror_never_fails_the_request(capsys):
    class Broken:
        def write(self, _record):
            raise ConnectionError("emulator is down")

    sink = StructuredLog(None, mirrors=[Broken()])
    sink.request("search").close()  # must not raise
    assert "log mirror failed: ConnectionError" in capsys.readouterr().err


def test_dynamo_mirror_swallows_and_counts_errors(cfg, capsys):
    class Down:
        def put_item(self, **_kw):
            raise OSError("down")

    m = aws.DynamoRequestLog(cfg, ddb=Down())
    m.write({"request_id": "x"})
    m.write({"request_id": "y"})
    assert m.failures == 2
    assert capsys.readouterr().err.count("request log to DynamoDB failed") == 1


def test_a_hung_emulator_holds_a_log_write_for_seconds_not_minutes():
    """A listening socket that never replies: the request that is being logged waits for this."""
    with socket.create_server(("127.0.0.1", 0)) as hung:
        url = f"http://127.0.0.1:{hung.getsockname()[1]}"
        mirror = aws.DynamoRequestLog(aws.AwsConfig.from_env({"AWS_ENDPOINT_URL": url}))
        t0 = time.perf_counter()
        mirror.write({"request_id": "x"})
    assert mirror.failures == 1
    assert time.perf_counter() - t0 < 10


# ---------------------------------------------------------------- Secrets and status


def test_llm_key_comes_from_secrets_manager_and_reaches_the_provider(cfg, cloud, monkeypatch):
    assert aws.get_llm_key(cfg, sm=cloud["secretsmanager"]) == "placeholder-not-a-real-key"

    from ragbench import cli, llm

    seen = {}

    class FakeProvider:
        name = "fake"

        def __init__(self, base_url, model, api_key=None, **kw):
            seen.update(model=model, api_key=api_key)

    monkeypatch.setattr(llm, "OpenAICompatLLM", FakeProvider)
    monkeypatch.setattr(aws, "get_llm_key", lambda _cfg: "from-secrets-manager")
    monkeypatch.setattr(aws.AwsConfig, "from_env", classmethod(lambda cls, env=None: cfg))
    args = cli.argparse.Namespace(
        provider="openai-compat",
        base_url="http://127.0.0.1:1/v1",
        model="m",
        api_key_env="OPENAI_API_KEY",
        timeout=5.0,
        extra_body=None,
        max_usd=1.0,
        price_in=1.0,
        price_out=1.0,
        accept_paid_calls=True,
        key_from_secrets_manager=True,
    )
    cli._make_llm(args)
    assert seen == {"model": "m", "api_key": "from-secrets-manager"}


def test_check_reports_every_resource(cfg, cloud):
    r = aws.check(cfg, clients=cloud)
    assert r["ok"] is True and all(r[k] is True for k in RESOURCES)
    cloud["s3"].delete_bucket(Bucket=cfg.reports_bucket)
    r = aws.check(cfg, clients=cloud)
    assert r["ok"] is False and r["reports_bucket"] is not True


class OneManifest:
    """An S3 double whose every data object is b"x" and whose manifest names `name`."""

    def __init__(self, name):
        entry = {"sha256": aws.sha256_bytes(b"x"), "bytes": 1}
        self.manifest = json.dumps({"files": {name: entry}}).encode()

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.manifest if Key.endswith("/manifest.json") else b"x")}


@pytest.mark.parametrize("name", ["../escaped", "sub/../../escaped", "ABSOLUTE"])
def test_pull_writes_nothing_for_a_manifest_name_that_is_not_a_snapshot_file(cfg, tmp_path, name):
    name = str(tmp_path / "escaped") if name == "ABSOLUTE" else name
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match="unexpected files"):
        aws.pull_snapshot(cfg, "snapshots/0123456789ab", dest, s3=OneManifest(name))
    assert not dest.exists() and not (tmp_path / "escaped").exists()


@pytest.mark.parametrize("prefix", ["..", "snapshots/../..", "snapshots/0123456789ab/.."])
def test_pull_and_worker_refuse_a_prefix_that_is_not_a_snapshot(cfg, tmp_path, prefix):
    s3 = OneManifest("passages.jsonl")
    with pytest.raises(ValueError, match="not a snapshot prefix"):
        aws.pull_snapshot(cfg, prefix, tmp_path / "dest", s3=s3)
    handle = aws.make_embed_handler(cfg, tmp_path / "work", {"hash": HashEmbedder}, s3=s3)
    with pytest.raises(ValueError, match="not a snapshot prefix"):
        handle(aws.embed_task(prefix, 0, 1, "hash"))
    assert not (tmp_path / "dest").exists() and not (tmp_path / "work").exists()


def test_an_http_proxy_in_the_environment_does_not_receive_emulator_requests(monkeypatch):
    received = []

    def serve(name):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                received.append(name)
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, f"http://127.0.0.1:{server.server_port}"

    (emulator, endpoint), (proxy, proxy_url) = serve("emulator"), serve("proxy")
    for var in ("NO_PROXY", "no_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HTTP_PROXY", proxy_url)
    monkeypatch.setenv("http_proxy", proxy_url)
    try:
        cfg = aws.AwsConfig.from_env({"AWS_ENDPOINT_URL": endpoint})
        aws.client(cfg, "dynamodb").put_item(TableName="t", Item={"request_id": {"S": "r"}})
    finally:
        for server in (emulator, proxy):
            server.shutdown()
            server.server_close()
    assert received == ["emulator"]
