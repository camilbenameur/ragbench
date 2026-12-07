"""Structure checks for the infrastructure files (the real check is `scripts/infra-test.sh`)."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
TF = ROOT / "infra" / "terraform"


def test_ci_infra_job_applies_terraform_to_the_emulator_with_no_secret():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    job = wf["jobs"]["infra"]
    runs = " ".join(s.get("run", "") for s in job["steps"])
    assert "floci.sh up" in runs and "infra-test.sh" in runs and "pytest -m integration" in runs
    env = [e for s in job["steps"] for e in s.get("env", {}).values()]
    assert env == ["http://127.0.0.1:4566"]
    assert "secrets." not in (ROOT / ".github" / "workflows" / "ci.yml").read_text()


def test_every_service_endpoint_is_overridden_and_only_loopback_is_accepted():
    providers = (TF / "providers.tf").read_text()
    for svc in ("s3", "sqs", "dynamodb", "secretsmanager", "iam", "sts", "cloudwatchlogs"):
        assert re.search(rf"^\s*{svc}\s*=\s*var\.endpoint$", providers, re.M), svc
    variables = (TF / "variables.tf").read_text()
    assert "127\\\\.0\\\\.0\\\\.1|localhost" in variables
    assert 'default     = "http://127.0.0.1:4566"' in variables


def test_no_real_credentials_in_terraform():
    text = "".join(p.read_text() for p in TF.glob("*.tf"))
    assert not re.search(r"AKIA[0-9A-Z]{16}", text)
    assert 'access_key = "test"' in text and 'secret_key = "test"' in text


def test_iam_policy_has_no_wildcard_action_or_resource():
    main = (TF / "main.tf").read_text()
    block = main[main.index('data "aws_iam_policy_document" "app"') :]
    block = block[: block.index('resource "aws_iam_role" "app"')]
    assert '"*"' not in block and ':*"]' not in block.replace(
        "${aws_cloudwatch_log_group.app.arn}:*", ""
    )
