"""Structure checks for the infrastructure files (the real check is `scripts/infra-test.sh`)."""

import importlib.util
import re
from pathlib import Path

import pytest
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


def test_the_documented_integration_command_collects_only_the_integration_tests():
    """The other test files import extras that this part of the README does not install."""
    for path in ("README.md", "tests/integration/test_floci.py"):
        text = (ROOT / path).read_text(encoding="utf-8")
        commands = re.findall(r"pytest -m integration.*", text)
        assert commands == ["pytest -m integration tests/integration"], path


def test_a_failed_resource_check_fails_the_integration_tests_in_ci(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "floci_tests", ROOT / "tests/integration/test_floci.py"
    )
    floci = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(floci)
    monkeypatch.setenv("CI", "true")
    floci.require_resources({"ok": True})
    # both outcomes are caught: a skip let through `pytest.raises` would skip this test, not fail it
    outcomes = (pytest.fail.Exception, pytest.skip.Exception)
    with pytest.raises(outcomes, match="not available") as caught:
        floci.require_resources({"ok": False})
    assert caught.type is pytest.fail.Exception
    monkeypatch.delenv("CI")
    with pytest.raises(pytest.skip.Exception, match="not available"):
        floci.require_resources({"ok": False})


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
    actions = re.findall(r"\bactions\s*=\s*\[(.*?)\]", block, re.DOTALL)
    assert actions and len(actions) == len(re.findall(r"\bactions\b", block))  # every list is read
    assert not [a for a in actions if "*" in a]  # nor a partial one, such as "s3:Put*"
    assert '"*"' not in block and ':*"]' not in block.replace(
        "${aws_cloudwatch_log_group.app.arn}:*", ""
    )  # the resources


# boto3 call -> IAM action. Only the calls of the runtime paths (serve/ask/worker/eval upload).
RUNTIME_CALLS = {
    "head_object": "s3:GetObject",
    "get_object": "s3:GetObject",
    "put_object": "s3:PutObject",
    "get_queue_url": "sqs:GetQueueUrl",
    "send_message_batch": "sqs:SendMessage",
    "receive_message": "sqs:ReceiveMessage",
    "delete_message": "sqs:DeleteMessage",
    "change_message_visibility": "sqs:ChangeMessageVisibility",
    "put_item": "dynamodb:PutItem",
    "get_item": "dynamodb:GetItem",
    "get_secret_value": "secretsmanager:GetSecretValue",
}
OPERATOR_ONLY = {"head_bucket", "describe_table", "describe_secret", "get_queue_attributes"}


def test_every_boto_call_in_the_code_is_allowed_by_the_runtime_policy_or_declared_operator_only():
    code = (ROOT / "src" / "ragbench" / "aws.py").read_text()
    called = set(re.findall(r"\b(?:s3|sqs|ddb|sm)\.(\w+)\(", code))
    called -= {"get_paginator"}
    unknown = called - RUNTIME_CALLS.keys() - OPERATOR_ONLY
    assert not unknown, f"classify these boto calls as runtime or operator: {sorted(unknown)}"
    main = (TF / "main.tf").read_text()
    policy = main[main.index('data "aws_iam_policy_document" "app"') :]
    policy = policy[: policy.index('resource "aws_iam_role" "app"')]
    granted = set(re.findall(r'"([a-z0-9]+:[A-Za-z]+)"', policy))
    missing = {RUNTIME_CALLS[c] for c in called & RUNTIME_CALLS.keys()} - granted
    assert not missing, f"runtime calls not allowed by the policy: {sorted(missing)}"
    # and nothing is granted that the code never calls
    needed = {RUNTIME_CALLS[c] for c in called & RUNTIME_CALLS.keys()} | {
        "s3:ListBucket",
        "logs:CreateLogStream",
        "logs:PutLogEvents",
        "sts:AssumeRole",
    }
    assert granted - needed == set(), f"granted but never used: {sorted(granted - needed)}"
