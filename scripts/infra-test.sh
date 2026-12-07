#!/usr/bin/env bash
# fmt, validate, plan, apply, then a second plan that must be empty; optionally destroy.
# Assumes the emulator answers on $ENDPOINT (default http://127.0.0.1:4566), e.g. after scripts/floci.sh up.
# Usage: scripts/infra-test.sh [--destroy]
set -euo pipefail
cd "$(dirname "$0")/../infra/terraform"
export TF_IN_AUTOMATION=1 TF_INPUT=0
ENDPOINT="${ENDPOINT:-http://127.0.0.1:4566}"
ARGS=(-var-file=envs/local.tfvars -var "endpoint=$ENDPOINT")

terraform fmt -check -recursive
terraform init -input=false >/dev/null
terraform validate
terraform plan "${ARGS[@]}" -out=/tmp/ragbench.tfplan >/dev/null
terraform apply -input=false /tmp/ragbench.tfplan
rm -f /tmp/ragbench.tfplan
# idempotence: a second plan must find nothing to do (exit code 0; 2 means changes)
terraform plan "${ARGS[@]}" -detailed-exitcode >/dev/null
echo "second plan is empty: idempotent"
if [ "${1:-}" = "--destroy" ]; then
  terraform destroy -input=false -auto-approve "${ARGS[@]}"
fi
