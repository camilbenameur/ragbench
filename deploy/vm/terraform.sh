#!/usr/bin/env bash
# Applies the Terraform to the emulator running on this VM, from this VM (user-space Terraform).
# The VM's sshd does not allow TCP forwarding, so there is no tunnel: Terraform runs next to the emulator.
# Usage: deploy/vm/terraform.sh [--destroy]
set -euo pipefail
. "$(dirname "$0")/env.sh"
BIN_DIR="$RB_HOME/bin" bash "$SRC/scripts/install-tools.sh" terraform
export PATH="$RB_HOME/bin:$PATH"
ENDPOINT="$AWS_ENDPOINT_URL" nice -n 15 bash "$SRC/scripts/infra-test.sh" "$@"
