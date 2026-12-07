#!/usr/bin/env bash
# Run on the dev machine: copies the sources, the verified Floci arm64 binary and the data to the VM.
# Usage: deploy/vm/sync.sh <ssh-host> /path/to/floci-aws-linux-arm64 /path/to/sha256sums.txt
set -euo pipefail
HOST="${1:?ssh host}"; FLOCI_BIN="${2:?floci arm64 binary}"; SUMS="${3:?sha256sums.txt}"
VERSION="${FLOCI_VERSION:-2.6.0}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RB="ragbench-aws"
ssh "$HOST" "mkdir -p $RB/src $RB/bin $RB/data/processed $RB/data/embeddings $RB/deploy $RB/logs $RB/run"
# sources: tracked files only (no .git, no data, no secrets)
git -C "$ROOT" ls-files -z | rsync -a --from0 --files-from=- "$ROOT/" "$HOST:$RB/src/"
rsync -a "$ROOT/deploy/vm/" "$HOST:$RB/deploy/"
# the binary: sent, then checked on the VM against the release's sha256sums.txt
want="$(grep ' floci-aws-linux-arm64$' "$SUMS" | cut -d' ' -f1)"
rsync -a --partial "$FLOCI_BIN" "$HOST:$RB/bin/floci-$VERSION"
ssh "$HOST" "echo '$want  $RB/bin/floci-$VERSION' | sha256sum -c - && chmod 0755 $RB/bin/floci-$VERSION"
# the processed corpus and its embeddings (the VM's sshd allows no port forwarding, so the data goes by rsync)
rsync -a "$ROOT/data/processed/" "$HOST:$RB/data/processed/"
rsync -a "$ROOT/data/embeddings/embeddings.npy" "$ROOT/data/embeddings/meta.json" "$HOST:$RB/data/embeddings/"
