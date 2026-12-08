#!/usr/bin/env bash
# One-time, user-space provisioning under ~/ragbench-aws: no sudo, no apt, no Docker, no linger.
#   - micromamba (conda-forge, sha256 pinned) -> PostgreSQL + pgvector in $PG_ENV
#   - a Python venv with the runtime dependencies (no torch: the API runs lexical-only here)
#   - an empty PostgreSQL cluster in $PGDATA, unix socket only
# Run on the VM after deploy/vm/sync.sh has copied the sources and the Floci binary.
set -euo pipefail
. "$(dirname "$0")/env.sh"
mkdir -p "$RUN_DIR" "$LOG_DIR" "$RB_HOME/bin"
chmod 700 "$RUN_DIR"
export MAMBA_ROOT_PREFIX="$RB_HOME/mamba"
N="nice -n 15"

MM_VERSION=2.10.0
MM_SHA256=890bc4906e6ab17f1b393f0da21547f75e000078e573a156316ec925b92a4a4c   # conda-forge linux-aarch64
if [ ! -x "$RB_HOME/bin/micromamba" ]; then
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
  curl -fsSL -o "$tmp/mm.tar.bz2" "https://conda.anaconda.org/conda-forge/linux-aarch64/micromamba-${MM_VERSION}-0.tar.bz2"
  echo "$MM_SHA256  $tmp/mm.tar.bz2" | sha256sum -c -
  # the VM has no bzip2 binary: Python's tarfile reads .tar.bz2 itself
  python3 -c 'import sys,tarfile; tarfile.open(sys.argv[1]).extract("bin/micromamba", sys.argv[2], filter="data")' \
    "$tmp/mm.tar.bz2" "$tmp"
  install -m 0755 "$tmp/bin/micromamba" "$RB_HOME/bin/micromamba"
fi

if [ ! -x "$PG_ENV/bin/initdb" ]; then
  $N "$RB_HOME/bin/micromamba" create -y -p "$PG_ENV" -c conda-forge --override-channels \
    postgresql pgvector   # not version-pinned: pgvector's conda build needs the current PostgreSQL, 18.x
fi
ls "$PG_ENV/share/extension/vector.control" >/dev/null   # pgvector is really there

if [ ! -x "$VENV/bin/python" ]; then python3 -m venv "$VENV"; fi
# The exact versions and hashes of uv.lock (the ones CI tests), exported to requirements.txt:
#   uv export --frozen --extra api --extra aws --no-dev --no-emit-project --no-header \
#     --no-emit-package pgserver --no-emit-package fasteners --no-emit-package platformdirs \
#     --no-emit-package psutil -o deploy/vm/requirements.txt
$N "$VENV/bin/pip" install -q --disable-pip-version-check --require-hashes \
  -r "$(dirname "$0")/requirements.txt"

if [ ! -f "$PGDATA/PG_VERSION" ]; then
  "$PG_ENV/bin/initdb" -D "$PGDATA" -U ragbench --auth-local=trust --auth-host=reject -E UTF8 >/dev/null
  cat >>"$PGDATA/postgresql.conf" <<CONF
listen_addresses = ''
unix_socket_directories = '$RUN_DIR'
shared_buffers = 128MB
max_connections = 20
maintenance_work_mem = 128MB
max_parallel_workers = 0
max_parallel_maintenance_workers = 0
CONF
fi
echo "provisioned under $RB_HOME"
