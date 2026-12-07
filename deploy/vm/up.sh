#!/usr/bin/env bash
# Starts the emulator, PostgreSQL and the API (lexical-only) as plain user processes.
# nice 15, oom_score_adj 1000, 127.0.0.1 / unix socket only, nothing starts at boot.
set -euo pipefail
. "$(dirname "$0")/env.sh"
mkdir -p "$RUN_DIR" "$LOG_DIR"; chmod 700 "$RUN_DIR"

wait_for() {  # wait_for <label> <seconds> <cmd...>
  local label="$1" n="$2"; shift 2
  for _ in $(seq 1 "$n"); do "$@" >/dev/null 2>&1 && { echo "$label up"; return 0; }; sleep 1; done
  echo "$label did not become ready; see $LOG_DIR" >&2; return 1
}

if ! is_running floci; then
  FLOCI_STORAGE_MODE=memory QUARKUS_HTTP_HOST=127.0.0.1 QUARKUS_HTTP_PORT="$FLOCI_PORT" \
  FLOCI_SERVICES_EC2_ENABLED=false FLOCI_DNS_BRIDGE_LISTENER_ENABLED=false \
    launch floci "$RB_HOME/bin/floci-$FLOCI_VERSION"
fi
wait_for floci 90 curl -fsS -m 2 "http://127.0.0.1:$FLOCI_PORT/_floci/health"

if ! is_running postgres; then
  launch postgres "$PG_ENV/bin/postgres" -D "$PGDATA"
fi
wait_for postgres 60 "$PG_ENV/bin/pg_isready" -h "$RUN_DIR" -U ragbench
"$PG_ENV/bin/psql" -h "$RUN_DIR" -U ragbench -d postgres -tAc \
  "SELECT 1 FROM pg_database WHERE datname='ragbench'" | grep -q 1 \
  || "$PG_ENV/bin/createdb" -h "$RUN_DIR" -U ragbench ragbench

if ! is_running api; then
  (cd "$SRC" && PYTHONPATH="$SRC/src" launch api "$VENV/bin/python" -m ragbench.cli \
     --data "$RB_HOME/data" serve --lexical-only --log-to-dynamodb --host 127.0.0.1 --port "$API_PORT")
fi
wait_for api 60 curl -fsS -m 3 "http://127.0.0.1:$API_PORT/healthz" || \
  echo "api not healthy yet: normal before 'ragbench index' has loaded the passages"
"$(dirname "$0")/status.sh" || true
