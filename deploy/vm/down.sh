#!/usr/bin/env bash
# Stops what up.sh started (API, PostgreSQL, emulator), only our own pids. Touches nothing else.
set -uo pipefail
. "$(dirname "$0")/env.sh"
for name in api postgres floci; do
  if is_running "$name"; then
    pid="$(cat "$RUN_DIR/$name.pid")"
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
    echo "$name stopped"
  else
    echo "$name not running"
  fi
  rm -f "$RUN_DIR/$name.pid"
done
