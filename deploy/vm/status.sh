#!/usr/bin/env bash
# Reports each process (pid, nice, oom_score_adj, memory), its listening sockets, and health.
# Exit code 0 only if everything this demo starts is up and loopback-only.
. "$(dirname "$0")/env.sh"
rc=0
for name in floci postgres api; do
  if is_running "$name"; then
    pid="$(cat "$RUN_DIR/$name.pid")"
    printf '%-9s pid=%s nice=%s oom_adj=%s rss=%sMB\n' "$name" "$pid" \
      "$(ps -o ni= -p "$pid" | tr -d ' ')" "$(cat "/proc/$pid/oom_score_adj")" \
      "$(( $(ps -o rss= -p "$pid" | tr -d ' ') / 1024 ))"
  else
    echo "$name: not running"; rc=1
  fi
done
# sockets opened by our processes (the parent shell wrapper execs, so pid == listener pid)
pids="$(cat "$RUN_DIR"/*.pid 2>/dev/null | tr '\n' ',' | sed 's/,$//')"
if [ -n "$pids" ]; then
  listeners="$(ss -ltnpH 2>/dev/null | grep -E "pid=($(echo "$pids" | tr ',' '|'))," || true)"
  echo "$listeners" | awk 'NF {print "listen " $4}'
  if echo "$listeners" | awk 'NF {print $4}' | grep -v -E '^(127\.0\.0\.1|\[::ffff:127\.0\.0\.1\]|\[::1\]):' | grep -q .; then
    echo "WARNING: a listener is not on loopback" >&2; rc=1
  fi
fi
curl -fsS -m 3 "http://127.0.0.1:$FLOCI_PORT/_floci/health" >/dev/null 2>&1 \
  && echo "floci health: ok" || { echo "floci health: down"; rc=1; }
"$PG_ENV/bin/pg_isready" -q -h "$RUN_DIR" -U ragbench 2>/dev/null \
  && echo "postgres: accepting connections" || { echo "postgres: down"; rc=1; }
if body="$(curl -fsS -m 3 "http://127.0.0.1:$API_PORT/healthz" 2>/dev/null)"; then
  echo "api /healthz: $body"
else
  echo "api /healthz: not healthy"; rc=1
fi
exit $rc
