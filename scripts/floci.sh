#!/usr/bin/env bash
# Starts / stops / reports the Floci emulator as a plain user process on 127.0.0.1:${FLOCI_PORT:-4566}.
# Only the services this project uses matter; EC2 is turned off because its metadata endpoint would
# listen on every interface. Memory storage: the state is lost when the process stops.
set -euo pipefail

VERSION="${FLOCI_VERSION:-2.6.0}"
PORT="${FLOCI_PORT:-4566}"
BIN="${FLOCI_BIN:-$HOME/.local/share/floci/$VERSION/floci}"
STATE="${FLOCI_STATE_DIR:-$HOME/.local/state/floci}"
PIDFILE="$STATE/floci.pid"
LOG="$STATE/floci.log"
mkdir -p "$STATE"

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-status}" in
  up)
    if running; then echo "floci already running (pid $(cat "$PIDFILE"))"; exit 0; fi
    [ -x "$BIN" ] || { echo "no floci binary at $BIN: run scripts/install-tools.sh floci" >&2; exit 1; }
    FLOCI_STORAGE_MODE=memory \
    QUARKUS_HTTP_HOST=127.0.0.1 QUARKUS_HTTP_PORT="$PORT" \
    FLOCI_SERVICES_EC2_ENABLED=false FLOCI_DNS_BRIDGE_LISTENER_ENABLED=false \
      setsid nohup nice -n "${FLOCI_NICE:-10}" "$BIN" >"$LOG" 2>&1 </dev/null &
    echo $! >"$PIDFILE"
    for _ in $(seq 1 60); do
      if curl -fsS -m 2 "http://127.0.0.1:$PORT/_floci/health" >/dev/null 2>&1; then
        echo "floci up (pid $(cat "$PIDFILE"), port $PORT)"; exit 0
      fi
      sleep 1
    done
    echo "floci did not become healthy; see $LOG" >&2; exit 1 ;;
  down)
    if running; then kill "$(cat "$PIDFILE")"; rm -f "$PIDFILE"; echo "floci stopped"; else echo "floci not running"; fi ;;
  status)
    if running && curl -fsS -m 2 "http://127.0.0.1:$PORT/_floci/health" >/dev/null 2>&1; then
      echo "floci healthy (pid $(cat "$PIDFILE"), port $PORT)"
    else
      echo "floci not running"; exit 1
    fi ;;
  *) echo "usage: $0 up|down|status" >&2; exit 2 ;;
esac
