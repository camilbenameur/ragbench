# Shared settings for the VM demo scripts. Sourced, not executed.
# Everything lives under $RB_HOME; nothing is installed system-wide and nothing starts at boot.
RB_HOME="${RB_HOME:-$HOME/ragbench-aws}"
FLOCI_VERSION="${FLOCI_VERSION:-2.6.0}"
FLOCI_PORT="${FLOCI_PORT:-4566}"
API_PORT="${API_PORT:-8090}"
RUN_DIR="$RB_HOME/run"          # pid files and the Postgres unix socket (mode 700)
LOG_DIR="$RB_HOME/logs"
PGDATA="$RB_HOME/pgdata"
PG_ENV="$RB_HOME/pg"            # conda environment holding PostgreSQL and pgvector
VENV="$RB_HOME/venv"
SRC="$RB_HOME/src"
export AWS_ENDPOINT_URL="http://127.0.0.1:$FLOCI_PORT"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-eu-west-3}"
# PostgreSQL listens on a unix socket only (no TCP port at all).
export DATABASE_URL="postgresql://ragbench@/ragbench?host=$RUN_DIR"

# launch <name> <cmd...>: detached, nice 15, first choice of the OOM killer, own log and pid file.
launch() {
  local name="$1"; shift
  setsid nohup bash -c 'echo 1000 > /proc/self/oom_score_adj; exec nice -n 15 "$@"' _ "$@" \
    >>"$LOG_DIR/$name.log" 2>&1 </dev/null &
  echo $! >"$RUN_DIR/$name.pid"
}

is_running() {  # is_running <name>
  [ -f "$RUN_DIR/$1.pid" ] && kill -0 "$(cat "$RUN_DIR/$1.pid")" 2>/dev/null
}
