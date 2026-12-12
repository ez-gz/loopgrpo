#!/usr/bin/env bash
# run_sweep.sh: one disagreement sweep at every pass count, then its summary.
# The sweep half of run_phase1.sh, for any sweep config. Resumable: rerun it and
# finished samples are skipped.
#
#   scripts/run_sweep.sh configs/phase1b_mix.yaml phase1b
#
# Raw rows go to runs/<name>/$QUANT (gitignored). The summary goes to
# results/<name>/sweep_summary.csv, which is what to commit, with items.csv beside
# it: one line per item and pass count (counts of right answers, no text).
# Env: QUANT (default Q8_0), PASSES (default "1 3 5"), PORT, LIMIT (smoke run).
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:?usage: run_sweep.sh <config.yaml> <name>}"
NAME="${2:?usage: run_sweep.sh <config.yaml> <name>}"
QUANT="${QUANT:-Q8_0}"
PORT="${PORT:-18431}"
PASSES="${PASSES:-1 3 5}"
RUN="runs/$NAME/$QUANT"
URL="http://127.0.0.1:$PORT"
limit=()
if [ -n "${LIMIT:-}" ]; then limit=(--limit "$LIMIT"); fi
if [ "$QUANT" = Q8_0 ] && [ -z "${LIMIT:-}" ]; then OUT="results/$NAME"; else OUT="$RUN/results"; fi
mkdir -p "$RUN/logs" "$OUT"
SERVER_PID=""

serve() { # serve <passes>: start the server and wait until it answers
  QUANT="$QUANT" scripts/launch_llamacpp.sh "$1" "$PORT" > "$RUN/logs/server_p$1.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 900); do
    if curl -fsS "$URL/health" > /dev/null 2>&1; then return 0; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "server for p$1 exited:" >&2; tail -5 "$RUN/logs/server_p$1.log" >&2; exit 1
    fi
    sleep 1
  done
  echo "server for p$1 not ready after 15 minutes" >&2; exit 1
}
stop() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap stop EXIT

for P in $PASSES; do
  serve "$P"
  uv run python -m loopgrpo.sweep run --config "$CONFIG" --server "$URL" --passes "$P" \
    --out "$RUN" ${limit[@]+"${limit[@]}"}
  stop
done
uv run python -m loopgrpo.sweep summarize --run "$RUN" --out "$OUT/sweep_summary.csv" \
  --items "$OUT/items.csv"
echo "done: $OUT/sweep_summary.csv"
