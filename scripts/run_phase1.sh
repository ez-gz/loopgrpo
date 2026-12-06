#!/usr/bin/env bash
# run_phase1.sh: the whole of Phase 1 on one machine. Resumable: rerun it and
# finished work is skipped. Untimed on Metal; the README sizes the run.
#
#   scripts/setup.sh && scripts/get_model.sh Q8_0 && scripts/run_phase1.sh
#
# Order: loop-flag test first (fast, and nothing else means anything if it
# fails), then per pass count the harness fidelity run and the sweep.
# Env:
#   QUANT   Q8_0 (default; the only quant whose numbers are reported) or IQ4_NL
#   LIMIT   items per bank, for a smoke run
#   PASSES  pass counts to sweep (default "1 3 5")
#   RUN     raw output directory (default runs/phase1/$QUANT, gitignored)
#   OUT     summary directory; defaults to results/phase1 for the full Q8_0 run
#           and to $RUN/results for anything else, so a smoke run can never
#           overwrite reported numbers
set -euo pipefail
cd "$(dirname "$0")/.."
QUANT="${QUANT:-Q8_0}"
PORT="${PORT:-18431}"
PASSES="${PASSES:-1 3 5}"
RUN="${RUN:-runs/phase1/$QUANT}"
URL="http://127.0.0.1:$PORT"
limit=()
if [ -n "${LIMIT:-}" ]; then limit=(--limit "$LIMIT"); fi
if [ "$QUANT" = Q8_0 ] && [ -z "${LIMIT:-}" ] && [ "$PASSES" = "1 3 5" ]; then
  OUT="${OUT:-results/phase1}"; REPORT=results/phase1.md; MIX=configs/train_mix.yaml
else
  OUT="${OUT:-$RUN/results}"; REPORT="$OUT/phase1.md"; MIX="$OUT/train_mix.yaml"
fi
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
py() { uv run python -m "$@"; }

# 1. Loop-flag test: 1 pass twice, then 3 passes.
LF="$RUN/loopflag"
if [ ! -f "$OUT/loopflag.json" ]; then
  serve 1
  py loopgrpo.loopflag capture --server "$URL" --passes 1 --out "$LF/p1_a.jsonl"
  py loopgrpo.loopflag capture --server "$URL" --passes 1 --out "$LF/p1_b.jsonl"
  stop
  serve 3
  py loopgrpo.loopflag capture --server "$URL" --passes 3 --out "$LF/p3.jsonl"
  stop
  py loopgrpo.loopflag compare --differ "$LF/p1_a.jsonl" "$LF/p3.jsonl" \
    --same "$LF/p1_a.jsonl" "$LF/p1_b.jsonl" --out "$OUT/loopflag.json"
fi

# 2. Per pass count: harness fidelity (1 and 3 passes), then the sweep.
for P in $PASSES; do
  serve "$P"
  if [ "$P" = 1 ] || [ "$P" = 3 ]; then
    py loopgrpo.fidelity run --server "$URL" --passes "$P" --out "$RUN/fidelity" ${limit[@]+"${limit[@]}"}
  fi
  py loopgrpo.sweep run --config configs/phase1_sweep.yaml --server "$URL" --passes "$P" \
    --out "$RUN" ${limit[@]+"${limit[@]}"}
  stop
done

# 3. Summaries and the gate report.
py loopgrpo.sweep summarize --run "$RUN" --out "$OUT/sweep_summary.csv"
py loopgrpo.fidelity score --run "$RUN/fidelity" --out "$OUT/fidelity.csv"
py loopgrpo.phase1_report --dir "$OUT" --report "$REPORT" --mix "$MIX"
