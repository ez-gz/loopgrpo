#!/usr/bin/env bash
# stack_check.sh: on the real weights, do Transformers and llama.cpp give the
# same greedy answers? For an Apple Silicon machine and no money.
#
#   scripts/stack_check.sh
#
# 1. Transformers, experts left packed in the checkpoint file, answers the
#    config's held-out items at each pass count, one prompt at a time. Also
#    records the loop flag, load time, memory and speed.
# 2. llama.cpp (Q8_0) answers the same items.
# 3. The two are compared item by item into results/phase3_prep/.
#
# The first run downloads the 20 GB checkpoint into the HF cache.
# Raw rows stay in runs/stack_check (gitignored).
# Env: CONFIG, LIMIT (held-out items per task, default 8), PASSES (default
# "1 3"), PORT, DEVICE (default mps), TIMEOUT_MIN for the Transformers step
# (default 240), BATCH (prompts at once, default 1), CACHE_GIB of unpacked
# experts kept on the GPU (default 8: use 3 on a 32 GB machine),
# LOOPGRPO_MIN_FREE_PCT (see guarded.sh), NEED_GIB and TF_ARGS (extra flags for
# the Transformers step; for a dry run on a tiny model).
#
# Measured on an M1 Max, 3 passes: the weights take 3.6 GiB and each prompt in
# the batch about 8 more at 2,800 tokens (the model's attention is quadratic in
# length). A 2,800-token prompt takes 112 s, then 5 s a token.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-configs/phase4_draft.yaml}"
LIMIT="${LIMIT:-8}"
PASSES="${PASSES:-1 3}"
PORT="${PORT:-18431}"
DEVICE="${DEVICE:-mps}"
TIMEOUT_MIN="${TIMEOUT_MIN:-240}"
RUN=runs/stack_check
OUT=results/phase3_prep
URL="http://127.0.0.1:$PORT"
BATCH="${BATCH:-1}"
CACHE_GIB="${CACHE_GIB:-8}"
NEED_GIB="${NEED_GIB:-$((4 + CACHE_GIB + 9 * BATCH))}"
mkdir -p "$RUN/logs" "$OUT"

uv sync -q --group train
PY=.venv/bin/python

disk_gib=$(df -Pk "${HF_HOME:-$HOME}" | awk 'NR == 2 {print int($4 / 1048576)}')
if [ "$disk_gib" -lt 30 ]; then
  echo "refusing: the checkpoint is 20 GB and ${disk_gib} GiB of disk is free" >&2
  exit 3
fi

# 1. Transformers, behind the launch guard, the memory watchdog and a time limit.
# shellcheck disable=SC2086  # PASSES and TF_ARGS are word lists
HF_HUB_DISABLE_TELEMETRY=1 scripts/guarded.sh "$NEED_GIB" "$TIMEOUT_MIN" \
  $PY -m loopgrpo.stack_check tf --config "$CONFIG" --passes $PASSES \
  --limit "$LIMIT" --batch-size "$BATCH" --device "$DEVICE" \
  --set "model.expert_cache_gib=$CACHE_GIB" \
  --out "$RUN" ${TF_ARGS:-}

# 2. llama.cpp on the same items, one server per pass count.
SERVER_PID=""
stop() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap stop EXIT
for P in $PASSES; do
  scripts/launch_llamacpp.sh "$P" "$PORT" > "$RUN/logs/server_p$P.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 900); do
    if curl -fsS "$URL/health" > /dev/null 2>&1; then break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "server for p$P exited:" >&2; tail -5 "$RUN/logs/server_p$P.log" >&2; exit 1
    fi
    sleep 1
  done
  $PY -m loopgrpo.stack_check llama --config "$CONFIG" --passes "$P" --limit "$LIMIT" \
    --server "$URL" --out "$RUN"
  stop
done

# 3. Compare.
$PY -m loopgrpo.stack_check compare --run "$RUN" --out "$OUT"
