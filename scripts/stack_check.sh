#!/usr/bin/env bash
# stack_check.sh: on the real weights, do Transformers and llama.cpp give the
# same greedy answers? For a 64 GB Apple Silicon machine and no money.
#
#   scripts/stack_check.sh
#
# 1. Transformers, experts left packed (about 24 GiB wired on the GPU), answers
#    the config's held-out items at each pass count. Also records the loop flag,
#    load time, memory and speed.
# 2. llama.cpp (Q8_0) answers the same items.
# 3. The two are compared item by item into results/phase3_prep/.
#
# The first run downloads the 20 GB checkpoint into the HF cache.
# Raw rows stay in runs/stack_check (gitignored).
# Env: CONFIG, LIMIT (held-out items per task, default 24), PASSES (default
# "1 3"), PORT, DEVICE (default mps), TIMEOUT_MIN for the Transformers step
# (default 240), LOOPGRPO_MIN_FREE_PCT (available-memory floor, default 20),
# NEED_GIB and TF_ARGS (extra flags for the Transformers step; for a dry run on
# a tiny model).
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-configs/phase4_draft.yaml}"
LIMIT="${LIMIT:-24}"
PASSES="${PASSES:-1 3}"
PORT="${PORT:-18431}"
DEVICE="${DEVICE:-mps}"
TIMEOUT_MIN="${TIMEOUT_MIN:-240}"
FLOOR="${LOOPGRPO_MIN_FREE_PCT:-20}"
RUN=runs/stack_check
OUT=results/phase3_prep
URL="http://127.0.0.1:$PORT"
NEED_GIB="${NEED_GIB:-24}" # 16 packed experts + 4 for the rest + 4 for activations and the KV cache
mkdir -p "$RUN/logs" "$OUT"

uv sync -q --group train
PY=.venv/bin/python

# Launch guard, as in launch_llamacpp.sh: GPU memory is wired, so a model that
# does not fit in what is available now pushes everything else to swap.
ram_gib=$(( $(sysctl -n hw.memsize 2>/dev/null || awk '/MemTotal/ {print $2 * 1024}' /proc/meminfo) >> 30 ))
free_pct=$(scripts/mem_free_pct.sh)
need_pct=$((NEED_GIB * 100 / ram_gib + FLOOR))
disk_gib=$(df -Pk "${HF_HOME:-$HOME}" | awk 'NR == 2 {print int($4 / 1048576)}')
echo "needs ${need_pct}% of ${ram_gib} GiB available, ${free_pct}% is; ${disk_gib} GiB of disk free" >&2
if [ "$free_pct" -lt "$need_pct" ]; then
  echo "refusing: $NEED_GIB GiB plus ${FLOOR}% headroom does not fit in available memory" >&2
  exit 3
fi
if [ "$disk_gib" -lt 30 ]; then
  echo "refusing: the checkpoint is 20 GB and ${disk_gib} GiB of disk is free" >&2
  exit 3
fi

# 1. Transformers, under the memory watchdog and a time limit.
# shellcheck disable=SC2086  # PASSES and TF_ARGS are word lists
HF_HUB_DISABLE_TELEMETRY=1 $PY -m loopgrpo.stack_check tf --config "$CONFIG" --passes $PASSES \
  --limit "$LIMIT" --device "$DEVICE" --out "$RUN" ${TF_ARGS:-} &
pid=$!
scripts/mem_watchdog.sh "$pid" "$FLOOR" &
( # the time limit; ends by itself once the step has
  end=$((SECONDS + TIMEOUT_MIN * 60))
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$SECONDS" -ge "$end" ]; then
      echo "time limit: stopping the Transformers step" >&2
      kill "$pid"
      break
    fi
    sleep 5
  done
) &
rc=0
wait "$pid" || rc=$?
if [ "$rc" != 0 ]; then
  echo "Transformers step exited $rc (143: stopped by the memory watchdog or the time limit)" >&2
  exit "$rc"
fi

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
