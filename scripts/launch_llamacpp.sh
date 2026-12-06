#!/usr/bin/env bash
# launch_llamacpp.sh <passes> [port]
# One llama-server per loop-pass count; the count is fixed at load, so changing
# it means a restart. Runs in the foreground with a memory watchdog attached:
# the server is killed (exit 4) if available memory falls below the floor.
# Env:
#   QUANT               Q8_0 (default) or IQ4_NL (smoke tests only)
#   LOOPGRPO_GGUF       explicit model path (skips the HF cache lookup)
#   LOOPGRPO_CTX        context tokens (default 16384)
#   LOOPGRPO_NGL        GPU layers: all (default) or 0 for CPU only
#   LOOPGRPO_MIN_FREE_PCT  available-memory floor, percent of RAM (default 20).
#                       Lower it only on purpose: the guard and the watchdog both use it.
#   LOOPGRPO_EXTRA_ARGS extra llama-server flags, word-split (e.g. "-t 6 --device none")
#   LOOPGRPO_DRY_RUN=1  run the guards, print the command, launch nothing
#   LOOPGRPO_FORCE=1    bypass the launch guards (the watchdog stays on)
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/pins.env
P="${1:?usage: launch_llamacpp.sh <passes 1-6> [port]}"
PORT="${2:-18431}"
QUANT="${QUANT:-Q8_0}"
CTX="${LOOPGRPO_CTX:-16384}"
NGL="${LOOPGRPO_NGL:-all}"
FLOOR="${LOOPGRPO_MIN_FREE_PCT:-20}"
SERVER="${LOOPGRPO_CACHE:-$HOME/.cache/loopgrpo}/llama.cpp/$LLAMA_CPP_TAG/llama-server"
# Never downloads: a launch must not pull 28 GB as a side effect.
HUB="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
MODEL="${LOOPGRPO_GGUF:-$HUB/models--${GGUF_REPO//\//--}/snapshots/$GGUF_REV/TML-d24-varloop-research-$QUANT.gguf}"
[ -x "$SERVER" ] || { echo "no llama-server at $SERVER: run scripts/setup.sh" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "no model at $MODEL: run scripts/get_model.sh $QUANT" >&2; exit 1; }

# Launch guard. GPU offload wires the whole footprint, so a model that does not
# fit in the memory available right now pushes every other process to swap.
# Footprint = weights + KV cache + buffers. The KV cache is per pass: 12 fixed
# layers plus the 12 loop-core layers once per pass, at 4096 bytes per token per
# layer (8 KV heads x 128 dims, K and V, f16). Measured 2026-12-05: IQ4_NL at 3
# passes and 16K context took 24 GB, against 23.8 GB from this estimate.
model_bytes=$(stat -L -f %z "$MODEL" 2>/dev/null || stat -L -c %s "$MODEL")
ram_bytes=$(sysctl -n hw.memsize 2>/dev/null || awk '/MemTotal/ {print $2 * 1024}' /proc/meminfo)
need_bytes=$((model_bytes + CTX * 4096 * (12 + 12 * P) + (3 << 30)))
need_pct=$((need_bytes * 100 / ram_bytes + FLOOR))
free_pct=$(scripts/mem_free_pct.sh)
echo "footprint ~$((need_bytes >> 30)) GiB on a $((ram_bytes >> 30)) GiB host;" \
     "needs ${need_pct}% of RAM available, ${free_pct}% is" >&2
if [ "${LOOPGRPO_FORCE:-0}" != 1 ] && [ "$free_pct" -lt "$need_pct" ]; then
  echo "refusing: the footprint plus ${FLOOR}% headroom does not fit in available memory." \
       "Use a larger host or a smaller LOOPGRPO_CTX." >&2
  exit 3
fi

# -c: the model's own default is its 1M-token maximum.
# --cache-ram 0: no host-RAM prompt cache; the in-slot cache is all we use.
# -np 1: one slot, so an item's 8 samples reuse its cached prompt back to back.
# reasoning_effort none: server-wide, so the harness runner gets it too. The
#     template's default is 0.9, and then the model thinks.
cmd=("$SERVER" -m "$MODEL"
  --override-kv "inkling2_loop.loop.count=int:$P"
  --alias "tml-varloop-$QUANT@p$P"
  --chat-template-kwargs '{"reasoning_effort":"none"}'
  -c "$CTX" -np 1 --cache-ram 0 -ngl "$NGL"
  --host 127.0.0.1 --port "$PORT" --no-webui)
# shellcheck disable=SC2206
extra=(${LOOPGRPO_EXTRA_ARGS:-})
cmd+=(${extra[@]+"${extra[@]}"})
if [ "${LOOPGRPO_DRY_RUN:-0}" = 1 ]; then
  printf 'would run:'; printf ' %q' "${cmd[@]}"; echo
  exit 0
fi

"${cmd[@]}" &
pid=$!
trap 'kill "$pid" 2>/dev/null' INT TERM EXIT
scripts/mem_watchdog.sh "$pid" "$FLOOR" &
dog=$!
set +e
wait "$pid"; rc=$?
wait "$dog"; [ $? -eq 4 ] && rc=4
trap - EXIT
exit "$rc"
