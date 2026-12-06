#!/usr/bin/env bash
# phase2_overnight.sh: Phase 2 on one CUDA box, start to finish.
#
#   scripts/phase2_overnight.sh
#
# Runs the two sanity checks, the spec's starting hyperparameters, the Phase 4
# config-parity check, then learning-rate arms, one after another. A failed run
# does not stop the rest. Each run writes runs/<name>/{runcard,summary}.json,
# heldout.jsonl and train_groups.jsonl; logs go to runs/logs/<name>.log. With
# WANDB_API_KEY set the training runs log to W&B and Weave, otherwise they run
# untracked.
# Env: ARMS, the learning rates to try after the main run (default "5e-5 2e-4").
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs

P2=(--config configs/phase2_small.yaml)
# The Phase 4 draft with only the model swapped for the small one.
P4=(--config configs/phase4_draft.yaml --set model.id=Qwen/Qwen3-0.6B --set model.revision=null
    --set model.passes=null --max-steps 3 --heldout-limit 16 --no-track)
track=()
if [ -z "${WANDB_API_KEY:-}" ]; then track=(--no-track); fi

t() { # t <name> [trainer args]: one trainer run, logged, never fatal
  local name="$1"; shift
  echo "[$(date '+%F %T')] start $name"
  uv run --group train python -m loopgrpo.train_grpo --device cuda --name "$name" "$@" \
    > "runs/logs/$name.log" 2>&1
  local rc=$? # read before any $(...), which would overwrite it
  echo "[$(date '+%F %T')] end $name: exit $rc"
  if [ "$rc" != 0 ]; then grep -a 'Error' "runs/logs/$name.log" | tail -n 3 | cut -c1-300; fi
  grep -a '^heldout' "runs/logs/$name.log" | tail -n 2
  return "$rc"
}

# Sanity 1: a reward hard-wired to 0 gives no signal and no weight change.
t phase2_small "${P2[@]}" --zero-reward --max-steps 10 --heldout-limit 16
# Sanity 2: the same seed gives the same first batch (compare first_batch).
t p2_seed_a "${P2[@]}" --no-track --max-steps 1 --heldout-limit 8
t p2_seed_b "${P2[@]}" --no-track --max-steps 1 --heldout-limit 8
grep -h '"first_batch"' runs/p2_seed_a/summary.json runs/p2_seed_b/summary.json

t phase2_small "${P2[@]}" ${track[@]+"${track[@]}"}

# Gate 2, last check. float32 because this card has no bf16; if the longer
# Phase 4 prompts do not fit in 8 GB at float32, try half precision.
t p4_parity "${P4[@]}" --set model.dtype=float32 \
  || t p4_parity_fp16 "${P4[@]}" --set model.dtype=float16

for lr in ${ARMS:-5e-5 2e-4}; do
  t "phase2_small_lr$lr" "${P2[@]}" ${track[@]+"${track[@]}"} --set "grpo.learning_rate=$lr"
done
echo "[$(date '+%F %T')] all done"
