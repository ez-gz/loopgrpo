#!/usr/bin/env bash
# phase2_overnight.sh: Phase 2 on one CUDA box, start to finish.
#
#   scripts/phase2_overnight.sh
#
# Runs the two sanity checks, then the spec's starting hyperparameters, then
# learning-rate arms, one after another. A failed run does not stop the rest.
# Each run writes runs/<name>/{runcard,summary}.json, heldout.jsonl and
# train_groups.jsonl; logs go to runs/logs/<name>.log. With WANDB_API_KEY set
# the training runs log to W&B and Weave, otherwise they run untracked.
# Env: ARMS, the learning rates to try after the main run (default "5e-5 2e-4").
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs

track=()
if [ -z "${WANDB_API_KEY:-}" ]; then track=(--no-track); fi

t() { # t <name> [trainer args]: one trainer run, logged, never fatal
  local name="$1"; shift
  echo "[$(date '+%F %T')] start $name"
  uv run --group train python -m loopgrpo.train_grpo --config configs/phase2_small.yaml \
    --device cuda --name "$name" "$@" > "runs/logs/$name.log" 2>&1
  echo "[$(date '+%F %T')] end $name: exit $?"
  grep '^heldout' "runs/logs/$name.log" | tail -n 2
}

# Sanity 1: a reward hard-wired to 0 gives no signal and no weight change.
t phase2_small --zero-reward --max-steps 10 --heldout-limit 16
# Sanity 2: the same seed gives the same first batch (compare first_batch).
t p2_seed_a --no-track --max-steps 1 --heldout-limit 8
t p2_seed_b --no-track --max-steps 1 --heldout-limit 8
grep -h '"first_batch"' runs/p2_seed_a/summary.json runs/p2_seed_b/summary.json

t phase2_small ${track[@]+"${track[@]}"}
for lr in ${ARMS:-5e-5 2e-4}; do
  t "phase2_small_lr$lr" ${track[@]+"${track[@]}"} --set "grpo.learning_rate=$lr"
done
echo "[$(date '+%F %T')] all done"
