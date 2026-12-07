#!/usr/bin/env bash
# grpo_check.sh: a few GRPO steps on the real weights, on Apple Silicon, for no money.
#
#   scripts/grpo_check.sh
#
# Runs the Phase 4 config with the experts left packed in the checkpoint file
# (loopgrpo/packed_experts.py), so LoRA goes on attention only: the experts
# cannot take LoRA while packed. Answers what a tiny random model cannot: does
# the real model give groups with mixed reward, does a step change the adapter
# and leave it finite, and does the held-out answer rate survive the update.
# It says nothing about speed or memory on the paid GPU.
#
# Summary files go to results/phase3_prep/$NAME; rollout rows stay in runs/.
# Env: CONFIG, NAME (default real_grpo_mps), STEPS (2), PROMPTS per step (2),
# GROUP (samples per prompt, 2: the config's 8 do not fit), HELDOUT items (6), DEVICE (mps), TIMEOUT_MIN (240), CACHE_GIB of unpacked
# experts kept on the GPU (8), NEED_GIB (30), LOOPGRPO_MIN_FREE_PCT (see
# guarded.sh), TRAIN_ARGS (extra trainer flags).
#
# Memory is a guess until this has run once on real weights: one 2,800-token
# prompt takes about 8 GiB to generate for, and a training step holds the 8
# samples of a group one at a time (grpo.micro_batch=1) with gradient
# checkpointing. The watchdog in guarded.sh stops it if the guess is wrong.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-configs/phase4_draft.yaml}"
NAME="${NAME:-real_grpo_mps}"
OUT="results/phase3_prep/$NAME"
CACHE_GIB="${CACHE_GIB:-8}"

uv sync -q --group train
# shellcheck disable=SC2086  # TRAIN_ARGS is a word list
HF_HUB_DISABLE_TELEMETRY=1 scripts/guarded.sh "${NEED_GIB:-30}" "${TIMEOUT_MIN:-240}" \
  .venv/bin/python -m loopgrpo.train_grpo --config "$CONFIG" --device "${DEVICE:-mps}" \
  --set model.experts=packed --set "model.expert_cache_gib=$CACHE_GIB" \
  --set lora.target_parameters=null --set eval.batch_size=1 \
  --set grpo.num_generations="${GROUP:-2}" \
  --set grpo.prompts_per_step="${PROMPTS:-2}" --max-steps "${STEPS:-2}" \
  --heldout-limit "${HELDOUT:-6}" --no-track --name "$NAME" ${TRAIN_ARGS:-}

mkdir -p "$OUT"
cp "runs/$NAME/summary.json" "runs/$NAME/runcard.json" "runs/$NAME/heldout.jsonl" \
  "runs/$NAME/train_groups.jsonl" "$OUT/"
