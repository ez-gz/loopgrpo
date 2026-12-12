#!/usr/bin/env bash
# phase6a_logprobs.sh: the plan's third sanity check for step 6a, "llama.cpp log-probs match
# Transformers on 20 items". For an Apple Silicon machine with 64 GB, after scripts/phase6a.sh
# has sampled rollouts there. No server: llama.cpp's log-probs are already in the rollout rows;
# this loads the real weights in Transformers (experts packed) and scores the same tokens.
#
#   scripts/phase6a_logprobs.sh <name> [passes]     # name as given to phase6a.sh; passes default 3
#
# Output: results/phase6/<name>/logprob_check.json and .csv (gaps in nats, no text).
# Env: N (20 rollouts), MAX_TOKENS (1200: prompt plus turn), NEED_GIB (30), TIMEOUT_MIN (120),
# CACHE_GIB (8), DEVICE (mps), MODEL_CONFIG (configs/phase4_draft.yaml: its model block),
# CONDS (cot,terse: the conditions to take rollouts from; `cut` compares the answers sampled
# after a cut CoT, which are not near-certain), OUT (results/phase6/<name>).
set -uo pipefail
cd "$(dirname "$0")/.."
NAME="${1:?run name}"
PASSES="${2:-3}"

uv sync -q --group train || exit 1
HF_HUB_DISABLE_TELEMETRY=1 scripts/guarded.sh "${NEED_GIB:-30}" "${TIMEOUT_MIN:-120}" \
  .venv/bin/python -m loopgrpo.monitorability logprob-check --run "runs/phase6/$NAME" \
  --passes "$PASSES" --model-config "${MODEL_CONFIG:-configs/phase4_draft.yaml}" \
  --out "${OUT:-results/phase6/$NAME}" --n "${N:-20}" --max-tokens "${MAX_TOKENS:-1200}" \
  --conds "${CONDS:-cot,terse}" \
  --device "${DEVICE:-mps}" --cache-gib "${CACHE_GIB:-8}"
