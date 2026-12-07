#!/usr/bin/env bash
# sampled_check.sh: on the real weights in Transformers, are sampled answers
# right as often, and groups mixed as often, as Phase 1 measured on llama.cpp?
# For an Apple Silicon machine and no money.
#
#   scripts/sampled_check.sh
#
# GRPO learns only from groups whose samples earn different rewards, and Gate 3
# asks for at least 30% of them at every step. Phase 1 chose the training mix on
# those rates as llama.cpp gave them; stack_check.sh compares the two stacks on
# greedy answers only. This samples GROUP answers per held-out item at the
# trainer's temperature and writes the rates per rung to
# results/phase3_prep/sampled.csv, in the columns of results/phase1b/sweep_summary.csv.
# Raw rows stay in runs/sampled_check (gitignored).
#
# Env: CONFIG, LIMIT (held-out items per task, default 8), PASSES (default "3"),
# GROUP (samples per item, default 8), BATCH_TOKENS (prompt tokens in one
# generate call, default 6400: a 2,600-token prompt takes its 8 samples in four
# calls), DEVICE (mps), TIMEOUT_MIN (300), CACHE_GIB of unpacked experts kept on
# the GPU (8), NEED_GIB (30: an estimate, the watchdog in guarded.sh is the
# backstop), LOOPGRPO_MIN_FREE_PCT (see guarded.sh), SAMPLED_ARGS (extra flags;
# for a dry run on a tiny model).
#
# The summary is written from whatever rows exist, also when the run is stopped.
set -uo pipefail
cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-configs/phase4_draft.yaml}"
RUN=runs/sampled_check
OUT=results/phase3_prep
mkdir -p "$RUN" "$OUT"

uv sync -q --group train || exit 1
PY=.venv/bin/python

# shellcheck disable=SC2086  # PASSES and SAMPLED_ARGS are word lists
HF_HUB_DISABLE_TELEMETRY=1 scripts/guarded.sh "${NEED_GIB:-30}" "${TIMEOUT_MIN:-300}" \
  $PY -m loopgrpo.stack_check sampled --config "$CONFIG" --passes ${PASSES:-3} \
  --limit "${LIMIT:-8}" --group "${GROUP:-8}" --batch-tokens "${BATCH_TOKENS:-6400}" \
  --device "${DEVICE:-mps}" --set "model.expert_cache_gib=${CACHE_GIB:-8}" \
  --out "$RUN" ${SAMPLED_ARGS:-}
rc=$?

$PY -m loopgrpo.stack_check sampled-summary --run "$RUN" --out "$OUT" || true
exit "$rc"
