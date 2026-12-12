#!/usr/bin/env bash
# phase6a_cold.sh <passes>: sample run 6a's cut answers again with the prompt cache off.
#
# The cache check (scripts/phase6a_cache_check.py) found that through the slot cache a
# minority of answer tokens get a log-prob that depends on what the cache held; with the
# cache off the log-probs repeat exactly. The cut answers of run 6a were sampled through
# the cache. This takes the same whole CoTs and thinking-off answers (copied, not sampled
# again) and samples the cut answers afresh, same seeds, cache off, into run 6a_cold.
# Accuracy by cut there against run 6a says whether the cache matters to it.
# Env: FROM (6a), NAME (6a_cold), CONFIG (configs/phase6a_cuts.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
P="${1:?usage: phase6a_cold.sh <passes>}"
FROM="${FROM:-6a}"
NAME="${NAME:-6a_cold}"
SRC="runs/phase6/$FROM/p$P/rollouts.jsonl"
DST="runs/phase6/$NAME/p$P/rollouts.jsonl"
[ -s "$SRC" ] || { echo "no rollouts at $SRC" >&2; exit 1; }
mkdir -p "$(dirname "$DST")"
if [ ! -s "$DST" ]; then
  uv run python -m loopgrpo.monitorability copy-uncut --src "$SRC" --dst "$DST"
fi
CONFIG="${CONFIG:-configs/phase6a_cuts.yaml}" STAGES=rollouts PASSES="$P" \
  SET="--set cache_prompt=false" scripts/phase6a.sh "$NAME"
