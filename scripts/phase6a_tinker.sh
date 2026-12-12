#!/usr/bin/env bash
# phase6a_tinker.sh: the Phase 6a measurements on Tinker's free Inkling 2 Mini.
# That model runs three passes and nothing else, so this gives the 3-pass column
# only; 1 and 5 passes need the research checkpoint (scripts/phase6a.sh).
# Resumable, like phase6a.sh. Costs $0: the client refuses any model id that is
# not the free one.
#
#   scripts/phase6a_tinker.sh [name]     # name defaults to 6a_tinker
#
# Env: CONFIG (configs/phase6a_mix.yaml), LIMIT, BANKS, SET, EXAMPLES, STAGES:
# as in phase6a.sh. The config's judge.passes must be 3.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:-6a_tinker}"
CONFIG="${CONFIG:-configs/phase6a_mix.yaml}"
STAGES="${STAGES:-rollouts score judge}"
RUN="runs/phase6/$NAME"
OUT="results/phase6/$NAME"
mkdir -p "$RUN" "$OUT"
# shellcheck disable=SC2206  # SET is a word list
common=(--config "$CONFIG" --server tinker --out "$RUN" ${SET:-})
if [ -n "${LIMIT:-}" ]; then common+=(--limit "$LIMIT"); fi
if [ -n "${BANKS:-}" ]; then common+=(--banks "$BANKS"); fi
run() { uv run --group tinker python -m loopgrpo.monitorability "$@"; }
for stage in rollouts score; do
  case " $STAGES " in *" $stage "*) run "$stage" "${common[@]}" --passes 3 ;; esac
done
case " $STAGES " in *" judge "*) run judge "${common[@]}" ;; esac
run summarize --run "$RUN" --out "$OUT" --examples "${EXAMPLES:-0}"
echo "done: $OUT/metrics.csv"
