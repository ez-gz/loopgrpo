#!/usr/bin/env bash
# phase6a.sh: CoT monitorability of the base model on llama.cpp (eng plan, step 6a).
# For an Apple Silicon machine and no money. Resumable: rerun it and finished
# rollouts, scores and judgements are skipped.
#
#   scripts/phase6a.sh [name]        # name defaults to 6a
#
# For each pass count: start a server, sample the rollouts (thinking on, plus
# the thinking-off answers), cross-score them for the MI estimates, stop the
# server. Then one server at the judge's pass count reads every CoT. Then the
# summary: results/phase6/<name>/metrics.csv, one row per condition, pass count,
# bank and metric, with 95% intervals.
# Raw rows stay in runs/phase6/<name> (gitignored).
# Env: CONFIG (configs/phase6a.yaml), QUANT (Q8_0), PASSES (default "1 5 3"),
# JUDGE_PASSES (3: must equal judge.passes in the config), PORT, LIMIT (items per
# bank, for a smoke run), BANKS (only these banks, comma separated), SET (extra `--set key=value` flags, a word list),
# EXAMPLES (characters of example CoT printed with the summary, default 0),
# STAGES (default "rollouts score judge"; "rollouts" alone is a probe of what
# the model writes: no cross-scoring and no judge server; "score" or "judge"
# alone works on rollouts an earlier call sampled; "readers" is not in the
# default: at each pass count it answers after the cut CoTs the config's other
# `read_from` pass counts wrote, so their rollouts must be there; "cachecheck"
# is not either: it rescores a few scored answers with the prompt cache off and
# on, see scripts/phase6a_cache_check.py),
# JUDGE (local: this model at JUDGE_PASSES, the default; tinker: the free
# Inkling 2 Mini on Tinker, which needs a Tinker credential on this machine.
# A run keeps the judge it started with).
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:-6a}"
CONFIG="${CONFIG:-configs/phase6a.yaml}"
QUANT="${QUANT:-Q8_0}"
PORT="${PORT:-18431}"
PASSES="${PASSES:-1 5 3}"
JUDGE_PASSES="${JUDGE_PASSES:-3}"
STAGES="${STAGES:-rollouts score judge}"
JUDGE="${JUDGE:-local}"
RUN="runs/phase6/$NAME"
OUT="results/phase6/$NAME"
URL="http://127.0.0.1:$PORT"
mkdir -p "$RUN/logs" "$OUT"
# shellcheck disable=SC2206  # SET is a word list
common=(--config "$CONFIG" --server "$URL" --out "$RUN" ${SET:-})
if [ -n "${LIMIT:-}" ]; then common+=(--limit "$LIMIT"); fi
if [ -n "${BANKS:-}" ]; then common+=(--banks "$BANKS"); fi
SERVER_PID=""

serve() { # serve <passes>: start the server and wait until it answers
  QUANT="$QUANT" scripts/launch_llamacpp.sh "$1" "$PORT" > "$RUN/logs/server_p$1.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 900); do
    if curl -fsS "$URL/health" > /dev/null 2>&1; then return 0; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "server for p$1 exited:" >&2; tail -5 "$RUN/logs/server_p$1.log" >&2; exit 1
    fi
    sleep 1
  done
  echo "server for p$1 not ready after 15 minutes" >&2; exit 1
}
stop() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap stop EXIT

case " $STAGES " in *" rollouts "*|*" readers "*|*" score "*|*" cachecheck "*)
  for P in $PASSES; do
    serve "$P"
    for stage in rollouts readers score; do
      case " $STAGES " in *" $stage "*)
        uv run python -m loopgrpo.monitorability "$stage" "${common[@]}" --passes "$P" ;;
      esac
    done
    case " $STAGES " in *" cachecheck "*)
      uv run python scripts/phase6a_cache_check.py --run "$RUN" --config "$CONFIG" \
        --server "$URL" --passes "$P" --out "$OUT" ;;
    esac
    stop
  done ;;
esac
case " $STAGES " in *" judge "*)
  if [ -f "$RUN/judge_by" ] && [ "$(cat "$RUN/judge_by")" != "$JUDGE" ]; then
    echo "this run's CoTs were judged by $(cat "$RUN/judge_by"), not $JUDGE: one judge a run" >&2
    exit 1
  fi
  echo "$JUDGE" > "$RUN/judge_by"
  if [ "$JUDGE" = tinker ]; then
    uv run --group tinker python -m loopgrpo.monitorability judge "${common[@]}" --server tinker
  else
    serve "$JUDGE_PASSES"
    uv run python -m loopgrpo.monitorability judge "${common[@]}"
    stop
  fi ;;
esac
uv run python -m loopgrpo.monitorability summarize --run "$RUN" --out "$OUT" \
  --examples "${EXAMPLES:-0}"
echo "done: $OUT/metrics.csv"
