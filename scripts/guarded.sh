#!/usr/bin/env bash
# guarded.sh <need_gib> <timeout_min> <command> [args...]
# Run a memory-heavy command on a shared machine without hurting it.
#   - Refuses to start (exit 3) unless <need_gib> plus the floor is available
#     right now. GPU memory on Apple Silicon is wired: a model that does not fit
#     pushes every other process to swap.
#   - Kills the command if available memory falls below the floor
#     (mem_watchdog.sh) or it runs longer than <timeout_min>. Either way the
#     exit code is 143.
# The command must be the process itself (`.venv/bin/python ...`, not `uv run`),
# so that killing it frees the memory.
# Env: LOOPGRPO_MIN_FREE_PCT, the floor as a percent of RAM (default 20).
set -uo pipefail
NEED_GIB="${1:?usage: guarded.sh <need_gib> <timeout_min> <command> [args...]}"
TIMEOUT_MIN="${2:?usage: guarded.sh <need_gib> <timeout_min> <command> [args...]}"
shift 2
FLOOR="${LOOPGRPO_MIN_FREE_PCT:-20}"
here="$(cd "$(dirname "$0")" && pwd)"

ram_gib=$(( $(sysctl -n hw.memsize 2>/dev/null || awk '/MemTotal/ {print $2 * 1024}' /proc/meminfo) >> 30 ))
free_pct=$("$here/mem_free_pct.sh")
need_pct=$((NEED_GIB * 100 / ram_gib + FLOOR))
echo "guarded: needs ${need_pct}% of ${ram_gib} GiB available, ${free_pct}% is" >&2
if [ "$free_pct" -lt "$need_pct" ]; then
  echo "guarded: refusing, ${NEED_GIB} GiB plus ${FLOOR}% headroom does not fit in available memory" >&2
  exit 3
fi

"$@" &
pid=$!
"$here/mem_watchdog.sh" "$pid" "$FLOOR" &
( # the time limit; ends by itself once the command has
  end=$((SECONDS + TIMEOUT_MIN * 60))
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$SECONDS" -ge "$end" ]; then
      echo "guarded: time limit of ${TIMEOUT_MIN} min reached, stopping" >&2
      kill "$pid"
      break
    fi
    sleep 5
  done
) &
wait "$pid"
rc=$?
if [ "$rc" = 143 ]; then
  echo "guarded: stopped by the memory watchdog or the time limit" >&2
fi
exit "$rc"
