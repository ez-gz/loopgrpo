#!/usr/bin/env bash
# mem_watchdog.sh <pid> [min_free_pct]
# Kills <pid> if system-wide available memory falls below the floor (default
# 20%), polling every second, so a model server cannot push a shared machine
# into swap. Exits 0 when the process ends by itself, 4 if it had to kill it.
# The floor is high on purpose: a 12% floor polled every 5 s let a 17.6 GB Metal
# load push 10 GB of other processes to swap before it fired (2026-12-05).
set -uo pipefail
pid="${1:?usage: mem_watchdog.sh <pid> [min_free_pct]}"
floor="${2:-20}"
cd "$(dirname "$0")"

while kill -0 "$pid" 2>/dev/null; do
  free=$(./mem_free_pct.sh)
  if [ -n "$free" ] && [ "$free" -lt "$floor" ]; then
    echo "$(date '+%F %T') available memory ${free}% < ${floor}%: killing $pid" >&2
    kill "$pid"
    exit 4
  fi
  sleep 1
done
