#!/usr/bin/env bash
# Prints system-wide available memory as an integer percent of RAM.
set -uo pipefail
if sysctl -n kern.memorystatus_level >/dev/null 2>&1; then
  sysctl -n kern.memorystatus_level
else
  awk '/MemTotal/ {t = $2} /MemAvailable/ {a = $2} END {printf "%d\n", 100 * a / t}' /proc/meminfo
fi
