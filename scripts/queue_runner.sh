#!/usr/bin/env bash
# queue_runner.sh: run the jobs listed for this machine, one at a time, then
# keep polling the repo for more. Lets work be queued through git while nobody
# is at the keyboard.
#
#   git fetch && git checkout queue-64gb && scripts/queue_runner.sh 64gb
#
# Jobs live in queue/<name>.jobs on branch queue-<name>, one per line:
#   job-name|command to run from the repo root
# Each job runs once. Its log goes to runs/queue/<name>/<job>.log (gitignored).
# When a job ends, everything it wrote under results/ plus the tail of its log
# is committed and pushed to branch results-<name>, so the outcome can be read
# remotely. Raw rows under runs/ never leave the machine.
#
# This runs whatever commands are pushed to that branch of this private repo,
# and pushes with this machine's git credentials. Stop it with Ctrl-C.
# Env: BRANCH (default queue-<name>), POLL seconds (default 300), PUSH=0 to
# keep results local.
set -uo pipefail
cd "$(dirname "$0")/.."

main() {
  local queue="${1:?usage: queue_runner.sh <name>}"
  local branch="${BRANCH:-queue-$queue}" poll="${POLL:-300}" push="${PUSH:-1}"
  local state="runs/queue/$queue" name cmd rc ran
  mkdir -p "$state"
  # Keep a Mac awake for as long as this script lives.
  if command -v caffeinate > /dev/null 2>&1; then caffeinate -i -w $$ & fi
  while true; do
    # Merge, not checkout: result commits from earlier jobs stay in the tree.
    if ! { git fetch -q origin "$branch" && git merge -q --no-edit "origin/$branch"; }; then
      git merge --abort 2> /dev/null
      echo "could not update from origin/$branch; using the tree as it is" >&2
    fi
    ran=0
    while IFS='|' read -r name cmd; do
      case "$name" in ''|'#'*) continue ;; esac
      if [ -e "$state/$name.done" ] || [ -e "$state/$name.failed" ]; then continue; fi
      echo "[$(date '+%F %T')] start $name: $cmd"
      bash -c "$cmd" > "$state/$name.log" 2>&1 < /dev/null
      rc=$?
      if [ "$rc" = 0 ]; then echo "$rc" > "$state/$name.done"; else echo "$rc" > "$state/$name.failed"; fi
      echo "[$(date '+%F %T')] end $name: exit $rc"
      if [ "$push" = 1 ]; then publish "$queue" "$name" "$rc" "$state/$name.log"; fi
      ran=1
      break # re-read the queue: it may have changed while the job ran
    done < "queue/$queue.jobs"
    if [ "$ran" = 0 ]; then sleep "$poll"; fi
  done
}

publish() { # publish <queue> <job> <exit code> <log>: results/ and the log tail, to results-<queue>
  local queue="$1" name="$2" rc="$3" log="$4"
  mkdir -p "results/queue/$queue"
  tail -n 150 "$log" > "results/queue/$queue/$name.log.tail"
  git add -A results
  if git commit -q -m "results: $name on $queue (exit $rc)"; then
    git push -q origin "HEAD:refs/heads/results-$queue" || echo "push failed for $name" >&2
  else
    echo "nothing to commit for $name" >&2
  fi
}

main "$@"; exit $?
