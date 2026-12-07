#!/usr/bin/env bash
# Unpack the harness's sealed banks and apply its own patch, in place, inside
# the pinned submodule. Idempotent. Shared by scripts/setup.sh and the Modal
# image (scripts/modal_app.py), which holds the submodule's tracked files only.
set -euo pipefail
cd "$(dirname "$0")/../third_party/nocot-bench"

# The sealed banks ship in a password-protected archive. The password is public
# (harness README); it only keeps items out of web crawls. The unpacked files
# are gitignored inside the submodule and must never be copied into this repo.
if [ ! -d data/ncri ]; then
  if command -v sha256sum > /dev/null; then sum=(sha256sum); else sum=(shasum -a 256); fi
  "${sum[@]}" -c data/NOCOT_DATA_ZIP.sha256
  unzip -q -o -P lantern-orchard-pebble data/nocot_data.zip
fi

# The harness's own patch: NOCOT_API points nocot.run at a local server.
if ! git apply --reverse --check varloop/run_py.diff 2>/dev/null; then
  git apply varloop/run_py.diff
fi
