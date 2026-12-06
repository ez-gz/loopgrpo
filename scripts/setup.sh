#!/usr/bin/env bash
# Idempotent setup. After it: the harness submodule is at its pinned commit with
# its data unpacked and its own run_py.diff applied, the Python env exists, and
# the pinned llama.cpp release, the model's tokenizer metadata and the GSM8K
# test split (loop-flag prompts) are cached.
# Downloads no weights; see scripts/get_model.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/pins.env
CACHE="${LOOPGRPO_CACHE:-$HOME/.cache/loopgrpo}"
NB=third_party/nocot-bench

git submodule update --init "$NB"
have=$(git -C "$NB" rev-parse HEAD)
if [ "$have" != "$NOCOT_BENCH_SHA" ]; then
  echo "nocot-bench is at $have, pinned $NOCOT_BENCH_SHA" >&2
  exit 1
fi

# The sealed banks ship in a password-protected archive. The password is public
# (harness README); it only keeps items out of web crawls. The unpacked files
# are gitignored inside the submodule and must never be copied into this repo.
if [ ! -d "$NB/data/ncri" ]; then
  (cd "$NB" && shasum -a 256 -c data/NOCOT_DATA_ZIP.sha256 \
    && unzip -q -o -P lantern-orchard-pebble data/nocot_data.zip)
fi

# The harness's own patch: NOCOT_API points nocot.run at a local server.
if ! git -C "$NB" apply --reverse --check varloop/run_py.diff 2>/dev/null; then
  git -C "$NB" apply varloop/run_py.diff
fi

uv sync

dest="$CACHE/llama.cpp/$LLAMA_CPP_TAG"
if [ ! -x "$dest/llama-server" ]; then
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) asset="llama-$LLAMA_CPP_TAG-bin-macos-arm64.tar.gz" ;;
    *) echo "no pinned llama.cpp binary for this platform: build $LLAMA_CPP_TAG" \
         "with Metal/CUDA and put llama-server in $dest" >&2; exit 1 ;;
  esac
  tmp=$(mktemp -d)
  curl -fsSL -o "$tmp/$asset" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_CPP_TAG/$asset"
  tar -xzf "$tmp/$asset" -C "$tmp"
  srv=$(find "$tmp" -name llama-server -type f | head -1)
  mkdir -p "$dest"
  cp -R "$(dirname "$srv")"/. "$dest"/
  rm -rf "$tmp"
fi

meta="$CACHE/model_meta/$MODEL_REV"
mkdir -p "$meta"
for f in tokenizer_config.json chat_template.jinja config.json; do
  [ -s "$meta/$f" ] || curl -fsSL -o "$meta/$f" \
    "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$f"
done

gsm="$CACHE/gsm8k/$GSM8K_SHA/test.jsonl"
if [ ! -s "$gsm" ]; then
  mkdir -p "$(dirname "$gsm")"
  curl -fsSL -o "$gsm" \
    "https://raw.githubusercontent.com/openai/grade-school-math/$GSM8K_SHA/grade_school_math/data/test.jsonl"
fi
echo "$GSM8K_SHA256  $gsm" | shasum -a 256 -c - > /dev/null

echo "setup ok: nocot-bench ${have:0:7}, llama.cpp $LLAMA_CPP_TAG at $dest, model meta at $meta"
