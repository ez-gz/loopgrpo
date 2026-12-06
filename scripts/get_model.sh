#!/usr/bin/env bash
# get_model.sh [QUANT]  ->  prints the local path of the pinned GGUF.
# QUANT is Q8_0 (default: near-lossless, 27.8 GB, the only quant whose numbers
# we report) or IQ4_NL (17.6 GB, 4-bit experts: pipeline smoke tests only).
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/pins.env
QUANT="${1:-Q8_0}"
HF_HUB_DISABLE_TELEMETRY=1 uvx --quiet --from huggingface_hub hf download "$GGUF_REPO" \
  "TML-d24-varloop-research-$QUANT.gguf" --revision "$GGUF_REV" 2>/dev/null | tail -1 \
  | sed 's/^path=//'
