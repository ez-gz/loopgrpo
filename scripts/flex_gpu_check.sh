#!/usr/bin/env bash
# FlexAttention on a GPU: the tests' gradient checks (skipped on CPU), then
# before/after timing and memory for one attention layer and for the whole
# model. Run on Modal from a clean tree:
#   LOOPGRPO_TIMEOUT_MIN=30 uvx --from modal==1.7.0 modal run scripts/modal_app.py::job \
#       --cmd "scripts/flex_gpu_check.sh"
# Results: runs/flex_check/ on the runs volume (pytest.txt, layer.csv, model.csv, model_check.json).
set -uo pipefail
out=runs/flex_check
mkdir -p "$out"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
python -m pytest -q tests/test_flex_attn.py 2>&1 | tail -30 | tee "$out/pytest.txt"
tests=${PIPESTATUS[0]}
python scripts/bench_flex_attn.py --lens 1907 2662 --batches 1 2 4 8 16 --out "$out/layer.csv" 2>&1 \
  | grep -v -i warn | tee "$out/layer.log"
layer=${PIPESTATUS[0]}
python scripts/bench_flex_model.py --passes 3 --lens 1907 2662 --prefill-batch 8 --train-batches 2 4 \
  --out "$out/model.csv" 2>&1 | grep -v -i warn | tee "$out/model.log"
model=${PIPESTATUS[0]}
echo "exit codes: tests $tests, layer bench $layer, model bench $model" | tee "$out/exit.txt"
[ "$tests" = 0 ] && [ "$layer" = 0 ] && [ "$model" = 0 ]
