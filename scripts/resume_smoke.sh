#!/usr/bin/env bash
# The v2 trainer end to end on the tiny random-weight model (scripts/tiny_inkling.py), on CPU,
# before any GPU time: the screen filter, prompts sampled 4 at a time, checkpoints, and --resume.
#
#   scripts/resume_smoke.sh [TINY_MODEL_DIR]
#
# Run a goes 4 steps straight. Run b goes 2 steps, stops, and resumes to 4. Every output must
# match but the timings. The tiny model answers nothing right, so the reward is train_prompt's
# coin on each completion's tokens, which still gives mixed groups and a real gradient. The
# screen is made up: an item counts as mixed when a hash says so, and no other item is kept.
set -euo pipefail
cd "$(dirname "$0")/.."
TINY=${1:-runs/tiny_inkling}
OUT=runs/resume_smoke
PY=${PYTHON:-.venv/bin/python}
rm -rf "$OUT" && mkdir -p "$OUT"

"$PY" - "$OUT/items.csv" <<'EOF'
import csv, hashlib, sys
from loopgrpo import train_grpo
cfg = train_grpo.load_config("configs/week2_v2.yaml")
recs = train_grpo.build_records(cfg["train"]["tasks"], cfg["train"]["seed_base"], seed=0)
with open(sys.argv[1], "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["entry", "item_id", "passes", "n_samples", "n_correct"])
    w.writeheader()
    for r in recs:
        i = r["item"]["item_id"]
        mixed = hashlib.sha256(i.encode()).digest()[0] < 8  # about 3% of items
        for p in (1, 3, 5):
            w.writerow({"entry": r["entry"], "item_id": i, "passes": p, "n_samples": 8,
                        "n_correct": 4 if mixed and p == 3 else 0})
EOF

common=(--config configs/week2_v2.yaml --objective rl --coin-reward --heldout-limit 2
        --set model.id="$TINY" --set model.revision=null --set model.dtype=float32 --set model.device=cpu
        --set train.screen.items="$OUT/items.csv" --set train.screen.keep_no_signal=0.0
        --set grpo.checkpoint_every=2 --set eval.every_steps=2 --name resume_smoke)
"$PY" -m loopgrpo.train_prompt "${common[@]}" --max-steps 4 --out "$OUT/a" > "$OUT/a.log" 2>&1
"$PY" -m loopgrpo.train_prompt "${common[@]}" --max-steps 2 --out "$OUT/b" > "$OUT/b1.log" 2>&1
"$PY" -m loopgrpo.train_prompt "${common[@]}" --max-steps 4 --out "$OUT/b" --resume > "$OUT/b2.log" 2>&1

"$PY" - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
from safetensors.torch import load_file
out = Path(sys.argv[1])
a, b = out / "a", out / "b"
def lines(p, drop=()):
    return [{k: v for k, v in json.loads(x).items() if k not in drop} for x in p.read_text().splitlines()]
for name, drop in [("train_steps.jsonl", ("seconds", "peak_gpu_gb")), ("train_groups.jsonl", ()),
                   ("train_samples.jsonl", ()), ("heldout.jsonl", ())]:
    x, y = lines(a / name, drop), lines(b / name, drop)
    assert x == y, f"{name} differs"
    print(f"{name}: {len(x)} lines, identical")
wa, wb = (load_file(str(d / "adapter" / "adapter_model.safetensors")) for d in (a, b))
assert wa.keys() == wb.keys() and all(bool((wa[k] == wb[k]).all()) for k in wa), "adapter weights differ"
print(f"adapter: {len(wa)} tensors, identical")
sa, sb = (json.loads((d / "summary.json").read_text()) for d in (a, b))
sa.pop("step_seconds_median"), sb.pop("step_seconds_median")
assert sa == sb, "summary differs"
assert sa["max_weight_change"] > 0, "the weights never moved: the check proves nothing"
steps = lines(a / "train_steps.jsonl")
print("summary identical; max weight change", sa["max_weight_change"],
      "| drawn a step", [s["prompts_drawn"] for s in steps], "| seconds a step", [s["seconds"] for s in steps])
EOF
grep -h "screen keeps\|training items\|resumed at" "$OUT/a.log" "$OUT/b2.log"
