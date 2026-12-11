#!/usr/bin/env bash
# step3_probe.sh: step 3 of docs/reviews/2026-12-10-review-2.md, "can a step be cheap?".
# Two training steps per row on the GPU, seconds per step and peak memory:
#   trl_recheck       today's trainer (train_grpo) on recheck only, Phase 3 batching
#   trl_recheck_big   the same with 4 prompts a generation and 8 completions a backward pass
#   po_recheck_p{1,3,5}  the prompt-once trainer (train_prompt) on recheck only
#   po_mix_p3         the prompt-once trainer on the full Phase 3 mix (long prompts), against
#                     the 165 s a step train_grpo took there (results/phase3.md)
#   *_flex            the same with model.attention=flex (results/flex_attn.md); trl_mix_p3_flex
#                     is Phase 3's own probe (165 s a step on eager)
#   trl_recheck_p1_big   today's trainer at 1 pass, against the prompt-once step at 1 pass
# `step3_probe.sh a b` runs only rows a and b; step3.csv covers every row on the volume.
# Runs on Modal: scripts/modal_app.py::run scripts/step3_probe.sh. A row that fails (out of
# memory, say) is recorded and the rest still run. Output: runs/step3/ (step3.csv, logs).
set -uo pipefail
ROWS="$*"
cd "$(dirname "$0")/.."
OUT=runs/step3
mkdir -p "$OUT/logs"
COMMON=(--max-steps 2 --heldout-limit 2 --no-track)

run() { # run <name> <module> <config> [args...]
  local name="$1" module="$2" config="$3"; shift 3
  if [ -n "$ROWS" ] && [[ " $ROWS " != *" $name "* ]]; then return; fi
  echo "== $name" >&2
  python -m "loopgrpo.$module" --config "$config" "${COMMON[@]}" --name "$name" \
    --out "$OUT/$name" "$@" > "$OUT/logs/$name.log" 2>&1
  echo "$?" > "$OUT/$name.exit"
}

run trl_recheck train_grpo configs/step3_recheck.yaml
run trl_recheck_big train_grpo configs/step3_recheck.yaml \
  --set grpo.prompts_per_generation=4 --set grpo.micro_batch=8
for p in 1 3 5; do
  run "po_recheck_p$p" train_prompt configs/step3_recheck.yaml --set "model.passes=$p"
done
run po_mix_p3 train_prompt configs/phase4_draft.yaml
FLEX=(--set model.attention=flex)
BIG=(--set grpo.prompts_per_generation=4 --set grpo.micro_batch=8)
run trl_mix_p3_flex train_grpo configs/phase4_draft.yaml "${FLEX[@]}"
run trl_recheck_big_flex train_grpo configs/step3_recheck.yaml "${BIG[@]}" "${FLEX[@]}"
run trl_recheck_p1_big train_grpo configs/step3_recheck.yaml "${BIG[@]}" --set model.passes=1
run po_recheck_p1_flex train_prompt configs/step3_recheck.yaml --set model.passes=1 "${FLEX[@]}"
run po_recheck_p3_flex train_prompt configs/step3_recheck.yaml "${FLEX[@]}"

python - "$OUT" <<'EOF'
import csv, json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for exit_file in sorted(out.glob("*.exit")):
    name = exit_file.stem
    run, log = out / name, (out / "logs" / f"{name}.log").read_text(errors="replace")
    row = {"run": name, "exit": exit_file.read_text().strip()}
    summary = run / "summary.json"
    s = json.loads(summary.read_text()) if summary.exists() else {}
    card = run / "runcard.json"
    if card.exists():
        row["passes"] = json.loads(card.read_text()).get("passes")
    row["peak_gpu_gib"] = s.get("peak_gpu_gb")
    steps = run / "train_steps.jsonl"
    if steps.exists():  # train_prompt: its own per-step timer
        secs = [json.loads(line)["seconds"] for line in steps.read_text().splitlines()]
        row["step1_s"], row["step2_s"] = secs[0], secs[-1]
    else:  # train_grpo: TRL's progress bar after the last step, as Phase 3 measured it
        rates = re.findall(r"2/2 \[[0-9:]+<[0-9:]+, *([0-9.]+)s/it\]", log.replace("\r", "\n"))
        row["step2_s"] = float(rates[-1]) if rates else None
    if row["exit"] != "0":
        tail = [ln for ln in log.splitlines() if ln.strip()][-1:]
        row["error"] = tail[0][:160] if tail else ""
    rows.append(row)
cols = ["run", "passes", "exit", "step1_s", "step2_s", "peak_gpu_gib", "error"]
with (out / "step3.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows({c: r.get(c) for c in cols} for r in rows)
print((out / "step3.csv").read_text())
sys.exit(1 if any(r["exit"] != "0" for r in rows) else 0)
EOF
