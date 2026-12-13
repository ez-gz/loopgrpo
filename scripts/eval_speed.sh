#!/usr/bin/env bash
# eval_speed.sh: greedy eval throughput by attention and batch size, for step 4's contract
# (one batch size for every eval). The same items at 3 passes under each setting; prints
# seconds, peak memory, accuracy, and how many answers differ from the first setting's.
#
#   scripts/eval_speed.sh [LIMIT]     # held-out items per task of configs/p1_twin_eval.yaml
set -uo pipefail
LIMIT="${1:-12}"
OUT=runs/eval_speed
mkdir -p "$OUT"
for v in eager_b4 eager_b16 flex_b16 flex_b32; do
  attn="${v%_b*}"; batch="${v#*_b}"
  echo "== $v" >&2
  python -m loopgrpo.stack_check tf --config configs/p1_twin_eval.yaml --passes 3 --limit "$LIMIT" \
    --device cuda --experts dense --batch-size "$batch" --set "model.attention=$attn" \
    --out "$OUT/$v" > "$OUT/$v.log" 2>&1 || echo "FAILED $v (see $OUT/$v.log)" >&2
done
python - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
first = None
for v in ["eager_b4", "eager_b16", "flex_b16", "flex_b32"]:
    rows, meta = out / v / "tf_p3.jsonl", out / v / "tf_p3.meta.json"
    if not meta.exists():
        print(f"{v:10s} failed"); continue
    m = json.loads(meta.read_text())
    ans = {r["item_id"]: (r.get("predicted"), r["reward"]) for r in map(json.loads, rows.read_text().splitlines())}
    first = first or ans
    differ = sum(ans[k][0] != first[k][0] for k in ans if k in first)
    acc = sum(r for _, r in ans.values()) / len(ans)
    print(f"{v:10s} n {m['n']}  eval_s {m['eval_s']:4d}  peak_gib {m['memory_gib']}  "
          f"accuracy {acc:.3f}  answers differing from eager_b4 {differ}")
EOF
