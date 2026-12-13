#!/usr/bin/env bash
# step5.sh: step 5 of docs/reviews/2026-12-10-review-2.md, under docs/contract_week2.md.
#
#   1. the base model on the week-2 eval set (configs/week2_eval.yaml) at 1, 3 and 5 passes;
#   2. the 3-pass supervised arm, 60 steps, seed 0, and its eval at 3 passes;
#   3. the contract's stop rule: supervised under +8 points over the base at 3 passes on the
#      primary pool (noref 6, 8, 14) means the task or adapter is wrong; stop here;
#   4. otherwise the 3-pass RL arm, same steps and seed, and its eval at 3 passes.
#
# Readouts: runs/w2_step5/{accuracy,contrasts,training}.csv (scripts/week2_summary.py). A stage
# whose output exists is skipped, so a second launch resumes after the last finished stage.
#
# The defaults are the contract's. For a CPU dry run on the tiny model, override them:
#   STEP5_LIMIT=2 STEP5_STEPS=2 STEP5_MIN_GAIN=-1 STEP5_DEVICE=cpu \
#   STEP5_SET="--set model.id=runs/tiny_inkling --set model.revision=null --set model.dtype=float32" \
#   STEP5_TRAIN="--set model.device=cpu --heldout-limit 2" STEP5_RL="--coin-reward" bash scripts/step5.sh
set -uo pipefail
LIMIT=${STEP5_LIMIT:-200}
MIN_GAIN=${STEP5_MIN_GAIN:-0.08}
read -r -a SET <<< "${STEP5_SET:-}"
read -r -a TRAIN_EXTRA <<< "${STEP5_TRAIN:-}"
read -r -a RL_EXTRA <<< "${STEP5_RL:-}"
EVAL=(--config configs/week2_eval.yaml --limit "$LIMIT" --device "${STEP5_DEVICE:-cuda}" --experts dense
      --batch-size 4 ${SET[@]+"${SET[@]}"})
TRAIN=(--config configs/week2.yaml --set model.passes=3 --set seed=0 --max-steps "${STEP5_STEPS:-60}"
       --no-track ${SET[@]+"${SET[@]}"} ${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"})
OUT=runs/w2_step5
LOGS=$OUT/logs
mkdir -p "$LOGS"

stage() {  # name, file that marks it done, command...
  local name=$1 done=$2
  shift 2
  if [ -e "$done" ]; then echo "== $name: done already"; return 0; fi
  echo "== $name $(date -u +%H:%M:%S)"
  if ! "$@" > "$LOGS/$name.log" 2>&1; then
    echo "FAILED $name (see $LOGS/$name.log)"
    tail -20 "$LOGS/$name.log"
    exit 1
  fi
}

summary() {  # extra --arm flags
  python scripts/week2_summary.py --config configs/week2_eval.yaml --primary noref_6 noref_8 noref_14 \
    --limit "$LIMIT" --arm base=w2_base "$@" --out "$OUT" > "$LOGS/summary.log" 2>&1 || { tail -20 "$LOGS/summary.log"; exit 1; }
}

gain() {  # the value of contrasts.csv's "gain ARM@3" row
  python - "$OUT/contrasts.csv" "gain $1@3" <<'EOF'
import csv, sys
print(next(r["value"] for r in csv.DictReader(open(sys.argv[1])) if r["contrast"] == sys.argv[2]))
EOF
}

stage base_eval runs/w2_base/tf_p5.jsonl \
  python -m loopgrpo.stack_check tf "${EVAL[@]}" --passes 1 3 5 --out runs/w2_base
stage sup_train runs/w2_s5_sup_p3/adapter \
  python -m loopgrpo.train_prompt "${TRAIN[@]}" --objective supervised --name w2_s5_sup_p3
stage sup_eval runs/w2_s5_sup_p3/eval/tf_p3.jsonl \
  python -m loopgrpo.stack_check tf "${EVAL[@]}" --passes 3 --adapter runs/w2_s5_sup_p3/adapter \
  --out runs/w2_s5_sup_p3/eval

summary --arm sup3=w2_s5_sup_p3/eval
SUP=$(gain sup3)
echo "== supervised gain at 3 passes on the primary pool: $SUP"
if python -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$SUP" "$MIN_GAIN"; then
  echo "STOP: supervised under +8 points; the task or adapter is wrong (contract, step 5)"
  exit 0
fi

stage rl_train runs/w2_s5_rl_p3/adapter \
  python -m loopgrpo.train_prompt "${TRAIN[@]}" ${RL_EXTRA[@]+"${RL_EXTRA[@]}"} --objective rl --name w2_s5_rl_p3
stage rl_eval runs/w2_s5_rl_p3/eval/tf_p3.jsonl \
  python -m loopgrpo.stack_check tf "${EVAL[@]}" --passes 3 --adapter runs/w2_s5_rl_p3/adapter \
  --out runs/w2_s5_rl_p3/eval

summary --arm sup3=w2_s5_sup_p3/eval --arm rl3=w2_s5_rl_p3/eval
echo "== RL gain at 3 passes on the primary pool: $(gain rl3)"
grep -E "^(H1|gain)" "$OUT/contrasts.csv" || true
echo "== done $(date -u +%H:%M:%S)"
