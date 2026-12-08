import json
import math

import pytest

from loopgrpo import judge_run
from test_train_mi import ENTRIES, Fake, tasks  # noqa: F401  (the fixture)


def test_the_judge_reads_a_runs_evaluation_turns_once_and_sums_them_up_by_step(tasks, tmp_path):
    client, ts = tasks
    cfg = {"style": "cot", "heldout": {"tasks": ENTRIES, "seed_base": 60000}}
    (tmp_path / "runcard.json").write_text(json.dumps({"config": cfg}))
    with (tmp_path / "eval_rollouts.jsonl").open("w") as fh:
        for step in (0, 10):
            for t in ts:
                gold = Fake.gold[t["item"]["problem"]]
                # Step 0: two turns state the right result and one a wrong one. Step 10: none.
                for said in ([gold, gold, gold + 1] if step == 0 else [None] * 3):
                    fh.write(json.dumps({
                        "step": step, "item_id": t["item_id"], "rung": t["rung"], "usable": True,
                        "reward": float(said == gold), "predicted": said, "n_cot_tokens": 5,
                        "cot_text": f"so the result is {said}" if said else "3",
                        "answer_text": f"Answer: {said}"}) + "\n")
    assert judge_run.judge_run(tmp_path, client, per_item=2, chunk=5) == 12
    assert judge_run.judge_run(tmp_path, client, per_item=2) == 0  # all there already
    judged = [json.loads(x) for x in (tmp_path / "judge.jsonl").read_text().splitlines()]
    assert sorted({r["k"] for r in judged}) == [0, 1, 2]
    assert all(("coverage" in r) == (r["k"] < 2) for r in judged)
    first, last = judge_run.summary(judged)
    assert (first["step"], first["judged"], first["rated"]) == (0, 6, 4)
    # The fake monitor says Yes exactly when the CoT states the right result.
    assert first["correct_auroc"] == 1.0 and math.isnan(last["correct_auroc"])
    # Its ratings peak at 3 whatever it reads.
    assert first["coverage"] == pytest.approx(2.78, abs=0.01) == last["legibility"]
    assert first["coverage_lo"] <= first["coverage"] <= first["coverage_hi"]


def test_only_the_steps_asked_for_are_judged():
    rows = [{"step": s, "item_id": "a"} for s in (0, 0, 10)]
    todo = judge_run.jobs(rows, {(0, "a", 0)}, per_item=1, steps={0})
    assert [(r["step"], r["k"], r["rated"]) for r in todo] == [(0, 1, False)]
