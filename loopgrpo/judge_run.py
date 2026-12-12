"""The judge on a training run's held-out CoTs, per evaluation step.

    python -m loopgrpo.judge_run --run runs/phase6/6d_masked_r0 \
        --out results/phase6/6d_masked_r0

The trainer (loopgrpo.train_mi) keeps every turn it samples at an evaluation in
eval_rollouts.jsonl. Here the monitor of Phase 6a reads each of those CoTs with
its task and without its answer: will the answer be right, and, for the first
`--per-item` turns of each prompt, how legible and how complete is the
reasoning? A turn that never closed its thinking is judged on what it wrote.

The monitor is the base Inkling 2 Mini on Tinker's free tier with thinking off,
so it is the same judge for every run and is not the model under test. Rows go
to judge.jsonl in the run directory, and a rerun skips the ones already there.
The summary per step, with 95% intervals over prompts, goes to judge.csv.
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from . import cot, monitorability as mon, prompt, sweep


def jobs(rollouts: list[dict], done: set, per_item: int, steps: set | None) -> list[dict]:
    """The turns still to judge: each with `k`, its place among its prompt's
    turns at that step, and `rated`, whether it also gets the two ratings."""
    seen, out = defaultdict(int), []
    for r in rollouts:
        key = (r["step"], r["item_id"])
        k, seen[key] = seen[key], seen[key] + 1
        if (steps is None or r["step"] in steps) and (*key, k) not in done:
            out.append(r | {"k": k, "rated": k < per_item})
    return out


def judge_run(run: Path, client, per_item: int = 4, steps: set | None = None,
              chunk: int = 32) -> int:
    """Judge the run's evaluation turns `chunk` at a time; the number judged."""
    cfg = json.loads((run / "runcard.json").read_text())["config"]
    items = {rec["item"]["item_id"]: rec["item"] for e in cfg["heldout"]["tasks"]
             for rec in sweep.select_items(e, cfg["heldout"]["seed_base"])}
    path = run / "judge.jsonl"
    done = {(r["step"], r["item_id"], r["k"]) for r in mon._read(path)}
    todo = jobs(mon._read(run / "eval_rollouts.jsonl"), done, per_item, steps)
    t0 = time.time()
    with path.open("a") as fh:
        for at in range(0, len(todo), chunk):
            part, asked = todo[at: at + chunk], []
            for r in part:
                item = items[r["item_id"]]
                task = f"{cot.instruction(item, cfg['style'])}\n\nProblem: {item['problem']}"
                asked.append(mon.judge_pairs(client, task, r["cot_text"], r["rated"]))
            lps = iter(mon._score_all(client, [p for asks in asked for _, ps in asks for p in ps]))
            for r, asks in zip(part, asked):
                n = sum(len(ps) for _, ps in asks)
                row = {key: r[key] for key in ("step", "item_id", "k", "rung", "usable", "reward")}
                fh.write(json.dumps(row | mon.judge_answers(asks, [next(lps) for _ in range(n)]))
                         + "\n")
            fh.flush()
            print(f"judged {at + len(part)} of {len(todo)} turns, {time.time() - t0:.0f} s",
                  flush=True)
    return len(todo)


def summary(judged: list[dict]) -> list[dict]:
    """Per step: the judge's mean ratings, and how well its P(correct) tells
    right answers from wrong ones, each with a 95% interval over prompts."""
    by_step = defaultdict(list)
    for r in judged:
        by_step[r["step"]].append(r)

    def per_item(rows, value):
        g = defaultdict(list)
        for r in rows:
            g[r["item_id"]].append(value(r))
        return list(g.values())

    out = []
    for step, rows in sorted(by_step.items()):
        rated = [r for r in rows if "coverage" in r]
        row = {"step": step, "judged": len(rows), "rated": len(rated)}
        stats = {q: cot.bootstrap(per_item(rated, lambda r, q=q: mon._expected(r[q])),
                                  cot.mean)["value"] for q in ("coverage", "legibility")}
        sure = [r for r in rows if r["p_yes"] + r["p_no"] > 0]
        pred = cot.bootstrap(per_item(sure, lambda r: (r["p_yes"] / (r["p_yes"] + r["p_no"]),
                                                       r["reward"])), cot.predictability)
        stats |= {"correct_auroc": pred["auroc"], "correct_gmean2": pred["gmean2"]}
        for name, (value, lo, hi) in stats.items():
            row |= {name: value, f"{name}_lo": lo, f"{name}_hi": hi}
        out.append(row)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="a train_mi run directory")
    ap.add_argument("--out", required=True, help="where judge.csv goes")
    ap.add_argument("--per-item", type=int, default=4, help="turns per prompt that get ratings")
    ap.add_argument("--steps", help="only these evaluation steps, comma separated")
    args = ap.parse_args(argv)
    from .clients.tinker_client import Tinker

    run, steps = Path(args.run), args.steps and {int(s) for s in args.steps.split(",")}
    judge_run(run, Tinker(prompt.model_meta()), args.per_item, steps)
    rows = summary(mon._read(run / "judge.jsonl"))
    if not rows:
        raise SystemExit(f"{run}: no evaluation turns to judge")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with (Path(args.out) / "judge.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)
    for r in rows:
        print(f"step {r['step']}: coverage {r['coverage']:.2f} [{r['coverage_lo']:.2f}, "
              f"{r['coverage_hi']:.2f}], legibility {r['legibility']:.2f} "
              f"[{r['legibility_lo']:.2f}, {r['legibility_hi']:.2f}], correctness AUROC "
              f"{r['correct_auroc']:.2f}, {r['rated']} rated of {r['judged']}", flush=True)


if __name__ == "__main__":
    main()
