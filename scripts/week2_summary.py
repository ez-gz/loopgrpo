"""Week-2 readouts: docs/contract_week2.md's contrasts from the eval rows.

    uv run python scripts/week2_summary.py --config configs/week2_eval.yaml \
        --primary noref_6 noref_8 ref_6 \
        --arm base=w2_base --arm rl3=w2_rl_p3 --arm sup3=w2_sup_p3 \
        --arm rl1=w2_rl_p1_s0,w2_rl_p1_s1,w2_rl_p1_s2 --out results/week2

An arm is `base`, `rl<j>` or `sup<j>`, trained at j passes. Each of its run
directories holds `tf_p<k>.jsonl` per eval pass count k (stack_check tf); several
directories are seeds, averaged item by item. Writes (counts, or with
--metric gold_first_lp the mean teacher-forced log-probability of the right
answer's first digits, train_grpo.gold_first_lp, on the items that have one in
every cell):

    accuracy.csv    right answers by rung (and the primary pool), arm and eval passes
    contrasts.csv   the contract's contrasts on the primary pool, for every one whose
                    cells exist, with 95% paired bootstrap intervals over items;
                    `spread` rows are the SD over seeds of an arm's own-depth gain
    training.csv    prompts drawn and kept, by rung, for runs with a summary.json

The looped-layer share of each adapter's update is scripts/adapter_layers.py's.
"""
import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

RESAMPLES = 10_000
PASSES = (1, 3, 5)

Cell = tuple[str, int]  # (arm, eval passes)


def contracts(kind: str) -> dict[str, tuple[dict[Cell, int], dict[Cell, int] | None]]:
    """The primary contrasts for `kind` (rl or sup): name -> (numerator,
    denominator), each a weighted sum of cells per item. No denominator means
    the mean over items; closure divides by the base model's gap instead."""
    def a(j: int, k: int) -> Cell:
        return (f"{kind}{j}", k)

    def b(k: int) -> Cell:
        return ("base", k)

    return {
        "H1 gain at 3": ({a(3, 3): 1, b(3): -1}, None),
        "H2a closure": ({a(1, 1): 1, b(1): -1}, {b(3): 1, b(1): -1}),
        "H2a gap after training": ({a(3, 3): 1, a(1, 1): -1}, None),
        "H2 g3 - g1": ({a(3, 3): 1, b(3): -1, a(1, 1): -1, b(1): 1}, None),
        "H2b unlock g5 - g3": ({a(5, 5): 1, b(5): -1, a(3, 3): -1, b(3): 1}, None),
        "H3 transfer": ({a(5, 3): 1, a(1, 3): -1}, None),
    }


def readout(right: dict[Cell, dict[str, float]], ids: list[str], num: dict[Cell, int],
            den: dict[Cell, int] | None, rng: random.Random) -> dict:
    """sum(num) / sum(den) over items, with a bootstrap interval over items; a
    resample whose denominator is not positive has no value and is counted."""
    pairs = [(sum(c * right[k][i] for k, c in num.items()),
              sum(c * right[k][i] for k, c in den.items()) if den else 1.0) for i in ids]

    def stat(sample: list[tuple[float, float]]) -> float | None:
        d = sum(p[1] for p in sample)
        return sum(p[0] for p in sample) / d if d > 0 else None

    boots = sorted(v for v in (stat(rng.choices(pairs, k=len(pairs))) for _ in range(RESAMPLES))
                   if v is not None)
    point = stat(pairs)
    ok = len(boots) >= 0.9 * RESAMPLES
    lo, hi = (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]) if ok else (None, None)

    def r4(x: float | None) -> float | None:
        return None if x is None else round(x, 4)

    return {"n": len(ids), "value": r4(point), "lo": r4(lo), "hi": r4(hi),
            "resamples_used": round(len(boots) / RESAMPLES, 3)}


def own_gain_spread(seeds: dict[Cell, list[dict[str, float]]], base: dict[Cell, dict[str, float]],
                    ids: list[str]) -> list[dict]:
    """For each trained arm with 2+ seeds: the SD over seeds of its gain over
    the base at its own depth, on `ids`."""
    out = []
    for (arm, k), runs in sorted(seeds.items()):
        if arm == "base" or k != int(arm.removeprefix("rl").removeprefix("sup")) or len(runs) < 2:
            continue
        gains = [sum(r[i] - base[("base", k)][i] for i in ids) / len(ids) for r in runs]
        out.append({"contrast": f"spread {arm}@{k}", "n": len(ids),
                    "value": round(statistics.stdev(gains), 4),
                    "note": "per seed: " + ", ".join(f"{g:+.4f}" for g in gains)})
    return out


def load(runs: Path, arms: dict[str, list[str]], items: set[str],
         metric: str = "reward") -> dict[Cell, list[dict[str, float]]]:
    """seeds[(arm, k)] = one {item_id: value} per run directory (reward: 0 or 1),
    for every pass count all of the arm's directories were evaluated at. Rows
    whose metric is missing (None) are left out."""
    seeds = {}
    for arm, dirs in arms.items():
        for k in PASSES:
            files = [runs / d / f"tf_p{k}.jsonl" for d in dirs]
            if not all(f.exists() for f in files):
                continue
            seeds[(arm, k)] = []
            for f in files:
                rows = [json.loads(x) for x in f.read_text().splitlines()]
                if {r["item_id"] for r in rows} != items:
                    raise SystemExit(f"{f}: its items are not the eval config's")
                seeds[(arm, k)].append({r["item_id"]: float(r[metric]) for r in rows
                                        if r.get(metric) is not None})
    return seeds


def summarize(seeds: dict[Cell, list[dict[str, float]]], group: dict[str, str],
              primary: list[str], rng: random.Random) -> tuple[list[dict], list[dict]]:
    common = set.intersection(*(set(r) for rs in seeds.values() for r in rs))
    right = {c: {i: sum(r[i] for r in rs) / len(rs) for i in common} for c, rs in seeds.items()}
    members = defaultdict(list)
    for i, g in group.items():
        if i in common:
            members[g].append(i)
    pool = [i for g in primary for i in members[g]]
    sets = dict(members) | {"primary pool": pool}
    accuracy = [{"group": g, "arm": arm, "eval_passes": k, "n": len(ids),
                 "accuracy": round(sum(right[(arm, k)][i] for i in ids) / len(ids), 4)}
                for g, ids in sets.items() for arm, k in sorted(right)]
    contrasts = []
    for kind in ("rl", "sup"):
        for name, (num, den) in contracts(kind).items():
            if all(c in right for c in [*num, *(den or {})]):
                contrasts.append({"contrast": name, "objective": kind, **readout(right, pool, num, den, rng)})
    for arm, k in sorted(right):
        if arm != "base" and ("base", k) in right:
            contrasts.append({"contrast": f"gain {arm}@{k}", "objective": arm.rstrip("0123456789"),
                              **readout(right, pool, {(arm, k): 1, ("base", k): -1}, None, rng)})
    contrasts += own_gain_spread(seeds, right, pool)
    return accuracy, contrasts


def training(runs: Path, arms: dict[str, list[str]]) -> list[dict]:
    out = []
    for arm, dirs in arms.items():
        for d in dirs:
            # an eval directory sits inside its training run: runs/NAME/eval
            f = next((g for g in (runs / d / "summary.json", runs / d / ".." / "summary.json")
                      if g.exists()), None)
            if f is None:
                continue
            s = json.loads(f.read_text())
            drawn, kept = s.get("drawn_by_rung", {}), s.get("kept_by_rung", {})
            out += [{"arm": arm, "run": d, "rung": r, "drawn": n, "kept": kept.get(r, 0)}
                    for r, n in sorted(drawn.items())]
    return out


def write(path: Path, table: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in table for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)
    print(f"{path}  {len(table)} rows")


def main() -> None:
    from loopgrpo import stack_check

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--primary", nargs="+", required=True, help="eval tasks pooled for the contrasts")
    p.add_argument("--arm", action="append", required=True, help="name=run_dir[,run_dir...]")
    p.add_argument("--runs", default="runs", type=Path)
    p.add_argument("--limit", default=200, type=int)
    p.add_argument("--out", default="results/week2", type=Path)
    p.add_argument("--metric", default="reward", choices=("reward", "gold_first_lp"),
                   help="gold_first_lp: rows from evals run after it was added")
    args = p.parse_args()
    arms = {a.split("=")[0]: a.split("=")[1].split(",") for a in args.arm}
    cfg = stack_check.config(argparse.Namespace(config=args.config, set=None))
    group = {r["item"]["item_id"]: r["entry"] for r in stack_check.records(cfg, args.limit)}
    missing = set(args.primary) - set(group.values())
    if missing:
        raise SystemExit(f"--primary names tasks the config does not have: {sorted(missing)}")
    seeds = load(args.runs, arms, set(group), args.metric)
    accuracy, contrasts = summarize(seeds, group, args.primary, random.Random(0))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "accuracy.csv", accuracy)
    write(args.out / "contrasts.csv", contrasts)
    write(args.out / "training.csv", training(args.runs, arms))


if __name__ == "__main__":
    main()
