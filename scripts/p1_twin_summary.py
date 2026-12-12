"""Step 1 tables: the 30-step adapter trained at 1 pass beside the one trained at 3.

Three models (the base, `a3` = p3_smoke trained at 3 passes, `a1` = p3_smoke_p1
trained at 1 pass) answered the same 480 held-out items at 1, 3 and 5 passes,
greedy (configs/p1_twin_eval.yaml). Their rows are fetched with

    for d in twin_base twin_a3 twin_a1; do for p in 1 3 5; do
      modal volume get --force loopgrpo-runs $d/tf_p$p.jsonl runs/$d/; done; done

and this writes results/p1_twin/ (counts per group, never per sample):

    accuracy.csv    right answers per group of items, model and eval pass count
    contrasts.csv   paired differences, each with a bootstrap interval over items
    training.csv    reward and share of groups with signal, by thirds of each run

The contrasts were fixed before either adapter was evaluated here. The primary
one is `closure` on recon:tier1: of the base model's gain from 1 to 3 passes,
the share that training at 1 pass recovers, (a1 at 1 - base at 1) / (base at 3
- base at 1). `left_after_training` is what a 3-pass model still has over the
trained 1-pass one, untrained (base at 3 - a1 at 1) and trained (a3 at 3 - a1
at 1).
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from loopgrpo import stack_check

MODELS = {"base": "twin_base", "a3": "twin_a3", "a1": "twin_a1"}
TRAIN_RUNS = {"a3": "p3_smoke", "a1": "p3_smoke_p1"}
PASSES = (1, 3, 5)
LONG_SHEETS = ("noref_6", "noref_8", "noref_14", "ref_6", "ref_8")
POOLS = {"trained mix (3 banks)": ("recheck_v2:ref_4", "recheck_v2:noref_3", "recon", "sudoku"),
         "trained mix, no recon": ("recheck_v2:ref_4", "recheck_v2:noref_3", "sudoku"),
         "sheets of 6+ lines": LONG_SHEETS,
         "harder rungs (7)": ("noref_4", *LONG_SHEETS, "recon_t4core")}
RESAMPLES, GROUPS_PER_STEP = 10_000, 8


def groups_of(cfg_path: str) -> dict[str, str]:
    """item_id -> group. A group is a task of the eval config; the training
    mix's recheck task is split into its two rungs."""
    cfg = stack_check.config(argparse.Namespace(config=cfg_path, set=None))
    out = {}
    for r in stack_check.records(cfg, 48):
        item, name = r["item"], r["entry"]
        if name == "recheck_v2":
            name += ":ref_4" if item["rung"].endswith(":ref") else ":noref_3"
        out[item["item_id"]] = name
    return out


def load(runs: Path, group: dict[str, str]) -> dict:
    """right[(model, passes)][item_id] = 0 or 1."""
    right = {}
    for model, d in MODELS.items():
        for p in PASSES:
            rows = [json.loads(x) for x in (runs / d / f"tf_p{p}.jsonl").read_text().splitlines()]
            if {r["item_id"] for r in rows} != set(group):
                raise SystemExit(f"{d} p{p}: its items are not the eval config's")
            right[(model, p)] = {r["item_id"]: int(r["reward"]) for r in rows}
    return right


def interval(values: list[float]) -> tuple[float, float]:
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def contrast(right: dict, ids: list[str], a: tuple, b: tuple, rng: random.Random) -> dict:
    """Paired difference a - b over `ids`: (model, passes) each."""
    d = [right[a][i] - right[b][i] for i in ids]
    boots = [sum(rng.choices(d, k=len(d))) / len(d) for _ in range(RESAMPLES)]
    lo, hi = interval(boots)
    return {"n": len(ids), "a_right": sum(right[a][i] for i in ids),
            "b_right": sum(right[b][i] for i in ids), "a_only": d.count(1), "b_only": d.count(-1),
            "value": round(sum(d) / len(d), 4), "lo": round(lo, 4), "hi": round(hi, 4)}


def closure(right: dict, ids: list[str], rng: random.Random) -> dict:
    """(a1 at 1 - base at 1) / (base at 3 - base at 1), resampling items; a
    resample where the base gap is not positive has no closure and is counted."""
    trip = [(right[("a1", 1)][i], right[("base", 1)][i], right[("base", 3)][i]) for i in ids]

    def ratio(sample):
        gap = sum(t[2] - t[1] for t in sample)
        return sum(t[0] - t[1] for t in sample) / gap if gap > 0 else None

    boots = [ratio(rng.choices(trip, k=len(trip))) for _ in range(RESAMPLES)]
    used = [b for b in boots if b is not None]
    point = ratio(trip)
    lo, hi = interval(used) if len(used) >= 0.9 * RESAMPLES else (None, None)
    return {"n": len(ids), "a_right": sum(t[0] for t in trip), "b_right": sum(t[1] for t in trip),
            "a_only": "", "b_only": "", "value": None if point is None else round(point, 3),
            "lo": None if lo is None else round(lo, 3), "hi": None if hi is None else round(hi, 3),
            "note": f"base at 3 passes: {sum(t[2] for t in trip)} right; "
                    f"{len(used) / RESAMPLES:.0%} of resamples had a positive base gap"}


def training(runs: Path) -> list[dict]:
    out = []
    for model, name in TRAIN_RUNS.items():
        groups = [json.loads(x) for x in (runs / name / "train_groups.jsonl").read_text().splitlines()]
        summary = json.loads((runs / name / "summary.json").read_text())
        steps = [groups[i:i + GROUPS_PER_STEP] for i in range(0, len(groups), GROUPS_PER_STEP)]
        third = len(steps) // 3
        for label, part in (("steps 1-10", steps[:third]), ("steps 11-20", steps[third:2 * third]),
                            ("steps 21-30", steps[2 * third:])):
            g = [r for s in part for r in s]
            out.append({"model": model, "run": name, "steps": label, "groups": len(g),
                        "reward": round(sum(r["accuracy"] for r in g) / len(g), 4),
                        "groups_with_signal": round(1 - sum(r["no_signal"] for r in g) / len(g), 4),
                        "first_batch": summary["first_batch"],
                        "peak_gpu_gb": summary["peak_gpu_gb"]})
    return out


def write(path: Path, table: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in table for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)
    print(f"{path}  {len(table)} rows")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default="runs", type=Path)
    p.add_argument("--config", default="configs/p1_twin_eval.yaml")
    p.add_argument("--out", default="results/p1_twin", type=Path)
    args = p.parse_args()
    group = groups_of(args.config)
    right = load(args.runs, group)
    members = defaultdict(list)
    for item_id, g in group.items():
        members[g].append(item_id)
    sets = dict(members) | {name: [i for g in gs for i in members[g]] for name, gs in POOLS.items()}
    sets["all 480"] = list(group)

    accuracy = [{"group": g, "model": m, "eval_passes": q, "n": len(ids),
                 "right": sum(right[(m, q)][i] for i in ids),
                 "accuracy": round(sum(right[(m, q)][i] for i in ids) / len(ids), 4)}
                for g, ids in sets.items() for m in MODELS for q in PASSES]
    rng = random.Random(0)
    named = [(f"gain_{m}_at_{q}", (m, q), ("base", q)) for m in ("a1", "a3") for q in PASSES]
    named += [("base_3_minus_1", ("base", 3), ("base", 1)), ("base_5_minus_3", ("base", 5), ("base", 3)),
              ("left_after_training_untrained_3", ("base", 3), ("a1", 1)),
              ("left_after_training_trained_3", ("a3", 3), ("a1", 1))]
    contrasts = []
    for g, ids in sets.items():
        for name, a, b in named:
            contrasts.append({"group": g, "contrast": name, "a": f"{a[0]}@{a[1]}", "b": f"{b[0]}@{b[1]}",
                              **contrast(right, ids, a, b, rng)})
        contrasts.append({"group": g, "contrast": "closure", "a": "a1@1 - base@1",
                          "b": "base@3 - base@1", **closure(right, ids, rng)})
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "accuracy.csv", accuracy)
    write(args.out / "contrasts.csv", contrasts)
    write(args.out / "training.csv", training(args.runs))


if __name__ == "__main__":
    main()
