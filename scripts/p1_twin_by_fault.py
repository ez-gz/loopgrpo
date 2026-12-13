"""Step 1's cross-pass eval split by where the fault is: on the sheet's last line
or on an earlier one.

One pass already repairs many last-line faults (results/depth_map.md); finding
an earlier faulty line is what extra passes buy. This asks which of the two
the 30-step adapters learned. Reads the eval rows in runs/twin_{base,a3,a1}
(rebuilt from configs/p1_twin_eval.yaml to get each sheet's faulty line) and
writes results/p1_twin/by_fault.csv.

    .venv/bin/python scripts/p1_twin_by_fault.py
"""
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopgrpo import sheet
from loopgrpo import stack_check as S
from loopgrpo import train_grpo as T

ARMS, PASSES = ("base", "a3", "a1"), (1, 3, 5)
TRAINED = {("recheck_v2:noref", 3), ("recheck_v2:ref", 4)}  # the step-1 training rungs (rung, lines)


def sheets(cfg: dict, limit: int) -> dict[str, dict]:
    out = {}
    for r in S.records(cfg, limit):
        it = r["item"]
        if it["domain"] == "recheck_v2":
            f = sheet.fault(it["problem"])
            out[it["item_id"]] = {"rung": it["rung"], "n_lines": f["n_lines"], "fault_line": f["fault_line"],
                                  "last": f["fault_line"] == f["n_lines"]}
    return out


def group(m: dict) -> str:
    if (m["rung"], m["n_lines"]) in TRAINED:
        return "trained rungs (3-4 lines)"
    return "held-out 4-line" if m["n_lines"] <= 4 else "held-out 6+ lines"


def closure(rows: list[dict], arm: str, p: int) -> float | None:
    """(arm at p passes - base at p) / (base at 3 - base at 1): the share of the
    untrained model's 1-to-3-pass gain that training buys."""
    gap = sum(r[("base", 3)] - r[("base", 1)] for r in rows)
    return sum(r[(arm, p)] - r[("base", p)] for r in rows) / gap if gap else None


def interval(rows: list[dict], f, n: int = 2000, seed: int = 0) -> tuple:
    rng, vals = random.Random(seed), []
    for _ in range(n):
        v = f([rows[rng.randrange(len(rows))] for _ in rows])
        if v is not None:
            vals.append(v)
    vals.sort()
    return (round(vals[int(0.025 * len(vals))], 2), round(vals[int(0.975 * len(vals)) - 1], 2)) if vals else (None, None)


def main() -> None:
    meta = sheets(T.load_config("configs/p1_twin_eval.yaml"), 48)
    right = defaultdict(dict)
    for arm in ARMS:
        for p in PASSES:
            for line in Path(f"runs/twin_{arm}/tf_p{p}.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["item_id"] in meta:
                    right[r["item_id"]][(arm, p)] = int(r["reward"] > 0)
    cells = defaultdict(list)
    for i, m in meta.items():
        where = "last line" if m["last"] else "earlier line"
        for g in (group(m), "all recheck sheets"):
            cells[(g, where)].append(right[i])
    out = []
    for (g, where), rows in sorted(cells.items()):
        row = {"sheets": g, "fault": where, "n": len(rows)}
        row |= {f"{a}_{p}": round(100 * sum(r[(a, p)] for r in rows) / len(rows), 1) for a in ARMS for p in PASSES}
        for arm, p in (("a1", 1),):
            c = closure(rows, arm, p)
            lo, hi = interval(rows, lambda rs, arm=arm, p=p: closure(rs, arm, p))
            row |= {f"closure_{arm}_{p}": None if c is None else round(c, 2), f"closure_{arm}_{p}_lo": lo,
                    f"closure_{arm}_{p}_hi": hi}
        out.append(row)
    path = Path("results/p1_twin/by_fault.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
