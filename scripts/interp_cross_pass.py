"""Does a line probe fit at one pass count read another? CPU only, stage B's records.

For each layer, the line probe (interp_probe's ridge, 5 folds by sheet) is fit on the states at one
pass count and read, on each held-out sheet, at every pass count. Loop layers read the 5-pass run's
call p (= the p-pass model); post-loop layers read each run's own output. Prints and writes "found":
how often a sheet's top-scoring line is its faulty line (line number alone: 0.32).

    PYTHONPATH=. .venv/bin/python scripts/interp_cross_pass.py [--base runs/interp_probe]
"""
import argparse
import csv
import json
from pathlib import Path

import torch

from loopgrpo import interp_probe as Q
from loopgrpo.interp_pilot import _file

LAYERS = (13, 17, 21, 22)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/interp_probe")
    ap.add_argument("--out", default="results/interp_probe/cross_pass.csv")
    args = ap.parse_args()
    base = Path(args.base)
    ids = json.loads((base / "runcard.json").read_text())["config"]["items"]
    recs = [torch.load(_file(base, i)) for i in ids]
    n_lines = len(recs[0]["meta"]["lines"])
    fault = torch.tensor([r["meta"]["fault_line"] - 1 for r in recs])
    groups = [r["meta"]["item_id"] for r in recs for _ in range(n_lines)]
    y = torch.nn.functional.one_hot(fault, n_lines).double().reshape(-1, 1)
    keys = Q.keys_by_pass(recs, range(6, 18))

    def lines_x(layer, p):
        h = torch.stack([Q.state(r, keys[(layer, p)]).float() for r in recs])
        return h[:, 1:].reshape(-1, h.shape[-1])

    rows = []
    for layer in LAYERS:
        xs = {p: lines_x(layer, p) for p in Q.RUNS}
        for p in Q.RUNS:
            reads = [q for q in Q.RUNS if q != p]
            scores = Q.ridge_cv_many(xs[p], y, groups, [xs[q] for q in reads])
            for q, s in zip([p, *reads], scores, strict=True):
                found = (s[:, 0].reshape(len(recs), n_lines).argmax(1) == fault).double().mean()
                rows.append({"layer": layer, "fit_pass": p, "read_pass": q, "found": round(float(found), 4)})
                print(f"layer {layer} fit p{p} read p{q}: found {float(found):.2f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
