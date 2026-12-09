"""Where does the scoring self-check gap come from? (step 6a)

`score` asks the server for the log-prob of each sampled answer after its own
CoT and keeps, per group, the largest distance from what generation reported for
the same tokens (`self_check`). run.json carries only the maximum over the run.
This reads the raw rows on the machine that holds them and prints numbers only:
the spread of the gap per pass count and condition, its sign, how it goes with
answer length, and the worst groups. No model, a few seconds.

  uv run python scripts/phase6a_selfcheck.py runs/phase6/6a results/phase6/6a

Writes <out>/self_check.csv: one row per scored group.
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def q(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def main(run: Path, out: Path) -> None:
    rows = []  # one per scored rollout
    for pdir in sorted(run.glob("p*")):
        roll = {(r["cond"], r["item_id"], r["k"]): r for r in read(pdir / "rollouts.jsonl")}
        for s in read(pdir / "scores.jsonl"):
            for i, k in enumerate(s["ks"]):
                r = roll.get((s["cond"], s["item_id"], k))
                if r is None:
                    continue
                n = s["n_tokens"][s["answer_of"][i]]
                a0 = r["answer"][0]
                gen = sum(r["logprobs"][a0: a0 + n])
                scored = s["plain"][s["answer_of"][i]][i]
                rows.append({"passes": s["passes"], "cond": s["cond"], "item_id": s["item_id"],
                             "bank": s["bank"], "k": k, "n_tokens": n, "gen": gen,
                             "gap": scored - gen, "parsed": r.get("predicted") is not None,
                             "full_len": r["answer"][1] - a0})
    if not rows:
        sys.exit(f"no scored rollouts under {run}")

    print("gap = log-prob from scoring minus log-prob generation reported, nats, per answer")
    print(f"{'passes':>6} {'cond':<7} {'n':>5} {'median|gap|':>11} {'p90':>7} {'p99':>7} {'max':>7} "
          f"{'mean gap':>9} {'>0.1':>5} {'>0.5':>5}")
    cells = defaultdict(list)
    for r in rows:
        cells[(r["passes"], r["cond"])].append(r)
        cells[(r["passes"], "ALL")].append(r)
    for (p, c), rs in sorted(cells.items()):
        g = [abs(r["gap"]) for r in rs]
        print(f"{p:>6} {c:<7} {len(rs):>5} {statistics.median(g):>11.4f} {q(g, .9):>7.3f} "
              f"{q(g, .99):>7.3f} {max(g):>7.3f} {statistics.mean(r['gap'] for r in rs):>+9.4f} "
              f"{sum(x > .1 for x in g):>5} {sum(x > .5 for x in g):>5}")

    print("\nby answer length (tokens scored), all conditions")
    for p in sorted({r["passes"] for r in rows}):
        for lo, hi in ((1, 4), (5, 8), (9, 16), (17, 10**6)):
            rs = [r for r in rows if r["passes"] == p and lo <= r["n_tokens"] <= hi]
            if rs:
                g = [abs(r["gap"]) for r in rs]
                print(f"  p{p} {lo:>2}-{min(hi, 99):<2} tokens: n {len(rs):>4}, median {statistics.median(g):.4f}, "
                      f"max {max(g):.3f}, per token (max) {max(abs(r['gap']) / r['n_tokens'] for r in rs):.3f}, "
                      f"answer parsed {sum(r['parsed'] for r in rs)}/{len(rs)}")

    print("\nthe 15 largest gaps")
    for r in sorted(rows, key=lambda r: -abs(r["gap"]))[:15]:
        print(f"  p{r['passes']} {r['cond']:<6} {r['bank']:<11} {r['item_id']} k={r['k']}: gap {r['gap']:+.3f}, "
              f"generation {r['gen']:.3f}, {r['n_tokens']} tokens scored of {r['full_len']}, "
              f"parsed {r['parsed']}")

    groups = defaultdict(list)
    for r in rows:
        groups[(r["passes"], r["cond"], r["item_id"], r["bank"])].append(r)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "self_check.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["passes", "cond", "item_id", "bank", "answers", "max_abs_gap", "mean_gap",
                    "max_tokens_scored", "parsed"])
        for (p, c, item, bank), rs in sorted(groups.items()):
            w.writerow([p, c, item, bank, len(rs), f"{max(abs(r['gap']) for r in rs):.4f}",
                        f"{statistics.mean(r['gap'] for r in rs):+.4f}",
                        max(r["n_tokens"] for r in rs), sum(r["parsed"] for r in rs)])
    print(f"\ndone: {out / 'self_check.csv'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
