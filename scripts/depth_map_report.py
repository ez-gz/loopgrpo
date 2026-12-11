"""Step 2's tables from the depth map's summary files, as markdown.

    uv run python scripts/depth_map_report.py results/depth_map

Reads sweep_summary.csv and items.csv (loopgrpo.sweep summarize) and prints:

1. greedy and sampled accuracy by rung and pass count, per bank;
2. chain against always giving its most common answer: the bank enters
   training only if greedy beats that by 15 points at some step count;
3. noref sheets by where the fault sits, counted back from the last line:
   whether loops buy finding the line or redoing it.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

CHAIN_MARGIN = 0.15


def pct(x: float | None) -> str:
    return "" if x is None else f"{100 * x:.0f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def main(d: Path) -> None:
    summary = list(csv.DictReader((d / "sweep_summary.csv").open()))
    items = list(csv.DictReader((d / "items.csv").open()))
    passes = sorted({int(r["passes"]) for r in summary})
    cell = {(r["entry"], r["rung"], int(r["passes"])): r for r in summary}
    entries = sorted({r["entry"] for r in summary})

    for entry in entries:
        rungs = [k for k in dict.fromkeys(r["rung"] for r in summary if r["entry"] == entry) if k != "ALL"]
        rows = []
        for rung in rungs + ["ALL"]:
            got = [cell.get((entry, rung, p)) for p in passes]
            first = next(g for g in got if g)
            rows.append([rung, first["n_items"], pct(float(first["majority_rate"]))]
                        + [pct(float(g["greedy_accuracy"])) if g else "" for g in got]
                        + [pct(float(g["accuracy"])) if g else "" for g in got])
        print(f"### {entry}: accuracy %, greedy then 8 samples\n")
        print(table(["rung", "items", "majority"] + [f"g p{p}" for p in passes] + [f"s p{p}" for p in passes],
                    rows) + "\n")

    chain = [r for r in summary if r["entry"] == "chain" and r["rung"] != "ALL"]
    if chain:
        best = max(chain, key=lambda r: float(r["greedy_accuracy"]) - float(r["majority_rate"]))
        margin = float(best["greedy_accuracy"]) - float(best["majority_rate"])
        verdict = "qualifies" if margin >= CHAIN_MARGIN else "does not qualify"
        print(f"**chain {verdict}**: its best cell is {best['rung']} at {best['passes']} passes, greedy "
              f"{pct(float(best['greedy_accuracy']))}% against {pct(float(best['majority_rate']))}% for the "
              f"most common answer, a margin of {100 * margin:.0f} points (the rule asks "
              f"{100 * CHAIN_MARGIN:.0f}).\n")

    noref = [r for r in items if r["entry"] == "recheck_v2_noref" and r["fault_line"]]
    if noref:
        sizes, wheres = ["3-4 lines", "6-8 lines", "14+ lines"], ["last line", "1 back", "2-3 back", "4+ back"]
        groups = defaultdict(list)
        for r in noref:
            n, back = int(r["n_lines"]), int(r["n_lines"]) - int(r["fault_line"])
            where = wheres[0 if back == 0 else 1 if back == 1 else 2 if back <= 3 else 3]
            size = sizes[0 if n <= 4 else 1 if n <= 8 else 2]
            groups[(size, where, int(r["passes"]))].append(r)
        rows = []
        for size, where in [(s, w) for s in sizes for w in wheres
                            if any((s, w, p) in groups for p in passes)]:
            got = [groups.get((size, where, p), []) for p in passes]
            n = max(len(g) for g in got)
            greedy = [sum(int(r["greedy_correct"]) for r in g if r["greedy_correct"] != "") / len(g)
                      if g else None for g in got]
            sampled = [sum(int(r["n_correct"]) for r in g) / sum(int(r["n_samples"]) for r in g)
                       if g else None for g in got]
            rows.append([size, where, str(n)] + [pct(x) for x in greedy] + [pct(x) for x in sampled])
        print("### noref by where the fault sits: accuracy %, greedy then 8 samples\n")
        print(table(["sheet", "fault", "items"] + [f"g p{p}" for p in passes] + [f"s p{p}" for p in passes],
                    rows) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results/depth_map"))
