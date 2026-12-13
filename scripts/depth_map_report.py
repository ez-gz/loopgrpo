"""Step 2's tables from the depth map's summary files, as markdown.

    uv run python scripts/depth_map_report.py results/depth_map

Reads sweep_summary.csv and items.csv (loopgrpo.sweep summarize) and prints:

1. greedy and sampled accuracy by rung and pass count, per bank;
2. chain against always giving its most common answer: a step count of 2 or
   more enters training if greedy beats that by 15 points at 1, 3 or 5 passes;
3. noref sheets by where the fault sits, counted back from the last line:
   whether loops buy finding the line or redoing it;
4. the rungs, primary pool and draw cap of docs/contract_week2.md, by its rules.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

CHAIN_MARGIN = 0.15
SHEETS = ("recheck_v2_noref", "recheck_v2_ref")
MIXED_FLOOR = 0.2   # a sheet rung trains if some pass count gives signal on a fifth of its items
PRIMARY_RUNGS = 3   # the primary pool: 3 rungs of 200 items
PER_STEP, MAX_DRAWS = 8, 32
ARM_PASSES = (1, 3, 5)  # the depths week 2 trains and evaluates at
CHAIN_MIN_STEPS = 2     # one step is not serial


def steps(rung: str) -> int:
    """A chain rung's step count: `chain:h3` is 3."""
    return int("".join(c for c in rung.rsplit(":", 1)[-1] if c.isdigit()))


def contract_picks(summary: list[dict], lines: dict[tuple[str, str], int]) -> dict:
    """docs/contract_week2.md's rules, applied to the depth map's cells.

    `lines` maps (entry, rung) to sheet lines. Only ARM_PASSES count. Training
    stream: sheet rungs of 4+ lines whose mixed-group rate reaches MIXED_FLOOR at
    some pass count, plus the chain step counts of CHAIN_MIN_STEPS or more whose
    greedy beats the most common answer by CHAIN_MARGIN at some pass count. Primary pool: the PRIMARY_RUNGS training sheets of 6+ lines
    with the largest greedy gain from 1 to 3 passes, fewer lines first on ties.
    Draw cap: enough draws for PER_STEP mixed prompts at the stream's 1-pass mixed
    rate, in whole steps of PER_STEP, at most MAX_DRAWS.
    """
    cell = {(r["entry"], r["rung"], int(r["passes"])): r for r in summary
            if r["rung"] != "ALL" and int(r["passes"]) in ARM_PASSES}
    rungs = list(dict.fromkeys((e, k) for e, k, _ in cell))

    def best(e: str, k: str, f) -> float:
        return max(f(r) for (e2, k2, _), r in cell.items() if (e2, k2) == (e, k))

    train = [(e, k) for e, k in rungs if e in SHEETS and lines[(e, k)] >= 4
             and best(e, k, lambda r: float(r["reward_mixed"])) >= MIXED_FLOOR]
    chain = [(e, k) for e, k in rungs if e == "chain" and steps(k) >= CHAIN_MIN_STEPS and best(
        e, k, lambda r: float(r["greedy_accuracy"]) - float(r["majority_rate"])) >= CHAIN_MARGIN]

    def gain(e: str, k: str) -> float:
        return float(cell[(e, k, 3)]["greedy_accuracy"]) - float(cell[(e, k, 1)]["greedy_accuracy"])

    primary = sorted((ek for ek in train if lines[ek] >= 6), key=lambda ek: (-gain(*ek), lines[ek]))
    stream = train + chain
    m1 = sum(float(cell[(e, k, 1)]["reward_mixed"]) for e, k in stream) / len(stream) if stream else 0.0
    draws = MAX_DRAWS if m1 <= 0 else min(MAX_DRAWS, PER_STEP * math.ceil(1 / m1))
    return {"train": train, "chain": chain, "primary": primary[:PRIMARY_RUNGS],
            "gain": {ek: gain(*ek) for ek in primary}, "m1": m1, "max_draws": draws}


def pct(x: float | None) -> str:
    return "" if x is None else f"{100 * x:.0f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def rates(got: list[list[dict]]) -> list[str]:
    """Greedy then sampled accuracy %, one cell per pass count's item rows."""
    greedy = [sum(int(r["greedy_correct"]) for r in g if r["greedy_correct"] != "") / len(g)
              if g else None for g in got]
    sampled = [sum(int(r["n_correct"]) for r in g) / sum(int(r["n_samples"]) for r in g)
               if g else None for g in got]
    return [pct(x) for x in greedy] + [pct(x) for x in sampled]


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

    chain = [r for r in summary if r["entry"] == "chain" and r["rung"] != "ALL"
             and steps(r["rung"]) >= CHAIN_MIN_STEPS and int(r["passes"]) in ARM_PASSES]
    if chain:
        best = max(chain, key=lambda r: float(r["greedy_accuracy"]) - float(r["majority_rate"]))
        margin = float(best["greedy_accuracy"]) - float(best["majority_rate"])
        verdict = "qualifies" if margin >= CHAIN_MARGIN else "does not qualify"
        print(f"**chain {verdict}**: its best cell is {best['rung']} at {best['passes']} passes, greedy "
              f"{pct(float(best['greedy_accuracy']))}% against {pct(float(best['majority_rate']))}% for the "
              f"most common answer, a margin of {100 * margin:.0f} points (the rule asks "
              f"{100 * CHAIN_MARGIN:.0f}; step counts of {CHAIN_MIN_STEPS}+ at passes "
              f"{', '.join(map(str, ARM_PASSES))}).\n")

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
            rows.append([size, where, str(max(len(g) for g in got))] + rates(got))
        print("### noref by where the fault sits: accuracy %, greedy then 8 samples\n")
        print(table(["sheet", "fault", "items"] + [f"g p{p}" for p in passes] + [f"s p{p}" for p in passes],
                    rows) + "\n")

    sheets = [r for r in items if r["entry"] in SHEETS and r["fault_op"]]
    if sheets:
        groups = defaultdict(list)
        for r in sheets:
            groups[(r["fault_op"], r["fault_digits"], int(r["passes"]))].append(r)
        rows = []
        for op, digits in sorted({k[:2] for k in groups}, key=lambda k: (k[0], len(k[1]), k[1])):
            got = [groups.get((op, digits, p), []) for p in passes]
            rows.append([op, digits.replace("x", "×"), str(max(len(g) for g in got))] + rates(got))
        print("### sheets by the faulty line's operation and operand digits (noref and ref): "
              "accuracy %, greedy then 8 samples\n")
        print(table(["op", "digits", "items"] + [f"g p{p}" for p in passes] + [f"s p{p}" for p in passes],
                    rows) + "\n")

    lines = {(r["entry"], r["rung"]): int(r["n_lines"]) for r in items if r["n_lines"]}
    picks = contract_picks(summary, lines)

    def name(ek: tuple[str, str]) -> str:
        return f"{ek[0].removeprefix('recheck_v2_')} {lines.get(ek, ek[1])}"

    stream = ", ".join(name(ek) for ek in picks["train"] + picks["chain"]) or "none"
    primary = ", ".join(f"{name(ek)} (+{100 * picks['gain'][ek]:.0f})" for ek in picks["primary"])
    print("### The week-2 contract's picks (docs/contract_week2.md)\n")
    print(f"- training stream: {stream}")
    print(f"- primary pool: {primary} (greedy gain from 1 to 3 passes, points)")
    print(f"- 1-pass mixed rate over the stream {pct(picks['m1'])}%, "
          f"so `max_draws_per_step: {picks['max_draws']}`\n")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results/depth_map"))
