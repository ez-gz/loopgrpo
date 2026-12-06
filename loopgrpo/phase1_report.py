"""Gate 1 report and the training mix, from the Phase 1 summary files.

    python -m loopgrpo.phase1_report --dir results/phase1 \
        --report results/phase1.md --mix configs/train_mix.yaml

Reads sweep_summary.csv, fidelity.csv and loopflag.json from --dir.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import yaml

MIN_MIXED = 0.30  # Gate 1: share of items whose samples earn mixed reward
MIN_CLEAN = 0.90  # Gate 1: answers that parse, with no repetition
TRAIN_PASSES = (1, 3, 5)


def _rows(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def pick_mix(sweep: list[dict]) -> dict[str, list[str]]:
    """Per sweep entry, the rungs with enough mixed-reward items at every trained
    pass count. A rung that carries signal at 5 passes but none at 1 would give
    the arms different effective training sets."""
    by = defaultdict(dict)
    for r in sweep:
        if r["rung"] != "ALL":
            by[(r["entry"], r["rung"])][int(r["passes"])] = float(r["reward_mixed"])
    mix = defaultdict(list)
    for (entry, rung), per_pass in sorted(by.items()):
        if all(per_pass.get(p, 0.0) >= MIN_MIXED for p in TRAIN_PASSES):
            mix[entry].append(rung)
    return dict(mix)


def _pooled(sweep: list[dict], field: str, passes: int, keep=lambda r: r["rung"] == "ALL",
            weight: str = "n_samples") -> float:
    rs = [r for r in sweep if int(r["passes"]) == passes and keep(r)]
    total = sum(int(r[weight]) for r in rs)
    return sum(float(r[field]) * int(r[weight]) for r in rs) / total if total else float("nan")


def build(d: Path) -> tuple[str, dict, bool]:
    sweep = _rows(d / "sweep_summary.csv")
    fidelity = _rows(d / "fidelity.csv")
    loopflag = json.loads((d / "loopflag.json").read_text())
    mix = pick_mix(sweep)

    def in_mix(r):
        return r["rung"] in mix.get(r["entry"], ())

    fid_cells = {(r["bank"], int(r["passes"])) for r in fidelity}
    fid_ok = (all(r["within_tolerance"] == "True" for r in fidelity)
              and all((b, p) in fid_cells for b in ("recheck_v2", "recon", "sudoku")
                      for p in (1, 3)))
    mixed = {p: _pooled(sweep, "reward_mixed", p, in_mix, "n_items") for p in TRAIN_PASSES}
    mix_ok = bool(mix) and all(v >= MIN_MIXED for v in mixed.values())
    clean = {p: _pooled(sweep, "clean", p) for p in (1, 5)}
    clean_ok = all(v >= MIN_CLEAN for v in clean.values())
    gates = [
        ("Loop-flag test", loopflag["passed"],
         (f"1 vs 3 passes differ on {loopflag['differ']}/{loopflag['differ_n']} prompts; "
          f"1 pass against itself on {loopflag['same']}/{loopflag['same_n']}")),
        ("Fidelity within 5 points at 1 and 3 passes", fid_ok,
         "; ".join(f"{r['bank']} p{r['passes']} {float(r['diff']):+.3f}" for r in fidelity)),
        ("Training mix with at least 30% mixed-reward items", mix_ok,
         "; ".join(f"p{p} {v:.0%}" for p, v in mixed.items()) if mix else "no rung qualifies"),
        ("At least 90% clean answers at 1 and 5 passes", clean_ok,
         "; ".join(f"p{p} {v:.1%}" for p, v in clean.items())),
    ]
    passed = all(ok for _, ok, _ in gates)

    md = ["# Phase 1: local baseline sweep", "",
          f"**Gate 1: {'PASS' if passed else 'FAIL'}**", "",
          "| Check | Result | Detail |", "|---|---|---|"]
    md += [f"| {name} | {'pass' if ok else 'FAIL'} | {detail} |" for name, ok, detail in gates]
    md += ["", "## Training mix", "",
           ("Rungs with at least 30% mixed-reward items at 1, 3 and 5 passes "
            "(`configs/train_mix.yaml`):"), ""]
    md += [f"- `{e}`: {', '.join(f'`{r}`' for r in rs)}" for e, rs in mix.items()] or ["- none"]
    md += ["", "## Fidelity against the harness (answer-first, greedy, sealed banks)", "",
           "| Bank | Passes | Local | Harness | Diff | n |", "|---|---|---|---|---|---|"]
    md += [f"| {r['bank']} | {r['passes']} | {float(r['af_acc']):.1%} | "
           f"{float(r['harness_af_acc']):.1%} | {float(r['diff']):+.1%} | {r['n']} |"
           for r in fidelity]
    md += ["", "## Sweep: 8 samples per fresh item at temperature 1.0", "",
           ("Mixed reward is the GRPO signal: the share of items whose 8 samples do not all "
            "earn the same reward. Answers differ counts items with more than one distinct "
            "answer."), "",
           ("| Bank | Rung | Passes | Items | Accuracy | Mixed reward | Answers differ | "
            "Thinks after answer | Shot echo | Repetition | Prompt tok/s | Gen tok/s |"),
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    shares = ("accuracy", "reward_mixed", "answers_differ", "thinking_after_answer",
              "shot_echo", "repetition")
    for r in sweep:
        cells = [r["entry"], r["rung"], r["passes"], r["n_items"],
                 *(f"{float(r[k]):.0%}" for k in shares),
                 f"{float(r['prompt_tok_s']):.0f}", f"{float(r['gen_tok_s']):.0f}"]
        md.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(md) + "\n", mix, passed


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--mix", required=True)
    args = ap.parse_args(argv)
    md, mix, passed = build(Path(args.dir))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(md)
    Path(args.mix).parent.mkdir(parents=True, exist_ok=True)
    Path(args.mix).write_text(
        f"# Generated by loopgrpo.phase1_report from {args.dir}/sweep_summary.csv.\n"
        "# Entries are named in configs/phase1_sweep.yaml.\n"
        + yaml.safe_dump({"min_reward_mixed": MIN_MIXED, "passes": list(TRAIN_PASSES),
                          "mix": mix}, sort_keys=False))
    print(f"Gate 1: {'PASS' if passed else 'FAIL'} -> {args.report}")


if __name__ == "__main__":
    main()
