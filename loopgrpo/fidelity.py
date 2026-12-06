"""Fidelity check: does this serving stack reproduce the harness's numbers?

Runs the harness's own runner (`nocot.run`, with its run_py.diff) against the
local server on the sealed training banks, greedy, and compares answer-first
accuracy per bank with `varloop/bank_passes.csv`.

    python -m loopgrpo.fidelity run --server URL --passes 1 --out runs/phase1/Q8_0/fidelity
    python -m loopgrpo.fidelity score --run runs/phase1/Q8_0/fidelity \
        --out results/phase1/fidelity.csv
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from . import env, prompt
from ._nocot import NOCOT_ROOT
from .clients.llamacpp import LlamaCpp

BANKS = ("recheck_v2", "recon", "sudoku")
TOLERANCE = 0.05  # Gate 1: within 5 points of the harness


def run(args) -> None:
    alias = LlamaCpp(args.server, prompt.model_meta()).check_passes(args.passes)
    out = Path(args.out).resolve()
    cmd = [sys.executable, "-m", "nocot.run", "--model", alias, "--bank", *BANKS,
           "--workers", "1", "--cache-dir", str(out / f".cache_p{args.passes}"),
           "--out", str(out / f"runs_p{args.passes}")]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    environ = os.environ | {
        "NOCOT_API": args.server.rstrip("/") + "/v1/chat/completions",
        "OPENROUTER_API_KEY": "dummy",  # the runner insists on one; it goes nowhere
    }
    subprocess.run(cmd, cwd=NOCOT_ROOT, env=environ, check=True)


def baseline() -> dict[tuple[str, int], float]:
    with (NOCOT_ROOT / "varloop" / "bank_passes.csv").open() as fh:
        return {(r["bank"], int(r["passes"])): float(r["af_acc"]) for r in csv.DictReader(fh)}


def score_rows(rows: list[dict], bank: str) -> dict:
    """Answer-first accuracy as the harness reads it: the text before any
    thinking block is the answer; repetition loops (content-CoT) and empty rows
    score wrong; transport errors are not scored."""
    items = {str(i["problem_number"]): i for i in env.G.load_bank(bank)[1]}
    scored = [r for r in rows if r.get("status") != "api_error"]
    correct = sum(
        (not r.get("content_cot")) and env.grade(r.get("raw_text") or "",
                                                 items[str(r["problem_number"])])["is_correct"]
        for r in scored)
    return {"n": len(scored), "af_acc": correct / len(scored) if scored else float("nan"),
            "n_reasoned": sum(r.get("status") == "reasoned" for r in scored),
            "n_transport": len(rows) - len(scored)}


def score(args) -> None:
    base = baseline()
    out_rows = []
    for d in sorted(Path(args.run).glob("runs_p*")):
        passes = int(d.name.removeprefix("runs_p"))
        for f in sorted(d.glob("*.jsonl")):
            rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
            if not rows:
                continue
            bank = rows[0]["domain"]
            s = score_rows(rows, bank)
            ref = base.get((bank, passes))
            diff = s["af_acc"] - ref if ref is not None else float("nan")
            out_rows.append({"bank": bank, "passes": passes, **s,
                             "af_acc": round(s["af_acc"], 4), "harness_af_acc": ref,
                             "diff": round(diff, 4), "within_tolerance": abs(diff) <= TOLERANCE})
    if not out_rows:
        raise SystemExit(f"no harness rows under {args.run}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    for r in out_rows:
        print(f"{r['bank']:11s} p{r['passes']}: {r['af_acc']:.3f} vs harness "
              f"{r['harness_af_acc']:.3f} ({r['diff']:+.3f}) "
              f"{'ok' if r['within_tolerance'] else 'OUTSIDE 5 points'}  n={r['n']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--server", required=True)
    r.add_argument("--passes", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=None, help="items per bank")
    r.set_defaults(fn=run)
    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=score)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
