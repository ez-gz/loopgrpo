"""Phase 3 summary tables, from the small files `modal_app.py pull` brings back.

    uvx --from modal==1.7.0 python scripts/modal_app.py pull
    python scripts/phase3_summary.py            # writes results/phase3/*.csv

Raw rows stay under runs/ (gitignored). What is written here is per step, per
job or per arm, never per sample.

    smoke_steps.csv   the 30-step run, one line per step
    heldout.csv       held-out greedy eval of every Phase 3 run, by step
    probes.csv        peak memory and share of groups with signal, per run
    jobs.csv          the Modal ledger: every GPU job, its seconds and cost
    cost_model.csv    GPU-hours for every Phase 4 arm from the measured step times
"""
import argparse
import csv
import json
from pathlib import Path

RUNS = ["p3_probe_p1", "p3_probe_p3_act2", "p3_probe_p5", "p3_smoke"]
GROUPS_PER_STEP = 8

# Seconds per GRPO step (8 items x 8 samples), read from the trainer's progress
# lines. The 3-pass figure is the 30-step run (30 steps in 1:42:47); the 1- and
# 5-pass figures are 2-step probes. At 3 passes the 2-step probe said 165 s and
# the 30-step run 205 s, so `high` scales the two probe figures by 205/165.
STEP_SECONDS = {1: (80, 80 * 205 / 165), 3: (205, 205), 5: (250, 250 * 205 / 165)}
RATES = {"modal": 4.22, "runpod_secure": 2.69, "runpod_community": 1.69}  # $ per GPU-hour


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path: Path, table: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"{path}  {len(table)} rows")


def mean(xs) -> float:
    xs = list(xs)
    return round(sum(xs) / len(xs), 4)


def steps(groups: list[dict]) -> list[dict]:
    out = []
    for i in range(0, len(groups), GROUPS_PER_STEP):
        g = groups[i:i + GROUPS_PER_STEP]
        quiet = [r for r in g if r["no_signal"]]
        out.append({
            "step": i // GROUPS_PER_STEP + 1,
            "accuracy": mean(r["accuracy"] for r in g),
            "groups_with_signal": mean(1 - r["no_signal"] for r in g),
            "groups_all_right": sum(r["accuracy"] == 1 for r in quiet),
            "groups_all_wrong": sum(r["accuracy"] == 0 for r in quiet),
            "shot_echo": mean(r["shot_echo"] for r in g),
            "thinking_after_answer": mean(r["thinking_after_answer"] for r in g),
            "clean": mean(r["clean"] for r in g),
            "mean_tokens": mean(r["mean_tokens"] for r in g),
        })
    return out


def cost_model(n_steps: list[int], seeds: int) -> list[dict]:
    out = []
    for n in n_steps:
        low_total = high_total = 0.0
        for passes, (low, high) in STEP_SECONDS.items():
            lo, hi = low * n / 3600, high * n / 3600
            low_total, high_total = low_total + lo * seeds, high_total + hi * seeds
            out.append({"steps": n, "arm": f"p{passes}", "runs": seeds, "step_seconds_low": round(low),
                        "step_seconds_high": round(high), "gpu_hours_per_run_low": round(lo, 1),
                        "gpu_hours_per_run_high": round(hi, 1), "gpu_hours_low": round(lo * seeds, 1),
                        "gpu_hours_high": round(hi * seeds, 1),
                        **{f"usd_{k}_high": round(hi * seeds * v) for k, v in RATES.items()}})
        out.append({"steps": n, "arm": "all", "runs": 3 * seeds, "step_seconds_low": "", "step_seconds_high": "",
                    "gpu_hours_per_run_low": "", "gpu_hours_per_run_high": "",
                    "gpu_hours_low": round(low_total, 1), "gpu_hours_high": round(high_total, 1),
                    **{f"usd_{k}_high": round(high_total * v) for k, v in RATES.items()}})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/phase3")
    args = p.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    write(out / "smoke_steps.csv", steps(rows(runs / "p3_smoke" / "train_groups.jsonl")))

    heldout, probes = [], []
    for name in RUNS:
        card = json.loads((runs / name / "runcard.json").read_text())
        summary = json.loads((runs / name / "summary.json").read_text())
        per_step = steps(rows(runs / name / "train_groups.jsonl"))
        for r in rows(runs / name / "heldout.jsonl"):
            heldout.append({"run": name, "passes": card["passes"], **{k: round(v, 4) if isinstance(v, float) else v
                                                                      for k, v in r.items()}})
        probes.append({
            "run": name, "passes": card["passes"], "git_sha": card["git_sha"][:7], "steps": summary["steps"],
            "peak_gpu_gib": summary["peak_gpu_gb"], "weights_finite": summary["weights_finite"],
            "expert_lora_modules": summary["expert_lora_modules"],
            "groups_with_signal_mean": mean(s["groups_with_signal"] for s in per_step),
            "groups_with_signal_min": min(s["groups_with_signal"] for s in per_step),
            "max_weight_change": f"{summary['max_weight_change']:.3g}",
        })
    write(out / "heldout.csv", [{k: r.get(k, "") for k in dict.fromkeys(k for h in heldout for k in h)}
                                for r in heldout])
    write(out / "probes.csv", probes)

    jobs = []
    for j in rows(runs / "modal_jobs.jsonl"):
        argv = j["argv"][2:] if j["argv"][1] == "-m" else j["argv"][1:]
        jobs.append({"started_at": j["started_at"], "command": " ".join(argv), "gpu": j["gpu"], "exit": j["exit"],
                     "seconds": j["seconds"], "cost_usd": j["cost_usd"]})
    write(out / "jobs.csv", jobs)
    print(f"spend: {sum(j['seconds'] for j in jobs) / 3600:.3f} GPU-hours, ${sum(j['cost_usd'] for j in jobs):.2f}")

    write(out / "cost_model.csv", cost_model([300, 150, 100], seeds=2) )


if __name__ == "__main__":
    main()
