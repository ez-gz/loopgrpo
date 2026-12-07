"""Gate 2 report, from the run directories of the Phase 2 trainer.

    python -m loopgrpo.phase2_report --runs runs --out results/phase2 \
        --report results/phase2.md --phase4 configs/phase4_draft.yaml

Reads runs/<name>/{summary.json,runcard.json,heldout.jsonl,train_groups.jsonl}
and, when present, <out>/weave_check.json (scripts/check_weave.py --out) and
<out>/notes.md, hand-written observations that go into the report as they are.
Writes summary CSVs and the run cards under --out, and the report. None of the
outputs holds a raw rollout row.
"""
import argparse
import csv
import json
from pathlib import Path

import yaml

MIN_RISE = 0.10  # Gate 2: held-out reward over the base model
# What may differ between the Phase 4 config and the run that proves it.
ALLOWED = {"model.id", "model.revision", "model.device", "model.passes"}
SHORT_RUN = {"name", "grpo.max_steps"}  # a named, shortened run is still the same config
# Fields a run card adds to the resolved config; no config file sets them.
CARD_ONLY = {"model_commit", "zero_reward", "versions", "coin_reward", "experts_implementation"}
# Parity runs, strictest first: float32 on the small model (did not fit the 8 GB card), the
# unchanged file on the tiny random looped model, then half precision on the small model.
PARITY_RUNS = ("p4_parity", "p4_parity_tiny", "p4_parity_fp16")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flat(v, f"{prefix}{k}.")
        else:
            out[f"{prefix}{k}"] = v
    return out


def load_runs(root: Path) -> dict[str, dict]:
    runs = {}
    for s in sorted(root.glob("*/summary.json")):
        d = s.parent
        runs[d.name] = {"summary": json.loads(s.read_text()),
                        "card": json.loads((d / "runcard.json").read_text()),
                        "heldout": _jsonl(d / "heldout.jsonl"),
                        "groups": _jsonl(d / "train_groups.jsonl")}
    return runs


def run_row(name: str, r: dict) -> dict:
    s, cfg, held = r["summary"], r["card"]["config"], r["heldout"]
    base, final = held[0]["reward"], held[-1]["reward"]
    last3 = [h["reward"] for h in held[-3:]]
    return {"run": name, "zero_reward": cfg.get("zero_reward", False),
            "learning_rate": cfg["grpo"]["learning_rate"], "steps": s["steps"],
            "heldout_n": held[0]["n"], "heldout_base": base, "heldout_final": final,
            "heldout_rise": round(final - base, 4),
            "heldout_last3_mean": round(sum(last3) / len(last3), 4),
            "kl_final": held[-1].get("kl"),
            "train_reward_first10": s["train_reward_first10"],
            "train_reward_last10": s["train_reward_last10"],
            "no_signal_mean": round(s["no_signal_mean"], 4),
            "max_weight_change": s["max_weight_change"], "first_batch": s.get("first_batch"),
            "peak_gpu_gb": s.get("peak_gpu_gb"), "git_sha": r["card"]["git_sha"],
            "model_commit": cfg.get("model_commit")}


def train_curve(name: str, r: dict) -> list[dict]:
    """Per optimizer step: the mean over that step's groups."""
    per = r["card"]["config"]["grpo"]["prompts_per_step"]
    keys = ("accuracy", "no_signal", "shot_echo", "thinking_after_answer", "clean", "mean_tokens")
    rows = []
    for i in range(0, len(r["groups"]) - per + 1, per):
        gs = r["groups"][i: i + per]
        rows.append({"run": name, "step": i // per + 1,
                     **{k: round(sum(g[k] for g in gs) / per, 4) for k in keys}})
    return rows


def config_diff(card_cfg: dict, config_path: Path) -> list[str]:
    """Dotted keys on which a run's resolved config differs from a config file."""
    a = _flat({k: v for k, v in card_cfg.items() if k not in CARD_ONLY})
    b = _flat(yaml.safe_load(config_path.read_text()))
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def build(runs: dict, weave: dict | None, phase4: Path) -> tuple[str, bool]:
    rows = {n: run_row(n, r) for n, r in runs.items()}
    full = {n: r for n, r in rows.items()
            if not r["zero_reward"] and not n.startswith(("p2_", "p4_")) and r["steps"] >= 100}
    # The gate is judged on the run whose rollouts were checked in Weave (the
    # plan's own settings), not on whichever arm happened to score highest.
    best = full.get((weave or {}).get("run")) or max(
        full.values(), key=lambda r: r["heldout_rise"], default=None)
    rise_ok = bool(best and best["heldout_rise"] >= MIN_RISE)
    rise_detail = "no full-length run" if not best else (
        f"`{best['run']}`: {_pct(best['heldout_base'])} to {_pct(best['heldout_final'])} "
        f"on {best['heldout_n']} held-out items ({100 * best['heldout_rise']:+.1f} points; "
        f"mean of the last three evals {_pct(best['heldout_last3_mean'])})")

    weave_ok = bool(weave and weave["found"] == weave["expected"] and not weave["missing"])
    weave_detail = "not checked" if not weave else (
        f"`{weave['run']}`: {weave['found']} of {weave['expected']} rollouts in Weave; "
        f"empty fields: {weave['missing'] or 'none'}")

    zero = next((r for r in rows.values() if r["zero_reward"]), None)
    zero_ok = bool(zero and zero["no_signal_mean"] == 1.0 and zero["max_weight_change"] == 0.0)
    a, b = rows.get("p2_seed_a"), rows.get("p2_seed_b")
    seed_ok = bool(a and b and a["first_batch"] and a["first_batch"] == b["first_batch"])
    sanity_detail = (
        ("zero reward: " + (f"{_pct(zero['no_signal_mean'])} equal-reward groups, largest weight "
                            f"change {zero['max_weight_change']:g} over {zero['steps']} steps"
                            if zero else "not run"))
        + "; same seed: " + (f"first batch `{a['first_batch']}` twice" if seed_ok else
                             "first batches differ or not run")
        + " (the item stream is covered by `tests/test_train_grpo.py`)")

    parity = next((n for n in PARITY_RUNS if n in runs), None)
    extra: list[str] = []
    if parity:
        diff = config_diff(runs[parity]["card"]["config"], phase4)
        extra = [k for k in diff if k not in ALLOWED | SHORT_RUN]
        parity_detail = (f"`{parity}` ran {rows[parity]['steps']} steps of `{phase4}`; it "
                         f"differs in {', '.join(f'`{k}`' for k in diff)}")
    else:
        parity_detail = "not run"
    # True, False, or None for "ran, but with a change the gate does not allow".
    parity_ok = (None if extra else True) if parity and rows[parity]["steps"] > 0 else False

    checks = [("Held-out reward rises at least 10 points over the base model", rise_ok,
               rise_detail),
              ("Every rollout appears in Weave with all fields filled", weave_ok, weave_detail),
              ("Both sanity checks pass", zero_ok and seed_ok, sanity_detail),
              ("The Phase 4 config runs with only model id, device and pass count changed",
               parity_ok, parity_detail)]
    word = {True: "pass", False: "FAIL", None: "partial"}
    states = [c[1] for c in checks]
    verdict = ("NOT PASSED" if False in states else
               "PASS" if all(states) else "PASS on every check but one, which needs a decision")
    ok = verdict == "PASS"
    md = ["# Phase 2: the GRPO loop on a small model", "",
          f"**Gate 2: {verdict}**", "",
          "| Check | Result | Detail |", "|---|---|---|"]
    md += [f"| {name} | {word[good]} | {detail} |" for name, good, detail in checks]
    if extra:
        md += ["", "The parity run changed " + ", ".join(f"`{k}`" for k in extra)
               + " as well, which the gate does not allow. See the caveats."]
    head = ("Run", "Learning rate", "Steps", "Held-out base", "Held-out final", "Rise",
            "Last 3 evals", "KL per token", "Train reward, first 10 groups", "Last 10",
            "Groups with no signal", "Peak GPU GB")
    md += ["", "## Runs", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows.values():
        kl = "n/a" if r["kl_final"] is None else f"{r['kl_final']:.4f}"
        md.append(f"| `{r['run']}`{' (zero reward)' if r['zero_reward'] else ''} "
                  f"| {r['learning_rate']:g} | {r['steps']} | {_pct(r['heldout_base'])} "
                  f"| {_pct(r['heldout_final'])} | {100 * r['heldout_rise']:+.1f} "
                  f"| {_pct(r['heldout_last3_mean'])} | {kl} "
                  f"| {_pct(r['train_reward_first10'])} | {_pct(r['train_reward_last10'])} "
                  f"| {_pct(r['no_signal_mean'])} "
                  f"| {'n/a' if r['peak_gpu_gb'] is None else r['peak_gpu_gb']} |")
    md += ["", "## Held-out reward by step", ""]
    for n in full:
        banks = sorted(k for k in runs[n]["heldout"][0] if k.startswith("reward/"))
        md += [f"`{n}`", "", "| Step | Reward | " + " | ".join(b[7:] for b in banks)
               + " | KL per token | Shot echo |", "|---|---|" + "---|" * (len(banks) + 2)]
        for h in runs[n]["heldout"]:
            md.append(f"| {h['step']} | {_pct(h['reward'])} | "
                      + " | ".join(_pct(h[b]) for b in banks)
                      + f" | {h['kl']:.4f} | {_pct(h['shot_echo'])} |")
        md.append("")
    return "\n".join(md).rstrip() + "\n", ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/phase2")
    p.add_argument("--report", default="results/phase2.md")
    p.add_argument("--phase4", default="configs/phase4_draft.yaml")
    args = p.parse_args()
    out = Path(args.out)
    (out / "runcards").mkdir(parents=True, exist_ok=True)
    runs = load_runs(Path(args.runs))
    if not runs:
        raise SystemExit(f"no runs under {args.runs}")
    _write_csv(out / "runs.csv", [run_row(n, r) for n, r in runs.items()])
    _write_csv(out / "heldout.csv", [{"run": n, **h} for n, r in runs.items()
                                     for h in r["heldout"]])
    _write_csv(out / "train_curve.csv", [row for n, r in runs.items()
                                         for row in train_curve(n, r)])
    for n, r in runs.items():
        (out / "runcards" / f"{n}.json").write_text(json.dumps(r["card"], indent=2) + "\n")
    weave_path = out / "weave_check.json"
    weave = json.loads(weave_path.read_text()) if weave_path.exists() else None
    md, ok = build(runs, weave, Path(args.phase4))
    notes = out / "notes.md"
    if notes.exists():
        md += "\n" + notes.read_text()
    Path(args.report).write_text(md)
    print(md.split("## Runs")[0])
    print(f"all checks pass: {ok} -> {args.report}")


if __name__ == "__main__":
    main()
