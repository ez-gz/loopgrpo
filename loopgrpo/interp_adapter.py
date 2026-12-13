"""Which layers carry what RL training changed? Stage D of docs/interp_plan.md,
read from activations rather than weights.

Each eval sheet runs teacher-forced (prompt plus the corrected answer, as in
interp_probe) under the base model and under a saved adapter put on whole or in
part (`packed_lora`): only the layers before the loop, only the loop, only the
layers after it, only attention, only experts. Per sheet and condition it keeps
log P of the corrected answer and whether greedy decoding gives it. A part's
share of the adapter's effect is (part - base) / (whole - base) on log P, as in
the splice test.

The sheets are step 1's cross-pass eval items (`configs/p1_twin_eval.yaml`,
recheck only), so the GPU's greedy answers for the same sheets (runs/twin_*)
check this path. `--fault last` keeps sheets whose fault is on the last line,
the ones the 1-pass adapter learned to repair (results/p1_twin.md, addendum).

    python -m loopgrpo.interp_adapter run --adapter runs/p3_smoke_p1/adapter --passes 1 \\
        --fault last --out runs/interp_adapter_a1
    python -m loopgrpo.interp_adapter report --run runs/interp_adapter_a1 --out results/interp_adapter/a1
"""
import argparse
import csv
import json
import time
from pathlib import Path

from . import interp, interp_probe, packed_lora, prompt, runcard, sheet
from . import stack_check as S
from . import train_grpo as T

STAT_KEYS = ("lp", "greedy", "first_lp")


def conditions(config, names: list[str]) -> dict[str, tuple | None]:
    """name -> (layers, parts) for packed_lora.attach; None is the base model."""
    start, end, n = config.loop_layer_index_start, config.loop_layer_index_end, config.num_hidden_layers
    every = {"base": None, "whole": (None, packed_lora.PARTS),
             "pre": (set(range(start)), packed_lora.PARTS), "loop": (set(range(start, end)), packed_lora.PARTS),
             "post": (set(range(end, n)), packed_lora.PARTS), "attn": (None, ("attn",)),
             "experts": (None, ("experts",))}
    for name in names:
        if name.startswith("layers:"):  # layers:6+7+8, or layers:6+7+8/attn for one part
            spec, _, part = name.partition("/")
            every[name] = ({int(i) for i in spec.split(":")[1].split("+")}, (part,) if part else packed_lora.PARTS)
    return {name: every[name] for name in names}


def run_condition(model, lays: list[dict], adapter, cond, passes: int, device: str, pad: int,
                  batch: int) -> list[dict]:
    """Each sheet's answer stats under one condition, in order, in batches of
    `batch`. A batch holds sheets with the same number of lines: the recorder
    reads the same positions in every row."""
    detach = packed_lora.attach(model, adapter, *cond) if cond is not None else (lambda: None)
    try:
        out: list[dict] = [{}] * len(lays)
        groups: dict[int, list[int]] = {}
        for j, x in enumerate(lays):
            groups.setdefault(len(x["read"]), []).append(j)
        for idx in groups.values():
            for i in range(0, len(idx), batch):
                part = idx[i:i + batch]
                _, stats = interp_probe.forward(model, [lays[j] for j in part], passes, device, pad)
                for j, s in zip(part, stats, strict=True):
                    out[j] = {k: s[k] for k in STAT_KEYS}
        return out
    finally:
        detach()


def sheets(config_path: str, limit: int, fault: str) -> list[dict]:
    recs = []
    for r in S.records(T.load_config(config_path), limit):
        if r["item"]["domain"] != "recheck_v2":
            continue
        f = sheet.fault(r["item"]["problem"])
        last = f["fault_line"] == f["n_lines"]
        if fault == "all" or (fault == "last") == last:
            recs.append(r)
    return recs


def gpu_greedy(item_ids: set[str], passes: int) -> dict:
    """The GPU eval's greedy right/wrong for these sheets: {arm: {item_id: 0/1}}."""
    out = {}
    for arm in ("base", "a1", "a3"):
        path = Path(f"runs/twin_{arm}/tf_p{passes}.jsonl")
        if path.exists():
            rows = (json.loads(line) for line in path.read_text().splitlines())
            out[arm] = {r["item_id"]: int(r["reward"] > 0) for r in rows if r["item_id"] in item_ids}
    return out


def run(args) -> None:
    from transformers import AutoTokenizer

    recs = sheets(args.config, args.limit, args.fault)
    mc = {**T.load_config(args.model_config)["model"], "experts": "packed", "passes": args.passes,
          "device": args.device, "expert_cache_gib": args.cache_gib}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    meta = prompt.model_meta()
    lays = [interp_probe.prepare(tok, r, meta) for r in recs]
    gpu = gpu_greedy({x["meta"]["item_id"] for x in lays}, args.passes)
    path = out / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {
        "sheets": [{**{k: x["meta"][k] for k in ("item_id", "n_lines", "fault_line", "fault_op")},
                    "rung": r["item"]["rung"], "gpu": {a: g.get(x["meta"]["item_id"]) for a, g in gpu.items()}}
                   for r, x in zip(recs, lays, strict=True)], "conditions": {}}
    if [s["item_id"] for s in res["sheets"]] != [x["meta"]["item_id"] for x in lays]:
        raise SystemExit(f"{path} holds other sheets: use another --out")
    model = None
    cfg_conds = None
    t0 = time.time()
    for name in args.conditions.split(","):
        if name in res["conditions"]:
            continue
        if model is None:
            runcard.write(out / "runcard.json", kind="interp_adapter", passes=args.passes, seed=None,
                          config={"model": mc, "adapter": args.adapter, "source": args.config, "limit": args.limit,
                                  "fault": args.fault, "conditions": args.conditions, "batch": args.batch})
            model = T.load_model(mc).to(args.device).eval()
            cfg_conds = interp.text_model(model).config
            adapter = packed_lora.read(args.adapter)  # read once; each condition puts on what it needs
        cond = conditions(cfg_conds, [name])[name]
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id  # as interp_probe
        res["conditions"][name] = run_condition(model, lays, adapter, cond, args.passes, args.device, pad, args.batch)
        path.write_text(json.dumps(res) + "\n")
        right = sum(s["greedy"] for s in res["conditions"][name])
        print(f"{name}: greedy {right}/{len(lays)}, mean log P "
              f"{sum(s['lp'] for s in res['conditions'][name]) / len(lays):.3f}; {time.time() - t0:.0f} s", flush=True)


def report_rows(res: dict, min_effect: float) -> list[dict]:
    """One row a condition: greedy accuracy, mean log P, and its share of the whole
    adapter's effect on log P over sheets where the whole adapter moves log P by
    min_effect or more."""
    conds, n = res["conditions"], len(res["sheets"])
    base, whole = conds.get("base"), conds.get("whole")
    rows = []
    for name, stats in conds.items():
        row = {"condition": name, "sheets": n, "greedy": round(sum(s["greedy"] for s in stats) / n, 3),
               "mean_lp": round(sum(s["lp"] for s in stats) / n, 3)}
        if base and whole:
            fr = [(s["lp"] - b["lp"]) / (w["lp"] - b["lp"]) for s, b, w in zip(stats, base, whole, strict=True)
                  if abs(w["lp"] - b["lp"]) >= min_effect]
            row |= {"share": round(sum(fr) / len(fr), 3) if fr else None,
                    "share_median": round(sorted(fr)[len(fr) // 2], 3) if fr else None, "n_share": len(fr),
                    "fixed": sum(s["greedy"] and not b["greedy"] for s, b in zip(stats, base, strict=True)),
                    "broken": sum(b["greedy"] and not s["greedy"] for s, b in zip(stats, base, strict=True))}
        rows.append(row)
    return rows


def agreement(res: dict) -> list[dict]:
    """This path's greedy against the GPU eval's, per arm it can be matched to."""
    rows = []
    for name, arm in (("base", "base"), ("whole", res.get("arm"))):
        stats = res["conditions"].get(name)
        if not stats or arm is None:
            continue
        pairs = [(s["greedy"], sh["gpu"].get(arm)) for s, sh in zip(stats, res["sheets"], strict=True)
                 if sh["gpu"].get(arm) is not None]
        rows.append({"condition": name, "gpu_arm": arm, "sheets": len(pairs),
                     "agree": sum(int(a) == b for a, b in pairs), "mac_right": sum(int(a) for a, _ in pairs),
                     "gpu_right": sum(b for _, b in pairs)})
    return rows


def report(args) -> None:
    res = json.loads((Path(args.run) / "results.json").read_text())
    res["arm"] = args.arm
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("conditions.csv", report_rows(res, args.min_effect)), ("agreement.csv", agreement(res))):
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        for r in rows:
            print(r)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--adapter", required=True)
    r.add_argument("--passes", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--conditions", default="base,whole,pre,loop,post,attn,experts",
                   help="base, whole, pre, loop, post, attn, experts, layers:6+7+8, layers:6+7+8/attn")
    r.add_argument("--fault", default="last", choices=["last", "earlier", "all"])
    r.add_argument("--config", default="configs/p1_twin_eval.yaml")
    r.add_argument("--limit", type=int, default=48)
    r.add_argument("--model-config", default="configs/phase4_draft.yaml")
    r.add_argument("--batch", type=int, default=4, help="8 took the 32 GB Mac under its memory floor")
    r.add_argument("--device", default="mps")
    r.add_argument("--cache-gib", type=float, default=0.0)
    p = sub.add_parser("report")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arm", default=None, help="the GPU eval arm the whole adapter is: a1 or a3")
    p.add_argument("--min-effect", type=float, default=1.0)
    args = ap.parse_args()
    {"run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
