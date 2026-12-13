"""Interp: steer the 1-pass model with what the true hint changes (results/interp_steer.md).

The hint test (interp_hint) tells the model "the wrong result is on line F",
and the 1-pass model, wrong on 123 of the 128 sheets without it, gets them
right. Here that effect is cut down to one vector in one place: the residual
stream at the digit position (the position that predicts the answer's first
digits) after layer L of the 1-pass model.

Per sheet j, d_j[L] = hinted state - unhinted state at that place, from the
records interp_probe (no hint) and interp_hint (true hint) saved. Added to the
unhinted run of a sheet i the 1-pass model gets wrong, at one layer at a time:

  line  mean of d_j over the other sheets whose fault is on i's line: "the
        fault is on line F", carrying nothing else about sheet i
  away  the same mean for line g, the hint test's false line: a hint about a
        wrong line, the control for the hint's generic part
  own   d_i itself: everything the hint changed in that place, an upper bound

plus the unsteered run, which must reproduce interp_probe's 1-pass answer. All
of a sheet's conditions are rows of one forward of its unhinted prompt.

    python -m loopgrpo.interp_steer collect     # loads the model
    python -m loopgrpo.interp_steer report

Tensors stay under runs/ (never committed); `report` writes CSVs and summary.json.
"""
import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import yaml

from . import interp, prompt, runcard
from . import interp_hint as H
from . import interp_probe as Q
from . import train_grpo as T
from .interp_pilot import _file, _write, answer_stats

LAYERS = (5, 9, 13, 17, 21)  # the last pre-loop layer, three loop layers, one post-loop layer
KINDS = ("line", "away", "own")


def state1(res: dict, layer: int, loop_end: int):
    """The 1-pass model's residual after `layer` at the digit position (read index 0).
    Up to the loop's end, pass 1 of the 5-pass run is the 1-pass model exactly."""
    rec = res["resid"] if layer < loop_end else res["post"][1]
    return rec[(layer, 1)][0].float()


def deltas(none: dict, true: dict, layers, loop_end: int) -> dict:
    """{item: {layer: hinted - unhinted state}} for sheets saved in both conditions."""
    return {i: {L: state1(true[i], L, loop_end) - state1(none[i], L, loop_end) for L in layers}
            for i in none if i in true}


def vectors(d: dict, fault: dict, away: dict) -> dict:
    """d {item: {layer: delta}}, fault {item: F}, away {item: g}: per item
    {(kind, layer): vector}. A mean leaves out the sheet it steers."""
    import torch
    by_line = defaultdict(list)
    for i in d:
        by_line[fault[i]].append(i)
    out = {}
    for i in d:
        out[i] = {}
        for kind, line in (("line", fault[i]), ("away", away[i])):
            peers = [j for j in by_line[line] if j != i]
            for L in d[i]:
                if peers:
                    out[i][(kind, L)] = torch.stack([d[j][L] for j in peers]).mean(0)
        for L, v in d[i].items():
            out[i][("own", L)] = v
    return out


def conditions(vecs: dict, layers=LAYERS, kinds=KINDS) -> list[dict]:
    """The rows of one sheet's forward: the unsteered run, then each kind at each layer."""
    rows = [{"name": "none", "kind": None, "layer": None, "vector": None}]
    for L in layers:
        for kind in kinds:
            if (kind, L) in vecs:
                rows.append({"name": f"{kind}@{L}", "kind": kind, "layer": L, "vector": vecs[(kind, L)]})
    return rows


def _add(h, pos: int, V):
    h = h.clone()
    h[:, pos] += V.to(h.device, h.dtype)
    return h


def steer_forward(model, lay: dict, rows: list[dict], device: str) -> list[dict]:
    """One forward at 1 pass of the prompt in `lay`, a row per condition, each
    row's vector added after its layer at the digit position. answer_stats per row."""
    import torch
    T.set_passes(model.config, 1)
    if interp.text_model(model).config.loop_num_passes != 1:
        raise SystemExit("the pass count did not reach the text model's config")
    pos, n = lay["positions"][0], len(rows)
    hidden = next(r["vector"] for r in rows if r["vector"] is not None).shape[-1]
    replace = {}
    for L in sorted({r["layer"] for r in rows if r["layer"] is not None}):
        V = torch.stack([r["vector"].float() if r["layer"] == L else torch.zeros(hidden) for r in rows])
        replace[("resid", L, 1)] = partial(_add, pos=pos, V=V)
    ids = torch.tensor([lay["ids"]] * n, device=device)
    first = lay["n_prompt"] - 1
    with torch.no_grad(), interp.Recorder(model, [pos], replace=replace, rows=True):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(lay["ids"]) - first).logits
    stats = [answer_stats(logits[b, :len(lay["answer_ids"])], lay["answer_ids"], lay["wrong_ids"],
                          lay["first_digit"]) for b in range(n)]
    del logits
    T._release(device)
    return stats


def _load(run: Path, items: list[str], cond: str | None) -> dict:
    import torch
    out = {}
    for i in items:
        f = _file(run, i) if cond is None else H._hfile(run, i, cond)
        if f.exists():
            out[i] = torch.load(f, weights_only=False)
    return out


def collect(args) -> None:
    import torch
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(Path(args.config).read_text())
    recs = Q.sheets(cfg, args.entry, args.rung, 128)
    items = [r["item"]["item_id"] for r in recs]
    none, true = _load(Path(args.base), items, None), _load(Path(args.hint), items, "true")
    mc = {**T.load_config(args.model_config)["model"], "experts": "packed", "passes": 1,
          "device": args.device, "expert_cache_gib": args.cache_gib}
    if args.model_id:
        mc |= {"id": args.model_id, "revision": None}
    both = [i for i in items if i in none and i in true]
    targets = [r for r in recs if r["item"]["item_id"] in both and not none[r["item"]["item_id"]]["answer"][1]["greedy"]]
    targets = targets[:args.n]
    out = Path(args.out)
    todo = [r for r in targets if not _file(out, r["item"]["item_id"]).exists()]
    if not todo:
        print("every sheet is steered")
        return
    out.mkdir(parents=True, exist_ok=True)
    runcard.write(out / "runcard.json", kind="interp_steer", passes=1, seed=cfg["seed_base"],
                  config={"model": mc, "source": args.config, "entry": args.entry, "rung": args.rung,
                          "base": args.base, "hint": args.hint, "layers": LAYERS, "kinds": KINDS,
                          "sheets_with_both": len(both), "items": [r["item"]["item_id"] for r in targets]})
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    meta = prompt.model_meta()
    model = T.load_model(mc).to(args.device).eval()
    d = deltas({i: none[i] for i in both}, true, LAYERS, interp.text_model(model).config.loop_layer_index_end)
    vecs = vectors(d, {i: true[i]["meta"]["fault_line"] for i in d}, {i: true[i]["meta"]["g"] for i in d})
    for saved in (none, true):  # the states are spent: keep answers and meta only
        for i in saved:
            saved[i] = {"answer": saved[i]["answer"], "meta": saved[i]["meta"]}
    t0, done = time.time(), len(targets) - len(todo)
    for rec in todo:
        i = rec["item"]["item_id"]
        lay = Q.prepare(tok, rec, meta)
        rows = conditions(vecs[i])
        stats = steer_forward(model, lay, rows, args.device)
        tm = true[i]["meta"]
        res = {"meta": {**lay["meta"], "g": tm["g"], "tokens": tm["tokens"]},
               "saved": {"none": {p: none[i]["answer"][p] for p in Q.RUNS},
                         "true": {p: true[i]["answer"][p] for p in Q.RUNS}},
               "rows": [{"name": r["name"], "kind": r["kind"], "layer": r["layer"],
                         "norm": None if r["vector"] is None else float(r["vector"].norm()), **s}
                        for r, s in zip(rows, stats, strict=True)]}
        torch.save(res, _file(out, i))
        done += 1
        right = [r["name"] for r, s in zip(rows, stats, strict=True) if s["greedy"]]
        print(f"{done}/{len(targets)} sheets; right: {' '.join(right) or '-'}; "
              f"{time.time() - t0:.0f} s", flush=True)
    print(f"{len(todo)} sheets steered")


# ---------------------------------------------------------------- report: pure functions of saved results

def group(res: dict) -> str:
    """never: wrong at 3 and 5 passes too; looped: the loop fixes it."""
    s = res["saved"]["none"]
    return "looped" if s[3]["greedy"] or s[5]["greedy"] else "never"


def table(results: list[dict]) -> list[dict]:
    """Per group (all, never, looped) and condition: right answers, first digits
    right, the top token's class, and the change in log P of the corrected
    answer and of its first digits against the unsteered row."""
    rows = []
    for name in ("all", "never", "looped"):
        part = [r for r in results if name == "all" or group(r) == name]
        if not part:
            continue
        conds = list(dict.fromkeys(x["name"] for r in part for x in r["rows"]))
        for c in conds:
            pairs = [(next(x for x in r["rows"] if x["name"] == "none"), x, r)
                     for r in part for x in r["rows"] if x["name"] == c]
            cls = Counter(H.top_class(r["meta"], x["top"][0][0]) for _, x, r in pairs)
            first = [x["top"][0][0] == r["meta"]["answer_ids"][r["meta"]["first_digit"]] for _, x, r in pairs]
            dlp = [x["lp"] - base["lp"] for base, x, _ in pairs]
            dfirst = [x["first_lp"] - base["first_lp"] for base, x, _ in pairs]
            rows.append({"group": name, "cond": c, "kind": pairs[0][1]["kind"], "layer": pairs[0][1]["layer"],
                         "n": len(pairs), "right": sum(x["greedy"] for _, x, _ in pairs), "first_right": sum(first),
                         "d_lp_mean": statistics.fmean(dlp), "d_lp_median": statistics.median(dlp),
                         "d_first_lp_mean": statistics.fmean(dfirst),
                         "norm_mean": statistics.fmean(x["norm"] for _, x, _ in pairs) if pairs[0][1]["norm"] is not None else None,
                         **{f"top_{k}": cls[k] for k in H.CLASSES}})
    return rows


def checks(results: list[dict]) -> dict:
    """The unsteered row against interp_probe's 1-pass record (batch shape can
    flip close calls), and the true hint's own 1-pass result on these sheets."""
    gaps = [abs(next(x for x in r["rows"] if x["name"] == "none")["lp"] - r["saved"]["none"][1]["lp"]) for r in results]
    agree = sum(next(x for x in r["rows"] if x["name"] == "none")["greedy"] == r["saved"]["none"][1]["greedy"]
                for r in results)
    return {"sheets": len(results), "none_agrees_with_saved": agree, "none_lp_gap_max": max(gaps, default=0.0),
            "true_hint_right_at_1": sum(r["saved"]["true"][1]["greedy"] for r in results),
            "groups": dict(Counter(group(r) for r in results))}


def report(args) -> None:
    import torch
    run, out = Path(args.run), Path(args.out)
    results = [torch.load(f, weights_only=False) for f in sorted(run.glob("*.pt"))]
    if not results:
        raise SystemExit(f"no steered sheets in {run}")
    out.mkdir(parents=True, exist_ok=True)
    rows = table(results)
    _write(out / "steer.csv", rows)
    _write(out / "items.csv", [{"item_id": r["meta"]["item_id"], "fault_line": r["meta"]["fault_line"],
                                "g": r["meta"]["g"], "group": group(r),
                                **{x["name"]: int(x["greedy"]) for x in r["rows"]}} for r in results])
    summary = {"checks": checks(results), "steer": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["checks"]))
    for r in rows:
        if r["group"] == "all":
            print(f"{r['cond']:>8}: right {r['right']}/{r['n']}, first {r['first_right']}, "
                  f"d_lp {r['d_lp_mean']:+.2f}, d_first {r['d_first_lp_mean']:+.2f}, "
                  f"top corrected/g/copy {r['top_corrected']}/{r['top_line_g']}/{r['top_copy_fault']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--config", default="configs/depth_map.yaml")
    c.add_argument("--entry", default="recheck_v2_noref")
    c.add_argument("--rung", default="recheck_v2:noref@d0.75")
    c.add_argument("--model-config", default="configs/phase4_draft.yaml")
    c.add_argument("--model-id", default=None, help="a local model directory instead (dry runs)")
    c.add_argument("--base", default="runs/interp_probe")
    c.add_argument("--hint", default="runs/interp_hint")
    c.add_argument("--out", default="runs/interp_steer")
    c.add_argument("--n", type=int, default=64, help="sheets the 1-pass model gets wrong, in item order")
    c.add_argument("--device", default="mps")
    c.add_argument("--cache-gib", type=float, default=0.0)
    r = sub.add_parser("report")
    r.add_argument("--run", default="runs/interp_steer")
    r.add_argument("--out", default="results/interp_steer")
    args = ap.parse_args()
    collect(args) if args.cmd == "collect" else report(args)


if __name__ == "__main__":
    main()
