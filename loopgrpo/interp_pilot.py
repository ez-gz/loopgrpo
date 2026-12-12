"""Interp pilot: what changes inside the loop, pass by pass (docs/interp_plan.md, stage A).

Items are depth-map recheck sheets picked by how llama.cpp's greedy answer moved
with depth (results/depth_map/items.csv): wrong at 1 pass and right by 3
("gain3"), right only at 5 ("gain5"), never right ("never"). Per item:

  - one forward at 5 passes over the prompt plus the corrected answer, under
    interp.Recorder: every pass's residuals, expert routes, attention mass on
    each sheet line and message depth weights. Pass k of a 5-pass run is the
    k-pass model (tests/test_interp.py), so this forward covers passes 1 to 5.
  - forwards at 4, 3, 2 and 1 passes for the exact log-probability of the
    corrected answer at each pass count. The post-loop layers see only the last
    pass, so nothing here is a learned or approximate lens.

    python -m loopgrpo.interp_pilot collect --out runs/interp_pilot     # loads the model
    python -m loopgrpo.interp_pilot report --run runs/interp_pilot --out results/interp_pilot

Tensors stay under runs/ (never committed); `report` writes CSVs and summary.json.
"""
import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import yaml

from . import env, interp, prompt, runcard, sheet, sweep
from . import train_grpo as T

PATTERNS = {"gain3": "011", "gain5": "001", "never": "000", "always": "111"}  # greedy at 1, 3, 5
MAX_PASSES = 5
MESSAGES = ("q", "k", "v", "mlp")


def pick(items_csv: Path, entry: str, rung: str, counts: dict[str, int]) -> list[dict]:
    """The first `counts[group]` items of each greedy pattern, in file order."""
    greedy, order = defaultdict(dict), []
    with open(items_csv) as f:
        for r in csv.DictReader(f):
            if r["entry"] == entry and r["rung"] == rung:
                if r["item_id"] not in greedy:
                    order.append(r["item_id"])
                greedy[r["item_id"]][int(r["passes"])] = int(r["greedy_correct"])
    out, taken = [], defaultdict(int)
    for i in order:
        pattern = "".join(str(greedy[i].get(p, "?")) for p in (1, 3, 5))
        group = next((g for g, want in PATTERNS.items() if want == pattern), None)
        if group and taken[group] < counts.get(group, 0):
            taken[group] += 1
            out.append({"item_id": i, "group": group, "llama_greedy": dict(sorted(greedy[i].items()))})
    return out


def printed(problem: str, line: int) -> int:
    """The result a sheet line shows."""
    m = next(m for m in sheet._LINE.finditer(problem) if int(m[1]) == line)
    return int(m[5].replace(",", ""))


def layout(tok, text: str, problem: str, answer: str) -> dict:
    """Token ids of the prompt plus ` answer`, and where the sheet sits in them.

    lines: [start, end) of each line of the asked sheet. spans: everything
    before the sheet (instruction, shots), each line, then the rest up to and
    including the token at `digit`. digit: the position that predicts the
    answer's first token with a digit in it (the answer opens with a lone space
    token on this tokenizer). positions: digit, the prompt's last token if that
    is another one, then each line's last token (the end of its result).
    """
    enc = tok(text, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), enc["offset_mapping"]
    full = list(tok(text + " " + answer)["input_ids"])
    if full[: len(ids)] != ids:
        raise ValueError("the prompt's tokens change when the answer is appended")
    base, lines = text.rindex(problem), []
    for m in sheet._LINE.finditer(problem):
        a, b = base + m.start(), base + m.end()
        toks = [i for i, (s, e) in enumerate(offsets) if s < b and e > a]
        lines.append((toks[0], toks[-1] + 1))
    n, answer_ids = len(ids), full[len(ids):]
    j = next(j for j, t in enumerate(answer_ids) if any(ch.isdigit() for ch in tok.decode([t])))
    digit = n - 1 + j
    head = [digit] + ([n - 1] if digit != n - 1 else [])
    return {"ids": full, "n_prompt": n, "answer_ids": answer_ids, "first_digit": j, "lines": lines,
            "spans": [(0, lines[0][0]), *lines, (lines[-1][1], digit + 1)],
            "positions": head + [b - 1 for _, b in lines],
            "names": ["digit"] + (["prompt_end"] if len(head) == 2 else [])
            + [f"line{i + 1}_end" for i in range(len(lines))]}


def answer_stats(logits, answer_ids: list[int], wrong_ids: list[int], j: int, k: int = 5) -> dict:
    """`logits` [len(answer_ids), vocab]: row i predicts answer_ids[i]. Teacher-forced
    log-probability of the corrected answer, whether greedy would give it, and at
    row j (the first digits) the top tokens and the log-probability of the first
    digits the faulty line printed, when they differ from the corrected ones."""
    import torch
    lp = torch.log_softmax(logits.float().cpu(), -1)
    target = torch.tensor(answer_ids)
    per_token = lp[torch.arange(len(answer_ids)), target]
    row = lp[j]
    top = row.topk(k)
    differs = len(wrong_ids) > j and wrong_ids[j] != answer_ids[j]
    return {"token_lp": per_token.tolist(), "lp": float(per_token.sum()),
            "greedy": bool((lp.argmax(-1) == target).all()),
            "first_lp": float(row[answer_ids[j]]),
            "first_wrong_lp": float(row[wrong_ids[j]]) if differs else None,
            "top": [(int(i), float(v)) for v, i in zip(top.values, top.indices, strict=True)]}


def collect_one(model, tok, rec: dict, meta, device: str, max_passes: int = MAX_PASSES) -> dict:
    """Everything the report reads for one item (module docstring)."""
    import torch
    item, lm = rec["item"], interp.text_model(model)
    f = sheet.fault(item["problem"])
    text = prompt.render(env.build_messages(item, rec["shots"]), meta)
    lay = layout(tok, text, item["problem"], str(item["answer"]))
    shown = printed(item["problem"], f["fault_line"])
    wrong = layout(tok, text, item["problem"], str(shown))["answer_ids"]
    ids = torch.tensor([lay["ids"]], device=device)
    n_answer = len(lay["answer_ids"])
    out = {"meta": {**f, "printed": shown, **{k: lay[k] for k in
                    ("n_prompt", "answer_ids", "first_digit", "lines", "spans", "positions", "names")},
                    "wrong_ids": wrong},
           "answer": {}, "post": {}, "exact": {}}
    loop_end = lm.config.loop_layer_index_end
    for passes in range(max_passes, 0, -1):
        T.set_passes(model.config, passes)
        if lm.config.loop_num_passes != passes:
            raise SystemExit("the pass count did not reach the text model's config")
        with torch.no_grad(), interp.Recorder(model, lay["positions"], lay["spans"]) as r:
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=n_answer + 1).logits
        out["answer"][passes] = answer_stats(logits[0, :n_answer], lay["answer_ids"], wrong,
                                             lay["first_digit"])
        if passes == max_passes:
            out |= {"resid": r.resid, "routes": r.routes, "attn": r.attn, "depth": r.depth}
        else:  # the loop's states must be the bigger run's first passes; the post-loop ones are new
            out["exact"][passes] = max(float((v - out["resid"][key]).abs().max())
                                       for key, v in r.resid.items() if key[0] < loop_end)
        out["post"][passes] = {key: (r.resid[key], r.attn.get(key)) for key in r.resid
                               if key[0] >= loop_end}
        del logits
        T._release(device)
    T.set_passes(model.config, max_passes)
    return out


# ---------------------------------------------------------------- report: pure functions of saved results

def _rel(a, b) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def item_row(res: dict, group: str, item_id: str) -> dict:
    m = res["meta"]
    row = {"item_id": item_id, "group": group, "n_lines": m["n_lines"], "fault_line": m["fault_line"],
           "fault_op": m["fault_op"], "n_answer_tokens": len(m["answer_ids"])}
    for p, a in sorted(res["answer"].items()):
        row[f"lp_p{p}"] = round(a["lp"], 4)
        row[f"greedy_p{p}"] = int(a["greedy"])
        gap = None if a["first_wrong_lp"] is None else a["first_lp"] - a["first_wrong_lp"]
        row[f"fix_vs_copy_p{p}"] = None if gap is None else round(gap, 4)
    return row


def loop_layers(res: dict) -> range:
    """The layers called more than once: the loop."""
    layers = sorted({layer for layer, call in res["resid"] if call > 1})
    return range(layers[0], layers[-1] + 1)


def per_pass(res: dict, loop: range) -> list[dict]:
    """At the digit position, for each pass k: how far the loop's states moved
    from pass k-1 and how far they are from the last pass, how many experts it
    kept, and the attention share on the faulty line (all loop layers and heads)."""
    passes = sorted({c for (layer, c) in res["resid"] if layer in loop})
    last, m = passes[-1], res["meta"]
    fault = m["fault_line"]  # spans: [before, line 1 .. line L, rest]
    lines = m["spans"][1:1 + m["n_lines"]]
    chance = (lines[fault - 1][1] - lines[fault - 1][0]) / sum(b - a for a, b in lines)
    rows = []
    for k in passes:
        h = {layer: res["resid"][(layer, k)][0] for layer in loop}
        row = {"pass": k, "fault_chance": chance,
               "to_last": sum(_rel(h[la], res["resid"][(la, last)][0]) for la in loop) / len(loop),
               "to_last_final_layer": _rel(h[loop[-1]], res["resid"][(loop[-1], last)][0])}
        if k > 1:
            row["step"] = sum(_rel(h[la], res["resid"][(la, k - 1)][0]) for la in loop) / len(loop)
            row["step_final_layer"] = _rel(h[loop[-1]], res["resid"][(loop[-1], k - 1)][0])
            same = [len(set(res["routes"][(la, k)][0].tolist()) & set(res["routes"][(la, k - 1)][0].tolist()))
                    / res["routes"][(la, k)].shape[-1] for la in loop]
            row["experts_kept"] = sum(same) / len(same)
        mass = [res["attn"][(la, k)][0] for la in loop if (la, k) in res["attn"]]  # [heads, spans] each
        if mass:
            on_lines = sum(float(x[:, 1:1 + m["n_lines"]].sum()) for x in mass)
            row["fault_share"] = sum(float(x[:, fault].sum()) for x in mass) / max(on_lines, 1e-12)
            row["sheet_mass"] = on_lines / sum(float(x.sum()) for x in mass)
        rows.append(row)
    return rows


def head_shares(results: list[dict]) -> dict:
    """{(layer, call, head): [fault mass, line mass, chance-weighted line mass]}
    summed over items at the digit position, for every recorded attention call."""
    acc = defaultdict(lambda: [0.0, 0.0, 0.0])
    for res in results:
        m = res["meta"]
        lines = m["spans"][1:1 + m["n_lines"]]
        chance = (lines[m["fault_line"] - 1][1] - lines[m["fault_line"] - 1][0]) / sum(b - a for a, b in lines)
        for (layer, call), x in res["attn"].items():
            on = x[0, :, 1:1 + m["n_lines"]].sum(-1)
            hit = x[0, :, m["fault_line"]]
            for hd in range(x.shape[1]):
                a = acc[(layer, call, hd)]
                a[0] += float(hit[hd])
                a[1] += float(on[hd])
                a[2] += float(on[hd]) * chance
    return acc


def depth_table(results: list[dict]) -> list[dict]:
    """Mean message depth weights at the digit position: for each loop layer, pass
    and message, the weight on each of the previous pass's snapshots (the last
    is its final state). Message keys count loop layers from 0; rows give both."""
    acc, n = {}, defaultdict(int)
    for res in results:
        for key, w in res["depth"].items():
            acc[key] = acc.get(key, 0) + w[0]
            n[key] += 1
    start = loop_layers(results[0])[0]
    rows = []
    for (index, p), w in sorted(acc.items()):
        w = w / n[(index, p)]
        for mi, name in enumerate(MESSAGES):
            rows.append({"layer": start + index, "loop_index": index, "pass": p, "message": name,
                         **{f"s{s}": round(float(w[mi, s]), 4) for s in range(w.shape[-1])}})
    return rows


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def report(args) -> None:
    import torch
    run, out = Path(args.run), Path(args.out)
    card = json.loads((run / "runcard.json").read_text())
    chosen = card["config"]["items"]
    results, rows, pass_rows = [], [], []
    for c in chosen:
        path = _file(run, c["item_id"])
        if not path.exists():
            continue
        res = torch.load(path, weights_only=False)
        loop = loop_layers(res)
        results.append(res)
        row = item_row(res, c["group"], c["item_id"])
        row |= {f"llama_greedy_p{p}": v for p, v in c["llama_greedy"].items()}
        rows.append(row)
        pass_rows += [{"group": c["group"], "item_id": c["item_id"], **r} for r in per_pass(res, loop)]
    if not results:
        raise SystemExit(f"no results in {run}")
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "items.csv", rows)
    _write(out / "passes.csv", pass_rows)

    groups = sorted({r["group"] for r in rows}, key=list(PATTERNS).index)
    by_pass = []
    for g in [*groups, "all"]:
        mine = [r for r in rows if g in (r["group"], "all")]
        for p in range(1, MAX_PASSES + 1):
            pr = [r for r in pass_rows if g in (r["group"], "all") and r["pass"] == p]
            by_pass.append({"group": g, "pass": p, "items": len(mine),
                            "mean_lp": _mean([r.get(f"lp_p{p}") for r in mine]),
                            "greedy_right": _mean([r.get(f"greedy_p{p}") for r in mine]),
                            "fix_vs_copy": _mean([r.get(f"fix_vs_copy_p{p}") for r in mine]),
                            **{k: _mean([r.get(k) for r in pr]) for k in
                               ("step", "step_final_layer", "to_last", "to_last_final_layer",
                                "experts_kept", "fault_share", "fault_chance", "sheet_mass")}})
    _write(out / "by_pass.csv", [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
                                 for r in by_pass])

    heads = [{"layer": la, "call": c, "head": hd, "fault_share": f / max(on, 1e-12),
              "lift": f / max(ch, 1e-12), "line_mass": on / len(results)}
             for (la, c, hd), (f, on, ch) in head_shares(results).items()]
    heads.sort(key=lambda r: (r["layer"], r["call"], r["head"]))
    _write(out / "heads.csv", [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
                               for r in heads])
    _write(out / "depth.csv", depth_table(results))

    agree = {p: _mean([int(r[f"greedy_p{p}"] == r[f"llama_greedy_p{p}"]) for r in rows
                       if f"llama_greedy_p{p}" in r]) for p in (1, 3, 5)}
    exact = max((v for res in results for v in res["exact"].values()), default=None)
    summary = {"items": len(results), "groups": {g: sum(r["group"] == g for r in rows) for g in groups},
               "greedy_agrees_with_llama_cpp": agree, "max_loop_state_gap_vs_5_pass_run": exact,
               "model": card["config"]["model"]["id"], "git_sha": card.get("git_sha")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def _file(run: Path, item_id: str) -> Path:
    return run / (item_id.replace("/", "__") + ".pt")


def _write(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def collect(args) -> None:
    import torch
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(Path(args.config).read_text())
    entry = next(e for e in cfg["banks"] if e["name"] == args.entry)
    counts = {g: int(n) for g, n in (kv.split("=") for kv in args.counts.split(","))}
    chosen = pick(Path(args.items), args.entry, args.rung, counts)
    recs = {r["item"]["item_id"]: r for r in sweep.select_items(entry, cfg["seed_base"])}
    mc = {**T.load_config(args.model_config)["model"], "experts": args.experts, "passes": MAX_PASSES,
          "device": args.device, "expert_cache_gib": args.cache_gib}
    if args.model_id:
        mc |= {"id": args.model_id, "revision": None}
    if args.experts == "dense":
        mc["dtype"] = args.dtype or mc.get("dtype", "float32")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runcard.write(out / "runcard.json", kind="interp_pilot", passes=MAX_PASSES, seed=cfg["seed_base"],
                  config={"model": mc, "source": args.config, "entry": args.entry, "rung": args.rung,
                          "counts": counts, "items": chosen})
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    model = T.load_model(mc).to(args.device).eval()
    meta, t0 = prompt.model_meta(), time.time()
    for n, c in enumerate(chosen):
        path = _file(out, c["item_id"])
        if path.exists():
            continue
        res = collect_one(model, tok, recs[c["item_id"]], meta, args.device)
        torch.save(res, path)
        lp = " ".join(f"p{p} {a['lp']:.2f}" for p, a in sorted(res["answer"].items()))
        print(f"{n + 1}/{len(chosen)} {c['group']} {c['item_id']} {res['meta']['n_prompt']} tokens: "
              f"log P(corrected) {lp}; exact {max(res['exact'].values()):.2g}; {time.time() - t0:.0f} s",
              flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", default="runs/interp_pilot")
    c.add_argument("--config", default="configs/depth_map.yaml")
    c.add_argument("--items", default="results/depth_map/items.csv")
    c.add_argument("--entry", default="recheck_v2_noref")
    c.add_argument("--rung", default="recheck_v2:noref@d0.75")
    c.add_argument("--counts", default="gain3=8,gain5=4,never=6")
    c.add_argument("--model-config", default="configs/phase4_draft.yaml")
    c.add_argument("--model-id", default=None, help="a local model directory instead (dry runs)")
    c.add_argument("--experts", default="packed", choices=["packed", "dense"])
    c.add_argument("--dtype", default=None, help="dense only")
    c.add_argument("--device", default="mps")
    c.add_argument("--cache-gib", type=float, default=2.0)
    r = sub.add_parser("report")
    r.add_argument("--run", default="runs/interp_pilot")
    r.add_argument("--out", default="results/interp_pilot")
    args = ap.parse_args()
    {"collect": collect, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
