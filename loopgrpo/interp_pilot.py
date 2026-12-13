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
    python -m loopgrpo.interp_pilot patch     # the fault-moving test (and --twin null, its control)
    python -m loopgrpo.interp_pilot splice    # which messages carry the fault's line (splice_mask)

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


KINDS = ("corrected", "copy_fault", "copy_other_line", "other")


def digit_token(tok, value: int) -> int:
    """The first token with a digit in ` value`: what the digit position predicts."""
    ids = tok(" " + str(value), add_special_tokens=False)["input_ids"]
    return next(t for t in ids if any(ch.isdigit() for ch in tok.decode([t])))


def answer_kinds(tok, res: dict, problem: str) -> dict:
    """{passes: kind} of the top token at the digit position: the corrected result's
    first digits, the faulty line's printed result's, another line's printed
    result's, or none of those."""
    m = res["meta"]
    shown = {int(x[1]): int(x[5].replace(",", "")) for x in sheet._LINE.finditer(problem)}
    corrected, fault = digit_token(tok, m["corrected"]), digit_token(tok, shown[m["fault_line"]])
    others = {digit_token(tok, v) for i, v in shown.items() if i != m["fault_line"]}
    kinds = {}
    for p, a in res["answer"].items():
        top = a["top"][0][0]
        kinds[p] = ("corrected" if top == corrected else "copy_fault" if top == fault
                    else "copy_other_line" if top in others else "other")
    return kinds


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def report(args) -> None:
    import torch
    run, out = Path(args.run), Path(args.out)
    card = json.loads((run / "runcard.json").read_text())
    chosen = card["config"]["items"]
    mc, src = card["config"]["model"], yaml.safe_load(Path(card["config"]["source"]).read_text())
    entry = next(e for e in src["banks"] if e["name"] == card["config"]["entry"])
    problems = {r["item"]["item_id"]: r["item"]["problem"] for r in sweep.select_items(entry, src["seed_base"])}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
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
        row |= {f"top_p{p}": k for p, k in sorted(answer_kinds(tok, res, problems[c["item_id"]]).items())}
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
                            **{f"top_{k}": _mean([int(r.get(f"top_p{p}") == k) for r in mine]) for k in KINDS},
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

# ---------------------------------------------------------------- patch: do the messages carry where the fault is?

def move_fault(problem: str) -> dict | None:
    """The same sheet with its faulty line f printed right and line g, the end of
    the sheet farther from f, printed wrong by f's error (minus it if plus would
    change g's digit count), each result in its line's own format. Returns the
    twin's problem, g, g's right result and its printed one; None for a sheet
    whose lines read each other, or when neither sign keeps g's digit count."""
    lines = list(sheet._LINE.finditer(problem))
    if any(sheet._REF.search(m[0]) for m in lines):
        return None
    f = sheet.fault(problem)
    fi, n = f["fault_line"], len(lines)
    g = 1 if fi > n / 2 else n
    shown = {int(m[1]): int(m[5].replace(",", "")) for m in lines}
    err, right = shown[fi] - f["corrected"], shown[g]
    wrong = next((v for v in (right + err, right - err) if v > 0 and len(str(v)) == len(str(right))), None)
    if wrong is None:
        return None
    out = problem
    for i, v in ((fi, f["corrected"]), (g, wrong)):
        out = _reprint(out, lines[i - 1], v)
    moved = sheet.fault(out)
    if (moved["fault_line"], moved["corrected"]) != (g, right):
        raise ValueError("moving the fault did not move it")
    return {"problem": out, "line": g, "corrected": right, "printed": wrong}


def reslip(problem: str) -> dict | None:
    """The control for `move_fault`: the same sheet with its faulty line f printed
    wrong by the opposite slip (corrected minus f's error, not plus). The fault
    and its corrected result stay; only f's wrong digits change. Slips never touch
    the units digit, so the last digit stays too. Returns move_fault's fields with
    line f; None for a sheet whose lines read each other, or when the opposite
    slip changes f's digit count."""
    lines = list(sheet._LINE.finditer(problem))
    if any(sheet._REF.search(m[0]) for m in lines):
        return None
    f = sheet.fault(problem)
    m = lines[f["fault_line"] - 1]
    shown = int(m[5].replace(",", ""))
    other = 2 * f["corrected"] - shown
    if other <= 0 or len(str(other)) != len(str(shown)):
        return None
    out = _reprint(problem, m, other)
    again = sheet.fault(out)
    if (again["fault_line"], again["corrected"]) != (f["fault_line"], f["corrected"]):
        raise ValueError("reslipping moved the fault")
    return {"problem": out, "line": f["fault_line"], "corrected": f["corrected"], "printed": other}


def _reprint(problem: str, m, v: int) -> str:
    """`problem` with line match m's printed result set to v, in the line's format."""
    return problem.replace(m[0], m[0][: m.start(5) - m.start()] + (f"{v:,}" if "," in m[5] else str(v)), 1)


TWINS = {"move": move_fault, "null": reslip}
PATCHES = {"own2": (2, ()), "own3": (3, ()), "p2": (2, (2,)), "p3": (3, (3,))}  # passes, passes patched


def _twin(tok, rec: dict, meta, twin: str) -> dict | None:
    """A sheet's layout and its twin's, with the two first-digits tokens read.
    None when the twin cannot be built, tokenises to another length, or (when it
    moves the fault) its corrected result opens with the same token."""
    item = rec["item"]
    moved = TWINS[twin](item["problem"])
    if moved is None:
        return None
    f = sheet.fault(item["problem"])

    def text(problem):
        return prompt.render(env.build_messages({**item, "problem": problem}, rec["shots"]), meta)

    own = layout(tok, text(item["problem"]), item["problem"], str(item["answer"]))
    tw = layout(tok, text(moved["problem"]), moved["problem"], str(item["answer"]))
    if len(tw["ids"]) != len(own["ids"]) or tw["lines"] != own["lines"]:
        return None
    first_f, first_g = digit_token(tok, f["corrected"]), digit_token(tok, moved["corrected"])
    if first_f == first_g and moved["line"] != f["fault_line"]:
        return None
    return {"fault": f, "moved": moved, "own": own, "twin": tw, "first_f": first_f, "first_g": first_g,
            "meta": {**f, "moved_to": moved["line"], "moved_corrected": moved["corrected"],
                     "n_prompt": own["n_prompt"]}}


def _runs(model, ctx: dict, ids: list[int], passes: int, device: str, rows: int = 1,
          capture=(), replace=None) -> tuple[list[dict], dict]:
    """`rows` copies of `ids` in one forward at `passes` passes. Per row, at the
    digit position: log P of f's and g's first-digits tokens and of the whole
    answer, which of them is on top, and the loop layers' attention share on
    lines f and g at the last pass. Also the messages captured."""
    import torch
    lm, own = interp.text_model(model), ctx["own"]
    loop = range(lm.config.loop_layer_index_start, lm.config.loop_layer_index_end)
    j, n_answer = own["first_digit"], len(own["answer_ids"])
    line_f, line_g, n_lines = ctx["fault"]["fault_line"], ctx["moved"]["line"], ctx["fault"]["n_lines"]
    T.set_passes(model.config, passes)
    x = torch.tensor([ids] * rows, device=device)
    with torch.no_grad(), interp.Recorder(model, own["positions"], own["spans"], capture=capture,
                                          replace=replace, rows=True) as r:
        logits = model(input_ids=x, use_cache=False, logits_to_keep=n_answer + 1).logits[:, :n_answer]
    lp = torch.log_softmax(logits.float().cpu(), -1)  # [rows, n_answer, vocab]
    target = torch.tensor(own["answer_ids"])
    out = []
    for b in range(rows):
        row, top = lp[b, j], int(lp[b, j].argmax())
        mass = [r.attn[(la, passes)][b, 0] for la in loop if (la, passes) in r.attn]  # [heads, spans] each
        on = sum(float(m[:, 1:1 + n_lines].sum()) for m in mass)
        out.append({"passes": passes, "lp_f": float(row[ctx["first_f"]]), "lp_g": float(row[ctx["first_g"]]),
                    "lp_answer": float(lp[b, torch.arange(n_answer), target].sum()),
                    "top": "f" if top == ctx["first_f"] else "g" if top == ctx["first_g"] else "other",
                    "share_f": sum(float(m[:, line_f].sum()) for m in mass) / max(on, 1e-12),
                    "share_g": sum(float(m[:, line_g].sum()) for m in mass) / max(on, 1e-12)})
    del logits
    T._release(device)
    return out, r.messages


def patch_one(model, tok, rec: dict, meta, device: str, twin: str = "move") -> dict | None:
    """The fault-moving test for one sheet (module docstring of `patch`), or with
    twin "null" its control. None when the twin sheet cannot be built or
    tokenises to another length."""
    ctx = _twin(tok, rec, meta, twin)
    if ctx is None:
        return None
    lm = interp.text_model(model)
    n_loop = lm.config.loop_layer_index_end - lm.config.loop_layer_index_start
    keys = {(i, p) for i in range(n_loop) for p in (2, 3)}
    res = {"meta": ctx["meta"]}
    twin_out, messages = _runs(model, ctx, ctx["twin"]["ids"], 3, device, capture=keys)
    res["twin3"] = twin_out[0]
    for name, (passes, patched) in PATCHES.items():
        swap = {k: v for k, v in messages.items() if k[1] in patched}
        res[name] = _runs(model, ctx, ctx["own"]["ids"], passes, device, replace=swap)[0][0]
    del messages
    T.set_passes(model.config, MAX_PASSES)
    return res


def patch_rows(results: dict[str, dict], groups: dict[str, str]) -> list[dict]:
    """One row a condition and group: means of each readout, and for the patched
    runs the change from the unpatched run at the same pass count."""
    base = {"p2": "own2", "p3": "own3"}
    cells = defaultdict(list)
    for item_id, res in results.items():
        for name in ("twin3", *PATCHES):
            r = dict(res[name])
            if name in base:
                b = res[base[name]]
                r |= {f"d_{k}": r[k] - b[k] for k in ("lp_f", "lp_g", "lp_answer", "share_f", "share_g")}
            for g in (groups[item_id], "all"):
                cells[(name, g)].append(r)
    order = ["twin3", *PATCHES]
    rows = []
    for (name, g), rs in sorted(cells.items(), key=lambda kv: (kv[0][1], order.index(kv[0][0]))):
        keys = [k for k in rs[0] if k not in ("passes", "top")]
        rows.append({"condition": name, "group": g, "items": len(rs), "passes": rs[0]["passes"],
                     **{k: round(_mean([r[k] for r in rs]), 4) for k in keys},
                     **{f"top_{t}": round(_mean([int(r["top"] == t) for r in rs]), 4) for t in ("f", "g", "other")}})
    return rows


def patch_items(results: dict[str, dict], groups: dict[str, str]) -> list[dict]:
    """One row a sheet and condition, for reading each patched run against the
    twin's own answer (twin3) rather than only the means."""
    return [{"item_id": item_id, "group": groups[item_id], "fault_line": res["meta"]["fault_line"],
             "moved_to": res["meta"]["moved_to"], "condition": name,
             **{k: round(v, 4) if isinstance(v, float) else v for k, v in res[name].items()}}
            for item_id, res in results.items() for name in ("twin3", *PATCHES)]


def patch(args) -> None:
    """Do the messages carry where the fault is? For each picked sheet, a twin
    sheet differing only in two printed results moves the fault from line f to
    line g. The twin runs at 3 passes and its messages are kept; the sheet then
    runs at 2 passes with pass 2's messages from the twin (what the twin's pass 1
    sent), and at 3 passes with pass 3's (what its pass 2 sent). Each run is set
    against the sheet's own run at that pass count: if the messages say where the
    fault is, patching moves the answer's first digits and attention from f to g.

    --twin null is the control: the twin keeps the fault on f with other wrong
    digits shown (`reslip`). If the messages carry where the fault is and what it
    should be, its messages leave the answer alone; if any foreign messages break
    the answer, they break it too. Its table is patch_null.csv."""
    from transformers import AutoTokenizer

    run_dir = Path(args.run)
    card = json.loads((run_dir / "runcard.json").read_text())
    cfg = yaml.safe_load(Path(card["config"]["source"]).read_text())
    entry = next(e for e in cfg["banks"] if e["name"] == card["config"]["entry"])
    chosen = [c for c in card["config"]["items"] if c["group"] in args.groups.split(",")]
    recs = {r["item"]["item_id"]: r for r in sweep.select_items(entry, cfg["seed_base"])}
    mc = {**card["config"]["model"], "passes": MAX_PASSES, "device": args.device}
    if args.cache_gib is not None:
        mc["expert_cache_gib"] = args.cache_gib
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    model, meta, t0, results = None, prompt.model_meta(), time.time(), {}
    for n, c in enumerate(chosen):
        path = out / (c["item_id"].replace("/", "__") + ".json")
        if not path.exists():
            if model is None:  # only when a sheet is left to run: a table rebuild keeps the run card
                runcard.write(out / "runcard.json", kind="interp_patch", passes=MAX_PASSES,
                              seed=cfg["seed_base"], config={"model": mc, "from": str(run_dir),
                                                             "groups": args.groups, "twin": args.twin,
                                                             "patches": PATCHES, "items": chosen})
                model = T.load_model(mc).to(args.device).eval()
            res = patch_one(model, tok, recs[c["item_id"]], meta, args.device, twin=args.twin)
            path.write_text(json.dumps(res) + "\n")
            if res is not None:
                print(f"{n + 1}/{len(chosen)} {c['group']} fault {res['meta']['fault_line']} -> "
                      f"{res['meta']['moved_to']}: " + "; ".join(
                          f"{k} f {res[k]['lp_f']:.2f} g {res[k]['lp_g']:.2f}" for k in ("twin3", *PATCHES))
                      + f"; {time.time() - t0:.0f} s", flush=True)
        res = json.loads(path.read_text())
        if res is not None:
            results[c["item_id"]] = res
    groups = {c["item_id"]: c["group"] for c in chosen}
    report_dir = Path(args.report_out)
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = "patch" if args.twin == "move" else f"patch_{args.twin}"
    _write(report_dir / f"{stem}.csv", patch_rows(results, groups))
    _write(report_dir / f"{stem}_items.csv", patch_items(results, groups))
    print(f"{len(results)} of {len(chosen)} sheets patched; tables in {report_dir}/{stem}*.csv")


# ---------------------------------------------------------------- splice: where in the messages is "which line"?

REGIONS = ("before", "f", "g", "other", "rest")  # instruction, faulty line, line g, other lines, after the sheet
SPLICES = ("none", "all", "f", "g", "f+g", "other", "rest", "before", "not_rest", "not_f+g",
           "all:q", "all:k", "all:v", "all:mlp", "all@b1", "all@b2")


def splice_mask(spec: str, ctx: dict, n_loop: int):
    """The [tokens, 4] mask of the messages a splice takes from the twin, and the
    loop layers (0-based within the loop) it covers.

    spec is REGIONS[:SLOTS][@LAYERS]. REGIONS: all, none, region names joined by
    +, or not_ and names. SLOTS: q, k, v, mlp joined by + (default all). LAYERS:
    b1 (the loop's first block), b2 (its second), or loop indices joined by +
    (default all). "rest" is everything after the sheet's last line: the
    question, the answer prefix and the digit position."""
    import torch
    head, _, layers = spec.partition("@")
    regions, _, slots = head.partition(":")
    lines, n = ctx["own"]["lines"], len(ctx["own"]["ids"])
    region = torch.zeros(n, dtype=torch.long)
    region[lines[0][0]:lines[-1][1]] = REGIONS.index("other")
    region[lines[-1][1]:] = REGIONS.index("rest")
    region[slice(*lines[ctx["fault"]["fault_line"] - 1])] = REGIONS.index("f")
    region[slice(*lines[ctx["moved"]["line"] - 1])] = REGIONS.index("g")
    names = {"all": set(REGIONS), "none": set()}.get(regions, set(regions.removeprefix("not_").split("+")))
    names = set(REGIONS) - names if regions.startswith("not_") else names
    picked = slots.split("+") if slots else list(MESSAGES)
    if names - set(REGIONS) or set(picked) - set(MESSAGES):
        raise ValueError(f"unknown region or slot in splice {spec!r}")
    tokens = torch.tensor([REGIONS[int(r)] in names for r in region])
    mask = tokens[:, None] & torch.tensor([s in picked for s in MESSAGES])[None, :]
    half = n_loop // 2
    covered = {"": range(n_loop), "b1": range(half), "b2": range(half, n_loop)}.get(layers)
    return mask, set(covered if covered is not None else (int(i) for i in layers.split("+")))


def head_mask(spec: str, lm) -> dict:
    """The heads a head swap takes from the twin: {layer: [heads * head_dim] bool}.

    spec is h:LAYER.HEAD joined by +, LAYER the model's own layer number (a loop
    layer, as in the attention tables) and HEAD a head or * for all of a layer's;
    h:* is every head of every loop layer."""
    import torch
    loop = range(lm.config.loop_layer_index_start, lm.config.loop_layer_index_end)
    body = spec.removeprefix("h:")
    picks = [(la, "*") for la in loop] if body == "*" else [p.split(".") for p in body.split("+")]
    on = {}
    for la, h in picks:
        if int(la) not in loop:
            raise ValueError(f"head swap {spec!r}: layer {la} is not a loop layer")
        attn = lm.layers[int(la)].self_attn
        m = on.setdefault(int(la), torch.zeros(attn.num_heads, dtype=torch.bool))
        if h == "*":
            m[:] = True
        elif int(h) in range(attn.num_heads):
            m[int(h)] = True
        else:
            raise ValueError(f"head swap {spec!r}: layer {la} has {attn.num_heads} heads")
    return {la: m.repeat_interleave(lm.layers[la].self_attn.head_dim) for la, m in on.items()}


def splice_one(model, tok, rec: dict, meta, device: str, specs: list[str], passes: int = 3,
               batch: int = 8) -> dict | None:
    """The fault-moving twin's pass-`passes` messages, spliced into the sheet only
    where each spec says (`splice_mask`), the rest the sheet's own. Passes before
    are not patched, so the sheet's own messages are what the layer computes:
    each splice is a mask applied in the hook, and `batch` splices share one
    forward. A spec h:... instead swaps in the twin's pass-`passes` output of
    some attention heads, at every token (`head_mask`). None when the twin
    cannot be built (`_twin`)."""
    import torch
    ctx = _twin(tok, rec, meta, "move")
    if ctx is None:
        return None
    lm = interp.text_model(model)
    n_loop = lm.config.loop_layer_index_end - lm.config.loop_layer_index_start
    keys = {(i, passes) for i in range(n_loop)}
    heads = {s: head_mask(s, lm) for s in specs if s.startswith("h:")}
    head_keys = {("heads", la, passes) for h in heads.values() for la in h}
    twin_out, messages = _runs(model, ctx, ctx["twin"]["ids"], passes, device, capture=keys | head_keys)
    masks = {s: (None, set()) if s in heads else splice_mask(s, ctx, n_loop) for s in specs}
    off = torch.zeros(len(ctx["own"]["ids"]), len(MESSAGES), dtype=torch.bool)
    res = {"meta": ctx["meta"], "twin": twin_out[0]}
    for at in range(0, len(specs), batch):
        chunk = specs[at:at + batch]
        replace = {}
        for i, p in keys:
            m = torch.stack([masks[s][0] if i in masks[s][1] else off for s in chunk])[..., None]  # [rows, tokens, 4, 1]
            replace[(i, p)] = (lambda out, m=m, d=messages[(i, p)]:
                               torch.where(m.to(out.device), d.to(out.device, out.dtype), out))
        for key in head_keys:
            none = torch.zeros_like(next(h[key[1]] for h in heads.values() if key[1] in h))
            m = torch.stack([heads.get(s, {}).get(key[1], none) for s in chunk])[:, None]  # [rows, 1, width]
            replace[key] = (lambda x, m=m, d=messages[key]:
                            torch.where(m.to(x.device), d.to(x.device, x.dtype), x))
        rows = _runs(model, ctx, ctx["own"]["ids"], passes, device, rows=len(chunk), replace=replace)[0]
        res |= dict(zip(chunk, rows, strict=True))
    del messages
    T.set_passes(model.config, MAX_PASSES)
    return res


def splice_rows(results: dict[str, dict], specs: list[str], min_effect: float) -> list[dict]:
    """One row a splice: mean readouts, and the share of the whole swap's effect
    it reproduces. frac_f: (lp_f under the splice - unspliced) / (whole swap -
    unspliced), over sheets where the whole swap moves lp_f by min_effect or
    more; frac_g likewise. agree_all: how often its top answer is the whole
    swap's."""
    rows = []
    for s in specs:
        rs = [res for res in results.values() if s in res]
        row = {"splice": s, "items": len(rs)}
        def r(x, n):
            return None if x is None else round(x, n)

        for k in ("lp_f", "lp_g", "share_f", "share_g"):
            row[k] = r(_mean([res[s][k] for res in rs]), 4)
        for k in ("lp_f", "lp_g"):
            fr = [(res[s][k] - res["none"][k]) / (res["all"][k] - res["none"][k]) for res in rs
                  if abs(res["all"][k] - res["none"][k]) >= max(min_effect, 1e-6)]
            row[f"frac_{k[3:]}"] = r(_mean(fr), 3)
            row[f"frac_{k[3:]}_median"] = r(sorted(fr)[len(fr) // 2], 3) if fr else None
            row[f"n_{k[3:]}"] = len(fr)
        row["agree_all"] = r(_mean([int(res[s]["top"] == res["all"]["top"]) for res in rs]), 3)
        rows.append(row)
    return rows


def splice(args) -> None:
    """Where in the messages is "which line"? Reruns the patch test's fault-moving
    twin on the sheets where swapping all of pass `--passes`'s messages moved the
    answer by `--min-effect` nats or more (from the patch run), splicing in only
    some messages (`splice_mask`). A sheet's JSON keeps every splice run on it;
    asking for new splices runs only those. With --adapter, every run (the
    sheet, its twin, each splice) is the trained model's: the whole adapter on,
    by packed_lora, so its low-rank terms read whatever a swap feeds them."""
    from transformers import AutoTokenizer

    run_dir, patch_dir = Path(args.run), Path(args.patch)
    card = json.loads((run_dir / "runcard.json").read_text())
    cfg = yaml.safe_load(Path(card["config"]["source"]).read_text())
    entry = next(e for e in cfg["banks"] if e["name"] == card["config"]["entry"])
    recs = {r["item"]["item_id"]: r for r in sweep.select_items(entry, cfg["seed_base"])}
    specs = list(dict.fromkeys(["none", "all", *args.specs.split(",")]))
    own_key, swap_key = f"own{args.passes}", f"p{args.passes}"
    chosen = []
    for c in card["config"]["items"]:
        if not args.patch:  # every sheet of the groups; the whole swap's own effect filters below
            if c["group"] in args.groups.split(","):
                chosen.append(c)
            continue
        path = patch_dir / (c["item_id"].replace("/", "__") + ".json")
        res = json.loads(path.read_text()) if path.exists() else None
        if res and max(abs(res[swap_key][k] - res[own_key][k]) for k in ("lp_f", "lp_g")) >= args.min_effect:
            chosen.append(c)
    mc = {**card["config"]["model"], "passes": MAX_PASSES, "device": args.device}
    if args.cache_gib is not None:
        mc["expert_cache_gib"] = args.cache_gib
    out = Path(args.out)
    prev = out / "runcard.json"
    if prev.exists() and json.loads(prev.read_text())["config"].get("adapter") != args.adapter:
        raise SystemExit(f"{out} holds splices of another model; give this one its own --out")
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    model, meta, t0, results = None, prompt.model_meta(), time.time(), {}
    for n, c in enumerate(chosen):
        path = out / (c["item_id"].replace("/", "__") + ".json")
        res = json.loads(path.read_text()) if path.exists() else {}
        missing = [s for s in specs if s not in res]
        if missing:
            if model is None:  # only when a splice is left to run: a table rebuild keeps the run card
                runcard.write(out / "runcard.json", kind="interp_splice", passes=args.passes,
                              seed=cfg["seed_base"], config={"model": mc, "from": str(run_dir),
                                                             "patch": args.patch or None, "specs": specs,
                                                             "min_effect": args.min_effect, "batch": args.batch,
                                                             "adapter": args.adapter, "items": chosen})
                model = T.load_model(mc).to(args.device).eval()
                if args.adapter:
                    from . import packed_lora
                    packed_lora.attach(model, args.adapter)
            new = splice_one(model, tok, recs[c["item_id"]], meta, args.device, missing, args.passes, args.batch)
            if new is None:
                continue
            res |= new
            path.write_text(json.dumps(res) + "\n")
            print(f"{n + 1}/{len(chosen)} {c['group']} fault {res['meta']['fault_line']} -> "
                  f"{res['meta']['moved_to']}: " + "; ".join(f"{s} f {res[s]['lp_f']:.2f} g {res[s]['lp_g']:.2f}"
                                                            for s in dict.fromkeys(("none", "all", *missing[:4])) if s in res)
                  + f"; {time.time() - t0:.0f} s", flush=True)
        if res:
            results[c["item_id"]] = res
    if not args.patch:  # the patch test's rule, read off this run's own whole swap
        results = {i: res for i, res in results.items()
                   if max(abs(res["all"][k] - res["none"][k]) for k in ("lp_f", "lp_g")) >= args.min_effect}
    report_dir = Path(args.report_out)
    report_dir.mkdir(parents=True, exist_ok=True)
    _write(report_dir / "splice.csv", splice_rows(results, specs, args.min_effect))
    _write(report_dir / "splice_items.csv",
           [{"item_id": i, "fault_line": res["meta"]["fault_line"], "moved_to": res["meta"]["moved_to"],
             "splice": s, **{k: round(v, 4) if isinstance(v, float) else v for k, v in res[s].items()}}
            for i, res in results.items() for s in ("twin", *specs) if s in res])
    print(f"{len(results)} of {len(chosen)} sheets spliced; tables in {report_dir}/splice*.csv")


def collect(args) -> None:
    import torch
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(Path(args.config).read_text())
    entry = next(e for e in cfg["banks"] if e["name"] == args.entry)
    counts = {g: int(n) for g, n in (kv.split("=") for kv in args.counts.split(","))}
    chosen = pick(Path(args.items), args.entry, args.rung, counts)
    if args.skip:  # sheets another run already has
        done = {c["item_id"] for c in json.loads(Path(args.skip).read_text())["config"]["items"]}
        chosen = [c for c in chosen if c["item_id"] not in done]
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
                          "counts": counts, "skip": args.skip, "items": chosen})
    if args.pick_only:  # the run card alone: what patch and splice read
        print(f"{len(chosen)} sheets picked -> {out / 'runcard.json'}")
        return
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
    c.add_argument("--pick-only", action="store_true", help="write the run card (the sheets) and stop")
    c.add_argument("--skip", default=None, help="a run card whose sheets to leave out")
    r = sub.add_parser("report")
    r.add_argument("--run", default="runs/interp_pilot")
    r.add_argument("--out", default="results/interp_pilot")
    q = sub.add_parser("patch")
    q.add_argument("--run", default="runs/interp_pilot", help="a collect run: its model and items")
    q.add_argument("--out", default="runs/interp_patch")
    q.add_argument("--report-out", default="results/interp_pilot")
    q.add_argument("--groups", default="gain3,gain5")
    q.add_argument("--twin", default="move", choices=sorted(TWINS), help="null: the control twin")
    q.add_argument("--device", default="mps")
    q.add_argument("--cache-gib", type=float, default=None)
    s = sub.add_parser("splice")
    s.add_argument("--run", default="runs/interp_pilot", help="a collect run: its model and items")
    s.add_argument("--patch", default="runs/interp_patch",
                   help="a patch run: which sheets the swap moved. '' takes every sheet of --groups and "
                        "keeps those whose whole swap moves log P by --min-effect")
    s.add_argument("--groups", default="gain3,gain5", help="with --patch ''")
    s.add_argument("--out", default="runs/interp_splice")
    s.add_argument("--report-out", default="results/interp_pilot")
    s.add_argument("--specs", default=",".join(SPLICES),
                   help="splices, REGIONS[:SLOTS][@LAYERS] (splice_mask), or head swaps, h:LAYER.HEAD+... (head_mask)")
    s.add_argument("--passes", type=int, default=3, choices=[2, 3])
    s.add_argument("--min-effect", type=float, default=2.0)
    s.add_argument("--batch", type=int, default=4, help="8 took the 32 GB Mac under its memory floor")
    s.add_argument("--device", default="mps")
    s.add_argument("--cache-gib", type=float, default=None)
    s.add_argument("--adapter", default=None, help="a saved train_grpo adapter: splice the trained model")
    args = ap.parse_args()
    {"collect": collect, "report": report, "patch": patch, "splice": splice}[args.cmd](args)


if __name__ == "__main__":
    main()
