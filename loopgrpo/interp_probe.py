"""Interp stage B: where, layer by layer and pass by pass, a sheet's faulty line
becomes linearly readable (docs/interp_plan.md).

Sheets come from the depth map's 6-line rung (configs/depth_map.yaml, entry
recheck_v2_noref, rung recheck_v2:noref@d0.75): the 100 the depth map ran, then
fresh ones from the same generator (its seeds walked further). Per sheet:

  - the residual stream after every layer and pass, at the position that
    predicts the corrected answer's first digits and at each line's last token.
    One forward at 5 passes gives the pre-loop layers and the loop's passes 1 to
    5 (pass k of it is the k-pass model, exactly); forwards at 3 and 1 passes
    add those models' post-loop layers.
  - the teacher-forced corrected answer at 1, 3 and 5 passes (answer_stats).

Sheets run in right-padded batches of different prompts (interp.Recorder with
positions per row). The run is bound by reading experts from disk, and a batch
reads them once.

    python -m loopgrpo.interp_probe collect --n 128     # loads the model
    python -m loopgrpo.interp_probe report

`report` fits ridge probes for each (layer, pass), with folds by sheet:
  line   from a line's last token: is this the faulty line? AUC over lines, and
         which-line accuracy (the sheet's top-scoring line is the faulty one).
  digit  from the answer position: which line is faulty (6-way accuracy).
The baselines are the line number alone (faults sit on lines 3 to 6 only, so
it beats 1/6) and shuffled labels (a random line per sheet). Which-line
accuracy is then split by whether the model answers right.

Tensors stay under runs/ (never committed); `report` writes CSVs and summary.json.
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import yaml

from . import env, interp, prompt, runcard, sheet, sweep
from . import train_grpo as T
from .interp_pilot import _file, _write, answer_stats, layout, printed

RUNS = (5, 3, 1)  # the first records every pass; the others add their post-loop layers
GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)  # ridge strength, times the mean squared norm of a row


def sheets(cfg: dict, entry_name: str, rung: str, n: int) -> list[dict]:
    """The rung's first n items: the same ones for every n."""
    entry = next(e for e in cfg["banks"] if e["name"] == entry_name)
    buckets = sum(len(v) for v in entry["knobs"]["plan"].values())
    recs = [r for r in sweep.select_items({**entry, "n_items": n * buckets}, cfg["seed_base"])
            if r["rung_key"] == rung]
    if len(recs) < n:
        raise SystemExit(f"the rung has {len(recs)} items, not {n}")
    return recs[:n]


def prepare(tok, rec: dict, meta) -> dict:
    """Token ids, labels and the positions read: the answer's first digits, then each line's end."""
    item = rec["item"]
    f = sheet.fault(item["problem"])
    text = prompt.render(env.build_messages(item, rec["shots"]), meta)
    lay = layout(tok, text, item["problem"], str(item["answer"]))
    shown = printed(item["problem"], f["fault_line"])
    lay["wrong_ids"] = layout(tok, text, item["problem"], str(shown))["answer_ids"]
    lay["read"] = [lay["positions"][0]] + [b - 1 for _, b in lay["lines"]]
    lay["meta"] = {"item_id": item["item_id"], **f, "printed": shown,
                   **{k: lay[k] for k in ("n_prompt", "answer_ids", "wrong_ids", "first_digit", "lines", "read")}}
    return lay


def forward(model, lays: list[dict], passes: int, device: str, pad: int):
    """One right-padded forward of several prompts at `passes`: the records at
    each prompt's own positions ([rows, positions, hidden]) and each prompt's answer_stats."""
    import torch
    lm = interp.text_model(model)
    T.set_passes(model.config, passes)
    if lm.config.loop_num_passes != passes:
        raise SystemExit("the pass count did not reach the text model's config")
    length = max(len(x["ids"]) for x in lays)
    first = min(x["n_prompt"] - 1 for x in lays)  # the first logit row any answer needs
    ids = torch.tensor([x["ids"] + [pad] * (length - len(x["ids"])) for x in lays], device=device)
    with torch.no_grad(), interp.Recorder(model, [x["read"] for x in lays], rows=True) as r:
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=length - first).logits
    stats = []
    for b, x in enumerate(lays):
        a = x["n_prompt"] - 1 - first
        rows = logits[b, a:a + len(x["answer_ids"])]
        s = answer_stats(rows, x["answer_ids"], x["wrong_ids"], x["first_digit"])
        if "extra" in x:  # {name: token}: their log-probabilities at the digit position
            row = torch.log_softmax(rows[x["first_digit"]].float().cpu(), -1)
            s["extra_lp"] = {k: float(row[t]) for k, t in x["extra"].items()}
        stats.append(s)
    del logits
    T._release(device)
    return r.resid, stats


def collect_batch(model, lays: list[dict], device: str, pad: int) -> tuple[list[dict], float]:
    """Each prompt's saved result, and the largest gap between the loop states
    of the smaller runs and the 5-pass run's first passes (0: exact)."""
    loop_end = interp.text_model(model).config.loop_layer_index_end
    out = [{"meta": x["meta"], "resid": {}, "post": {}, "answer": {}} for x in lays]
    full, gap = None, 0.0
    for passes in RUNS:
        resid, stats = forward(model, lays, passes, device, pad)
        if full is None:
            full = resid
        else:
            gap = max([gap] + [float((v - full[k]).abs().max()) for k, v in resid.items() if k[0] < loop_end])
        for b, res in enumerate(out):
            res["answer"][passes] = stats[b]
            keep = {k: v[b].half() for k, v in resid.items() if passes == RUNS[0] or k[0] >= loop_end}
            (res["resid"] if passes == RUNS[0] else res["post"].setdefault(passes, {})).update(keep)
    T.set_passes(model.config, RUNS[0])
    return out, gap


def collect(args) -> None:
    import torch
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(Path(args.config).read_text())
    recs = sheets(cfg, args.entry, args.rung, args.n)
    mc = {**T.load_config(args.model_config)["model"], "experts": "packed", "passes": RUNS[0],
          "device": args.device, "expert_cache_gib": args.cache_gib}
    if args.model_id:
        mc |= {"id": args.model_id, "revision": None}
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    meta = prompt.model_meta()
    out = Path(args.out)
    todo = [r for r in recs if not _file(out, r["item"]["item_id"]).exists()]
    if not todo:
        print("every sheet is collected")
        return
    out.mkdir(parents=True, exist_ok=True)
    runcard.write(out / "runcard.json", kind="interp_probe", passes=RUNS[0], seed=cfg["seed_base"],
                  config={"model": mc, "source": args.config, "entry": args.entry, "rung": args.rung,
                          "n": args.n, "batch": args.batch, "runs": RUNS,
                          "items": [r["item"]["item_id"] for r in recs]})
    lays = sorted((prepare(tok, r, meta) for r in todo), key=lambda x: len(x["ids"]))  # similar lengths batch
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = T.load_model(mc).to(args.device).eval()
    t0, done = time.time(), len(recs) - len(todo)
    for i in range(0, len(lays), args.batch):
        chunk = lays[i:i + args.batch]
        results, gap = collect_batch(model, chunk, args.device, pad)
        for res in results:
            torch.save(res, _file(out, res["meta"]["item_id"]))
        done += len(chunk)
        right = {p: sum(r["answer"][p]["greedy"] for r in results) for p in RUNS}
        print(f"{done}/{len(recs)} sheets, {len(chunk)} of {min(len(x['ids']) for x in chunk)}-"
              f"{max(len(x['ids']) for x in chunk)} tokens; right at 5/3/1: {right[5]}/{right[3]}/{right[1]}; "
              f"exact {gap:.2g}; {time.time() - t0:.0f} s", flush=True)
    print(f"{len(todo)} sheets collected")


# ---------------------------------------------------------------- report: pure functions of saved results

def folds(groups: list, k: int, seed: int = 0) -> list[int]:
    """Each row's fold; a group's rows share one."""
    uniq = sorted(set(groups), key=str)
    random.Random(seed).shuffle(uniq)
    of = {g: n % k for n, g in enumerate(uniq)}
    return [of[g] for g in groups]


def ridge(Xtr, Ytr, Xte, grid=GRID) -> list:
    """Ridge predictions of Xte for each strength in `grid`, standardised on
    Xtr, in the dual (one eigendecomposition: rows are fewer than features)."""
    import torch
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ybar = Ytr.mean(0)
    s, U = torch.linalg.eigh(A @ A.T)
    proj, cross, scale = U.T @ (Ytr - ybar), B @ A.T @ U, float(s.sum()) / len(A)
    return [cross @ (proj / (s + c * scale)[:, None]) + ybar for c in grid]


def ridge_cv(X, Y, groups: list, k: int = 5, inner: int = 4, grid=GRID, seed: int = 0):
    """Out-of-fold ridge predictions of Y [n, c] from X [n, d], folds by group;
    on each training fold the strength is the one an inner split by group
    predicts best (squared error)."""
    return ridge_cv_many(X, Y, groups, (), k, inner, grid, seed)[0]


def ridge_cv_many(X, Y, groups: list, others, k: int = 5, inner: int = 4, grid=GRID, seed: int = 0) -> list:
    """ridge_cv's predictions of X's rows, then of each matrix in `others` (rows
    aligned with X's, groups too: the same sheets in other prompts), each row by
    the probe fit on the folds of X that hold none of its group."""
    import torch
    X, Y = X.double(), Y.double()
    mats = [X, *(o.double() for o in others)]
    fold = torch.tensor(folds(groups, k, seed))
    outs = [torch.empty(len(m), Y.shape[1], dtype=torch.float64) for m in mats]
    for f in range(k):
        tr, te = (fold != f).nonzero().squeeze(1), (fold == f).nonzero().squeeze(1)
        g = [groups[i] for i in tr.tolist()]
        sub = torch.tensor(folds(g, inner, seed + 1 + f))
        err = torch.zeros(len(grid), dtype=torch.float64)
        for j in range(inner):
            a, b = (sub != j).nonzero().squeeze(1), (sub == j).nonzero().squeeze(1)
            for n, pred in enumerate(ridge(X[tr][a], Y[tr][a], X[tr][b], grid)):
                err[n] += float(((pred - Y[tr][b]) ** 2).sum())
        pred = ridge(X[tr], Y[tr], torch.cat([m[te] for m in mats]), (grid[int(err.argmin())],))[0]
        for out, part in zip(outs, pred.split(len(te)), strict=True):
            out[te] = part
    return outs


def auc(scores: list[float], labels: list[int]) -> float:
    """P(a positive outscores a negative), ties half."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks, i = [0.0] * len(scores), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for m in range(i, j + 1):
            ranks[order[m]] = (i + j) / 2 + 1
        i = j + 1
    pos = [r for r, y in zip(ranks, labels, strict=True) if y]
    n_pos, n_neg = len(pos), len(labels) - len(pos)
    return (sum(pos) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def spearman(a: list[float], b: list[float]) -> float | None:
    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for n, i in enumerate(order):
            r[i] = n
        return r
    if len(a) < 3:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / (va * vb) ** 0.5 if va and vb else None


def keys_by_pass(results: list[dict], loop: range) -> dict:
    """(layer, pass) -> where its state lives: the loop layers at passes 1..5
    and the pre-loop layers (pass 0) in the 5-pass run, each run's post-loop
    layers at its own pass count."""
    first = results[0]
    out = {}
    for (layer, call) in first["resid"]:
        out[(layer, 0 if layer < loop.start else call if layer in loop else RUNS[0])] = ("resid", (layer, call))
    for passes, post in first["post"].items():
        for key in post:
            out[(key[0], passes)] = ("post", passes, key)
    return dict(sorted(out.items()))


def state(res: dict, where: tuple):
    return res["resid"][where[1]] if where[0] == "resid" else res["post"][where[1]][where[2]]


def probe_tables(results: list[dict], loop: range, shuffle_seed: int = 0) -> dict:
    """The line and digit probes at every (layer, pass), with their baselines
    and per-sheet out-of-fold scores (for the behaviour split)."""
    import torch
    n_lines = len(results[0]["meta"]["lines"])
    sheets_ = [r["meta"]["item_id"] for r in results]
    fault = [r["meta"]["fault_line"] - 1 for r in results]
    rng = random.Random(shuffle_seed)
    shuffled = [rng.randrange(n_lines) for _ in results]
    line_groups = [s for s in sheets_ for _ in range(n_lines)]
    rows, scores = [], {}
    for (layer, p), where in keys_by_pass(results, loop).items():
        H = torch.stack([state(r, where).float() for r in results])  # [sheets, 1 + lines, hidden]
        X = H[:, 1:].reshape(-1, H.shape[-1])
        row = {"layer": layer, "pass": p}
        for name, labels in (("line", fault), ("shuffled", shuffled)):
            y = torch.zeros(len(results), n_lines)
            y[torch.arange(len(results)), torch.tensor(labels)] = 1
            s = ridge_cv(X, y.reshape(-1, 1), line_groups)[:, 0].reshape(len(results), n_lines)
            row[f"{name}_which"] = float((s.argmax(1) == torch.tensor(labels)).float().mean())
            if name == "line":
                row["line_auc"] = auc(s.reshape(-1).tolist(), y.reshape(-1).int().tolist())
                scores[(layer, p)] = s
        y = torch.nn.functional.one_hot(torch.tensor(fault), n_lines).float()
        d = ridge_cv(H[:, 0], y, sheets_)
        row["digit_which"] = float((d.argmax(1) == torch.tensor(fault)).float().mean())
        rows.append(row)
    fold = folds(sheets_, 5)
    prior, prior_scores = [], []
    for i, f in enumerate(fold):  # the line number alone, from the training folds
        seen = Counter(fault[j] for j in range(len(results)) if fold[j] != f)
        prior.append(seen.most_common(1)[0][0] == fault[i])
        prior_scores += [seen[line] for line in range(n_lines)]
    prior_auc = auc(prior_scores, [int(line == f) for f in fault for line in range(n_lines)])
    return {"rows": rows, "scores": scores, "prior": sum(prior) / len(prior), "prior_auc": prior_auc,
            "chance": 1 / n_lines}


def behaviour_rows(results: list[dict], scores: dict, loop: range) -> list[dict]:
    """At each pass count the model was run at, which-line accuracy of the line
    probe on the sheets it answers right and wrong, and how the probe's margin
    for the faulty line ranks with the answer's fix-over-copy margin."""
    import torch
    fault = torch.tensor([r["meta"]["fault_line"] - 1 for r in results])
    rows = []
    for (layer, p), s in scores.items():
        if p not in RUNS or layer < loop.start:
            continue
        right = torch.tensor([bool(r["answer"][p]["greedy"]) for r in results])
        hit = s.argmax(1) == fault
        own = s[torch.arange(len(results)), fault]
        others = s.clone()
        others[torch.arange(len(results)), fault] = float("-inf")
        margin = (own - others.max(1).values).tolist()
        gap = [None if r["answer"][p]["first_wrong_lp"] is None else
               r["answer"][p]["first_lp"] - r["answer"][p]["first_wrong_lp"] for r in results]
        pairs = [(m, g) for m, g in zip(margin, gap, strict=True) if g is not None]
        rows.append({"layer": layer, "pass": p, "n_right": int(right.sum()),
                     "which_right": float(hit[right].float().mean()) if right.any() else None,
                     "n_wrong": int((~right).sum()),
                     "which_wrong": float(hit[~right].float().mean()) if (~right).any() else None,
                     "rho_margin_fix": spearman([m for m, _ in pairs], [g for _, g in pairs])})
    return rows


def item_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        m = r["meta"]
        row = {"item_id": m["item_id"], "fault_line": m["fault_line"], "fault_op": m["fault_op"]}
        for p in sorted(r["answer"]):
            a = r["answer"][p]
            row[f"greedy_p{p}"] = int(a["greedy"])
            row[f"lp_p{p}"] = round(a["lp"], 4)
        rows.append(row)
    return rows


def report(args) -> None:
    import torch
    run, out = Path(args.run), Path(args.out)
    card = json.loads((run / "runcard.json").read_text())
    ids = card["config"]["items"]
    results = [torch.load(_file(run, i)) for i in ids if _file(run, i).exists()]
    calls = [c for layer, c in results[0]["resid"] if c > 1]
    loop_layers = sorted({layer for layer, c in results[0]["resid"] if c > 1})
    loop = range(loop_layers[0], loop_layers[-1] + 1)
    t0 = time.time()
    tables = probe_tables(results, loop)
    behaviour = behaviour_rows(results, tables["scores"], loop)
    out.mkdir(parents=True, exist_ok=True)
    r4 = [{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()} for row in tables["rows"]]
    _write(out / "probes.csv", r4)
    _write(out / "behaviour.csv", [{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
                                   for row in behaviour])
    items = item_rows(results)
    _write(out / "items.csv", items)
    patterns = Counter("".join(str(i[f"greedy_p{p}"]) for p in (1, 3, 5)) for i in items)
    summary = {"sheets": len(results), "of": len(ids), "passes": max(calls), "chance": tables["chance"],
               "prior": round(tables["prior"], 4), "prior_auc": round(tables["prior_auc"], 4),
               "greedy_patterns_1_3_5": dict(patterns.most_common()),
               "fault_lines": dict(sorted(Counter(i["fault_line"] for i in items).items())),
               "best": {k: max(r4, key=lambda r, k=k: r[k]) for k in ("line_which", "line_auc", "digit_which")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"probes fit in {time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", default="runs/interp_probe")
    c.add_argument("--n", type=int, default=128)
    c.add_argument("--batch", type=int, default=4, help="8 took the 32 GB Mac under its memory floor")
    c.add_argument("--config", default="configs/depth_map.yaml")
    c.add_argument("--entry", default="recheck_v2_noref")
    c.add_argument("--rung", default="recheck_v2:noref@d0.75")
    c.add_argument("--model-config", default="configs/phase4_draft.yaml")
    c.add_argument("--model-id", default=None, help="a local model directory instead (dry runs)")
    c.add_argument("--device", default="mps")
    c.add_argument("--cache-gib", type=float, default=0.0)
    r = sub.add_parser("report")
    r.add_argument("--run", default="runs/interp_probe")
    r.add_argument("--out", default="results/interp_probe")
    args = ap.parse_args()
    {"collect": collect, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
