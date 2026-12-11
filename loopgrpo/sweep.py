"""Phase 1 disagreement sweep.

For fresh items from each training bank, sample K answers per item at one loop
pass count and record how often they disagree. Mixed reward within a group is
the only signal GRPO learns from.

    python -m loopgrpo.sweep run --config configs/phase1_sweep.yaml \
        --server http://127.0.0.1:18431 --passes 1 --out runs/phase1/Q8_0
    python -m loopgrpo.sweep summarize --run runs/phase1/Q8_0 \
        --out results/phase1/sweep_summary.csv

`run` talks to one server (one pass count) and resumes from its own output.

With `greedy: true` in the config each item also gets one temperature-0 answer
(row `k` = -1), kept apart from the samples in the summary. `summarize --items`
writes one line per item and pass count: counts, no answer text.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import yaml

from . import env, metrics, prompt, runcard, sheet
from .clients.llamacpp import LlamaCpp

MAX_SEEDS = 64
GREEDY = -1  # the `k` of an item's temperature-0 answer


def rung_key(item: dict, group_by: list[str]) -> str:
    parts = [str(item["rung"])]
    if "difficulty" in group_by:
        parts.append(f"d{item['difficulty']:g}")
    return "@".join(parts)


def select_items(entry: dict, seed_base: int) -> list[dict]:
    """`n_items` fresh items spread evenly over the entry's rungs.

    Walks seeds upward from `seed_base` until every rung has its share. Each
    returned record carries the item, the shots of its own seed, and its rung.
    """
    bank, preset = entry["bank"], entry.get("preset", "shipped")
    knobs, group_by = entry.get("knobs"), entry.get("group_by", ["rung"])
    n = entry["n_items"]
    buckets = defaultdict(list)
    for seed in range(seed_base, seed_base + MAX_SEEDS):
        shots = env.make_shots(bank, preset, seed, knobs)
        for item in env.make_items(bank, preset, seed, knobs):
            buckets[rung_key(item, group_by)].append({"item": item, "shots": shots})
        if all(len(b) >= math.ceil(n / len(buckets)) for b in buckets.values()):
            break
    keys = sorted(buckets)
    out, depth = [], 0
    while len(out) < n and any(depth < len(buckets[k]) for k in keys):
        for k in keys:
            if depth < len(buckets[k]) and len(out) < n:
                out.append({**buckets[k][depth], "rung_key": k,
                            "entry": entry.get("name", bank)})
        depth += 1
    return out


def _sample_seed(item_id: str, passes: int, k: int) -> int:
    return int(hashlib.sha1(f"{item_id}|p{passes}|{k}".encode()).hexdigest()[:8], 16)


def preflight(client: LlamaCpp, passes: int, records: list[dict]) -> dict:
    """Fail before the long run, not during it: right server, markers are single
    special tokens, and the server renders the prompt exactly as we do locally
    (effort 0, ending inside the open assistant turn after the prefill)."""
    props = client.props()
    client.check_passes(passes)
    client.marker_ids()
    meta = client.meta
    seen = set()
    for rec in records:
        if rec["entry"] in seen:
            continue
        seen.add(rec["entry"])
        msgs = env.build_messages(rec["item"], rec["shots"])
        served = client.apply_template(msgs)
        local = prompt.render(msgs, meta)
        if served != local:
            i = next((j for j, (a, b) in enumerate(zip(served, local)) if a != b),
                     min(len(served), len(local)))
            raise SystemExit(
                f"prompt mismatch for {rec['entry']} at char {i}:\n"
                f"  server: {served[max(0, i - 80): i + 80]!r}\n"
                f"  local:  {local[max(0, i - 80): i + 80]!r}")
        if not served.endswith(prompt.PREFILL) or meta.thinking_tag in served:
            raise SystemExit(f"prompt for {rec['entry']} does not end in the open prefill")
    return props


def run(args) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out) / f"p{args.passes}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "samples.jsonl"
    records = [r for e in cfg["banks"] for r in select_items(e, cfg["seed_base"])]
    if args.limit:
        by_entry = defaultdict(list)
        for r in records:
            by_entry[r["entry"]].append(r)
        records = [r for rs in by_entry.values() for r in rs[: args.limit]]
    # Items of one seed share their shots. Run them back to back and the server
    # re-reads only the final problem, not the whole prompt.
    records.sort(key=lambda r: r["item"]["item_id"].rsplit("/", 1)[0])

    client = LlamaCpp(args.server, prompt.model_meta())
    props = preflight(client, args.passes, records)
    runcard.write(out_dir / "runcard.json", kind="phase1_sweep", passes=args.passes,
                  seed=cfg["seed_base"], config=cfg | {"limit": args.limit}, server=props)

    done = defaultdict(set)
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done[r["item_id"]].add(r["k"])
    k_total = cfg["samples_per_item"]
    ks = ([GREEDY] if cfg.get("greedy") else []) + list(range(k_total))
    t0, n_new = time.time(), 0
    with rows_path.open("a") as fh:
        for i, rec in enumerate(records):
            item, shots = rec["item"], rec["shots"]
            todo = [k for k in ks if k not in done[item["item_id"]]]
            if not todo:
                continue
            text = client.apply_template(env.build_messages(item, shots))
            where = _sheet(item)
            # Back to back, so the shared prompt stays in the slot's cache.
            for k in todo:
                s = client.sample(text, temperature=0.0 if k == GREEDY else cfg["temperature"],
                                  max_tokens=cfg["max_tokens"],
                                  seed=_sample_seed(item["item_id"], args.passes, k))
                row = {"item_id": item["item_id"], "entry": rec["entry"],
                       "bank": item["domain"], "rung_key": rec["rung_key"],
                       "passes": args.passes, "k": k, "gold": item["answer"], **where,
                       **metrics.score(s.answer_text, item, shots), **asdict(s)}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_new += 1
            fh.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(records):
                print(f"p{args.passes}: {i + 1}/{len(records)} items, {n_new} new samples, "
                      f"{time.time() - t0:.0f}s", file=sys.stderr, flush=True)


def _sheet(item: dict) -> dict:
    """Where a recheck sheet's fault sits (nothing for other banks)."""
    if item["domain"] != "recheck_v2":
        return {}
    f = sheet.fault(item["problem"])
    return {k: f[k] for k in SHEET_FIELDS}


def _speed(rows: list[dict]) -> dict:
    """Tokens per second: prompt speed from uncached evaluations only."""
    fresh = [r for r in rows if r["prompt_n"] > 16 and r["prompt_ms"] > 0]
    gen = [r for r in rows if r["predicted_ms"] > 0]
    return {
        "prompt_tok_s": (1000 * sum(r["prompt_n"] for r in fresh)
                         / sum(r["prompt_ms"] for r in fresh)) if fresh else float("nan"),
        "gen_tok_s": (1000 * sum(r["n_tokens"] for r in gen)
                      / sum(r["predicted_ms"] for r in gen)) if gen else float("nan"),
        "mean_prompt_tokens": (sum(r["prompt_n"] + r["cache_n"] for r in rows) / len(rows)),
    }


def summarize(args) -> None:
    rows = []
    for p in sorted(Path(args.run).glob("p*/samples.jsonl")):
        rows += [json.loads(line) for line in p.read_text().splitlines()]
    if not rows:
        raise SystemExit(f"no samples under {args.run}")
    greedy = defaultdict(list)
    for r in rows:
        if r["k"] == GREEDY:
            greedy[(r["entry"], r["rung_key"], r["passes"])].append(r)
            greedy[(r["entry"], "ALL", r["passes"])].append(r)
    rows = [r for r in rows if r["k"] != GREEDY]
    cells = defaultdict(list)
    for r in rows:
        cells[(r["entry"], r["rung_key"], r["passes"])].append(r)
        cells[(r["entry"], "ALL", r["passes"])].append(r)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = None
    with out.open("w", newline="") as fh:
        w = None
        for (entry, key, passes), rs in sorted(cells.items()):
            rec = {"entry": entry, "rung": key, "passes": passes,
                   **metrics.summarize(rs), **_speed(rs)}
            if greedy:
                rec |= _greedy(greedy[(entry, key, passes)], rs)
            rec = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}
            if w is None:
                fields = list(rec)
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
            w.writerow(rec)
    print(f"{len(rows)} samples -> {out} ({len(cells)} cells)")
    if args.items:
        _write_items(Path(args.items), rows, greedy)


def _greedy(grows: list[dict], rs: list[dict]) -> dict:
    """Temperature-0 rates for a cell, and the score of always giving the cell's
    most common gold answer: the bar a bank with few possible answers must clear."""
    gold = {r["item_id"]: str(r["gold"]) for r in rs}
    top = max(set(gold.values()), key=list(gold.values()).count)
    return {"greedy_n": len(grows),
            "greedy_accuracy": metrics._mean(r["reward"] for r in grows),
            "greedy_parsed": metrics._mean(r["parsed"] for r in grows),
            "majority_rate": list(gold.values()).count(top) / len(gold)}


SHEET_FIELDS = ["n_lines", "fault_line", "fault_op", "fault_refs", "fault_digits"]


def _write_items(path: Path, rows: list[dict], greedy: dict) -> None:
    """One line per item and pass count: how many samples were right, whether
    the greedy answer was, and for a recheck sheet where its fault sits."""
    g = {(r["item_id"], r["passes"]): r for (_, key, _), rs in greedy.items() if key != "ALL"
         for r in rs}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["entry"], r["rung_key"], r["item_id"], r["passes"])].append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["entry", "rung", "item_id", "passes", *SHEET_FIELDS,
                                           "n_samples", "n_correct", "n_parsed", "n_distinct",
                                           "greedy_correct", "greedy_parsed"])
        w.writeheader()
        for (entry, key, item_id, passes), rs in sorted(groups.items()):
            gr = g.get((item_id, passes))
            w.writerow({"entry": entry, "rung": key, "item_id": item_id, "passes": passes,
                        **{f: rs[0].get(f, "") for f in SHEET_FIELDS},
                        "n_samples": len(rs), "n_correct": int(sum(r["reward"] for r in rs)),
                        "n_parsed": sum(bool(r["parsed"]) for r in rs),
                        "n_distinct": len({str(r["predicted"]) for r in rs}),
                        "greedy_correct": "" if gr is None else int(gr["reward"]),
                        "greedy_parsed": "" if gr is None else int(bool(gr["parsed"]))})
    print(f"{len(groups)} item rows -> {path}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--server", required=True)
    r.add_argument("--passes", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=None, help="items per bank entry")
    r.set_defaults(fn=run)
    s = sub.add_parser("summarize")
    s.add_argument("--run", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--items", help="also write one line per item and pass count to this CSV")
    s.set_defaults(fn=summarize)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
