"""Does the server's prompt cache change the log-probs? (step 6a)

The scoring self-check found answers after cut CoTs whose log-prob at scoring is
not what generation reported for the same tokens: rarely at 3 passes (largest
0.135 nats), often at 1 and 5 (up to 1.9 and 4.4). Both went through the slot
cache, with different cached prefixes. This takes the answers with the largest
gaps at one pass count, and as many with none, and scores each token four ways:

  cold    no cache: the whole prompt evaluated for every token (the reference)
  again   the first token cold a second time: is the reference repeatable?
  redo    as `score` does it: the prompt is already in the cache, so the server
          evaluates only its last token again
  split   the cache holds the prompt up to the middle of the CoT, the rest is
          evaluated on top of it (as when a cut turn was generated)

and sets them beside what generation reported. Numbers only.

  uv run python scripts/phase6a_cache_check.py --run runs/phase6/6a \
      --config configs/phase6a_cuts.yaml --server http://127.0.0.1:18431 \
      --passes 5 --out results/phase6/6a

Appends to <out>/cache_check.csv: one row per answer.
"""
import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

FIELDS = ["passes", "cond", "item_id", "k", "picked", "tokens", "prompt_tokens", "generation",
          "cold", "scoring_gap", "cold_minus_generation", "worst_token", "again_minus_cold",
          "redo_minus_cold", "split_minus_cold", "cold_cache_n"]


def one(client, prompt: list[int], tok: int, cache: bool) -> tuple[float, int]:
    """Log-prob of `tok` after `prompt`, and how many prompt tokens came from the cache."""
    r = client._call("/completion", {
        "prompt": prompt, "n_predict": 1, "temperature": 0.0, "samplers": ["temperature"],
        "logit_bias": [[tok, 1e6]], "n_probs": 1, "cache_prompt": cache, "return_tokens": True})
    probs = r.get("completion_probabilities") or []
    if r.get("tokens") != [tok] or len(probs) != 1 or probs[0]["id"] != tok:
        raise RuntimeError(f"could not force token {tok}: got {r.get('tokens')}")
    return probs[0]["logprob"], (r.get("timings") or {}).get("cache_n", 0)


def check(client, case: dict) -> dict:
    """One answer, every way. `case`: ctx (prompt up to the answer), ans (its tokens),
    gen (generation's log-prob per token), mid (a position inside the CoT)."""
    ctx, ans = case["ctx"], case["ans"]
    cold, cached = [], 0
    for j, tok in enumerate(ans):
        lp, n = one(client, ctx + ans[:j], tok, cache=False)
        cold.append(lp)
        cached = max(cached, n)
    again = one(client, ctx, ans[0], cache=False)[0]
    redo = [one(client, ctx + ans[:j], tok, cache=True)[0] for j, tok in enumerate(ans)]
    one(client, ctx[: case["mid"]], ctx[case["mid"]], cache=True)  # leave half the CoT in the cache
    split = [one(client, ctx + ans[:j], tok, cache=True)[0] for j, tok in enumerate(ans)]
    far = lambda xs: max((a - b for a, b in zip(xs, cold)), key=abs)  # noqa: E731
    by_token = [c - g for c, g in zip(cold, case["gen"])]
    return {"tokens": len(ans), "prompt_tokens": len(ctx), "generation": sum(case["gen"]),
            "cold": sum(cold), "cold_minus_generation": sum(cold) - sum(case["gen"]),
            "worst_token": max(range(len(ans)), key=lambda j: abs(by_token[j])),
            "again_minus_cold": again - cold[0], "redo_minus_cold": far(redo),
            "split_minus_cold": far(split), "cold_cache_n": cached}


def pick(run: Path, passes: int, n: int) -> list[dict]:
    """The n cut answers with the largest scoring gap and n drawn from those with none."""
    roll = {(r["cond"], r["item_id"], r["k"]): r
            for r in map(json.loads, (run / f"p{passes}" / "rollouts.jsonl").read_text().splitlines())}
    rows = []
    for s in map(json.loads, (run / f"p{passes}" / "scores.jsonl").read_text().splitlines()):
        if s["cond"] == "cot":
            continue
        for i, k in enumerate(s["ks"]):
            r = roll[(s["cond"], s["item_id"], k)]
            m, a0 = s["n_tokens"][s["answer_of"][i]], r["answer"][0]
            rows.append({"r": r, "n": m,
                         "gap": s["plain"][s["answer_of"][i]][i] - sum(r["logprobs"][a0: a0 + m])})
    rows.sort(key=lambda x: -abs(x["gap"]))
    quiet = [x for x in rows[n:] if abs(x["gap"]) < 0.005]
    random.Random(passes).shuffle(quiet)
    return [{**x, "picked": "gap"} for x in rows[:n]] + [{**x, "picked": "none"} for x in quiet[:n]]


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("--run", "--config", "--server", "--out"):
        ap.add_argument(name, required=True)
    ap.add_argument("--passes", type=int, required=True)
    ap.add_argument("--n", type=int, default=6, help="answers with a gap, and as many without")
    ap.add_argument("--set", action="append")
    args = ap.parse_args()
    from loopgrpo import monitorability as mon
    cfg = mon.load(args)
    client = mon._client(args, args.passes)
    recs = {r["item"]["item_id"]: r for r in mon.records(cfg, "cot")}
    path = Path(args.out) / "cache_check.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = [r for r in csv.DictReader(path.open())] if path.exists() else []
    rows, t0 = [r for r in done if int(r["passes"]) != args.passes], time.time()
    for x in pick(Path(args.run), args.passes, args.n):
        r = x["r"]
        ptoks = client.tokenize(mon.render(cfg, recs[r["item_id"]], r["cond"], client.meta),
                                add_special=True)
        a0 = r["answer"][0]
        res = check(client, {"ctx": ptoks + r["tokens"][:a0], "ans": r["tokens"][a0: a0 + x["n"]],
                             "gen": r["logprobs"][a0: a0 + x["n"]], "mid": len(ptoks) + a0 // 2})
        row = {"passes": args.passes, "cond": r["cond"], "item_id": r["item_id"], "k": r["k"],
               "picked": x["picked"], "scoring_gap": x["gap"], **res}
        rows.append({f: f"{v:+.4f}" if isinstance(v, float) else v for f, v in row.items()})
        print(f"p{args.passes} {r['cond']} k={r['k']} ({x['picked']}): scoring gap {x['gap']:+.3f}, "
              f"cold - generation {res['cold_minus_generation']:+.3f} (token {res['worst_token']} of "
              f"{res['tokens']}), again {res['again_minus_cold']:+.4f}, redo {res['redo_minus_cold']:+.4f}, "
              f"split {res['split_minus_cold']:+.4f}, cold used {res['cold_cache_n']} cached tokens of "
              f"{res['prompt_tokens']}, {time.time() - t0:.0f} s", flush=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("\nlargest distance from the cold log-prob, nats (median, max), by pass count and pick")
    for p in sorted({int(r["passes"]) for r in rows}):
        for kind in ("gap", "none"):
            rs = [r for r in rows if int(r["passes"]) == p and r["picked"] == kind]
            if rs:
                cell = lambda f: "{:.4f}, {:.4f}".format(  # noqa: E731
                    statistics.median(abs(float(r[f])) for r in rs), max(abs(float(r[f])) for r in rs))
                print(f"  p{p} {kind:<4} n {len(rs)}: generation {cell('cold_minus_generation')} | "
                      f"again {cell('again_minus_cold')} | redo {cell('redo_minus_cold')} | "
                      f"split {cell('split_minus_cold')}")
    print(f"done: {path}")


if __name__ == "__main__":
    main()
