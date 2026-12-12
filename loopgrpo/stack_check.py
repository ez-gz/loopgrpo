"""Do Transformers and llama.cpp give the same greedy answers on the real weights?

The training stack (Transformers) and the stack every number so far came from
(llama.cpp, Q8_0) each answer the same held-out items of a training config at
temperature 0, and the answers are compared item by item.

    python -m loopgrpo.stack_check tf --config configs/phase4_draft.yaml --passes 1 3 \
        --limit 24 --device mps --out runs/stack_check
    python -m loopgrpo.stack_check llama --config configs/phase4_draft.yaml --passes 1 \
        --limit 24 --server URL --out runs/stack_check
    python -m loopgrpo.stack_check compare --run runs/stack_check --out results/phase3_prep

`tf` loads the model with packed experts (packed_experts.py), so it fits a Mac,
and also records that the pass count changes the logits. Raw rows stay under
runs/; `compare` writes the summary to commit.

`sampled` asks the other question GRPO depends on: sampled at the trainer's
temperature, are answers right as often, and groups mixed as often, as Phase 1
measured on llama.cpp? `sampled-summary` writes the rates per rung.

    python -m loopgrpo.stack_check sampled --config CONFIG --passes 3 --limit 8 \
        --out runs/sampled_check
    python -m loopgrpo.stack_check sampled-summary --run runs/sampled_check \
        --out results/phase3_prep

`tf` is also the path that reloads a saved adapter. `--adapter DIR` puts it on
the model, and `--like ROWS` scores exactly the items of another run's rows
(a trainer's heldout_samples/stepN.jsonl) and counts identical answers:

    python -m loopgrpo.stack_check tf --config CONFIG --passes 3 --out runs/reload \
        --adapter runs/NAME/adapter --like runs/NAME/heldout_samples/step300.jsonl
"""
import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from . import env, metrics, prompt, runcard
from . import train_grpo as T
from .clients.llamacpp import LlamaCpp

TOLERANCE = 0.05  # Gate 3: accuracy within 5 points


def config(args) -> dict:
    cfg = T.load_config(args.config)
    T.apply_overrides(cfg, args.set or [])
    return cfg


def heldout(cfg: dict) -> list[dict]:
    train = T.build_records(cfg["train"]["tasks"], cfg["train"]["seed_base"], cfg["seed"])
    return T.heldout_records(cfg, train)


def records(cfg: dict, limit: int) -> list[dict]:
    """The config's held-out items, the first `limit` of each task."""
    by_entry = defaultdict(list)
    for r in heldout(cfg):
        by_entry[r["entry"]].append(r)
    return [r for rs in by_entry.values() for r in rs[:limit]]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def agreement(scored: list[dict], like: dict[str, dict]) -> dict:
    """How many of `scored` give the answer the same item has in `like`."""
    same = sum(r["answer_text"].strip() == like[r["item_id"]]["answer_text"].strip()
               for r in scored)
    return {"n": len(scored), "same_answer": same}


def write(path: Path, rows: list[dict], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


def tf(args) -> None:
    import torch
    from transformers import AutoTokenizer

    cfg = config(args)
    mc = {**cfg["model"], "experts": args.experts, "passes": args.passes[0], "device": args.device}
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = T.find_markers(tok)
    T.check_markers(tok, m, cfg.get("chat_template_kwargs") or {})
    recs, like = records(cfg, args.limit), None
    if args.like:
        like = {r["item_id"]: r for r in map(json.loads, Path(args.like).read_text().splitlines())}
        recs = [r for r in heldout(cfg) if r["item"]["item_id"] in like]
        if len(recs) != len(like):
            raise SystemExit(f"--like: {len(like)} items, {len(recs)} of them in this config's "
                             "held-out set: pass the run's --set overrides")
    rows = T.to_rows(recs, tok, cfg.get("chat_template_kwargs") or {})
    t0 = time.time()
    model = T.load_model(mc).to(args.device).eval()
    if args.adapter:
        import peft

        from . import expert_lora
        model = peft.PeftModel.from_pretrained(model, args.adapter).eval()
        expert_lora.install(model)  # the path the adapter was trained on
    load_s = time.time() - t0
    runcard.write(Path(args.out) / "runcard.json", kind="stack_check", passes=args.passes,
                  seed=cfg["seed"], config=cfg | {"limit": args.limit, "experts": args.experts})

    def held_gb():
        return round(torch.mps.driver_allocated_memory() / 2**30, 1) if args.device == "mps" else (
            round(torch.cuda.max_memory_allocated() / 2**30, 1) if args.device == "cuda" else None)

    # The loop flag: the same prompt must give different next-token logits at each pass count.
    probe = tok(rows[0]["prompt"], return_tensors="pt").to(args.device)
    last = {}
    for p in (1, 3, 5):
        T.set_passes(model.config, p)
        with torch.no_grad():
            last[p] = model(**probe).logits[0, -1].float().cpu()
    flag = {f"max_logit_diff_p{a}_p{b}": round(float((last[a] - last[b]).abs().max()), 4)
            for a, b in ((1, 3), (3, 5), (1, 5))}
    flag["finite"] = all(bool(torch.isfinite(v).all()) for v in last.values())
    print("loop flag", json.dumps(flag), flush=True)

    for p in args.passes:
        T.set_passes(model.config, p)
        t0 = time.time()
        dump = Path(args.out) / f"tf_p{p}.raw.jsonl"
        res = T.evaluate(model, tok, rows, m, max_new_tokens=cfg["grpo"]["max_completion_length"],
                         batch_size=args.batch_size, dump=dump)
        by_id = {r["item_id"]: r for r in rows}
        scored = [{**json.loads(line), "passes": p} for line in dump.read_text().splitlines()]
        for r in scored:
            r["prompt_sha"] = sha(by_id[r["item_id"]]["prompt"])
        dump.unlink()
        extra = {"adapter": args.adapter, "kl_from_base": res.get("kl")} if args.adapter else {}
        if like:
            extra["like"] = {"rows": args.like, **agreement(scored, like)}
        write(Path(args.out) / f"tf_p{p}.jsonl", scored, extra | {
            "stack": "transformers", "experts": args.experts, "passes": p, "n": len(scored),
            "device": args.device, "dtype": mc.get("dtype"), "load_s": round(load_s),
            "eval_s": round(time.time() - t0), "memory_gib": held_gb(), "loop_flag": flag,
            "torch": torch.__version__})


def sampled(args) -> None:
    """Sample answers the way the trainer does and keep every scored row.

    Phase 1 measured accuracy and the share of groups with mixed reward on
    llama.cpp. GRPO's signal depends on the same rates holding in Transformers,
    and the greedy comparison says nothing about them.
    """
    import torch
    from transformers import AutoTokenizer

    cfg = config(args)
    mc = {**cfg["model"], "experts": args.experts, "passes": args.passes[0], "device": args.device}
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = T.find_markers(tok)
    tk = cfg.get("chat_template_kwargs") or {}
    T.check_markers(tok, m, tk)
    # Short prompts first: the cheap banks report before the long ones are tried.
    rows = sorted(T.to_rows(records(cfg, args.limit), tok, tk), key=lambda r: len(r["prompt"]))
    model = T.load_model(mc).to(args.device).eval()
    runcard.write(Path(args.out) / "runcard.json", kind="sampled_check", passes=args.passes,
                  seed=cfg["seed"], config=cfg | {"limit": args.limit, "experts": args.experts,
                                                  "group": args.group})
    g = cfg["grpo"]
    for p in args.passes:
        T.set_passes(model.config, p)
        path = Path(args.out) / f"sampled_p{p}.jsonl"
        path.write_text("")
        torch.manual_seed(cfg["seed"])
        t0 = time.time()
        for k, row in enumerate(rows):
            enc = tok([row["prompt"]], return_tensors="pt").to(args.device)
            n_prompt = enc["input_ids"].shape[1]
            # Memory follows the tokens in a call, so long prompts take their group in pieces.
            per_call = max(1, min(args.group, args.batch_tokens // n_prompt))
            done = []
            while len(done) < args.group:
                with torch.no_grad():
                    seqs = model.generate(
                        **enc, do_sample=True, temperature=g["temperature"], top_p=1.0, top_k=0,
                        num_return_sequences=min(per_call, args.group - len(done)),
                        max_new_tokens=g["max_completion_length"],
                        eos_token_id=list(m.cut_ids), pad_token_id=tok.pad_token_id)
                done += seqs[:, n_prompt:].tolist()
                del seqs
                T._release(args.device)
            scored = [T.sample_row(tok, m, T._trim(ids, m.cut_ids), row) for ids in done]
            with path.open("a") as f:
                f.write("".join(json.dumps({**r, "passes": p}, ensure_ascii=False) + "\n" for r in scored))
            print(f"p{p} {k + 1}/{len(rows)} {row['rung']} {n_prompt} tokens: "
                  f"{sum(r['reward'] for r in scored):.0f}/{len(scored)} right, "
                  f"{round(time.time() - t0)} s", flush=True)


SAMPLED_COLUMNS = ("n_items", "n_samples", "accuracy", "reward_mixed", "answers_differ", "parsed",
                   "clean", "mean_tokens")


def sampled_summary(args) -> None:
    """Rates per rung of the sampled rows, in the columns of Phase 1's sweep summary."""
    run, out = Path(args.run), Path(args.out)
    table = []
    for path in sorted(run.glob("sampled_p*.jsonl")):
        groups = defaultdict(list)
        for r in map(json.loads, path.read_text().splitlines()):
            groups[(r["bank"], r["rung"])].append(r)
            groups[(r["bank"], "ALL")].append(r)
        for (bank, rung), rs in sorted(groups.items()):
            s = metrics.summarize(rs)
            table.append({"passes": int(path.stem.split("_p")[1]), "bank": bank, "rung": rung,
                          **{k: round(s[k], 4) for k in SAMPLED_COLUMNS}})
    if not table:
        raise SystemExit(f"no sampled rows under {run}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sampled.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for row in table:
        print(row)
    print(f"{len(table)} rows -> {out}/sampled.csv")


def llama(args) -> None:
    cfg = config(args)
    recs = records(cfg, args.limit)
    client = LlamaCpp(args.server, prompt.model_meta())
    alias = client.check_passes(args.passes[0])
    p, t0, rows = args.passes[0], time.time(), []
    # Items of one seed share their shots: back to back, the server re-reads only the last problem.
    for rec in sorted(recs, key=lambda r: r["item"]["item_id"].rsplit("/", 1)[0]):
        item, shots = rec["item"], rec["shots"]
        text = client.apply_template(env.build_messages(item, shots))
        s = client.sample(text, temperature=0.0, max_tokens=cfg["grpo"]["max_completion_length"], seed=0)
        rows.append({**metrics.score(s.answer_text, item, shots), "item_id": item["item_id"],
                     "bank": rec["entry"], "rung": rec["rung_key"], "answer_text": s.answer_text,
                     "passes": p, "prompt_sha": sha(text)})
    write(Path(args.out) / f"llama_p{p}.jsonl", rows, {
        "stack": "llama.cpp", "server": alias, "passes": p, "n": len(rows),
        "eval_s": round(time.time() - t0)})


def compare(args) -> None:
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def load(path):
        return {r["item_id"]: r for r in map(json.loads, path.read_text().splitlines())}

    table, metas = [], []
    for tf_path in sorted(run.glob("tf_p*.jsonl")):
        p = int(tf_path.stem.split("_p")[1])
        metas.append(json.loads(tf_path.with_suffix(".meta.json").read_text()))
        ll_path = run / f"llama_p{p}.jsonl"
        if not ll_path.exists():
            continue
        metas.append(json.loads(ll_path.with_suffix(".meta.json").read_text()))
        a, b = load(tf_path), load(ll_path)
        if a.keys() != b.keys():
            raise SystemExit(f"p{p}: the two stacks answered different items")
        groups = defaultdict(list)
        for i in a:
            groups[a[i]["bank"]].append(i)
            groups["all"].append(i)
        for bank, ids in sorted(groups.items()):
            n = len(ids)
            tf_acc = sum(a[i]["reward"] for i in ids) / n
            ll_acc = sum(b[i]["reward"] for i in ids) / n
            table.append({
                "passes": p, "task": bank, "n": n, "tf_acc": round(tf_acc, 4),
                "llama_acc": round(ll_acc, 4), "diff": round(tf_acc - ll_acc, 4),
                "same_answer": round(sum(a[i]["answer_text"].strip() == b[i]["answer_text"].strip()
                                         for i in ids) / n, 4),
                "same_prompt": round(sum(a[i]["prompt_sha"] == b[i]["prompt_sha"] for i in ids) / n, 4),
                "within_tolerance": abs(tf_acc - ll_acc) <= TOLERANCE})
    if table:
        with (out / "stack_check.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    (out / "stack_check.json").write_text(json.dumps(metas, indent=2) + "\n")
    for row in table:
        print(row)
    print(f"{len(table)} rows -> {out}/stack_check.csv; run details -> {out}/stack_check.json")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("tf", tf), ("llama", llama)):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--passes", type=int, nargs="+", required=True)
        p.add_argument("--limit", type=int, default=24, help="held-out items per task")
        p.add_argument("--out", required=True)
        p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value")
        p.set_defaults(fn=fn)
        if name == "tf":
            p.add_argument("--device", default="mps")
            p.add_argument("--experts", default="packed", choices=["packed", "dense"])
            p.add_argument("--batch-size", type=int, default=8)
            p.add_argument("--adapter", help="a saved LoRA adapter to put on the model")
            p.add_argument("--like", help="score the items of these rows and count identical answers")
        else:
            p.add_argument("--server", required=True)
    p = sub.add_parser("sampled")
    p.add_argument("--config", required=True)
    p.add_argument("--passes", type=int, nargs="+", required=True)
    p.add_argument("--limit", type=int, default=8, help="held-out items per task")
    p.add_argument("--group", type=int, default=8, help="samples per item")
    p.add_argument("--batch-tokens", type=int, default=6400,
                   help="prompt tokens in one generate call, at most")
    p.add_argument("--out", required=True)
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value")
    p.add_argument("--device", default="mps")
    p.add_argument("--experts", default="packed", choices=["packed", "dense"])
    p.set_defaults(fn=sampled)
    for name, fn in (("compare", compare), ("sampled-summary", sampled_summary)):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--out", required=True)
        p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
