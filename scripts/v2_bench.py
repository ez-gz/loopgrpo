"""Week-2 v2's GPU benchmark (docs/contract_week2_v2.md, step v2-0): what the v2
changes buy on the card, measured before any v2 run is priced.

    env -u WANDB_API_KEY LOOPGRPO_TIMEOUT_MIN=40 uvx --from modal==1.7.0 modal run --detach \
        scripts/modal_app.py::job --cmd "scripts/v2_bench.py --out runs/v2_bench"

1. Sampling, the bulk of an RL step: 16 stream prompts, 8 completions each, at
   3 and 5 passes, three ways: v1's (one prompt at a time, 32 tokens), the cap
   alone (one at a time, 10 tokens), and v2's (4 prompts together, 10 tokens).
   The same decoder serves all three (prompt_step.sample_many), so the
   difference is the batch and the cap.
2. One training backward on the longest prompt, 8 completions of 10 tokens, at
   5 to 8 passes: peak memory, to say which past-plateau depth fits the card.
3. Eval as stack_check runs it (greedy generate, prompts sorted by length): 64
   eval items at 5 passes at batch 4 and 16, seconds an item, peak memory, and
   how many answers the batch size changes.

Writes OUT/bench.json and prints it. The LoRA is the trainer's (fresh, so the
model answers as the base does), installed the trainer's way. A CPU dry run on
the tiny model (scripts/tiny_inkling.py) checks the script, not the numbers:

    python scripts/v2_bench.py --tiny runs/tiny_inkling --prompts 4 --out runs/v2_bench_tiny
"""
import argparse
import json
import time
from pathlib import Path

import peft
import torch
from transformers import AutoTokenizer

from loopgrpo import expert_lora, stack_check
from loopgrpo import prompt_step as S
from loopgrpo import train_grpo as T


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn):
    sync()
    t0 = time.time()
    out = fn()
    sync()
    return out, time.time() - t0


def peak_gib():
    return round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="runs/v2_bench")
    p.add_argument("--prompts", type=int, default=16)
    p.add_argument("--tiny", help="a tiny model directory: a CPU dry run of the script")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = T.load_config("configs/week2_v2.yaml")
    g, mc, tk = cfg["grpo"], cfg["model"], cfg.get("chat_template_kwargs") or {}
    if args.tiny:
        mc = {**mc, "id": args.tiny, "revision": None, "dtype": "float32", "device": "cpu"}
    dev = mc["device"]
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = T.find_markers(tok)
    torch.manual_seed(0)
    base = T.load_model(mc).to(dev)
    base.generation_config.eos_token_id = list(m.cut_ids)
    model = peft.get_peft_model(base, T.lora_config(cfg["lora"]))
    expert_lora.install(model)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rows = T.to_rows(T.build_records(cfg["train"]["tasks"], cfg["train"]["seed_base"], 0)[: args.prompts], tok, tk)
    enc = [tok(r["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev) for r in rows]
    res = {"gpu": torch.cuda.get_device_name() if dev == "cuda" else dev, "prompts": len(enc),
           "prompt_tokens_mean": sum(e.shape[1] for e in enc) / len(enc), "sampling": [], "backward": [], "eval": []}

    def sample(k, cap, gen):
        got = []
        for i in range(0, len(enc), k):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                got += S.sample_many(model, enc[i:i + k], g["num_generations"], max_new_tokens=cap,
                                     temperature=1.0, stop_ids=m.cut_ids, generator=gen, pad_id=tok.pad_token_id)
        return got

    for passes in (3, 5):
        T.set_passes(model.config, passes)
        sample(4, 2, torch.Generator().manual_seed(9))  # warm-up
        for name, k, cap in [("v1: 1 prompt, 32 tokens", 1, 32), ("cap: 1 prompt, 10 tokens", 1, 10),
                             ("v2: 4 prompts, 10 tokens", 4, 10)]:
            groups, sec = timed(lambda k=k, cap=cap: sample(k, cap, torch.Generator().manual_seed(0)))
            decoded = sum(max(len(c) for c in grp) for grp in groups) / len(groups)
            res["sampling"].append({"passes": passes, "way": name, "seconds_a_draw": round(sec / len(enc), 3),
                                    "tokens_decoded_a_draw": round(decoded, 2)})
            print(json.dumps(res["sampling"][-1]), flush=True)

    longest = max(enc, key=lambda e: e.shape[1])
    ids = torch.randint(1000, 2000, (g["num_generations"], g["max_completion_length"]), device=dev)
    mask = torch.ones_like(ids, dtype=torch.float32)
    weights = torch.randn(g["num_generations"], device=dev)
    for passes in (5, 6, 7, 8):
        T.set_passes(model.config, passes)
        reset_peak()
        line = {"passes": passes, "prompt_tokens": longest.shape[1]}
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                _, sec = timed(lambda: S.backward(model, longest, ids, lambda lp: S.loss(lp, mask, weights, 8)))
            line |= {"seconds": round(sec, 2), "peak_gib": peak_gib()}
        except torch.cuda.OutOfMemoryError:
            line |= {"oom": True}
        model.zero_grad(set_to_none=True)
        res["backward"].append(line)
        print(json.dumps(line), flush=True)

    ecfg = T.load_config("configs/week2_v2_eval.yaml")
    held = sorted(T.to_rows(stack_check.records(ecfg, 16 if not args.tiny else 2), tok, tk), key=lambda r: len(r["prompt"]))
    T.set_passes(model.config, 5)
    answers = {}
    for b in (4, 16):
        reset_peak()
        dump = out / f"eval_b{b}.jsonl"
        r, sec = timed(lambda b=b, dump=dump: T.evaluate(model, tok, held, m, batch_size=b, kl_rows=0,
                                                         max_new_tokens=g["max_completion_length"], dump=dump))
        answers[b] = [json.loads(x).get("answer_text") for x in dump.read_text().splitlines()]
        res["eval"].append({"passes": 5, "batch": b, "items": len(held), "seconds_an_item": round(sec / len(held), 3),
                            "peak_gib": peak_gib(), "accuracy": r["reward"]})
        print(json.dumps(res["eval"][-1]), flush=True)
    res["eval_answers_changed_by_batch"] = sum(a != b for a, b in zip(answers[4], answers[16], strict=True))
    (out / "bench.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
