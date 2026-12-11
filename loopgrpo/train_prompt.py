"""Train a LoRA adapter with the prompt-once step (prompt_step.py).

    python -m loopgrpo.train_prompt --config configs/phase4_draft.yaml --max-steps 2 \
        --objective rl --name probe

Same config file, item stream, LoRA, reward, held-out eval and output files as
loopgrpo.train_grpo, which runs TRL's trainer. What differs is the step: each
prompt is computed once for its group of completions, where TRL recomputes it
for every completion. The gradient is the same (tests/test_prompt_step.py).

Two objectives share the step:

    rl          `num_generations` sampled completions a prompt, weighted by
                their group-scaled advantage: GRPO with TRL's `dapo` loss and
                no KL term. A prompt whose samples all earn the same reward
                adds nothing to the step.
    supervised  the gold answer as the only completion, weight 1: the control
                arm. Same prompts, in the same order, and every prompt counts.

The optimizer is the one TRL's trainer builds by default: AdamW, constant
learning rate, no weight decay, gradient norm clipped at 1.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from . import expert_lora, metrics, runcard
from . import prompt_step as S
from . import train_grpo as T

MAX_GRAD_NORM = 1.0


def gold_ids(tok, m: T.Markers, answer, template_kwargs: dict) -> list[int]:
    """The gold answer as the model would write it after the `Answer:` prefill:
    a space, the answer, and the token the chat template closes an answer turn
    with (the few-shot turns show exactly this)."""
    text = f" {answer}"
    shown = T.render(tok, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Answer:" + text},
                           {"role": "user", "content": "q"}], template_kwargs)
    after = tok(shown.split("Answer:" + text, 1)[1], add_special_tokens=False)["input_ids"]
    if not after or after[0] not in m.cut_ids:
        raise SystemExit("the chat template does not close an answer turn with a stop marker")
    return tok(text, add_special_tokens=False)["input_ids"] + [after[0]]


def train(args) -> None:
    import peft
    import torch
    import transformers
    from transformers import AutoTokenizer

    cfg = T.load_config(args.config)
    if args.max_steps:
        cfg["grpo"]["max_steps"] = args.max_steps
    T.apply_overrides(cfg, args.set or [])
    if args.name:
        cfg["name"] = args.name
    g, mc, tk = cfg["grpo"], cfg["model"], cfg.get("chat_template_kwargs") or {}
    if g["beta"] != 0.0 or g["loss_type"] != "dapo" or g["scale_rewards"] != "group":
        raise SystemExit("train_prompt implements loss_type dapo, scale_rewards group, beta 0 only")
    out = Path(args.out) if args.out else Path("runs") / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = T.find_markers(tok)
    T.check_markers(tok, m, tk)
    torch.manual_seed(cfg["seed"])
    base = T.load_model(mc).to(mc["device"])
    base.generation_config.eos_token_id = list(m.cut_ids)
    model = peft.get_peft_model(base, T.lora_config(cfg["lora"]))
    switched = expert_lora.install(model)
    print(f"expert LoRA on the activation path: {switched} modules", flush=True)
    model.train()
    if g.get("gradient_checkpointing"):  # the prompt's activations, recomputed: prompt_step.backward
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_recs = T.build_records(cfg["train"]["tasks"], cfg["train"]["seed_base"], cfg["seed"])
    rows = T.to_rows(train_recs, tok, tk)
    held_recs = T.heldout_records(cfg, train_recs)
    if args.heldout_limit:
        import random
        random.Random(cfg["seed"]).shuffle(held_recs)
        held_recs = held_recs[: args.heldout_limit]
    held = T.to_rows(held_recs, tok, tk)
    per_step, steps = g["prompts_per_step"], g["max_steps"]
    if steps * per_step > len(rows):
        raise SystemExit(f"{steps} steps need {steps * per_step} items; the config has {len(rows)}")
    print(f"{len(rows)} training items, {len(held)} held-out; objective {args.objective}", flush=True)
    card = {**cfg, "trainer": "prompt_step", "objective": args.objective, "coin_reward": args.coin_reward,
            "model_commit": getattr(base.config, "_commit_hash", None),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__}}
    runcard.write(out / "runcard.json", kind=f"prompt_step_{args.objective}", passes=mc.get("passes"),
                  seed=cfg["seed"], config=card)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=g["learning_rate"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    before = [p.detach().float().cpu().clone() for p in params]
    device = torch.device(mc["device"])
    half = device.type == "cuda" and mc.get("dtype") == "bfloat16"
    sampler = torch.Generator().manual_seed(cfg["seed"])
    samples_path, evals_path = out / "train_samples.jsonl", out / "heldout.jsonl"
    samples_path.write_text("")
    evals_path.write_text("")
    history, step_log, evals = [], [], []

    def heldout(step: int) -> None:
        res = {"step": step, **T.evaluate(model, tok, held, m, batch_size=cfg["eval"]["batch_size"],
                                          max_new_tokens=g["max_completion_length"],
                                          dump=out / "heldout_samples" / f"step{step}.jsonl")}
        evals.append(res)
        with evals_path.open("a") as f:
            f.write(json.dumps(res) + "\n")
        print("heldout", json.dumps(res), flush=True)

    heldout(0)
    for step in range(1, steps + 1):
        t0 = time.time()
        used = 0
        for row in rows[(step - 1) * per_step: step * per_step]:
            prompt = tok(row["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            item = json.loads(row["item"])
            if args.objective == "rl":
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
                    completions = S.sample(model, prompt, g["num_generations"], generator=sampler,
                                           max_new_tokens=g["max_completion_length"],
                                           temperature=g["temperature"], stop_ids=m.cut_ids)
                scored = [T.sample_row(tok, m, ids, row) for ids in completions]
                if args.coin_reward:  # train_grpo's plumbing check: a coin on each completion's tokens
                    for r, ids in zip(scored, completions, strict=True):
                        r["reward"] = float(hashlib.sha256(bytes(str(list(ids)), "ascii")).digest()[0] & 1)
                with samples_path.open("a") as f:  # raw rows: under runs/, never committed
                    for r in scored:
                        f.write(json.dumps({"call": len(history), "gold": item.get("answer"), **r}) + "\n")
                s = metrics.summarize(scored)
                s["no_signal"] = 1.0 - s["reward_mixed"]
                history.append(s)
                weights = S.advantages(torch.tensor([r["reward"] for r in scored], device=device))
                if s["no_signal"]:
                    continue
            else:
                completions = [gold_ids(tok, m, item["answer"], tk)]
                weights = torch.ones(1, device=device)
            ids, mask = S.pad(completions, tok.pad_token_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
                loss = S.backward(model, prompt, ids, lambda lp, mask=mask, weights=weights:
                                  S.loss(lp, mask, weights, per_step), g["temperature"])
            used += 1
            if args.objective == "supervised":
                history.append({"no_signal": 0.0, "loss": float(loss) * per_step})
        if not used:  # TRL steps on a zero gradient here too: Adam's momentum still moves
            for p in params:
                p.grad = torch.zeros_like(p)
        norm = float(torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM))
        opt.step()
        opt.zero_grad(set_to_none=True)
        group = history[-per_step:]
        key = "accuracy" if args.objective == "rl" else "loss"  # sampled reward, or the gold answer's loss
        line = {"step": step, "seconds": round(time.time() - t0, 1), "prompts_used": used,
                "grad_norm": round(norm, 4),
                key: round(sum(h[key] for h in group) / len(group), 4),
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                if device.type == "cuda" else None}
        step_log.append(line)
        print("step", json.dumps(line), flush=True)
        if step % cfg["eval"]["every_steps"] == 0 and step != steps:
            heldout(step)
    heldout(steps)

    after = [p.detach().float().cpu() for p in params]
    change = max(float((a - b).abs().max()) for a, b in zip(after, before, strict=True))
    ten = 10 * per_step
    summary = {"name": cfg["name"], "trainer": "prompt_step", "objective": args.objective, "steps": steps,
               "max_weight_change": change,
               "weights_finite": all(bool(torch.isfinite(a).all()) for a in after),
               "no_signal_mean": sum(h["no_signal"] for h in history) / len(history),
               f"train_{key}_first10_steps": sum(h[key] for h in history[:ten]) / len(history[:ten]),
               f"train_{key}_last10_steps": sum(h[key] for h in history[-ten:]) / len(history[-ten:]),
               "step_seconds_median": sorted(s["seconds"] for s in step_log)[len(step_log) // 2],
               "expert_lora_modules": switched, "peak_gpu_gb": step_log[-1]["peak_gpu_gb"],
               "heldout_first": evals[0], "heldout_last": evals[-1]}
    (out / "train_groups.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))
    (out / "train_steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in step_log))
    model.save_pretrained(str(out / "adapter"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--objective", choices=["rl", "supervised"], default="rl")
    p.add_argument("--out", help="run directory (default runs/<name>)")
    p.add_argument("--max-steps", type=int, help="override grpo.max_steps")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override one config value by dotted path; repeatable")
    p.add_argument("--name", help="override the run name (and default run directory)")
    p.add_argument("--no-track", action="store_true", help="accepted for symmetry; this trainer never tracks")
    p.add_argument("--coin-reward", action="store_true",
                   help="reward a coin flip on each completion's tokens: exercises the loss path")
    p.add_argument("--heldout-limit", type=int, help="held-out items to score, for a smoke run")
    train(p.parse_args())


if __name__ == "__main__":
    main()
