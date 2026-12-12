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

Prompts come off one stream, the config's whole task mix shuffled once, and
reshuffled each time it runs out (Stream). With `train.screen`, items that a
base-model screen found all right or all wrong at every screened depth are
left out, but for a hashed share kept to show whether training unlocks them.
A step takes `prompts_per_step` prompts, or with `grpo.max_draws_per_step`
N > 0 (rl only: dynamic sampling) keeps drawing until `prompts_per_step` have
mixed rewards or N have been drawn. RL samples `grpo.prompts_per_generation`
prompts in one batch (prompt_step.sample_many). train_groups.jsonl has one
line per drawn prompt with its step, rung and item; the summary counts drawn
and kept prompts by rung.

With `grpo.checkpoint_every` K, the run saves checkpoint.pt every K steps and
at its last; `--resume` goes on from it and gives the run it would have had
uninterrupted (tests/test_train_prompt.py).

The optimizer is the one TRL's trainer builds by default: AdamW, constant
learning rate, no weight decay, gradient norm clipped at 1.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import Counter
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


def fill_step(start: int, per_step: int, limit: int, use) -> tuple[int, int]:
    """Hand stream positions start, start + 1, ... one at a time to `use`,
    which trains on that row and says whether it counted, until `per_step`
    have counted or `limit` have been drawn. Returns (drawn, counted)."""
    drawn = counted = 0
    while counted < per_step and drawn < limit:
        counted += bool(use(start + drawn))
        drawn += 1
    return drawn, counted


class Stream:
    """The rows in order, then again in a fresh order each time they run out:
    position i is row i % n of pass i // n. Pass 0 is the rows as given, so a
    run that never runs out sees what it saw before streams cycled; later
    passes are shuffled by seed and pass number alone."""

    def __init__(self, rows: list, seed: int):
        self.rows, self.seed, self.orders = rows, seed, {0: range(len(rows))}

    def __getitem__(self, i: int):
        lap, j = divmod(i, len(self.rows))
        if lap not in self.orders:
            order = list(range(len(self.rows)))
            random.Random(f"{self.seed}:{lap}").shuffle(order)
            self.orders[lap] = order
        return self.rows[self.orders[lap][j]]


def _share(item_id: str) -> float:
    """A fixed number in [0, 1) for an item: the same on every machine and run."""
    return int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) / 2**32


def screen(records: list[dict], spec: dict) -> dict[str, str]:
    """Which records to train on, by item id: "mixed" for an item whose screen
    found right and wrong samples at one of `spec["passes"]` or more, and
    "no_signal" for the `spec["keep_no_signal"]` share of the rest, picked by a
    hash of the id. Items absent from the screen at any of those depths stop the
    run: a filter that silently passes unscreened items is no filter."""
    want = set(spec["passes"])
    seen: dict[str, dict[int, tuple[int, int]]] = {}
    with open(spec["items"], newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["passes"]) in want:
                seen.setdefault(r["item_id"], {})[int(r["passes"])] = (int(r["n_correct"]), int(r["n_samples"]))
    missing = [r["item"]["item_id"] for r in records if set(seen.get(r["item"]["item_id"], {})) != want]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(records)} items lack a screen at passes {sorted(want)} "
                         f"in {spec['items']}, e.g. {missing[0]}")
    keep = {}
    for r in records:
        i = r["item"]["item_id"]
        if any(0 < c < n for c, n in seen[i].values()):
            keep[i] = "mixed"
        elif _share(i) < spec["keep_no_signal"]:
            keep[i] = "no_signal"
    return keep


def save_checkpoint(path: Path, model, opt, sampler, state: dict) -> None:
    """Everything a run needs to go on as if it had not stopped: the trainable
    weights, the optimizer's moments, every random generator, and the loop's
    own state. Written beside its final name and moved there, so a run killed
    mid-write leaves the last good checkpoint."""
    import torch
    blob = {"params": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
            "optimizer": opt.state_dict(), "sampler": sampler.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, **state}
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, model, opt, sampler) -> dict:
    """Put a checkpoint back into a freshly built model, optimizer and sampler;
    returns the loop state saved with it."""
    import torch
    blob = torch.load(path, weights_only=False)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in blob.pop("params").items():
            params[n].copy_(v)
    opt.load_state_dict(blob.pop("optimizer"))
    sampler.set_state(blob.pop("sampler"))
    torch.set_rng_state(blob.pop("torch_rng"))
    cuda = blob.pop("cuda_rng")
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    return blob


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
    held_recs = T.heldout_records(cfg, train_recs)  # against every item, screened out or not
    kept = screen(train_recs, cfg["train"]["screen"]) if cfg["train"].get("screen") else None
    if kept is not None:
        print(f"screen keeps {len(kept)} of {len(train_recs)} items "
              f"({sum(v == 'no_signal' for v in kept.values())} without signal at any screened depth)", flush=True)
        train_recs = [r for r in train_recs if r["item"]["item_id"] in kept]
    rows = T.to_rows(train_recs, tok, tk)
    stream = Stream(rows, cfg["seed"])
    if args.heldout_limit:
        random.Random(cfg["seed"]).shuffle(held_recs)
        held_recs = held_recs[: args.heldout_limit]
    held = T.to_rows(held_recs, tok, tk)
    per_step, steps = g["prompts_per_step"], g["max_steps"]
    limit = g.get("max_draws_per_step", 0) if args.objective == "rl" else 0
    if limit and limit < per_step:
        raise SystemExit(f"grpo.max_draws_per_step {limit} is below prompts_per_step {per_step}")
    limit = limit or per_step
    chunk = g.get("prompts_per_generation", 1) if args.objective == "rl" else 1
    every = g.get("checkpoint_every", 0)
    print(f"{len(rows)} training items, {len(held)} held-out; objective {args.objective}, "
          f"{per_step} prompts a step from at most {limit} drawn, sampled {chunk} at a time; "
          f"{steps * limit / len(rows):.2f} passes over the items at most", flush=True)
    card = {**cfg, "trainer": "prompt_step", "objective": args.objective, "coin_reward": args.coin_reward,
            "model_commit": getattr(base.config, "_commit_hash", None),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__}}
    ckpt = out / "checkpoint.pt"
    if args.resume and not ckpt.exists():
        raise SystemExit(f"--resume: no {ckpt}")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=g["learning_rate"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    before = [p.detach().float().cpu().clone() for p in params]  # the seeded init, resumed or not
    device = torch.device(mc["device"])
    half = device.type == "cuda" and mc.get("dtype") == "bfloat16"
    sampler = torch.Generator().manual_seed(cfg["seed"])
    samples_path, evals_path = out / "train_samples.jsonl", out / "heldout.jsonl"
    history, step_log, evals, start, done = [], [], [], 0, 0
    if args.resume:
        state = load_checkpoint(ckpt, model, opt, sampler)
        same = {**state["config"], "grpo": {**state["config"]["grpo"], "max_steps": steps}}
        if same != cfg:  # only the length may change: anything else is another run
            raise SystemExit("--resume: the config differs from the checkpoint's in more than grpo.max_steps")
        history, step_log, evals = state["history"], state["step_log"], state["evals"]
        start, done = state["start"], state["step"]
        if done >= steps:
            raise SystemExit(f"--resume: the checkpoint is at step {done}; pass a larger --max-steps")
        # the rows written after the checkpoint belong to steps that will run again
        lines = samples_path.read_text().splitlines() if samples_path.exists() else []
        samples_path.write_text("".join(x + "\n" for x in lines if json.loads(x)["call"] < len(history)))
        evals_path.write_text("".join(json.dumps(e) + "\n" for e in evals))
        print(f"resumed at step {done} from {ckpt}", flush=True)
    else:
        samples_path.write_text("")
        evals_path.write_text("")
    runcard.write(out / (f"runcard_resume{done}.json" if done else "runcard.json"),
                  kind=f"prompt_step_{args.objective}", passes=mc.get("passes"), seed=cfg["seed"], config=card)

    def heldout(step: int) -> None:
        res = {"step": step, **T.evaluate(model, tok, held, m, batch_size=cfg["eval"]["batch_size"],
                                          max_new_tokens=g["max_completion_length"],
                                          dump=out / "heldout_samples" / f"step{step}.jsonl")}
        evals.append(res)
        with evals_path.open("a") as f:
            f.write(json.dumps(res) + "\n")
        print("heldout", json.dumps(res), flush=True)

    def encode(row: dict):
        return tok(row["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    pending: dict[int, list] = {}  # stream position -> its completions, sampled with its chunk

    def completions_at(i: int, end: int) -> list:
        """Row i's completions. A miss samples rows i .. i + chunk - 1 together,
        never past `end`, the step's last allowed draw. The step clears what it
        did not use, so every completion comes from the weights it trains."""
        if i not in pending:
            pending.clear()
            at = range(i, min(i + chunk, end))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
                got = S.sample_many(model, [encode(stream[j]) for j in at], g["num_generations"],
                                    generator=sampler, max_new_tokens=g["max_completion_length"],
                                    temperature=g["temperature"], stop_ids=m.cut_ids, pad_id=tok.pad_token_id)
            pending.update(zip(at, got, strict=True))
        return pending.pop(i)

    def train_on(i: int, step: int, end: int) -> bool:
        """Sample (rl) or take the gold answer (supervised) for the prompt at
        stream position i and add its gradient. False when it has no signal."""
        row = stream[i]
        prompt = encode(row)
        item = json.loads(row["item"])
        where = {"step": step, "rung": row["rung"], "bank": row["bank"], "item_id": row["item_id"]}
        if kept is not None:
            where["screen"] = kept[row["item_id"]]
        if args.objective == "rl":
            completions = completions_at(i, end)
            scored = [T.sample_row(tok, m, ids, row) for ids in completions]
            if args.coin_reward:  # train_grpo's plumbing check: a coin on each completion's tokens
                for r, ids in zip(scored, completions, strict=True):
                    r["reward"] = float(hashlib.sha256(bytes(str(list(ids)), "ascii")).digest()[0] & 1)
            with samples_path.open("a") as f:  # raw rows: under runs/, never committed
                for r in scored:
                    f.write(json.dumps({"call": len(history), "gold": item.get("answer"), **r}) + "\n")
            s = metrics.summarize(scored)
            history.append({**s, **where, "no_signal": 1.0 - s["reward_mixed"]})
            if history[-1]["no_signal"]:
                return False
            weights = S.advantages(torch.tensor([r["reward"] for r in scored], device=device))
        else:
            completions = [gold_ids(tok, m, item["answer"], tk)]
            weights = torch.ones(1, device=device)
        ids, mask = S.pad(completions, tok.pad_token_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
            loss = S.backward(model, prompt, ids, lambda lp: S.loss(lp, mask, weights, per_step),
                              g["temperature"])
        if args.objective == "supervised":
            history.append({**where, "no_signal": 0.0, "loss": float(loss) * per_step})
        return True

    if not done:
        heldout(0)
    for step in range(done + 1, steps + 1):
        t0, first = time.time(), len(history)
        drawn, used = fill_step(start, per_step, limit,
                                lambda i, step=step, end=start + limit: train_on(i, step, end))
        pending.clear()
        start += drawn
        if not used:  # TRL steps on a zero gradient here too: Adam's momentum still moves
            for p in params:
                p.grad = torch.zeros_like(p)
        norm = float(torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM))
        opt.step()
        opt.zero_grad(set_to_none=True)
        group = history[first:]
        key = "accuracy" if args.objective == "rl" else "loss"  # sampled reward, or the gold answer's loss
        line = {"step": step, "seconds": round(time.time() - t0, 1), "prompts_drawn": drawn,
                "prompts_used": used, "grad_norm": round(norm, 4),
                key: round(sum(h[key] for h in group) / len(group), 4),
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                if device.type == "cuda" else None}
        step_log.append(line)
        print("step", json.dumps(line), flush=True)
        if step % cfg["eval"]["every_steps"] == 0 or step == steps:
            heldout(step)
        if every and (step % every == 0 or step == steps):  # the last step too: a run can be extended
            save_checkpoint(ckpt, model, opt, sampler, {"step": step, "start": start, "history": history,
                                                        "step_log": step_log, "evals": evals, "config": cfg})

    after = [p.detach().float().cpu() for p in params]
    change = max(float((a - b).abs().max()) for a, b in zip(after, before, strict=True))
    head = [h[key] for h in history if h["step"] <= 10]
    tail = [h[key] for h in history if h["step"] > steps - 10]
    summary = {"name": cfg["name"], "trainer": "prompt_step", "objective": args.objective, "steps": steps,
               "max_weight_change": change,
               "weights_finite": all(bool(torch.isfinite(a).all()) for a in after),
               "no_signal_mean": sum(h["no_signal"] for h in history) / len(history),
               "prompts_drawn": len(history),
               "drawn_by_rung": dict(Counter(h["rung"] for h in history)),
               "kept_by_rung": dict(Counter(h["rung"] for h in history if not h["no_signal"])),
               f"train_{key}_first10_steps": sum(head) / len(head),
               f"train_{key}_last10_steps": sum(tail) / len(tail),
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
    p.add_argument("--resume", action="store_true",
                   help="go on from the run directory's checkpoint.pt (grpo.checkpoint_every); "
                        "--max-steps may lengthen the run, nothing else may change")
    train(p.parse_args())


if __name__ == "__main__":
    main()
