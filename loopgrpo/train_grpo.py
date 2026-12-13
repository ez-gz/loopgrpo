"""GRPO training (Phases 2 to 4): TRL's GRPOTrainer on fresh generator items.

One config drives every phase. Only `model.id`, `model.device` and
`model.passes` may differ between the small-model proof and the looped model.

Two things here work around how TRL handles prompts:

- Prompts are rendered to strings that end in the open `Answer:` prefill. TRL's
  chat path always opens a new assistant turn, so it cannot continue a prefill.
- Completions are graded from their token ids. TRL's decoded text has special
  tokens stripped, and the tag that opens a thinking block is one of them.

    uv run --group train python -m loopgrpo.train_grpo --config configs/phase2_small.yaml
"""
import argparse
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import env, metrics, prompt, runcard, tracing
from .sweep import select_items

# Qwen-style thinking tag, for models whose tokenizer config names no blocks.
THINK_FALLBACK = "<think>"


def load_config(path) -> dict:
    """A YAML config. With `base: other.yaml` (a file beside it), that config
    with this one's top-level keys in place of its own."""
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("base", None)
    return load_config(Path(path).parent / base) | cfg if base else cfg


def apply_overrides(cfg: dict, sets: list[str]) -> None:
    """Apply `--set a.b=value` overrides in place. A value must keep the type
    of the one it replaces: YAML reads `5e-5` as a string, so numbers are
    parsed here."""
    for kv in sets:
        path, _, raw = kv.partition("=")
        *parents, leaf = path.split(".")
        node = cfg
        for k in parents:
            node = node.get(k) if isinstance(node, dict) else None
        if not isinstance(node, dict) or leaf not in node:
            raise SystemExit(f"--set {path}: no such config key")
        old, new = node[leaf], yaml.safe_load(raw)
        if isinstance(old, float) and not isinstance(new, bool):
            try:
                new = float(new)
            except (TypeError, ValueError):
                pass
        if old is not None and new is not None and type(old) is not type(new):
            raise SystemExit(f"--set {path}: {raw!r} is not a {type(old).__name__}")
        node[leaf] = new


def build_records(tasks: list[dict], seed_base: int, seed: int) -> list[dict]:
    """The training item stream: every task's items, shuffled once by `seed`.

    The trainer is told not to reshuffle, so the same seed gives the same
    stream and the same first batch.
    """
    records = [r for e in tasks for r in select_items(e, seed_base)]
    random.Random(seed).shuffle(records)
    return records


def heldout_records(cfg: dict, train: list[dict]) -> list[dict]:
    """Fresh items from other seeds. Small grids can repeat, so anything whose
    text is also a training item is dropped."""
    seen = {env.problem_key(r["item"]) for r in train}
    held = cfg["heldout"]
    tasks = [{**e, "n_items": held["n_items"]} for e in cfg["train"]["tasks"]]
    return [r for e in tasks for r in select_items(e, held["seed_base"])
            if env.problem_key(r["item"]) not in seen]


@dataclass(frozen=True)
class Markers:
    """Where the answer block ends, as strings and as single token ids."""
    cut: tuple[str, ...]
    cut_ids: tuple[int, ...]
    thinking_id: int | None


def find_markers(tok) -> Markers:
    # The checkpoint names its block tokens (`end_message`, `content_thinking`) in
    # tokenizer_config.json. Where the loaded tokenizer keeps those names has moved
    # between Transformers versions; 5.26 has them in special_tokens_map only.
    special = {}
    for source in (getattr(tok, "extra_special_tokens", None), tok.init_kwargs.get("extra_special_tokens"),
                   tok.init_kwargs.get("model_specific_special_tokens"),
                   getattr(tok, "special_tokens_map", None)):
        if isinstance(source, dict):
            special.update({k: str(v) for k, v in source.items() if v})
    vocab = tok.get_vocab()
    thinking = special.get("content_thinking") or (
        THINK_FALLBACK if THINK_FALLBACK in vocab else None)
    cut = [t for t in (tok.eos_token, special.get("end_message"), thinking) if t]
    missing = [t for t in cut if t not in vocab]
    if missing:
        raise SystemExit(f"block markers are not single tokens: {missing}")
    return Markers(cut=tuple(cut), cut_ids=tuple(vocab[t] for t in cut),
                   thinking_id=vocab[thinking] if thinking else None)


def check_markers(tok, m: Markers, template_kwargs: dict) -> None:
    """The token the chat template writes after a finished answer must end the
    answer block. If it does not, generation runs on past the answer, the answer
    text keeps that token, nothing parses and every reward is 0, with no error."""
    probe = "71417"
    text = tok.apply_chat_template(
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": probe}],
        tokenize=False, **template_kwargs)
    after = text[text.rindex(probe) + len(probe):].lstrip()
    closer = next((t for t in tok.all_special_tokens if after.startswith(t)), None)
    if closer and closer not in m.cut:
        raise SystemExit(f"the chat template ends an answer with {closer}, which is not among the "
                         f"block markers {m.cut}: answers would not parse")


def render(tok, messages: list[dict], template_kwargs: dict) -> str:
    return tok.apply_chat_template(messages, tokenize=False, continue_final_message=True,
                                   **template_kwargs)


def check_prompt(tok, messages: list[dict], template_kwargs: dict) -> None:
    """The string we hand TRL must tokenize to exactly what the template gives
    (no doubled BOS), and must end inside the open prefill."""
    text = render(tok, messages, template_kwargs)
    direct = tok.apply_chat_template(messages, tokenize=True, continue_final_message=True,
                                     **template_kwargs)
    direct = direct["input_ids"] if hasattr(direct, "keys") else direct
    if list(tok(text)["input_ids"]) != list(direct):
        raise SystemExit("prompt string does not tokenize to the template's own ids")
    if not text.endswith(prompt.PREFILL):
        raise SystemExit("prompt does not end in the open prefill")


def to_rows(records: list[dict], tok, template_kwargs: dict) -> list[dict]:
    checked = set()
    rows = []
    for rec in records:
        msgs = env.build_messages(rec["item"], rec["shots"])
        if rec["entry"] not in checked:
            check_prompt(tok, msgs, template_kwargs)
            checked.add(rec["entry"])
        rows.append({"prompt": render(tok, msgs, template_kwargs),
                     "item": json.dumps(rec["item"]), "shots": json.dumps(rec["shots"]),
                     "item_id": rec["item"]["item_id"], "bank": rec["entry"],
                     "rung": rec["rung_key"]})
    return rows


def sample_row(tok, m: Markers, ids: list[int], row: dict) -> dict:
    """One completion, scored: the row shape `metrics.summarize` reads."""
    raw = tok.decode(ids, skip_special_tokens=False)
    text = env.answer_segment(raw, m.cut)
    s = metrics.score(text, json.loads(row["item"]), json.loads(row["shots"]))
    return {**s, "item_id": row["item_id"], "bank": row["bank"], "rung": row["rung"],
            "completion": raw, "answer_text": text, "n_tokens": len(ids),
            "thought": m.thinking_id is not None and m.thinking_id in ids}


def gold_first_lp(tok, row: dict, ids: list[int], step_logits, b: int) -> float | None:
    """Teacher-forced log-probability of the reference answer's first token with
    a non-space character (` answer` after the prefill), read off greedy
    decoding's own step logits: they are teacher-forced wherever greedy wrote the
    reference's tokens before it (on this tokenizer, a lone space). None when it
    did not, or when appending the answer changes the prompt's tokens.

    Greedy right/wrong flips on borderline items with bf16 batch shape; this is
    the continuous score beside it, at no cost (interp_pilot's first_lp)."""
    import torch
    p = tok(row["prompt"])["input_ids"]
    full = tok(row["prompt"] + " " + str(json.loads(row["item"])["answer"]))["input_ids"]
    if full[:len(p)] != p:
        return None
    gold = full[len(p):]
    j = next((j for j, t in enumerate(gold) if tok.decode([t]).strip()), None)
    if j is None or j >= len(step_logits) or ids[:j] != gold[:j]:
        return None
    return float(torch.log_softmax(step_logits[j][b].float(), -1)[gold[j]])


STEP_METRICS = ("no_signal", "thinking_after_answer", "shot_echo", "repetition", "clean")


class Reward:
    """TRL reward function: 1.0 for a correct answer block, else 0.0.

    Also traces every rollout to Weave and logs the per-step behaviour rates.
    `override` replaces the reward: a number hard-wires it (the zero-reward
    sanity check), and "coin" flips a coin on each completion's tokens, which
    gives a model that cannot answer a non-zero update to exercise.
    """
    __name__ = "correct"

    def __init__(self, tok, markers: Markers, passes: int | None,
                 override: float | str | None = None, run: str = "",
                 dump: Path | None = None):
        # A dense model makes one pass.
        self.tok, self.m, self.passes, self.override = tok, markers, passes or 1, override
        self.run, self.dump = run, dump
        self.history: list[dict] = []
        self.first_batch: str | None = None  # fingerprint of the first group sampled

    def __call__(self, prompts, completions, completion_ids, item, shots, item_id, bank, rung,
                 log_metric=None, **_):
        if self.first_batch is None:
            blob = json.dumps([[item_id[i], list(map(int, ids))]
                               for i, ids in enumerate(completion_ids)])
            self.first_batch = hashlib.sha256(blob.encode()).hexdigest()[:16]
        rows = []
        for i, ids in enumerate(completion_ids):
            row = {"item": item[i], "shots": shots[i], "item_id": item_id[i],
                   "bank": bank[i], "rung": rung[i]}
            r = sample_row(self.tok, self.m, list(ids), row)
            tracing.rollout(run=self.run, item_id=item_id[i], bank=bank[i], rung=rung[i], passes=self.passes,
                            prompt=prompts[i], completion=r["completion"],
                            answer_text=r["answer_text"], item=json.loads(item[i]))
            if self.override == "coin":
                r["reward"] = float(hashlib.sha256(bytes(str(list(map(int, ids))), "ascii")).digest()[0] & 1)
            elif self.override is not None:
                r["reward"] = self.override
            rows.append(r)
        if self.dump is not None:
            # Raw rows, under runs/ and never committed: without them a step
            # with no reward cannot be told from a scoring fault afterwards.
            with self.dump.open("a") as f:
                for i, r in enumerate(rows):
                    gold = json.loads(item[i]).get("answer")
                    f.write(json.dumps({"call": len(self.history), "gold": gold, **r}) + "\n")
        s = metrics.summarize(rows)
        s["no_signal"] = 1.0 - s["reward_mixed"]
        self.history.append(s)
        if log_metric:
            for k in STEP_METRICS:
                log_metric(k, s[k])
        return [r["reward"] for r in rows]


def _release(device_type: str) -> None:
    """Hand cached memory back. MPS keeps a buffer per batch shape; on an 8 GB
    CUDA card the cache a held-out pass leaves behind starves the next step."""
    import torch
    if device_type == "mps":
        torch.mps.empty_cache()
    elif device_type == "cuda":
        torch.cuda.empty_cache()


def _trim(ids: list[int], stop: tuple[int, ...]) -> list[int]:
    for i, t in enumerate(ids):
        if t in stop:
            return ids[: i + 1]
    return ids


def evaluate(model, tok, rows: list[dict], m: Markers, *, max_new_tokens: int,
             batch_size: int, kl_rows: int = 32,
             dump: Path | None = None) -> dict:
    """Greedy accuracy on held-out rows, overall and per task.

    `kl` is KL(trained || base) per generated token, averaged over the answer
    tokens up to and including the stop token, with the base read by switching
    the adapter off. TRL logs KL only when its
    coefficient is non-zero; this one is reported whatever the coefficient.
    """
    import torch

    was_training, side = model.training, tok.padding_side
    model.eval()
    tok.padding_side = "left"
    scored, kls = [], []
    # Longest first: similar lengths share a batch, so little padding, and the
    # largest allocation comes first.
    rows = sorted(rows, key=lambda r: -len(r["prompt"]))
    try:
        with torch.no_grad():
            for i in range(0, len(rows), batch_size):
                chunk = rows[i: i + batch_size]
                enc = tok([r["prompt"] for r in chunk], return_tensors="pt",
                          padding=True).to(model.device)
                gen = {"do_sample": False, "eos_token_id": list(m.cut_ids),
                           "pad_token_id": tok.pad_token_id, "output_logits": True,
                           "return_dict_in_generate": True}
                out = model.generate(**enc, max_new_tokens=max_new_tokens, **gen)
                new_ids = out.sequences[:, enc["input_ids"].shape[1]:].tolist()
                for b, (r, ids) in enumerate(zip(chunk, new_ids, strict=True)):
                    scored.append({**sample_row(tok, m, _trim(ids, m.cut_ids), r),
                                   "gold_first_lp": gold_first_lp(tok, r, ids, out.logits, b)})
                if i < kl_rows and hasattr(model, "disable_adapter"):
                    # Base logits on the trained model's own tokens: decode
                    # again with the adapter off and every token forced. Only
                    # per-step logits are kept; full-sequence logits (prompt
                    # length x vocabulary per row) do not fit in memory.
                    start, seqs = enc["input_ids"].shape[1], out.sequences

                    def force(b, ids, start=start, seqs=seqs):
                        return [int(seqs[b, ids.shape[0]])] if ids.shape[0] < seqs.shape[1] \
                            else [tok.pad_token_id]

                    with model.disable_adapter():
                        ref = model.generate(**enc, max_new_tokens=seqs.shape[1] - start,
                                             prefix_allowed_tokens_fn=force, **gen)
                    for t, (lt, lb) in enumerate(zip(out.logits, ref.logits, strict=True)):
                        new = torch.log_softmax(lt.float(), -1)
                        kl = (new.exp() * (new - torch.log_softmax(lb.float(), -1))).sum(-1)
                        kls += [kl[b].item() for b, ids in enumerate(new_ids)
                                if t < len(_trim(ids, m.cut_ids))]
                del out
                _release(model.device.type)
    finally:
        _release(model.device.type)
        tok.padding_side = side
        model.train(was_training)
    if dump is not None:  # raw rows: under runs/, never committed
        dump.parent.mkdir(parents=True, exist_ok=True)
        dump.write_text("".join(json.dumps(r) + "\n" for r in scored))
    by_bank = defaultdict(list)
    for r in scored:
        by_bank[r["bank"]].append(r)
    s = metrics.summarize(scored)
    res = {"reward": s["accuracy"], "n": len(scored),
           "thinking_after_answer": s["thinking_after_answer"], "shot_echo": s["shot_echo"],
           "clean": s["clean"], "kl": sum(kls) / len(kls) if kls else None}
    lps = [r["gold_first_lp"] for r in scored if r["gold_first_lp"] is not None]
    res["gold_first_lp"] = sum(lps) / len(lps) if lps else None
    res["gold_first_lp_n"] = len(lps)
    for b, rs in sorted(by_bank.items()):
        res[f"reward/{b}"] = metrics.summarize(rs)["accuracy"]
    return res


def set_passes(config, passes: int | None) -> None:
    """Set the looped model's pass count on its config, before the model is built.

    The count has to be set on the config object: passing
    `text_config={"loop_num_passes": n}` to `from_pretrained` is accepted and
    then ignored (Transformers 5.26), which leaves every run at the
    checkpoint's default of 3 passes with no error."""
    if passes is None:
        return
    text = config.get_text_config()
    if not hasattr(text, "loop_num_passes"):
        raise SystemExit(f"model.passes is {passes}, but {type(config).__name__} has no "
                         "loop_num_passes: set model.passes to null for a dense model")
    text.loop_num_passes = passes


def model_class(config):
    """`AutoModelForCausalLM` where it knows the config. The looped checkpoint
    is a multimodal class it does not map, so that one is taken by name."""
    import transformers
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    if config.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return transformers.AutoModelForCausalLM
    return getattr(transformers, config.architectures[0])


def dense_gib(config, dtype) -> float:
    """What a looped model takes once its routed experts are loaded dense: the
    experts, plus 4 GiB for everything else. 0 for a model without experts."""
    t = config.get_text_config()
    n = 3 * math.prod(getattr(t, k, 0) for k in ("num_hidden_layers", "n_routed_experts",
                                                  "hidden_size", "moe_intermediate_size"))
    return n * dtype.itemsize / 2**30 + 4 if n else 0.0


def device_gib(device: str | None) -> float:
    """Memory of the device the weights end up on: the GPU for cuda, else this machine's RAM."""
    import torch
    if device == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).total_memory / 2**30
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30


def load_model(mc: dict):
    """The model named by the config's `model` block, at its pass count."""
    import torch
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(mc["id"], revision=mc.get("revision"))
    set_passes(config, mc.get("passes"))
    dtype = getattr(torch, mc.get("dtype", "float32"))
    if mc.get("experts", "dense") == "packed":  # 4 GB held instead of 53: see packed_experts.py
        from . import packed_experts
        model = packed_experts.load(mc, config, model_class(config))
    else:
        # The checkpoint is 20 GB on disk and 53 GB loaded: refuse before the
        # download, not when a shared machine starts to swap.
        need, have = dense_gib(config, dtype), device_gib(mc.get("device"))
        if need > 0.7 * have:
            raise SystemExit(f"{mc['id']} takes about {need:.0f} GiB loaded dense and this device "
                             f"has {have:.0f} GiB: use a larger GPU, or model.experts=packed "
                             "(inference only)")
        model = model_class(config).from_pretrained(
            mc["id"], revision=mc.get("revision"), config=config, dtype=dtype)
    got = getattr(model.config.get_text_config(), "loop_num_passes", None)
    if mc.get("passes") is not None and got != mc["passes"]:
        raise SystemExit(f"model loaded at {got} passes, config asked for {mc['passes']}")
    attention = mc.get("attention", "eager")
    if attention == "flex":  # the fused kernel (flex_attn.py); results/flex_attn.md has the numbers
        from . import flex_attn
        flex_attn.install(model)
    elif attention != "eager":
        raise SystemExit(f"model.attention is eager or flex, not {attention!r}")
    return model


def lora_config(lc: dict):
    """`target_modules` is a list of names, "all-linear", or one regex matched
    against full module names. `target_parameters` names bare parameters (the
    looped model's expert tensors are not Linear layers)."""
    import peft

    extra = {"target_parameters": lc["target_parameters"]} if lc.get("target_parameters") else {}
    return peft.LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                           target_modules=lc["target_modules"], task_type="CAUSAL_LM", **extra)


def _grpo_args(cfg: dict, out: Path, track: bool) -> dict:
    """One optimizer step covers `prompts_per_step` prompts. Generation and the
    backward pass run in smaller pieces (`prompts_per_generation`,
    `micro_batch`) so memory does not scale with the step size."""
    g = cfg["grpo"]
    group, micro = g["num_generations"], g["micro_batch"]
    per_gen = g["prompts_per_generation"] * group
    per_step = g["prompts_per_step"] * group
    if per_gen % micro or per_step % per_gen:
        raise SystemExit("micro_batch must divide a generation, and a generation the step")
    if g.get("max_draws_per_step"):
        raise SystemExit("grpo.max_draws_per_step (dynamic sampling) is train_prompt's; set it to 0 here")
    return {
        "output_dir": str(out / "trainer"), "run_name": cfg["name"], "seed": cfg["seed"],
        "learning_rate": g["learning_rate"], "lr_scheduler_type": "constant",
        "max_steps": g["max_steps"], "per_device_train_batch_size": micro,
        "steps_per_generation": per_gen // micro, "gradient_accumulation_steps": per_step // micro,
        "num_generations": group, "max_completion_length": g["max_completion_length"],
        "temperature": g["temperature"], "top_p": 1.0, "top_k": 0, "beta": g["beta"],
        "loss_type": g["loss_type"], "scale_rewards": g["scale_rewards"],
        "gradient_checkpointing": g.get("gradient_checkpointing", False),
        "shuffle_dataset": False, "logging_steps": 1, "save_strategy": "no",
        "report_to": ["wandb"] if track else "none",
        "use_cpu": cfg["model"]["device"] == "cpu",
        # TRL turns bf16 autocast on by default; follow the weights' dtype instead.
        "bf16": cfg["model"].get("dtype") == "bfloat16"}


def train(args) -> None:
    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback

    cfg = load_config(args.config)
    if args.max_steps:
        cfg["grpo"]["max_steps"] = args.max_steps
    if args.device:
        cfg["model"]["device"] = args.device
    apply_overrides(cfg, args.set or [])
    if args.name:
        cfg["name"] = args.name
    track = not (args.no_track or args.zero_reward or args.coin_reward)
    name = cfg["name"] + ("_zero_reward" if args.zero_reward else "")
    override = 0.0 if args.zero_reward else "coin" if args.coin_reward else None
    out = Path(args.out) if args.out else Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)

    mc = cfg["model"]
    passes = mc.get("passes")
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = find_markers(tok)
    check_markers(tok, m, cfg.get("chat_template_kwargs") or {})  # before the load: it is free
    model = load_model(mc)
    model.generation_config.eos_token_id = list(m.cut_ids)

    tk = cfg.get("chat_template_kwargs") or {}
    train_recs = build_records(cfg["train"]["tasks"], cfg["train"]["seed_base"], cfg["seed"])
    rows = to_rows(train_recs, tok, tk)
    held_recs = heldout_records(cfg, train_recs)
    if args.heldout_limit:
        random.Random(cfg["seed"]).shuffle(held_recs)
        held_recs = held_recs[: args.heldout_limit]
    held = to_rows(held_recs, tok, tk)
    print(f"{len(rows)} training items, {len(held)} held-out; markers {m.cut}", flush=True)
    # Memory follows prompt length, and the banks differ threefold: say it up front.
    lens = sorted(len(tok(r["prompt"])["input_ids"]) for r in rows[:96])
    print(f"prompt tokens, first {len(lens)} training items: shortest {lens[0]}, "
          f"median {lens[len(lens) // 2]}, longest {lens[-1]}", flush=True)

    # Expert LoRA rebuilds each expert stack once per layer call under grouped_mm,
    # but once per routed expert under eager, which the library falls back to
    # silently: measured 8x slower at 32 experts (scripts/bench_expert_lora.py).
    impl = getattr(model.config.get_text_config(), "_experts_implementation", None)
    print(f"experts implementation: {impl}", flush=True)
    if impl == "eager" and cfg["lora"].get("target_parameters"):
        print("WARNING: expert LoRA on the eager experts path: expect a much slower step", flush=True)
    card = {**cfg, "model_commit": getattr(model.config, "_commit_hash", None),
            "experts_implementation": impl,
            "zero_reward": args.zero_reward, "coin_reward": args.coin_reward,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "trl": trl.__version__, "peft": peft.__version__}}
    runcard.write(out / "runcard.json", kind="grpo", passes=passes, seed=cfg["seed"],
                  config=card)

    if track:
        import os
        os.environ.setdefault("WANDB_PROJECT", cfg["tracking"]["wandb_project"])
        tracing.init(cfg["tracking"]["weave_project"])

    samples_path = out / "train_samples.jsonl"
    samples_path.write_text("")
    reward = Reward(tok, m, passes, override=override, run=name, dump=samples_path)
    ev = cfg["eval"]
    evals_path = out / "heldout.jsonl"
    evals_path.write_text("")

    class Heldout(TrainerCallback):
        last = -1

        def run(self, model, step):
            if step == self.last:
                return
            self.last = step
            res = {"step": step, **evaluate(model, tok, held, m, batch_size=ev["batch_size"],
                                            max_new_tokens=cfg["grpo"]["max_completion_length"],
                                            dump=out / "heldout_samples" / f"step{step}.jsonl")}
            with evals_path.open("a") as f:
                f.write(json.dumps(res) + "\n")
            print("heldout", json.dumps(res), flush=True)
            if track:
                import wandb
                if wandb.run:
                    wandb.log({f"heldout/{k}": v for k, v in res.items() if k != "step"}
                              | {"train/global_step": step})

        def on_train_begin(self, args, state, control, model=None, **kw):
            self.run(model, 0)

        def on_step_end(self, args, state, control, model=None, **kw):
            if state.global_step % ev["every_steps"] == 0:
                self.run(model, state.global_step)
                if ev.get("save_adapters") and state.global_step < state.max_steps:  # the last is adapter/
                    model.save_pretrained(str(out / "checkpoints" / f"step{state.global_step}"))

        def on_train_end(self, args, state, control, model=None, **kw):
            self.run(model, state.global_step)

    trainer = trl.GRPOTrainer(
        model=model, processing_class=tok, reward_funcs=[reward],
        args=trl.GRPOConfig(**_grpo_args(cfg, out, track)),
        train_dataset=Dataset.from_list(rows),
        peft_config=lora_config(cfg["lora"]),
        callbacks=[Heldout()])
    # PEFT rebuilds each expert stack on every layer call; see expert_lora.py.
    from . import expert_lora
    switched = expert_lora.install(trainer.model)
    print(f"expert LoRA on the activation path: {switched} modules", flush=True)
    if trainer.model.device.type != cfg["model"]["device"]:
        raise SystemExit(f"model is on {trainer.model.device.type}, config says "
                         f"{cfg['model']['device']}: pass --device")

    def trainable():
        return {n: p.detach().float().cpu().clone()
                for n, p in trainer.model.named_parameters() if p.requires_grad}

    before = trainable()
    trainer.train()
    after = trainable()
    change = max(float((after[n] - before[n]).abs().max()) for n in before)
    finite = all(bool(torch.isfinite(p).all()) for p in after.values())

    evals = [json.loads(line) for line in evals_path.read_text().splitlines()]
    hist = reward.history
    # The reward is called once per generation round, several times a step:
    # `first10` and `last10` are ten of those groups (little more than one step
    # at 8 prompts a step), the `_steps` fields ten whole steps.
    ten = 10 * max(1, len(hist) // max(1, trainer.state.global_step))
    summary = {"name": name, "steps": trainer.state.global_step,
               "max_weight_change": change, "weights_finite": finite,
               "no_signal_mean": sum(h["no_signal"] for h in hist) / len(hist),
               "train_reward_first10": sum(h["accuracy"] for h in hist[:10]) / len(hist[:10]),
               "train_reward_last10": sum(h["accuracy"] for h in hist[-10:]) / len(hist[-10:]),
               "train_reward_first10_steps": sum(h["accuracy"] for h in hist[:ten]) / len(hist[:ten]),
               "train_reward_last10_steps": sum(h["accuracy"] for h in hist[-ten:]) / len(hist[-ten:]),
               "first_batch": reward.first_batch, "expert_lora_modules": switched,
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
               if torch.cuda.is_available() else None,
               "heldout_first": evals[0], "heldout_last": evals[-1]}
    (out / "train_groups.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hist))
    if args.zero_reward:
        summary["passed"] = summary["no_signal_mean"] == 1.0 and change == 0.0
    else:
        trainer.model.save_pretrained(str(out / "adapter"))
    if args.coin_reward:
        summary["passed"] = change > 0.0 and finite
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--out", help="run directory (default runs/<name>)")
    p.add_argument("--max-steps", type=int, help="override grpo.max_steps")
    p.add_argument("--device", help="override model.device (mps, cuda, cpu)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override one config value by dotted path; repeatable")
    p.add_argument("--name", help="override the run name (and default run directory)")
    p.add_argument("--zero-reward", action="store_true",
                   help="sanity check: hard-wire the reward to 0; nothing may change")
    p.add_argument("--coin-reward", action="store_true",
                   help="smoke test: reward each completion by a coin flip on its tokens, so a "
                        "model that cannot answer still gets a non-zero update; not tracked")
    p.add_argument("--no-track", action="store_true", help="no W&B and no Weave")
    p.add_argument("--heldout-limit", type=int, help="held-out items to score, for a smoke run")
    train(p.parse_args())


if __name__ == "__main__":
    main()
