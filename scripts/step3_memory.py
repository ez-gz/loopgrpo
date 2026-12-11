"""Where the prompt-once step's GPU memory goes, stage by stage, on one prompt.

    python scripts/step3_memory.py --config configs/step3_recheck.yaml --passes 1 3

The step 3 probe (results/step3.md) ran out of memory in the prompt's backward
pass at 3 and 5 passes, holding about 0.8 GiB per layer call above the
weights with or without checkpointing. The tiny CPU model does not reproduce
that (checkpointing drops 90% of the saved bytes there), so this measures the
real model on the GPU. For each pass count, checkpointing off and on:

- allocated GiB after each layer call of the prompt's forward pass;
- bytes autograd saved outside the checkpointed layers, prompt and completions;
- allocated GiB after the completions, after their backward, and the peak
  while the prompt's backward recomputes each layer.

Completions are fixed random tokens, so nothing is sampled.
"""
import argparse
import json
from collections import Counter

import peft
import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from loopgrpo import expert_lora
from loopgrpo import prompt_step as S
from loopgrpo import train_grpo as T


def gib(x: int) -> float:
    return round(x / 2**30, 2)


CUDA = torch.cuda.is_available()
alloc = torch.cuda.memory_allocated if CUDA else (lambda: 0)  # a CPU dry run checks the plumbing only
peak = torch.cuda.max_memory_allocated if CUDA else (lambda: 0)
reset = torch.cuda.reset_peak_memory_stats if CUDA else (lambda: None)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--passes", type=int, nargs="+", default=[1, 3])
    p.add_argument("--completions", type=int, default=8)
    p.add_argument("--completion-len", type=int, default=32)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()

    cfg = T.load_config(args.config)
    T.apply_overrides(cfg, args.set)
    mc, tk = cfg["model"], cfg.get("chat_template_kwargs") or {}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    base = T.load_model(mc).to(mc["device"])
    model = peft.get_peft_model(base, T.lora_config(cfg["lora"]))
    expert_lora.install(model)
    model.train()
    text = model.config.get_text_config()
    print("experts", getattr(text, "_experts_implementation", None), "attention",
          getattr(text, "_attn_implementation", None), flush=True)
    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    row = T.to_rows(T.build_records(cfg["train"]["tasks"], cfg["train"]["seed_base"], cfg["seed"])[:1], tok, tk)[0]
    dev = torch.device(mc["device"])
    prompt = tok(row["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 100000, (args.completions, args.completion_len), generator=g).to(dev)
    mask = torch.ones_like(ids, dtype=torch.float32)
    weights = torch.linspace(-1, 1, args.completions, device=dev)
    print("prompt tokens", prompt.shape[1], "weights GiB", gib(alloc()), flush=True)

    stage = ["idle"]
    trace = []
    saved = Counter()
    shapes = Counter()

    def pack(t):
        n = t.numel() * t.element_size()
        saved[stage[0]] += n
        shapes[(stage[0], tuple(t.shape), str(t.dtype))] += n
        return t

    def after_layer(m, a, k, out):
        trace.append((stage[0], alloc()))

    calls = [0]

    def model_pre(m, a, k):
        calls[0] += 1
        stage[0] = "prompt" if calls[0] == 1 else "completions"

    hooks = [L.register_forward_hook(after_layer, with_kwargs=True) for L in layers]
    hooks.append(model.get_base_model().register_forward_pre_hook(model_pre, with_kwargs=True))
    for L in layers:  # submodule hooks fire again when the checkpoint recomputes the layer
        sub = next(iter(L.children()))
        hooks.append(sub.register_forward_pre_hook(
            lambda m, a: trace.append((stage[0] + "_recompute", alloc()))
            if stage[0] == "send_back" else None))
    send = S._Leaves.send_back

    def send_back(self):
        stage[0] = "send_back"
        reset()
        trace.append(("before_send_back", alloc()))
        send(self)

    S._Leaves.send_back = send_back

    results = []
    for passes in args.passes:
        text.loop_num_passes = passes
        for ckpt in (True, False):  # off last: at 3 passes it is expected to run out
            if ckpt:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                model.gradient_checkpointing_disable()
            model.zero_grad(set_to_none=True)
            if CUDA:
                torch.cuda.empty_cache()
            trace.clear(); saved.clear(); shapes.clear(); calls[0] = 0
            start = alloc()
            reset()
            res = {"passes": passes, "checkpointing": ckpt, "start_gib": gib(start)}
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CUDA), \
                        torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                    S.backward(model, prompt, ids, lambda lp: S.loss(lp, mask, weights, 1))
                res["send_back_peak_gib"] = gib(peak() - start)
            except torch.OutOfMemoryError as e:
                res["oom"] = str(e)[:160]
            prompt_after = [m for s, m in trace if s == "prompt"]
            comp_after = [m for s, m in trace if s == "completions"]
            res["prompt_layer_calls"] = len(prompt_after)
            res["after_prompt_gib"] = gib(prompt_after[-1] - start) if prompt_after else None
            res["per_prompt_layer_call_gib"] = (gib((prompt_after[-1] - prompt_after[0]) / max(1, len(prompt_after) - 1))
                                                if len(prompt_after) > 1 else None)
            res["after_completions_gib"] = gib(comp_after[-1] - start) if comp_after else None
            res["before_send_back_gib"] = next((gib(m - start) for s, m in trace if s == "before_send_back"), None)
            rec = [m for s, m in trace if s == "send_back_recompute"]
            res["recomputes"] = len(rec)
            res["recompute_alloc_gib"] = [gib(m - start) for m in rec[:: max(1, len(rec) // 8)]]
            res["saved_gib"] = {k: gib(v) for k, v in saved.items()}
            res["largest_saved"] = [(s, list(shape), dt, gib(n)) for (s, shape, dt), n in shapes.most_common(8)]
            results.append(res)
            print("memory", json.dumps(res), flush=True)
            model.zero_grad(set_to_none=True)
    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
