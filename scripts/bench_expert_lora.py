"""Time and size one MoE block of the looped model at its real dimensions, with
random weights, with and without PEFT LoRA on the routed experts.

    python scripts/bench_expert_lora.py --experts 128 --tokens 512 --device cuda --dtype bfloat16

One block is the unit of cost: a training step runs it once per layer per pass
(24, 48 and 72 times at 1, 3 and 5 passes), and again under gradient
checkpointing. `--impl` picks the experts implementation: the full model
defaults to grouped_mm, which reads each expert stack once per call; eager reads
it once per routed expert, and under LoRA rebuilds its gradient each time.
Prints one JSON line per mode. Needs no checkpoint.
"""
import argparse
import json
import resource
import sys
import time

import torch

REPO, REV = "thinkingmachines/TML-d24-varloop-research", "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"


def block(experts: int, impl: str, dtype, device):
    from transformers import AutoConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock

    text = AutoConfig.from_pretrained(REPO, revision=REV).get_text_config()
    text.n_routed_experts = experts
    text._experts_implementation = impl
    torch.manual_seed(0)
    moe = Inkling2LoopSparseMoeBlock(text)
    for p in moe.parameters():
        torch.nn.init.normal_(p, std=0.02)
    moe.experts.to(dtype)  # the router stays in float32, as in the full model
    return torch.nn.ModuleDict({"mlp": moe}).to(device), text


def add_lora(model, mode: str, rank: int):
    if mode in ("peft", "lowrank"):
        import peft
        cfg = peft.LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=[],
                              target_parameters=["experts.gate_up_proj", "experts.down_proj"])
        model = peft.get_peft_model(model, cfg)
        if mode == "lowrank":  # the same adapter, applied to activations
            from loopgrpo import expert_lora
            assert expert_lora.install(model) == 1
        return model
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def peak_gb(device) -> float:
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1e9 if sys.platform == "darwin" else 1e6)


def run(mode: str, args) -> dict:
    dtype = getattr(torch, args.dtype)
    model, text = block(args.experts, args.impl, dtype, args.device)
    model = add_lora(model, mode, args.rank)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    base = model.base_model.model if mode in ("peft", "lowrank") else model
    x = torch.randn(1, args.tokens, text.hidden_size, device=args.device, dtype=dtype)
    x.requires_grad_(True)  # stands in for the layers below, so backward reaches the block input
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    fwd, bwd = [], []
    for _ in range(args.reps + 1):
        sync(args.device)
        t0 = time.perf_counter()
        out = base["mlp"](x)
        loss = out.float().pow(2).mean()
        sync(args.device)
        t1 = time.perf_counter()
        loss.backward()
        sync(args.device)
        t2 = time.perf_counter()
        fwd.append(t1 - t0)
        bwd.append(t2 - t1)
        model.zero_grad(set_to_none=True)
        x.grad = None
    return {"mode": mode, "impl": args.impl, "experts": args.experts, "tokens": args.tokens, "rank": args.rank,
            "device": args.device, "dtype": args.dtype, "trainable_params": trainable,
            "forward_s": round(min(fwd[1:]), 4), "backward_s": round(min(bwd[1:]), 4),
            "peak_gb": round(peak_gb(args.device), 2)}


def zero_check(args) -> dict:
    """A fresh adapter (B = 0) must leave the block's output bit for bit as it
    was: PEFT's path, the activation path, and the block run twice."""
    dtype = getattr(torch, args.dtype)
    model, text = block(args.experts, args.impl, dtype, args.device)
    torch.manual_seed(1)
    x = torch.randn(1, args.tokens, text.hidden_size, device=args.device, dtype=dtype)
    with torch.no_grad():
        base, again = model["mlp"](x).float(), model["mlp"](x).float()
        model = add_lora(model, "peft", args.rank)
        mlp = model.base_model.model["mlp"]
        merged = mlp(x).float()
        from loopgrpo import expert_lora
        expert_lora.install(model)
        ours, ours_again = mlp(x).float(), mlp(x).float()
    diff = (ours - base).abs()
    return {"check": "zero_init", "tokens": args.tokens, "device": args.device, "dtype": args.dtype,
            "base_repeats": torch.equal(base, again), "peft_equals_base": torch.equal(merged, base),
            "lowrank_equals_base": torch.equal(ours, base), "lowrank_repeats": torch.equal(ours, ours_again),
            "lowrank_max_diff": float(diff.max()), "lowrank_share_differing": float((diff > 0).float().mean()),
            "base_abs_mean": float(base.abs().mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--impl", default="grouped_mm", choices=["grouped_mm", "batched_mm", "eager"])
    ap.add_argument("--modes", default="none,peft,lowrank")
    ap.add_argument("--zero-check", action="store_true")
    args = ap.parse_args()
    if args.zero_check:
        print(json.dumps(zero_check(args)), flush=True)
        return
    for mode in args.modes.split(","):
        print(json.dumps(run(mode, args)), flush=True)
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
