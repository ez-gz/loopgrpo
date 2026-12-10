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


def batched_gib(text, tokens: int, dtype) -> float:
    """batched_mm copies one expert's weights for every routed row: right for the
    few rows of a decoding step, tens of GiB for a long input. A run at 2,000
    tokens on a 32 GB laptop took it deep into swap (2026-12-09)."""
    per_row = 3 * text.moe_intermediate_size * text.hidden_size * torch.finfo(dtype).bits // 8
    return tokens * text.num_experts_per_tok * per_row / 2**30


def run(mode: str, args) -> dict:
    dtype = getattr(torch, args.dtype)
    model, text = block(args.experts, args.impl, dtype, args.device)
    if args.impl == "batched_mm" and batched_gib(text, args.tokens, dtype) > 4:
        raise SystemExit(f"batched_mm at {args.tokens} tokens copies "
                         f"{batched_gib(text, args.tokens, dtype):.0f} GiB of expert weights: use fewer tokens")
    model = add_lora(model, mode, args.rank)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    base = model if mode == "none" else model.base_model.model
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


def path_check(args) -> None:
    """The same block, the same inputs, on each path, under each of the library's
    two experts forwards. With a fresh adapter (B = 0) both paths must give the
    block without LoRA bit for bit; with B set they must agree up to rounding.
    One JSON line per input size: a decoding step routes a handful of rows, a
    training forward thousands."""
    dtype, outs = getattr(torch, args.dtype), {}

    def gap(a, b):
        return float((a - b).abs().nan_to_num(nan=float("inf")).max())

    # batched_mm only at the sizes of a decoding step: see batched_gib
    for impl, sizes in (("grouped_mm", (4, 16, 64, 512, 2000)), ("batched_mm", (4, 16, 64))):
        for mode in ("none", "peft", "lowrank"):
            model, text = block(args.experts, impl, dtype, args.device)
            model = add_lora(model, mode, args.rank)
            mlp = (model if mode == "none" else model.base_model.model)["mlp"]
            g = torch.Generator().manual_seed(1)
            for b_set in (False, True) if mode != "none" else (False,):
                if b_set:
                    for name, p in model.named_parameters():
                        if "lora_B" in name:
                            p.data = (0.01 * torch.randn(p.shape, generator=g)).to(p.device, p.dtype)
                for n in sizes:
                    x = torch.randn(1, n, text.hidden_size, generator=torch.Generator().manual_seed(n))
                    with torch.no_grad():
                        outs[mode, n, b_set] = mlp(x.to(args.device, dtype)).float().cpu()
            del model, mlp
            if args.device == "cuda":
                torch.cuda.empty_cache()
        for n in sizes:
            base = outs["none", n, False]
            print(json.dumps({
                "check": "paths", "impl": impl, "tokens": n, "device": args.device, "dtype": args.dtype,
                "fresh_peft_equals_no_lora": torch.equal(outs["peft", n, False], base),
                "fresh_lowrank_equals_no_lora": torch.equal(outs["lowrank", n, False], base),
                "set_lowrank_vs_peft": gap(outs["lowrank", n, True], outs["peft", n, True]),
                "set_effect": gap(outs["lowrank", n, True], base),
                "output_abs_mean": float(base.abs().mean())}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--tokens", default="512", help="one size, or several separated by commas")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--impl", default="grouped_mm", choices=["grouped_mm", "batched_mm", "eager"])
    ap.add_argument("--modes", default="none,peft,lowrank")
    ap.add_argument("--path-check", action="store_true")
    args = ap.parse_args()
    if args.path_check:
        path_check(args)
        return
    for tokens in map(int, str(args.tokens).split(",")):
        args.tokens = tokens
        for mode in args.modes.split(","):
            print(json.dumps(run(mode, args)), flush=True)
            if args.device == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
