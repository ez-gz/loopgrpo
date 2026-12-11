"""Time and peak memory of one attention layer at the model's real size: the
library's eager attention against loopgrpo.flex_attn.

    python scripts/bench_flex_attn.py --lens 1907 2662 --batches 1 2 4 8 --out runs/bench_flex.csv

One layer, random weights, real dimensions from the pinned config (24 query
heads, 8 key-value heads, head dim 128, bias extent and window 1,024). Both
kinds of layer are measured: sliding (20 of the 24 layers) and full. For each
length and batch: forward only (generation's prefill) and forward plus
backward to the layer's input (training), median of 5 after warm-up, and the
peak memory above the layer's weights. A shape that runs out of memory is
recorded as such and the sweep goes on.

Needs a CUDA GPU. Half precision is bf16 where the GPU has it, else fp16.
"""
import argparse
import copy
import csv
import statistics
import sys
from pathlib import Path

import torch
from transformers import AutoConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopgrpo import flex_attn
from loopgrpo.flex_attn import M

REPO, REV = "thinkingmachines/TML-d24-varloop-research", "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"


def layer(sliding: bool, dtype):
    cfg = AutoConfig.from_pretrained(REPO, revision=REV).text_config
    cfg._attn_implementation = "eager"
    idx = cfg.local_layer_ids[0] if sliding else next(
        i for i in range(cfg.num_hidden_layers) if i not in cfg.local_layer_ids)
    torch.manual_seed(0)
    cls = M.Inkling2LoopSlidingAttention if sliding else M.Inkling2LoopFullAttention
    mod = cls(cfg, idx)
    for p in mod.parameters():  # the library leaves some parameters empty until loading
        p.data = 0.02 * torch.randn_like(p, dtype=torch.float32)
    return mod.to("cuda", dtype)


def mask(batch: int, n: int, window: int | None, dtype):
    d = torch.arange(n, device="cuda")[:, None] - torch.arange(n, device="cuda")[None, :]
    ok = (d >= 0) & (d < window) if window else d >= 0
    m = torch.zeros(n, n, device="cuda", dtype=dtype).masked_fill(~ok, torch.finfo(dtype).min)
    return m.expand(batch, 1, n, n), d


def run(mod, batch: int, n: int, backward: bool, dtype):
    h = torch.randn(batch, n, mod.config.hidden_size, device="cuda", dtype=dtype, requires_grad=backward)
    am, dist = mask(batch, n, mod.sliding_window, dtype)
    pos = torch.arange(n, device="cuda").expand(batch, -1)
    kw = {"attention_mask": am, "relative_distance": dist, "position_ids": pos}
    if isinstance(mod, M.Inkling2LoopFullAttention):
        kw |= {"key_hidden_states": h, "value_hidden_states": h}
    with torch.set_grad_enabled(backward):
        out, _ = mod(h, **kw)
        if backward:
            out.float().pow(2).mean().backward()


def measure(mod, batch, n, backward, dtype, reps=5):
    try:
        for _ in range(2):  # warm-up, and compilation for the flex layer
            run(mod, batch, n, backward, dtype)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(reps):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            run(mod, batch, n, backward, dtype)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return round(statistics.median(times), 2), round((torch.cuda.max_memory_allocated() - base) / 2**30, 3)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "oom", "oom"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lens", type=int, nargs="+", default=[1907, 2662])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--out", default="runs/bench_flex.csv")
    a = p.parse_args()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    rows = []
    for sliding in (True, False):
        eager = layer(sliding, dtype)
        flex = copy.deepcopy(eager)  # its own config too
        flex_attn.install(flex)
        flex_attn.MIN_FLEX_Q = 1
        for n in a.lens:
            for batch in a.batches:
                for backward in (False, True):
                    row = {"layer": "sliding" if sliding else "full", "len": n, "batch": batch,
                           "pass": "fwd+bwd" if backward else "fwd", "dtype": str(dtype).split(".")[-1],
                           "gpu": torch.cuda.get_device_name()}
                    for name, mod in (("eager", eager), ("flex", flex)):
                        row[f"{name}_ms"], row[f"{name}_gib"] = measure(mod, batch, n, backward, dtype)
                    rows.append(row)
                    print(row, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
