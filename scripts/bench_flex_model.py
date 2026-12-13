"""Before and after FlexAttention on the whole model: the real checkpoint with
the training LoRA, eager attention first, then loopgrpo.flex_attn, same
weights, same inputs.

    python scripts/bench_flex_model.py --passes 3 --lens 1907 2662 --out runs/flex_check/model.csv

Two workloads, at each prompt length (median and longest training prompt):

    prefill   no gradient, `--prefill-batch` rows: what generation does
              before its first token.
    train     forward and backward with gradient checkpointing, as the
              trainer runs it, for each `--train-batches` row count, with
              logits for the last 32 positions only (the completion).

Time is the median of 3 after warm-up (the flex warm-up includes
compilation); memory is the peak above the loaded model. A shape that runs
out of memory is recorded as "oom".

Before timing, one fixed batch checks that the two paths agree: largest logit
difference and the relative difference and cosine of the full LoRA gradient.
The same numbers between eager and eager with the batch shape changed (row 0
alone; two micro-batches of one row) give the BF16 noise floor to read them
against (results/phase3.md: the arithmetic depends on batch shape).
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import peft
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopgrpo import expert_lora, flex_attn
from loopgrpo import train_grpo as T

KEEP = 32  # completion positions with logits


def load(passes: int):
    cfg = T.load_config("configs/phase4_draft.yaml")
    model = T.load_model({**cfg["model"], "passes": passes}).to("cuda")
    model = peft.get_peft_model(model, T.lora_config(cfg["lora"]))
    expert_lora.install(model)
    g = torch.Generator().manual_seed(1)
    for name, p in model.named_parameters():  # B starts at zero: give the gradient check something to see
        if "lora_B" in name:
            p.data = (1e-3 * torch.randn(p.shape, generator=g)).to(p.device, p.dtype)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    return model


def ids(batch: int, n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, 100_000, (batch, n), generator=g).to("cuda")


def prefill(model, x):
    model.eval()
    with torch.no_grad():
        return model(input_ids=x, logits_to_keep=KEEP).logits


def train(model, x, zero: bool = True, scale: float = 1.0):
    model.train()
    if zero:
        model.zero_grad(set_to_none=True)
    logits = model(input_ids=x, logits_to_keep=KEEP).logits.float()
    (scale * logits.logsumexp(-1).mean()).backward()  # a stand-in loss over the completion positions


def grads(model) -> torch.Tensor:
    # float64: in float32 the cosine over this many elements read 1.003
    return torch.cat([p.grad.detach().double().flatten().cpu() for p in model.parameters()
                      if p.requires_grad and p.grad is not None])


def compare(a_logits, b_logits, a_grad, b_grad) -> dict:
    return {"max_logit_diff": float((a_logits.float() - b_logits.float()).abs().max()),
            "grad_rel_diff": float((a_grad - b_grad).norm() / a_grad.norm()),
            "grad_cosine": float(torch.nn.functional.cosine_similarity(a_grad, b_grad, dim=0))}


def timed(fn, reps=3, warm=2):
    try:
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return round(statistics.median(times), 3), round((torch.cuda.max_memory_allocated() - base) / 2**30, 2)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "oom", "oom"


def bench(model, impl: str, a) -> list[dict]:
    rows = []
    for n in a.lens:
        work = [("prefill", a.prefill_batch, prefill)] + [("train", b, train) for b in a.train_batches]
        for kind, batch, fn in work:
            x = ids(batch, n)
            secs, gib = timed(lambda fn=fn, x=x: fn(model, x))
            row = {"impl": impl, "passes": a.passes, "len": n, "work": kind, "batch": batch,
                   "seconds": secs, "peak_gib": gib, "gpu": torch.cuda.get_device_name()}
            rows.append(row)
            print(row, flush=True)
            model.zero_grad(set_to_none=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--lens", type=int, nargs="+", default=[1907, 2662])
    p.add_argument("--prefill-batch", type=int, default=8)
    p.add_argument("--train-batches", type=int, nargs="+", default=[2, 4])
    p.add_argument("--check-len", type=int, default=1907)
    p.add_argument("--out", default="runs/flex_check/model.csv")
    a = p.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = load(a.passes)
    print(f"loaded in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

    # Agreement on one batch of two rows. The floor: eager against eager with
    # the batch shape changed (row 0 alone; two micro-batches of one row).
    x = ids(2, a.check_len, seed=1)
    e_logits = prefill(model, x)
    train(model, x)
    e_grad = grads(model)
    alone = prefill(model, x[:1])
    train(model, x[:1], scale=0.5)
    train(model, x[1:], zero=False, scale=0.5)
    floor = compare(e_logits[:1], alone, e_grad, grads(model))
    rows = bench(model, "eager", a)

    flex_attn.install(model)
    f_logits = prefill(model, x)
    train(model, x)
    check = {"passes": a.passes, "len": a.check_len,
             "flex_vs_eager": compare(e_logits, f_logits, e_grad, grads(model)),
             "eager_batch_shape_floor": floor}
    print("check", json.dumps(check), flush=True)
    (out.parent / "model_check.json").write_text(json.dumps(check, indent=2) + "\n")
    del e_grad
    rows += bench(model, "flex", a)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
