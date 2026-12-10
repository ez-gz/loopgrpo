"""Does a fresh adapter leave the model bit for bit unchanged? (Gate 3)

    python scripts/zero_init_check.py --config configs/phase4_draft.yaml

Loads the model of a training config, adds its LoRA (B = 0), and compares the
adapter switched on with the adapter switched off: greedy decoding of a padded
batch as the trainer's held-out check does it, and one plain forward with every
MoE block's output recorded. Run once on PEFT's path for expert LoRA and once on
the activation path (loopgrpo/expert_lora.py). Prints one JSON line per path.
"""
import argparse
import json

import torch

from loopgrpo import expert_lora
from loopgrpo import train_grpo as T


def decode(model, enc, tok, new: int):
    out = model.generate(**enc, max_new_tokens=new, do_sample=False, pad_token_id=tok.pad_token_id,
                         output_logits=True, return_dict_in_generate=True)
    return torch.stack(out.logits).float().cpu()


def blocks(model, enc) -> list[dict]:
    """Every MoE block call of one forward: its output, and what went in."""
    seen, hooks = [], []

    def hook(mod, args, out):
        x = args[0]
        seen.append({"out": out.float().cpu(), "in_dtype": str(x.dtype), "in_shape": list(x.shape),
                     "in_finite": bool(torch.isfinite(x).all()), "out_finite": bool(torch.isfinite(out).all())})

    for mod in model.modules():
        if type(mod).__name__ == "Inkling2LoopSparseMoeBlock":
            hooks.append(mod.register_forward_hook(hook))
    logits = model(**enc).logits[:, -1].float().cpu()
    for h in hooks:
        h.remove()
    return seen, logits


def compare(model, enc, tok, new: int) -> dict:
    with torch.no_grad():
        on, (on_blocks, on_last) = decode(model, enc, tok, new), blocks(model, enc)
        on_again = decode(model, enc, tok, new)
        with model.disable_adapter():
            off, (off_blocks, off_last) = decode(model, enc, tok, new), blocks(model, enc)
    diffs = [float((a["out"] - b["out"]).abs().nan_to_num(nan=float("inf")).max())
             for a, b in zip(on_blocks, off_blocks, strict=True)]
    first = next((i for i, d in enumerate(diffs) if d > 0), None)
    p = torch.log_softmax(on, -1)
    kl = (p.exp() * (p - torch.log_softmax(off, -1))).sum(-1)
    res = {"decode_equal": torch.equal(on, off), "decode_repeats": torch.equal(on, on_again),
           "decode_max_diff": float((on - off).abs().max()), "decode_kl_mean": float(kl.mean()),
           "forward_equal": torch.equal(on_last, off_last),
           "forward_max_diff": float((on_last - off_last).abs().max()),
           "moe_calls": len(diffs), "moe_calls_differing": sum(d > 0 for d in diffs),
           "first_differing_call": first, "inputs_finite": all(b["in_finite"] for b in on_blocks),
           "outputs_finite": all(b["out_finite"] for b in on_blocks)}
    if first is not None:
        res["first"] = {"max_diff": diffs[first], **{k: on_blocks[first][k] for k in ("in_dtype", "in_shape")}}
    return res


def main() -> None:
    import peft
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append")
    ap.add_argument("--new-tokens", type=int, default=8)
    args = ap.parse_args()
    cfg = T.load_config(args.config)
    T.apply_overrides(cfg, args.set or [])
    mc = cfg["model"]
    tok = AutoTokenizer.from_pretrained(mc["id"], revision=mc.get("revision"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = T.load_model(mc).to(mc["device"]).eval()
    model = peft.get_peft_model(model, T.lora_config(cfg["lora"])).eval()
    b_max = max(float(p.abs().max()) for n, p in model.named_parameters() if "lora_B" in n)
    texts = [" ".join(str(i * k % 97) for i in range(n)) for k, n in ((3, 400), (5, 250), (7, 120), (11, 40))]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    base = {"passes": mc.get("passes"), "lora_B_abs_max": b_max, "batch": list(enc["input_ids"].shape)}
    print(json.dumps({"path": "peft", **base, **compare(model, enc, tok, args.new_tokens)}), flush=True)
    switched = expert_lora.install(model)
    print(json.dumps({"path": "activations", "switched": switched, **base,
                      **compare(model, enc, tok, args.new_tokens)}), flush=True)


if __name__ == "__main__":
    main()
