"""A saved train_grpo LoRA adapter on any model, packed experts included.

PEFT cannot load these adapters onto packed experts (`packed_experts.py`): its
expert LoRA wraps `experts.gate_up_proj` as a parameter, and a packed stack is
not one. This puts the same low-rank terms on by hand, on the activation path:

- attention (`self_attn.{q,k,v,o}_proj.linear`): a forward hook adds
  `scaling * B(A(x))`, in the adapter's float32, as PEFT's Linear does;
- experts (`mlp.experts` gate_up_proj and down_proj): the model's eager expert
  loop with each expert's low-rank term added, factors in the model's dtype, as
  `expert_lora`'s activation path (the one the adapters were trained on).

Nothing is merged into the weights: in bf16 a merged update this small rounds
away. `layers` and `parts` put only some of the adapter on, to ask which layers
carry what training changed. `attach` returns a function that takes it off, so
one loaded model can run the base model, several adapters and their parts.
"""
import functools
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import packed_experts

PARTS = ("attn", "experts")
_KEY = re.compile(r"^base_model\.model\.(?P<module>.*\.layers\.(?P<layer>\d+)\.(?P<kind>self_attn\.[qkvo]_proj\.linear"
                  r"|mlp\.experts(?:\.base_layer)*))\.lora_(?P<ab>[AB])\.weight$")


def read(adapter_dir: str) -> tuple[float, dict]:
    """The adapter's scaling and its factors: {(module, layer, kind): {"A": t, "B": t}}."""
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_rslora") or cfg.get("use_dora"):
        raise ValueError("only plain LoRA with one rank and alpha is supported")
    factors = {}
    with safe_open(str(Path(adapter_dir) / "adapter_model.safetensors"), "pt") as f:
        for key in f.keys():  # noqa: SIM118 (safe_open is not a dict)
            m = _KEY.match(key)
            if m is None:
                raise ValueError(f"unexpected adapter tensor {key}")
            factors.setdefault((m["module"], int(m["layer"]), m["kind"]), {})[m["ab"]] = f.get_tensor(key)
    return cfg["lora_alpha"] / cfg["r"], factors


def attach(model, adapter, layers=None, parts=PARTS):
    """Put `adapter` (a directory, or what `read` returned for one) on `model`,
    only on `layers` (all if None) and `parts` (attn, experts). Returns a
    function that takes it off."""
    if set(parts) - set(PARTS):
        raise ValueError(f"parts are {PARTS}")
    scaling, factors = read(adapter) if isinstance(adapter, (str, Path)) else adapter
    param = next(model.parameters())
    undo, experts_lora = [], {}
    for (module, layer, kind), ab in factors.items():
        if layers is not None and layer not in layers:
            continue
        target = model.get_submodule(re.sub(r"(\.base_layer)+$", "", module))
        if kind.startswith("self_attn"):
            if "attn" in parts:
                a, b = (ab[k].to(param.device, torch.float32) for k in "AB")
                undo.append(target.register_forward_hook(_attn_hook(a, b, scaling)).remove)
        elif "experts" in parts:
            experts_lora.setdefault(target, []).append(ab)
    for experts, abs_ in experts_lora.items():
        lora = {}
        for ab in abs_:  # which stack a pair belongs to: A's input width (hidden for gate_up, intermediate for down)
            name = "gate_up_proj" if ab["A"].shape[1] == experts.gate_up_proj[0].shape[1] else "down_proj"
            if name in lora:
                raise ValueError("two LoRA pairs map to the same expert stack")
            n, dtype = experts.num_experts, experts.gate_up_proj[0].dtype
            rank = ab["A"].shape[0] // n  # PEFT: A is (experts * rank, in), B is (out, rank * experts), rank first
            a = ab["A"].to(param.device, dtype).view(n, rank, -1)
            b = ab["B"].to(param.device, dtype).view(ab["B"].shape[0], rank, n).permute(2, 0, 1).contiguous()
            lora[name] = (a, b, scaling)
        experts.forward = functools.partial(_experts_forward, experts, lora)
        undo.append(functools.partial(delattr, experts, "forward"))

    def detach():
        for f in undo:
            f()
        undo.clear()
    return detach


def _attn_hook(a, b, scaling):
    def hook(module, args, out):
        x = args[0]
        return (out.float() + scaling * F.linear(F.linear(x.float(), a), b)).to(out.dtype)
    return hook


def _linear(x, weight, lora, e):
    out = F.linear(x, weight)
    if lora is None:
        return out
    a, b, scaling = lora
    return out + scaling * F.linear(F.linear(x, a[e]), b[e])


def _experts_forward(experts, lora: dict, hidden_states, top_k_index, top_k_weights):
    """The model's eager experts forward (modeling_inkling2_loop.Inkling2LoopExperts)
    with each routed expert's low-rank terms added."""
    final = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        mask = F.one_hot(top_k_index, num_classes=experts.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for e in hit:
        e = int(e[0])
        if e == experts.num_experts:
            continue
        pos, tok = torch.where(mask[e])
        h = _linear(hidden_states[tok], experts.gate_up_proj[e], lora.get("gate_up_proj"), e)
        h = _linear(experts._apply_gate(h), experts.down_proj[e], lora.get("down_proj"), e)
        final.index_add_(0, tok, (h * top_k_weights[tok, pos, None]).to(final.dtype))
    out = final.to(hidden_states.dtype)
    if isinstance(experts.gate_up_proj, packed_experts.PackedStack):
        packed_experts.trim(hidden_states.device)
    return out
