"""LoRA on the routed experts, applied to activations instead of weights.

PEFT adapts a bare parameter (`target_parameters`) by rebuilding the whole
parameter, W + s * A @ B, each time its module is called. For the looped model
that is a stack of 128 experts per layer call, 48 calls per forward at 3
passes, for a batch that routes a few hundred tokens. Measured on the Modal GPU
(results/phase3.md): a GRPO step took 300 s and one sample's backward pass
10 GiB. In BF16 the sum is also rounded weight by weight to W's precision
(steps of about 0.4% of a weight), which loses part of a small update.

`install` keeps PEFT's modules and parameters, so adapters save and load as
before, and replaces the forward of each wrapped experts module with
x @ W + s * (x @ A) @ B, grouped by expert as the library's grouped_mm path
does. Nothing the size of an expert stack is built.
"""
import functools

import torch
from transformers.integrations import moe


def _linear(x, weight, offsets, lora):
    """Grouped x @ weight.T, plus the low-rank term. `lora` is (lhs, rhs, s) with
    the weight's update equal to s * lhs @ rhs: (experts, out, rank) and
    (experts, rank, in)."""
    out = moe._grouped_linear(x, weight, offsets)
    if lora is None:
        return out
    lhs, rhs, scaling = lora
    # PEFT's factors are permuted views, which the grouped kernel refuses. They
    # are small (experts x rank x width), so copy them into the layout it takes.
    down = rhs.transpose(-2, -1).contiguous()  # (experts, in, rank)
    up = lhs.transpose(-2, -1).contiguous()  # (experts, rank, out)
    return out + scaling * moe._grouped_mm(moe._grouped_mm(x, down, offsets), up, offsets)


def experts_forward(experts, loras: dict, hidden_states, top_k_index, top_k_weights):
    """The library's grouped_mm experts forward (transformers.integrations.moe),
    without its bias, post-norm and expert-parallel branches, which this model
    does not use, and with the low-rank terms in `loras` added."""
    num_tokens, hidden_dim = hidden_states.shape
    num_top_k = top_k_index.size(-1)
    expert_ids, perm = torch.sort(top_k_index.reshape(-1))
    x = hidden_states[perm // num_top_k]
    # histc takes floats on cpu and mps and ints on cuda, as in the library
    ids = expert_ids.float() if hidden_states.device.type in ("cpu", "mps") else expert_ids.int()
    counts = torch.histc(ids, bins=experts.num_experts, min=0, max=experts.num_experts - 1)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)

    out = _linear(x, experts.gate_up_proj, offsets, loras.get("gate_up_proj"))
    out = experts._apply_gate(out)
    out = _linear(out, experts.down_proj, offsets, loras.get("down_proj"))
    out = moe._unsort(out, perm)
    out = moe._weighted_sum(out.view(num_tokens, num_top_k, hidden_dim),
                            top_k_weights.reshape(num_tokens, num_top_k))
    return out.to(hidden_states.dtype)


def _supported(experts) -> bool:
    return (getattr(experts, "has_gate", False) and not experts.has_bias
            and not experts.has_post_expert_norm and not experts.is_transposed
            and not experts._is_expert_parallel
            and hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"))


def _forward(wrappers: dict, experts, peft_forward, hidden_states, top_k_index, top_k_weights):
    loras = {}
    for name, w in wrappers.items():
        active = [a for a in w.active_adapters if a in w.lora_A]
        # Anything but one plain active adapter is PEFT's business: adapters
        # switched off (the base model's answers), merged, or stacked.
        if w.disable_adapters or w.merged or len(active) != 1 or w.lora_bias[active[0]]:
            return peft_forward(hidden_states, top_k_index, top_k_weights)
        loras[name] = w.get_delta_factors(active[0])
    return experts_forward(experts, loras, hidden_states, top_k_index, top_k_weights)


def install(model) -> int:
    """Switch every LoRA-wrapped experts module in `model` to the activation
    path. Returns how many were switched; 0 if the model has no expert LoRA."""
    from peft.tuners.lora.layer import ParamWrapper

    found = [m for m in model.modules() if isinstance(m, ParamWrapper)]
    nested = {id(m.base_layer) for m in found}
    switched = 0
    for outer in found:
        if id(outer) in nested or isinstance(outer.forward, functools.partial):
            continue
        wrappers, experts = {}, outer
        while isinstance(experts, ParamWrapper):
            wrappers[experts.parameter_name] = experts
            experts = experts.base_layer
        if not _supported(experts) or not set(wrappers) <= {"gate_up_proj", "down_proj"}:
            continue
        outer.forward = functools.partial(_forward, wrappers, experts, outer.forward)
        switched += 1
    return switched
