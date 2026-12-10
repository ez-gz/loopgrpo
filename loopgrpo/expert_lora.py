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
x @ W + s * (x @ A) @ B for each row's own expert. Nothing the size of an
expert stack is built.

The library has two experts forwards and switches between them: grouped_mm, and
on a GPU batched_mm for the single-token steps of `generate`. They round
differently, so this follows whichever the model's config names at the time of
the call. A fresh adapter (B = 0) then gives the base model bit for bit
(scripts/zero_init_check.py).
"""
import functools

import torch
from transformers.integrations import moe


def _factors(lora, dtype):
    """PEFT's (A, B, s, experts, rank) as per-expert factors: A as (experts,
    rank, in), B as (experts, out, rank). PEFT stores A as (experts * rank, in),
    one block of rows per expert, and B as (out, rank * experts), rank first."""
    a, b, scaling, experts, rank = lora
    return (a.to(dtype).view(experts, rank, -1), b.to(dtype).view(-1, rank, experts).permute(2, 0, 1),
            scaling)


def grouped_forward(experts, loras: dict, hidden_states, top_k_index, top_k_weights):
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

    def linear(x, weight, lora):
        out = moe._grouped_linear(x, weight, offsets)
        if lora is None:
            return out
        a, b, scaling = _factors(lora, weight.dtype)
        # PEFT's factors are permuted views, which the grouped kernel refuses;
        # they are small, so copy them into the (experts, in, out) layout it takes
        down, up = a.transpose(1, 2).contiguous(), b.transpose(1, 2).contiguous()
        return out + scaling * moe._grouped_mm(moe._grouped_mm(x, down, offsets), up, offsets)

    out = linear(x, experts.gate_up_proj, loras.get("gate_up_proj"))
    out = experts._apply_gate(out)
    out = linear(out, experts.down_proj, loras.get("down_proj"))
    out = moe._unsort(out, perm)
    out = moe._weighted_sum(out.view(num_tokens, num_top_k, hidden_dim),
                            top_k_weights.reshape(num_tokens, num_top_k))
    return out.to(hidden_states.dtype)


def batched_forward(experts, loras: dict, hidden_states, top_k_index, top_k_weights):
    """The library's batched_mm experts forward, cut down in the same way: each
    routed row gets its own expert's weights, and its own low-rank factors."""
    num_tokens, hidden_dim = hidden_states.shape
    num_top_k = top_k_index.size(-1)
    x = hidden_states.repeat_interleave(num_top_k, dim=0)
    expert_ids = top_k_index.reshape(-1)

    def linear(x, weight, lora):
        out = moe._batched_linear(x, weight[expert_ids])
        if lora is None:
            return out
        a, b, scaling = _factors(lora, weight.dtype)
        mid = torch.bmm(a[expert_ids], x.to(weight.dtype).unsqueeze(-1))
        return out + scaling * torch.bmm(b[expert_ids], mid).squeeze(-1)

    out = linear(x, experts.gate_up_proj, loras.get("gate_up_proj"))
    out = experts._apply_gate(out)
    out = linear(out, experts.down_proj, loras.get("down_proj"))
    out = moe._weighted_sum(out.view(num_tokens, num_top_k, hidden_dim),
                            top_k_weights.reshape(num_tokens, num_top_k))
    return out.to(hidden_states.dtype)


FORWARDS = {"grouped_mm": grouped_forward, "batched_mm": batched_forward}


def _supported(experts) -> bool:
    return (getattr(experts, "has_gate", False) and not experts.has_bias
            and not experts.has_post_expert_norm and not experts.is_transposed
            and not experts._is_expert_parallel
            and hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"))


def _forward(wrappers: dict, experts, peft_forward, hidden_states, top_k_index, top_k_weights):
    # read at every call: `generate` switches the implementation while decoding
    forward = FORWARDS.get(experts.config._experts_implementation)
    loras = {}
    for name, w in wrappers.items():
        active = [a for a in w.active_adapters if a in w.lora_A]
        # Anything but one plain active adapter is PEFT's business: adapters
        # switched off (the base model's answers), merged, or stacked. So is an
        # implementation not copied here (eager).
        if forward is None or w.disable_adapters or w.merged or len(active) != 1 or w.lora_bias[active[0]]:
            return peft_forward(hidden_states, top_k_index, top_k_weights)
        a = active[0]
        loras[name] = (w.lora_A[a].weight, w.lora_B[a].weight, w.scaling[a], w.num_experts, w.r[a])
    return forward(experts, loras, hidden_states, top_k_index, top_k_weights)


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
