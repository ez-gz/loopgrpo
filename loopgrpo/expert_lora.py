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
"""
import functools

import torch
from transformers.integrations import moe


def _low_rank(x, expert_ids, offsets, lora, how: str):
    """s * (x @ A_e.T) @ B_e.T for each row's expert e. `lora` is PEFT's
    (A, B, s, experts, rank): A is (experts * rank, in) with one block of rows per
    expert; B is (out, rank * experts), its columns ordered rank first.

    `dense` runs every row through every expert's A and keeps its own block:
    two plain matmuls of width experts * rank. `grouped` uses the grouped kernel:
    far fewer operations when a call routes many rows. results/phase3.md has the
    timings and the checks of each on the GPU.
    """
    a, b, scaling, experts, rank = lora
    a, b = a.to(x.dtype), b.to(x.dtype)
    if how == "grouped":
        down = a.view(experts, rank, -1).transpose(1, 2).contiguous()  # (experts, in, rank)
        up = b.view(-1, rank, experts).permute(2, 1, 0).contiguous()  # (experts, rank, out)
        return scaling * moe._grouped_mm(moe._grouped_mm(x, down, offsets), up, offsets)
    mid = torch.nn.functional.linear(x, a).view(-1, experts, rank)
    own = torch.nn.functional.one_hot(expert_ids.long(), experts).to(mid.dtype).unsqueeze(-1)
    mid = (mid * own).transpose(1, 2).reshape(-1, rank * experts)
    return scaling * torch.nn.functional.linear(mid, b)


def experts_forward(experts, loras: dict, hidden_states, top_k_index, top_k_weights, how: str = "dense"):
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
        return out + _low_rank(x.to(weight.dtype), expert_ids, offsets, lora, how)

    out = linear(x, experts.gate_up_proj, loras.get("gate_up_proj"))
    out = experts._apply_gate(out)
    out = linear(out, experts.down_proj, loras.get("down_proj"))
    out = moe._unsort(out, perm)
    out = moe._weighted_sum(out.view(num_tokens, num_top_k, hidden_dim),
                            top_k_weights.reshape(num_tokens, num_top_k))
    return out.to(hidden_states.dtype)


def _supported(experts) -> bool:
    return (getattr(experts, "has_gate", False) and not experts.has_bias
            and not experts.has_post_expert_norm and not experts.is_transposed
            and not experts._is_expert_parallel
            and hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"))


def _forward(wrappers: dict, experts, peft_forward, how, hidden_states, top_k_index, top_k_weights):
    loras = {}
    for name, w in wrappers.items():
        active = [a for a in w.active_adapters if a in w.lora_A]
        # Anything but one plain active adapter is PEFT's business: adapters
        # switched off (the base model's answers), merged, or stacked.
        if w.disable_adapters or w.merged or len(active) != 1 or w.lora_bias[active[0]]:
            return peft_forward(hidden_states, top_k_index, top_k_weights)
        a = active[0]
        loras[name] = (w.lora_A[a].weight, w.lora_B[a].weight, w.scaling[a], w.num_experts, w.r[a])
    return experts_forward(experts, loras, hidden_states, top_k_index, top_k_weights, how)


def install(model, how: str = "dense") -> int:
    """Switch every LoRA-wrapped experts module in `model` to the activation
    path, in the formulation `how` (see `_low_rank`). Returns how many were
    switched; 0 if the model has no expert LoRA."""
    from peft.tuners.lora.layer import ParamWrapper

    found = [m for m in model.modules() if isinstance(m, ParamWrapper)]
    nested = {id(m.base_layer) for m in found}
    switched = 0
    for outer in found:
        if id(outer) in nested:
            continue
        wrappers, experts = {}, outer
        while isinstance(experts, ParamWrapper):
            wrappers[experts.parameter_name] = experts
            experts = experts.base_layer
        if not _supported(experts) or not set(wrappers) <= {"gate_up_proj", "down_proj"}:
            continue
        # a second call switches formulation: keep PEFT's own forward to fall back on
        peft_forward = outer.forward.args[2] if isinstance(outer.forward, functools.partial) else outer.forward
        outer.forward = functools.partial(_forward, wrappers, experts, peft_forward, how)
        switched += 1
    return switched
