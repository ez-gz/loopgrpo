"""The activation path for expert LoRA gives what PEFT's merged-weight path gives."""
import peft
import pytest
import torch
import transformers
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from loopgrpo import expert_lora

TARGETS = ["experts.gate_up_proj", "experts.down_proj"]


def tiny(targets=TARGETS, dtype=torch.float32, rank=4):
    cfg = Inkling2LoopTextConfig(
        hidden_size=64, num_attention_heads=4, swa_num_attention_heads=4, num_key_value_heads=1,
        swa_num_key_value_heads=1, head_dim=16, swa_head_dim=16, moe_intermediate_size=32,
        n_routed_experts=8, num_experts_per_tok=2, dtype="float32")
    torch.manual_seed(0)
    model = transformers.Inkling2LoopForCausalLM(cfg)
    for mod in model.modules():  # only the experts: the router and norms stay in float32
        if type(mod).__name__ == "Inkling2LoopExperts":
            mod.to(dtype)
    model = peft.get_peft_model(model, peft.LoraConfig(
        r=rank, lora_alpha=2 * rank, target_modules=[], target_parameters=targets))
    g = torch.Generator().manual_seed(1)
    for name, p in model.named_parameters():
        if "lora_B" in name:  # B starts at zero, which would make the two paths trivially equal
            p.data = (0.05 * torch.randn(p.shape, generator=g)).to(p.dtype)
    return model


def run(model, ids):
    model.zero_grad()
    logits = model(input_ids=ids).logits.float()
    logits.pow(2).mean().backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    return logits.detach(), grads


@pytest.mark.parametrize("how", ["dense", "grouped"])
@pytest.mark.parametrize("targets", [TARGETS, TARGETS[:1], TARGETS[1:]])
def test_logits_and_gradients_match_the_merged_weight_path(targets, how):
    model, ids = tiny(targets), torch.arange(2, 26).reshape(2, 12)
    want, want_grads = run(model, ids)
    with model.disable_adapter():
        base = model(input_ids=ids).logits.float().detach()
    assert (want - base).abs().max() > 1e-3  # the adapter does something

    layers = model.base_model.model.config.num_hidden_layers
    assert expert_lora.install(model, "grouped" if how == "dense" else "dense") == layers
    assert expert_lora.install(model, how) == layers  # a second call switches formulation
    got, got_grads = run(model, ids)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-4)
    assert got_grads.keys() == want_grads.keys() and len(got_grads) == 2 * len(targets) * layers
    for name, g in want_grads.items():
        assert g.abs().max() > 0, name
        assert torch.allclose(got_grads[name], g, atol=1e-6, rtol=1e-3), name


def test_adapters_switched_off_give_the_base_model():
    model, ids = tiny(), torch.arange(2, 14).reshape(1, 12)
    with model.disable_adapter():
        base = model(input_ids=ids).logits.detach()
    expert_lora.install(model)
    with model.disable_adapter():
        assert torch.equal(model(input_ids=ids).logits, base)
    assert not torch.equal(model(input_ids=ids).logits, base)


def test_a_model_without_expert_lora_is_left_alone():
    cfg = Inkling2LoopTextConfig(
        hidden_size=64, num_attention_heads=4, swa_num_attention_heads=4, num_key_value_heads=1,
        swa_num_key_value_heads=1, head_dim=16, swa_head_dim=16, moe_intermediate_size=32,
        n_routed_experts=8, num_experts_per_tok=2, dtype="float32")
    assert expert_lora.install(transformers.Inkling2LoopForCausalLM(cfg)) == 0

