"""The activation path for expert LoRA gives what PEFT's merged-weight path gives."""
import peft
import pytest
import torch
import transformers
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from loopgrpo import expert_lora

TARGETS = ["experts.gate_up_proj", "experts.down_proj"]
IMPLS = ["grouped_mm", "batched_mm"]


def config():
    return Inkling2LoopTextConfig(
        hidden_size=64, num_attention_heads=4, swa_num_attention_heads=4, num_key_value_heads=1,
        swa_num_key_value_heads=1, head_dim=16, swa_head_dim=16, moe_intermediate_size=32,
        n_routed_experts=8, num_experts_per_tok=2, dtype="float32")


def tiny(impl: str, targets=TARGETS, fresh: bool = False):
    torch.manual_seed(0)
    model = transformers.Inkling2LoopForCausalLM(config())
    model.set_experts_implementation(impl)
    model = peft.get_peft_model(model, peft.LoraConfig(
        r=4, lora_alpha=8, target_modules=[], target_parameters=targets))
    g = torch.Generator().manual_seed(1)
    for name, p in model.named_parameters():
        if "lora_B" in name and not fresh:  # B starts at zero: the two paths would be trivially equal
            p.data = 0.05 * torch.randn(p.shape, generator=g)
    return model


def run(model, ids):
    model.zero_grad()
    logits = model(input_ids=ids).logits.float()
    logits.pow(2).mean().backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    return logits.detach(), grads


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("targets", [TARGETS, TARGETS[:1], TARGETS[1:]])
def test_logits_and_gradients_match_the_merged_weight_path(targets, impl):
    model, ids = tiny(impl, targets), torch.arange(2, 26).reshape(2, 12)
    want, want_grads = run(model, ids)
    with model.disable_adapter():
        base = model(input_ids=ids).logits.float().detach()
    assert (want - base).abs().max() > 1e-3  # the adapter does something

    layers = model.base_model.model.config.num_hidden_layers
    assert expert_lora.install(model) == layers
    assert expert_lora.install(model) == 0  # a second call finds nothing left to switch
    got, got_grads = run(model, ids)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-4)
    assert got_grads.keys() == want_grads.keys() and len(got_grads) == 2 * len(targets) * layers
    for name, g in want_grads.items():
        assert g.abs().max() > 0, name
        assert torch.allclose(got_grads[name], g, atol=1e-6, rtol=1e-3), name


@pytest.mark.parametrize("impl", [*IMPLS, "eager"])
def test_a_fresh_adapter_gives_the_base_model_bit_for_bit(impl):
    """Gate 3 asks for this. It holds only if the path follows the library's
    choice of experts forward: the two round differently."""
    model, ids = tiny(impl, fresh=True), torch.arange(2, 14).reshape(1, 12)
    with torch.no_grad():
        with model.disable_adapter():
            base = model(input_ids=ids).logits
        expert_lora.install(model)
        assert torch.equal(model(input_ids=ids).logits, base)


def test_the_forward_follows_a_switch_of_implementation_after_install(monkeypatch):
    """`generate` on a GPU switches to batched_mm for its single-token steps."""
    model = tiny("grouped_mm")
    expert_lora.install(model)
    used = []
    for name in expert_lora.FORWARDS:
        monkeypatch.setitem(expert_lora.FORWARDS, name,
                            lambda *a, _f=expert_lora.FORWARDS[name], _n=name: (used.append(_n), _f(*a))[1])
    ids = torch.arange(2, 14).reshape(1, 12)
    with torch.no_grad():
        model(input_ids=ids)
        model.base_model.model.set_experts_implementation("batched_mm")
        model(input_ids=ids)
    assert set(used[: len(used) // 2]) == {"grouped_mm"} and set(used[len(used) // 2:]) == {"batched_mm"}


def test_adapters_switched_off_give_the_base_model():
    model, ids = tiny("grouped_mm"), torch.arange(2, 14).reshape(1, 12)
    with model.disable_adapter():
        base = model(input_ids=ids).logits.detach()
    expert_lora.install(model)
    with model.disable_adapter():
        assert torch.equal(model(input_ids=ids).logits, base)
    assert not torch.equal(model(input_ids=ids).logits, base)


def test_a_model_without_expert_lora_is_left_alone():
    assert expert_lora.install(transformers.Inkling2LoopForCausalLM(config())) == 0
