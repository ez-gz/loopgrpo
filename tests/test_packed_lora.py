"""packed_lora puts a saved adapter on a packed model and gives what the trainer's
path (PEFT plus expert_lora) gives on the dense one."""
import re

import peft
import pytest
import torch
from test_packed_experts import tiny_checkpoint

from loopgrpo import expert_lora, packed_lora, train_grpo

ATTN = r"(.*language_model\.|model\.)layers\.\d+\.self_attn\.(q|k|v|o)_proj\.linear"  # the real adapters' targets
EXPERTS = ["experts.gate_up_proj", "experts.down_proj"]
IDS = torch.randint(0, 2000, (2, 20), generator=torch.Generator().manual_seed(3))


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_packed"))
    tiny_checkpoint(path, packed=True)
    model = peft.get_peft_model(dense(path), peft.LoraConfig(
        r=4, lora_alpha=8, target_modules=ATTN, target_parameters=EXPERTS))
    g = torch.Generator().manual_seed(1)
    for name, p in model.named_parameters():
        if "lora_B" in name:  # B starts at zero: every path would agree trivially
            p.data = 0.05 * torch.randn(p.shape, generator=g)
    adapter = str(tmp_path_factory.mktemp("adapter"))
    model.save_pretrained(adapter)
    return path, adapter


def dense(path):
    return train_grpo.load_model({"id": path, "dtype": "float32", "passes": 3}).eval()


def reference(path, adapter, layers=None, parts=packed_lora.PARTS):
    """The trainer's path on the dense model, with lora_B zeroed outside `layers` and `parts`."""
    model = peft.PeftModel.from_pretrained(dense(path), adapter).eval()
    for name, p in model.named_parameters():
        if "lora_B" in name:
            layer = int(re.search(r"\.layers\.(\d+)\.", name)[1])
            part = "attn" if "self_attn" in name else "experts"
            if (layers is not None and layer not in layers) or part not in parts:
                p.data.zero_()
    expert_lora.install(model)
    with torch.no_grad():
        return model(IDS).logits


@pytest.fixture(scope="module")
def packed(ckpt):
    return train_grpo.load_model({"id": ckpt[0], "dtype": "float32", "passes": 3, "experts": "packed"}).eval()


def test_the_adapter_on_packed_experts_gives_the_dense_peft_logits_and_comes_off(ckpt, packed):
    want = reference(*ckpt)
    with torch.no_grad():
        base = packed(IDS).logits
    assert (want - base).abs().max() > 1e-2  # the adapter does something
    detach = packed_lora.attach(packed, ckpt[1])
    with torch.no_grad():
        got = packed(IDS).logits
    assert torch.allclose(got, want, atol=1e-4)
    detach()
    with torch.no_grad():
        assert torch.equal(packed(IDS).logits, base)


@pytest.mark.parametrize("layers, parts", [({6, 7, 8}, packed_lora.PARTS), (None, ("attn",)),
                                           (None, ("experts",)), (set(range(18, 24)), ("experts",))])
def test_part_of_the_adapter_is_the_adapter_with_the_rest_zeroed(ckpt, packed, layers, parts):
    want = reference(*ckpt, layers=layers, parts=parts)
    with torch.no_grad():
        base = packed(IDS).logits
    assert (want - base).abs().max() > 1e-3  # this part of the adapter does something
    detach = packed_lora.attach(packed, ckpt[1], layers=layers, parts=parts)
    try:
        with torch.no_grad():
            got = packed(IDS).logits
    finally:
        detach()
    assert torch.allclose(got, want, atol=1e-4)
