"""Packed experts must give what the library's own dense load gives."""
import types

import pytest

torch =pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop")

import transformers
from safetensors.torch import load_file, save_file
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from loopgrpo import packed_experts, train_grpo


def random_packed(shape, nvfp4: bool, g) -> dict:
    """Random expert tensors in the checkpoint's layout, keyed by key suffix."""
    e, rows, cols = shape
    if nvfp4:
        return {"": torch.randint(0, 256, (e, rows, cols // 2), generator=g, dtype=torch.uint8),
                "_scale": (0.5 + torch.rand(e, rows, cols // 16, generator=g)).to(torch.float8_e4m3fn),
                "_amax": 0.5 + torch.rand(e, generator=g),
                "_outer_scale_denominator": torch.tensor([100.0])}
    return {"": torch.randn(e, rows, cols, generator=g).to(torch.float8_e4m3fn),
            "_scale": torch.randint(121, 124, (e, rows, cols // 32), generator=g, dtype=torch.uint8)}


def library_dense(t: dict, interleave: bool, dtype) -> torch.Tensor:
    patterns = ["w", "w_scale", "w_amax", "w_outer_scale_denominator"]
    out = Inkling2LoopDequantizeExperts().convert(
        {"w" + suffix: v for suffix, v in t.items()}, patterns, ["out"],
        model=torch.nn.ParameterDict({"p": torch.nn.Parameter(torch.empty(0, dtype=dtype))}),
        full_layer_name="p")
    return Interleave(dim=1).convert(out, None, ["out"])["out"] if interleave else out["out"]


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize("interleave", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_one_expert_unpacks_to_the_library_value(nvfp4, interleave, dtype):
    t = random_packed((5, 8, 64), nvfp4, torch.Generator().manual_seed(1))
    stack = packed_experts.PackedStack(t[""], t["_scale"], t.get("_amax"),
                                       t.get("_outer_scale_denominator"), interleave=interleave, dtype=dtype)
    want = library_dense(t, interleave, dtype)
    assert want.dtype == dtype and want.abs().max() > 0
    for e in range(5):
        assert torch.equal(stack[torch.tensor(e)], want[e])


def tiny_checkpoint(path, packed: bool) -> None:
    """A random 24-layer text model; with `packed`, its experts are rewritten as
    the real checkpoint stores them: 4-bit, and 8-bit in the last four layers."""
    cfg = Inkling2LoopTextConfig(
        hidden_size=64, num_attention_heads=4, swa_num_attention_heads=4, num_key_value_heads=1,
        swa_num_key_value_heads=1, head_dim=16, swa_head_dim=16, moe_intermediate_size=32,
        n_routed_experts=8, num_experts_per_tok=2, dtype="float32")
    torch.manual_seed(0)
    transformers.Inkling2LoopForCausalLM(cfg).save_pretrained(path)
    if not packed:
        return
    file, g = f"{path}/model.safetensors", torch.Generator().manual_seed(2)
    tensors = load_file(file)
    stacks = sorted(k for k in tensors if packed_experts.EXPERT_KEY.search(k))
    layers = len(stacks) // 2
    for key in stacks:
        layer = int(packed_experts.EXPERT_KEY.search(key)[1])
        new = random_packed(tensors[key].shape, layer < layers - 4, g)
        tensors.update({key + suffix: v for suffix, v in new.items()})
    save_file(tensors, file, metadata={"format": "pt"})


@pytest.fixture(scope="module")
def packed_dir(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny_packed"))
    tiny_checkpoint(path, packed=True)
    return path


@pytest.mark.parametrize("passes", [1, 3, 5])
def test_packed_model_gives_the_dense_logits(packed_dir, passes, monkeypatch):
    mc = {"id": packed_dir, "dtype": "float32", "passes": passes}
    ids = torch.randint(0, 2000, (2, 24), generator=torch.Generator().manual_seed(3))
    dense = train_grpo.load_model(mc).eval()
    with torch.no_grad():
        want = dense(ids).logits
        dense.config.get_text_config()._experts_implementation = "eager"
        want_eager = dense(ids).logits

    def refuse(*a, **k):
        raise AssertionError("the packed load unpacked an expert stack")
    monkeypatch.setattr(Inkling2LoopDequantizeExperts, "convert", refuse)
    packed = train_grpo.load_model({**mc, "experts": "packed"}).eval()
    assert not [n for n, _ in packed.named_parameters() if "experts" in n]
    with torch.no_grad():
        got = packed(ids).logits
    assert torch.isfinite(got).all()
    assert torch.equal(got, want_eager)  # same arithmetic, same order
    assert torch.allclose(got, want, atol=1e-4)  # the library's default grouped forward


def test_packed_greedy_decoding_matches_dense(packed_dir):
    mc = {"id": packed_dir, "dtype": "float32", "passes": 3}
    ids = torch.randint(0, 2000, (2, 16), generator=torch.Generator().manual_seed(4))
    kw = {"max_new_tokens": 6, "do_sample": False, "pad_token_id": 0}
    want = train_grpo.load_model(mc).generate(ids, **kw)
    got = train_grpo.load_model({**mc, "experts": "packed"}).generate(ids, **kw)
    assert torch.equal(got, want)


def test_cached_experts_give_the_same_logits_within_the_budget(packed_dir):
    mc = {"id": packed_dir, "dtype": "float32", "passes": 3, "experts": "packed"}
    ids = torch.randint(0, 2000, (2, 24), generator=torch.Generator().manual_seed(3))
    cache = packed_experts.UNPACKED
    with torch.no_grad():
        want = train_grpo.load_model(mc).eval()(ids).logits
        assert not cache.items  # off unless asked for
        cached = train_grpo.load_model({**mc, "expert_cache_gib": 0.001}).eval()
        first = cached(ids).logits
        # The budget is smaller than the experts this batch touches, so some were dropped.
        assert 0 < cache.held <= cache.budget < 2**21
        assert cache.held == sum(v.numel() * v.element_size() for v in cache.items.values())
        assert torch.equal(first, want)
        assert torch.equal(cached(ids).logits, want)
    cache.reset()


def test_a_dense_checkpoint_is_refused(tmp_path):
    tiny_checkpoint(str(tmp_path), packed=False)
    with pytest.raises(SystemExit, match="stored dense"):
        train_grpo.load_model({"id": str(tmp_path), "dtype": "float32", "passes": 3, "experts": "packed"})


def test_a_dense_load_that_cannot_fit_is_refused_before_it_starts(packed_dir, monkeypatch):
    real = types.SimpleNamespace(get_text_config=lambda: types.SimpleNamespace(
        num_hidden_layers=24, n_routed_experts=128, hidden_size=2304, moe_intermediate_size=1152))
    assert 49 < train_grpo.dense_gib(real, torch.bfloat16) < 50  # the real model: no 64 GB machine
    assert train_grpo.dense_gib(types.SimpleNamespace(get_text_config=lambda: object()), torch.float32) == 0
    monkeypatch.setattr(train_grpo, "device_gib", lambda device: 0.001)
    mc = {"id": packed_dir, "dtype": "float32", "passes": 3}
    with pytest.raises(SystemExit, match="loaded dense"):
        train_grpo.load_model(mc)
    assert train_grpo.load_model({**mc, "experts": "packed"}) is not None
