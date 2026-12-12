"""FlexAttention gives what the library's eager attention gives.

CPU runs the uncompiled kernel, forward only (torch has no FlexAttention
backward on CPU). The gradient test runs where CUDA is available.
"""
import copy

import pytest
import torch
import transformers
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from loopgrpo import flex_attn
from loopgrpo.flex_attn import M

# Short window and bias extent, so that a 24-token sequence crosses both edges.
WINDOW, EXTENT, LEN = 5, 7, 24


def config():
    return Inkling2LoopTextConfig(
        hidden_size=64, num_attention_heads=4, swa_num_attention_heads=4, num_key_value_heads=2,
        swa_num_key_value_heads=2, head_dim=16, swa_head_dim=16, moe_intermediate_size=32,
        n_routed_experts=8, num_experts_per_tok=2, dtype="float32",
        rel_extent=EXTENT, sliding_window_size=WINDOW)


def pair(passes: int, device="cpu"):
    """The same random model twice: eager, and with FlexAttention installed."""
    torch.manual_seed(0)
    eager = transformers.Inkling2LoopForCausalLM(config())
    eager.set_experts_implementation("grouped_mm")
    eager.config.loop_num_passes = passes
    g = torch.Generator().manual_seed(1)
    for name, p in eager.named_parameters():  # make the bias and sink matter
        if name.endswith("relative_position_bias.proj") or "sink_proj" in name:
            p.data = torch.randn(p.shape, generator=g)
    flex = copy.deepcopy(eager)
    assert flex_attn.install(flex) == eager.config.num_hidden_layers  # one bias module per layer
    return eager.to(device).eval(), flex.to(device).eval()


def inputs(device="cpu"):
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(2, 200, (2, LEN), generator=g)
    mask = torch.ones(2, LEN, dtype=torch.long)
    mask[1, :6] = 0  # left padding on the second row: its first queries see no key at all
    return ids.to(device), mask.to(device)


@pytest.fixture(autouse=True)
def every_query_block(monkeypatch):
    monkeypatch.setattr(flex_attn, "MIN_FLEX_Q", 1)


def test_install_names_the_implementation_on_every_config():
    _, flex = pair(1)
    assert {m.config._attn_implementation for m in flex.modules() if hasattr(m, "config")} == {
        flex_attn.NAME}


def test_the_table_gathers_to_the_library_bias():
    eager, flex = pair(1)
    module, twin = (next(m for m in model.modules() if isinstance(m, M.Inkling2LoopRelativePositionBias))
                    for model in (eager, flex))
    h = torch.randn(2, LEN, eager.config.hidden_size)
    pos = torch.arange(LEN).expand(2, -1)
    dist = torch.arange(LEN)[:, None] - torch.arange(LEN)[None, :]
    want = module(h, dist, pos)
    got = twin(h, dist, pos)
    assert isinstance(got, flex_attn.RelTable)
    assert want.abs().max() > 0
    torch.testing.assert_close(got.dense(), want, rtol=0, atol=0)


@pytest.mark.parametrize("passes", [1, 3])
def test_logits_match_eager(passes, monkeypatch):
    eager, flex = pair(passes)
    ids, mask = inputs()
    calls = []
    kernel = flex_attn._kernel
    monkeypatch.setattr(flex_attn, "_kernel", lambda device: calls.append(1) or kernel(device))
    with torch.no_grad():
        want = eager(input_ids=ids, attention_mask=mask).logits

        library = M.eager_attention_forward

        def no_fallback(module, *a, **k):
            # The depth-wise attention residuals attend over a few block states
            # per token, with no mask or bias: eager is right for them.
            if isinstance(module, (M.Inkling2LoopSlidingAttention, M.Inkling2LoopFullAttention)):
                pytest.fail(f"sequence attention fell back to eager: {type(module).__name__}")
            return library(module, *a, **k)

        monkeypatch.setattr(M, "eager_attention_forward", no_fallback)
        got = flex(input_ids=ids, attention_mask=mask).logits
    # every layer, and the loop layers once more for each extra pass
    assert len(calls) == eager.config.num_hidden_layers + 12 * (passes - 1)
    keep = mask.bool()  # padded positions are not compared: neither path defines them for use
    torch.testing.assert_close(got[keep], want[keep], rtol=1e-5, atol=1e-5)


def test_short_query_blocks_take_the_eager_path(monkeypatch):
    monkeypatch.setattr(flex_attn, "MIN_FLEX_Q", 10_000)
    called = []
    monkeypatch.setattr(flex_attn, "_kernel", lambda device: called.append(1))
    eager, flex = pair(1)
    ids, mask = inputs()
    with torch.no_grad():
        torch.testing.assert_close(flex(input_ids=ids, attention_mask=mask).logits,
                                   eager(input_ids=ids, attention_mask=mask).logits, rtol=0, atol=0)
    assert not called


@pytest.mark.parametrize("min_q", [1, 2])
def test_cached_greedy_decode_matches_eager(min_q, monkeypatch):
    """The prompt through the kernel, then one token at a time against the cache, as the
    trainers and evals decode. min_q 2: the one-token steps take the eager path over a RelTable."""
    monkeypatch.setattr(flex_attn, "MIN_FLEX_Q", min_q)
    eager, flex = pair(3)
    ids, mask = inputs()
    kw = {"attention_mask": mask, "max_new_tokens": 8, "do_sample": False, "pad_token_id": 0,
          "output_scores": True, "return_dict_in_generate": True}
    with torch.no_grad():
        a, b = eager.generate(ids, **kw), flex.generate(ids, **kw)
    assert torch.equal(b.sequences, a.sequences)
    torch.testing.assert_close(torch.stack(b.scores), torch.stack(a.scores), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("min_q", [1, 8])
def test_prompt_once_logps_match_eager(min_q, monkeypatch):
    """The prompt-once step: prompt into the cache, the cache forked to n rows, the
    completions against it. min_q 8: the prompt takes the kernel, the completions eager."""
    from loopgrpo import prompt_step as S
    monkeypatch.setattr(flex_attn, "MIN_FLEX_Q", min_q)
    eager, flex = pair(3)
    ids, _ = inputs()
    prompt, completions = ids[:1, :LEN - 6], ids[:, LEN - 6:]
    with torch.no_grad():
        torch.testing.assert_close(S.logps(flex, prompt, completions),
                                   S.logps(eager, prompt, completions), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention has no CPU backward")
@pytest.mark.parametrize("passes", [1, 3])
def test_gradients_match_eager_on_gpu(passes):
    eager, flex = pair(passes, "cuda")
    eager.train()
    flex.train()
    ids, mask = inputs("cuda")
    grads = []
    for model in (eager, flex):
        model.zero_grad()
        logits = model(input_ids=ids, attention_mask=mask).logits
        logits[mask.bool()].float().pow(2).mean().backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(grads[1][name], grads[0][name], rtol=1e-4, atol=1e-5, msg=name)
