"""loopgrpo.interp on a tiny random-weight copy of the looped model: the
recorder labels passes right, reads the messages as the module builds them,
and swapping a pass's messages is an exact intervention."""
import torch
from test_prompt_step import looped

from loopgrpo import interp

T = 20
SPANS = [(0, 5), (5, 12), (12, T)]


def ids(seed: int) -> torch.Tensor:
    return torch.randint(2, 200, (1, T), generator=torch.Generator().manual_seed(seed))


def record(model, x, **kw):
    with torch.no_grad(), interp.Recorder(model, positions=[T - 1], spans=SPANS, **kw) as rec:
        logits = model(input_ids=x, use_cache=False).logits[0, -1]
    return rec, logits


def test_passes_are_counted_and_a_pass_never_looks_ahead():
    """Pass k of a 5-pass run is the last pass of a k-pass run: passes only
    look back, so a k-pass model's state can be read off a deeper run."""
    model = looped(5).eval()
    rec, _ = record(model, ids(0))
    loop = list(interp.text_model(model).layers)[6:18]
    assert len(loop) == 12 and {c for (i, c) in rec.resid if 6 <= i < 18} == {1, 2, 3, 4, 5}
    assert {c for (i, c) in rec.resid if not 6 <= i < 18} == {1}
    for k in (1, 3):
        model.config.loop_num_passes = k
        short, _ = record(model, ids(0))
        assert torch.allclose(short.resid[(17, k)], rec.resid[(17, k)], atol=1e-5)


def test_depth_weights_rebuild_the_modules_messages():
    model = looped(3).eval()
    lm = interp.text_model(model)
    seen = []
    h = lm.message_input.register_forward_hook(lambda m, a, o: seen.append((a, o)))
    try:
        with torch.no_grad():
            model(input_ids=ids(1), use_cache=False)
    finally:
        h.remove()
    assert len(seen) == 12 * 2  # each loop layer, in passes 2 and 3
    for (block_states, partial, layer), out in seen[:3] + seen[-3:]:
        w, stacked = interp.depth_weights(lm.message_input, block_states, partial, layer)
        assert torch.allclose(w.sum(-1), torch.ones(()), atol=1e-5)
        assert torch.allclose(torch.einsum("btms,btsh->btmh", w, stacked), out.float(), atol=1e-5)


def test_swapping_a_passes_messages_is_exact():
    model = looped(3).eval()
    keys = {(layer, 2) for layer in range(12)}
    a, a_logits = record(model, ids(2), capture=keys)
    assert set(a.messages) == keys and set(a.depth) == {(layer, p) for layer in range(12) for p in (2, 3)}
    _, same_logits = record(model, ids(2), replace=a.messages)
    assert torch.equal(same_logits, a_logits)  # its own messages: nothing changes
    b, b_logits = record(model, ids(3))
    swapped, swapped_logits = record(model, ids(3), replace=a.messages)
    assert not torch.allclose(swapped_logits, b_logits, atol=1e-4)
    # pass 1 and everything before the loop are untouched; pass 2 on changes
    assert torch.equal(swapped.resid[(17, 1)], b.resid[(17, 1)])
    assert not torch.allclose(swapped.resid[(17, 2)], b.resid[(17, 2)], atol=1e-4)


def test_routes_and_attention_mass():
    model = looped(3).eval()
    rec, _ = record(model, ids(4))
    top_k, experts = model.config.num_experts_per_tok, model.config.n_routed_experts
    routed = [k for k in rec.routes]
    assert routed and all(rec.routes[k].shape == (1, top_k) for k in routed)
    assert all(int(rec.routes[k].max()) < experts for k in routed)
    assert {c for (i, c) in rec.routes if i == 6} == {1, 2, 3}
    mass = rec.attn[(10, 2)]  # [positions, heads, spans]
    assert mass.shape == (1, model.config.num_attention_heads, len(SPANS))
    total = mass.sum(-1)  # the spans cover every key; what is missing went to the sink
    assert bool(((total > 0) & (total <= 1 + 1e-5)).all())


def test_a_batch_of_splices_matches_its_single_runs():
    """rows=True keeps each run of a batch apart, and a function replacement
    sees the layer's own messages: splicing a donor in everywhere is the whole
    swap, splicing nowhere is no swap, and a batch row equals its single run."""
    model = looped(3).eval()
    keys = {(layer, 3) for layer in range(12)}
    donor, _ = record(model, ids(5), capture=keys)
    _, own_logits = record(model, ids(6))
    _, swapped_logits = record(model, ids(6), replace=donor.messages)
    half = torch.zeros(1, T, 4, 1, dtype=torch.bool)
    half[:, : T // 2] = True
    masks = torch.stack([torch.zeros_like(half[0]), torch.ones_like(half[0]), half[0]])  # [3, T, 4, 1]
    splice = {k: (lambda out, m=donor.messages[k]: torch.where(masks, m.to(out), out)) for k in keys}
    x = ids(6).repeat(3, 1)
    with torch.no_grad(), interp.Recorder(model, positions=[T - 1], spans=SPANS, replace=splice, rows=True) as rec:
        logits = model(input_ids=x, use_cache=False).logits[:, -1]
    assert torch.allclose(logits[0], own_logits, atol=1e-4)
    assert torch.allclose(logits[1], swapped_logits, atol=1e-4)
    assert not torch.allclose(logits[2], logits[0], atol=1e-4) and not torch.allclose(logits[2], logits[1], atol=1e-4)
    assert rec.attn[(10, 3)].shape == (3, 1, model.config.num_attention_heads, len(SPANS))
    assert rec.resid[(17, 3)].shape[:2] == (3, 1) and rec.routes[(10, 3)].shape[:2] == (3, 1)


def test_swapping_heads_is_exact_and_kept_to_its_layer_pass_and_row():
    """("heads", layer, call) is what the layer's output projection reads: a
    run's own heads change nothing; another run's change that layer from that
    pass on and nothing before; a mask per row swaps one head in one row."""
    model = looped(3).eval()
    key = ("heads", 10, 2)
    attn = interp.text_model(model).layers[10].self_attn
    donor, _ = record(model, ids(5), capture={key})
    own, own_logits = record(model, ids(6), capture={key})
    assert donor.messages[key].shape == (1, T, attn.num_heads * attn.head_dim)
    _, same_logits = record(model, ids(6), replace={key: own.messages[key]})
    assert torch.equal(same_logits, own_logits)
    swapped, swapped_logits = record(model, ids(6), replace={key: donor.messages[key]})
    assert not torch.allclose(swapped_logits, own_logits, atol=1e-4)
    assert torch.equal(swapped.resid[(10, 1)], own.resid[(10, 1)]) and torch.equal(swapped.resid[(9, 2)], own.resid[(9, 2)])
    assert not torch.allclose(swapped.resid[(10, 2)], own.resid[(10, 2)], atol=1e-4)
    m = torch.zeros(2, 1, attn.num_heads * attn.head_dim, dtype=torch.bool)
    m[1, :, :attn.head_dim] = True  # head 0, row 1
    one = {key: lambda x: torch.where(m, donor.messages[key].to(x), x)}
    with torch.no_grad(), interp.Recorder(model, positions=[T - 1], replace=one, rows=True):
        logits = model(input_ids=ids(6).repeat(2, 1), use_cache=False).logits[:, -1]
    assert torch.allclose(logits[0], own_logits, atol=1e-4)
    assert not torch.allclose(logits[1], own_logits, atol=1e-4) and not torch.allclose(logits[1], swapped_logits, atol=1e-4)


def test_positions_per_row_read_a_padded_batch_of_prompts_like_single_runs():
    """A batch of different prompts, right-padded to one length, read at each
    row's own positions: every record equals the prompt's single run there,
    because the model is causal and padding comes after what is read."""
    model = looped(3).eval()
    lengths, pos = [T, T - 6, T - 11], [[T - 1, 3], [T - 7, 0], [T - 12, 5]]
    prompts = [ids(7 + n)[:, :L] for n, L in enumerate(lengths)]
    x = torch.stack([torch.nn.functional.pad(p[0], (0, T - p.shape[1]), value=1) for p in prompts])
    with torch.no_grad(), interp.Recorder(model, positions=pos, rows=True) as rec:
        model(input_ids=x, use_cache=False)
    for n, p in enumerate(prompts):
        with torch.no_grad(), interp.Recorder(model, positions=pos[n]) as one:
            model(input_ids=p, use_cache=False)
        for key in ((0, 1), (6, 1), (17, 3), (23, 1)):
            assert torch.allclose(rec.resid[key][n], one.resid[key], atol=1e-4), (n, key)
        assert torch.equal(rec.routes[(10, 2)][n], one.routes[(10, 2)])
        assert torch.allclose(rec.depth[(9, 3)][n], one.depth[(9, 3)], atol=1e-4)
    assert rec.resid[(17, 3)].shape[:2] == (3, 2)


def test_replacing_a_layers_output_steers_from_that_layer_and_pass_on():
    """("resid", layer, call) replaces what the layer hands on: a function that
    returns its input changes nothing; adding to one position at layer 10's
    pass 2 leaves pass 1 and the layers before alone, moves the logits, and the
    record reads the steered state."""
    model = looped(3).eval()
    own, own_logits = record(model, ids(6))
    _, same = record(model, ids(6), replace={("resid", 10, 2): lambda h: h})
    assert torch.equal(same, own_logits)
    v = torch.randn(model.config.hidden_size)

    def add(h):
        h = h.clone()
        h[:, T - 1] += v.to(h)
        return h
    steered, logits = record(model, ids(6), replace={("resid", 10, 2): add})
    assert not torch.allclose(logits, own_logits, atol=1e-4)
    assert torch.equal(steered.resid[(10, 1)], own.resid[(10, 1)]) and torch.equal(steered.resid[(9, 2)], own.resid[(9, 2)])
    assert torch.allclose(steered.resid[(10, 2)][0], own.resid[(10, 2)][0] + v, atol=1e-2)
