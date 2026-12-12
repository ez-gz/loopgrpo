"""The prompt-once step gives TRL's gradient, and samples what the model would."""
import peft
import pytest
import torch
import transformers
from test_expert_lora import TARGETS, config

from loopgrpo import expert_lora
from loopgrpo import prompt_step as S

ATTENTION = r"model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj\.linear"
LORA = {"r": 4, "lora_alpha": 8, "target_modules": ATTENTION, "target_parameters": TARGETS,
        "task_type": "CAUSAL_LM"}
GROUP, PROMPTS, MICRO, PROMPT_LEN = 4, 2, 2, 30
COLD = 1e-4  # a temperature at which sampling is argmax, even between this model's near-ties


def looped(passes: int, **overrides):
    torch.manual_seed(0)
    c = config()
    for k, v in overrides.items():
        setattr(c, k, v)
    model = transformers.Inkling2LoopForCausalLM(c)
    model.set_experts_implementation("grouped_mm")
    model.config.loop_num_passes = passes
    return model


def wake(model):
    """LoRA's B starts at zero, which would make every gradient check trivial."""
    g = torch.Generator().manual_seed(1)
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.data = 0.05 * torch.randn(p.shape, generator=g)
    return g


def batch(g):
    prompts = [torch.randint(2, 200, (1, PROMPT_LEN), generator=g) for _ in range(PROMPTS)]
    completions = [[torch.randint(2, 200, (int(torch.randint(2, 6, (1,), generator=g)),),
                                  generator=g).tolist() for _ in range(GROUP)] for _ in range(PROMPTS)]
    rewards = [torch.tensor([1.0, 0.0, 0.0, 1.0]), torch.tensor([0.0, 0.0, 1.0, 0.0])]
    return prompts, completions, rewards


def grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}


def step_grads(model, prompts, completions, rewards):
    model.zero_grad()
    for prompt, comp, reward in zip(prompts, completions, rewards, strict=True):
        ids, mask = S.pad(comp, 0, "cpu")
        S.loss(S.logps(model, prompt, ids), mask, S.advantages(reward), PROMPTS).backward()
    return grads(model)


def same(got, want):
    assert got.keys() == want.keys() and len(want) == 2 * 6 * 24  # A and B: 4 projections, 2 expert tensors
    scale = max(float(v.abs().max()) for v in want.values())
    assert scale > 1e-3
    for name, g in want.items():
        assert torch.allclose(got[name], g, atol=2e-5 * scale, rtol=1e-3), name


@pytest.mark.parametrize("passes", [1, 3, 5])
def test_the_step_gives_the_gradient_of_a_trl_training_step(passes, tmp_path):
    trl = pytest.importorskip("trl")
    from datasets import Dataset
    from tokenizers import Tokenizer, models

    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({f"t{i}": i for i in range(256)}, unk_token="t0")),
        pad_token="t0", eos_token="t1")
    # The arithmetic of loopgrpo.train_grpo._grpo_args, scaled down. bf16 off: TRL turns
    # half-precision autocast on by default, and this compares float32 with float32.
    args = trl.GRPOConfig(
        output_dir=str(tmp_path), per_device_train_batch_size=MICRO, steps_per_generation=GROUP // MICRO,
        gradient_accumulation_steps=PROMPTS * GROUP // MICRO, num_generations=GROUP,
        max_completion_length=6, temperature=1.0, top_p=1.0, top_k=0, beta=0.0, loss_type="dapo",
        scale_rewards="group", max_steps=1, report_to="none", use_cpu=True, bf16=False,
        save_strategy="no", shuffle_dataset=False)
    trainer = trl.GRPOTrainer(
        model=looped(passes), processing_class=tok, args=args, peft_config=peft.LoraConfig(**LORA),
        reward_funcs=[lambda **kw: [0.0] * len(kw["prompts"])],
        train_dataset=Dataset.from_list([{"prompt": "t5 t6"}] * 8))
    model = trainer.model
    assert expert_lora.install(model) == 24
    prompts, completions, rewards = batch(wake(model))
    model.train()

    # TRL: each micro-batch of completions through its own training_step, as its loop does.
    model.zero_grad()
    trainer._prepare_inputs = lambda x: x  # the completions are given, not generated
    trainer.current_gradient_accumulation_steps = args.gradient_accumulation_steps
    for prompt, comp, reward in zip(prompts, completions, rewards, strict=True):
        ids, mask = S.pad(comp, 0, "cpu")
        adv, n_tokens = S.advantages(reward), mask.sum()
        for i in range(0, GROUP, MICRO):
            trainer.training_step(model, {
                "prompt_ids": prompt.expand(MICRO, -1),
                "prompt_mask": torch.ones(MICRO, PROMPT_LEN, dtype=torch.long),
                "completion_ids": ids[i:i + MICRO], "completion_mask": mask[i:i + MICRO].long(),
                "advantages": adv[i:i + MICRO], "num_items_in_batch": n_tokens}, n_tokens)
    want = grads(model)
    same(step_grads(model, prompts, completions, rewards), want)


@pytest.mark.parametrize("passes", [1, 3, 5])
@pytest.mark.parametrize("window", [None, 8])
def test_checkpointed_backward_gives_the_gradient_of_logps(passes, window):
    """`backward` checkpoints the prompt and splits the backward at the cache. Window 8:
    the prompt overruns the sliding window, so the cache keeps only the prompt's tail."""
    def build():
        model = peft.get_peft_model(looped(passes, **({"sliding_window_size": window} if window else {})),
                                    peft.LoraConfig(**LORA))
        expert_lora.install(model)
        g = wake(model)
        return model.train(), g

    model, g = build()
    prompts, completions, rewards = batch(g)
    want = step_grads(model, prompts, completions, rewards)
    if window:
        with torch.no_grad():
            kept = [layer.keys.shape[-2] for layer in model(input_ids=prompts[0], use_cache=True).cache.layers
                    if getattr(layer, "keys", None) is not None]
        assert min(kept) < window < PROMPT_LEN  # sliding layers keep the last window - 1

    model, _ = build()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    calls = []
    for m in model.modules():
        if getattr(m, "gradient_checkpointing", False):
            f = m._gradient_checkpointing_func
            m._gradient_checkpointing_func = lambda *a, _f=f, **k: calls.append(1) or _f(*a, **k)
    model.zero_grad()
    for prompt, comp, reward in zip(prompts, completions, rewards, strict=True):
        ids, mask = S.pad(comp, 0, "cpu")
        adv = S.advantages(reward)
        S.backward(model, prompt, ids, lambda lp, mask=mask, adv=adv: S.loss(lp, mask, adv, PROMPTS))
    assert calls  # the prompt did run checkpointed
    same(grads(model), want)


def test_checkpointed_backward_frees_each_replay():
    """The backward's replays write the cache; kept, those writes held every
    layer's recomputed activations to the end (+0.55 GiB a layer call on the
    GPU, +200 MiB over 48 here). Live tensor bytes must stay flat instead."""
    import gc

    model = peft.get_peft_model(looped(3), peft.LoraConfig(**LORA))
    expert_lora.install(model)
    g = wake(model)
    model.train().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    kept = {id(t) for t in [*model.parameters(), *model.buffers()]}

    def live_mib():
        storages = {o.untyped_storage().data_ptr(): o.untyped_storage().nbytes() for o in gc.get_objects()
                    if type(o) is torch.Tensor and id(o) not in kept and o.device.type == "cpu"}  # not compile's fakes
        return sum(storages.values()) / 2**20

    replays, layers = [], [m for m in model.modules() if getattr(m, "gradient_checkpointing", False)]
    for layer in layers:  # a submodule's hook fires again when the checkpoint replays its layer
        next(iter(layer.children())).register_forward_pre_hook(
            lambda m, a: replays.append(live_mib()) if len(forwards) == 2 else None)
    forwards = []  # the prompt's, then the completions': after that, only the backward's replays
    model.register_forward_hook(lambda *a: forwards.append(1))
    prompt = torch.randint(2, 200, (1, 256), generator=g)
    ids = torch.randint(2, 200, (GROUP, 8), generator=g)
    S.backward(model, prompt, ids, lambda lp: S.loss(lp, torch.ones(ids.shape), torch.linspace(-1, 1, GROUP), 1))
    assert len(replays) == 6 + 3 * 12 + 6  # layers 6-17 loop: every layer call is replayed
    assert max(replays) - replays[0] < 16


@pytest.mark.parametrize("passes", [1, 3])
def test_log_probs_are_those_of_the_whole_sequence(passes):
    model = peft.get_peft_model(looped(passes), peft.LoraConfig(**LORA))
    prompts, completions, _ = batch(wake(model))
    ids, mask = S.pad(completions[0], 0, "cpu")
    with torch.no_grad():
        got = S.logps(model, prompts[0], ids)
        whole = model(input_ids=torch.cat([prompts[0].expand(GROUP, -1), ids], 1)).logits
        want = torch.log_softmax(whole[:, PROMPT_LEN - 1:-1].float(), -1).gather(
            -1, ids.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(got * mask, want * mask, atol=1e-5)
    # one token: nothing runs after the prompt
    assert torch.allclose(S.logps(model, prompts[0], ids[:, :1]), want[:, :1], atol=1e-5)


def test_sampling_follows_the_model_and_stops_at_a_stop_token():
    model = looped(3).eval()
    prompt = torch.randint(2, 200, (1, PROMPT_LEN), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        first = torch.softmax(model(input_ids=prompt).logits[0, -1].float() / COLD, -1)
    likely = int(first.argmax())
    # Near temperature 0 every sample starts with the model's most likely token.
    rows = S.sample(model, prompt, 6, max_new_tokens=4, temperature=COLD, stop_ids=(-1,),
                    generator=torch.Generator().manual_seed(0))
    assert len(rows) == 6 and all(len(r) == 4 and r[0] == likely for r in rows)
    # ... and each later token is the one a whole-sequence forward pass picks.
    with torch.no_grad():
        again = model(input_ids=torch.cat([prompt, torch.tensor([rows[0][:-1]])], 1)).logits[0, -3:]
    assert rows[0][1:] == again.argmax(-1).tolist()
    stopped = S.sample(model, prompt, 3, max_new_tokens=4, temperature=COLD, stop_ids=(likely,))
    assert stopped == [[likely]] * 3
    # At temperature 1 the samples are spread, and the same generator repeats them.
    a = S.sample(model, prompt, 8, max_new_tokens=2, temperature=1.0, stop_ids=(-1,),
                 generator=torch.Generator().manual_seed(5))
    b = S.sample(model, prompt, 8, max_new_tokens=2, temperature=1.0, stop_ids=(-1,),
                 generator=torch.Generator().manual_seed(5))
    assert a == b and len({tuple(r) for r in a}) > 1


@pytest.mark.parametrize("passes", [1, 3])
def test_a_left_padded_batch_computes_what_each_prompt_does_alone(passes):
    """sample_many's premise: prompts of unequal length, left-padded and masked,
    with positions counted from each prompt's first real token, give each row
    the logits it gets alone, at the prefill and at every decode step after the
    cache is forked. A window of 8 puts the sliding layers' cut inside the
    prompts, and the short convolutions see the padding's edge."""
    model = looped(passes, sliding_window_size=8).eval()
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(2, 200, (1, n), generator=g) for n in (19, 11, 6)]
    k, n, width = len(prompts), 2, 19
    ids = torch.zeros((k, width), dtype=torch.long)
    mask = torch.zeros((k, width), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, width - p.shape[1]:], mask[i, width - p.shape[1]:] = p[0], 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    forced = torch.randint(2, 200, (k * n, 3), generator=g)
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
        rows = torch.arange(k).repeat_interleave(n)
        out.cache.reorder_cache(rows)
        got = [out.logits[:, -1][rows]]
        mask, pos = mask[rows], pos[rows, -1:]
        for t in range(forced.shape[1] - 1):
            mask, pos = torch.cat([mask, torch.ones((k * n, 1), dtype=torch.long)], 1), pos + 1
            got.append(model(input_ids=forced[:, t:t + 1], attention_mask=mask, position_ids=pos,
                             cache=out.cache, use_cache=True).logits[:, -1])
        got = torch.stack(got, 1)  # [k*n, steps, vocab]
        for r in range(k * n):
            alone = torch.cat([prompts[r // n], forced[r:r + 1, :-1]], 1)
            want = model(input_ids=alone).logits[0, -forced.shape[1]:]
            assert torch.allclose(got[r], want, atol=1e-4), (r, float((got[r] - want).abs().max()))


def test_sample_many_samples_each_prompt_as_it_would_alone():
    model = looped(3).eval()
    g = torch.Generator().manual_seed(4)
    prompts = [torch.randint(2, 200, (1, n), generator=g) for n in (PROMPT_LEN, 12, PROMPT_LEN)]
    kw = {"max_new_tokens": 4, "temperature": COLD, "stop_ids": (-1,)}
    together = S.sample_many(model, prompts, 3, **kw)
    assert together == [S.sample(model, p, 3, **kw) for p in prompts]
    # a stop token ends a row; the batch runs on until every row has stopped
    first = together[1][0][0]
    stopped = S.sample_many(model, prompts, 2, **{**kw, "stop_ids": (first,)})
    assert stopped[1] == [[first]] * 2
    assert all(len(r) == 4 or r[-1] == first for rs in stopped for r in rs)


def test_advantages_and_loss():
    assert S.advantages(torch.tensor([1.0, 1.0, 1.0])).tolist() == [0.0, 0.0, 0.0]  # no signal
    adv = S.advantages(torch.tensor([1.0, 0.0, 0.0, 1.0]))
    assert torch.allclose(adv, torch.tensor([1.0, -1.0, -1.0, 1.0]) * 0.5 / (0.57735 + 1e-4), atol=1e-4)
    # the gold answer with weight 1 is plain cross-entropy over its tokens, shared by the step's prompts
    lp = torch.tensor([[-1.0, -3.0, -9.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    assert float(S.loss(lp, mask, torch.ones(1), prompts_per_step=4)) == pytest.approx(0.5)
    ids, m = S.pad([[5, 6], [7]], 0, "cpu")
    assert ids.tolist() == [[5, 6], [7, 0]] and m.tolist() == [[1.0, 1.0], [1.0, 0.0]]
