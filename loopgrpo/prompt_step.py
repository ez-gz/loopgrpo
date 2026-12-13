"""A training step whose unit is one prompt and its completions.

TRL's GRPO step runs every completion as its own full sequence, so a prompt of
1,900 tokens is recomputed for each of its 8 samples, once to sample and once
more with gradients (results/phase3.md: 205 s a step at 3 passes). Here the
prompt is computed once, its cache is shared by the completions, and only the
few answer tokens run per completion. The gradient still flows through the
prompt, so it is the same gradient (tests/test_prompt_step.py checks it
against full recomputation and against TRL's own loss).

The same step serves both arms of the plan:

    RL          completions sampled from the model, weighted by their advantage
    supervised  one completion, the gold answer, with weight 1

Functions here take tensors and return tensors; the loop that calls them is
loopgrpo/train_prompt.py.
"""
import contextlib
import copy

import torch


def _cache_of(out) -> tuple[str, object]:
    """The cache a forward pass returned, and the argument name that takes it
    back: `cache` on the looped model, `past_key_values` on older classes."""
    name = "cache" if "cache" in out else "past_key_values"
    return name, out[name]


def _fork(cache, n: int, device) -> None:
    """Make a one-row cache serve `n` rows. `reorder_cache` is the one cache
    method that also carries the looped model's convolution state."""
    cache.reorder_cache(torch.zeros(n, dtype=torch.long, device=device))


@torch.no_grad()
def sample(model, prompt_ids: torch.Tensor, n: int, *, max_new_tokens: int, temperature: float,
           stop_ids: tuple[int, ...], generator: torch.Generator | None = None) -> list[list[int]]:
    """`n` completions of one prompt ([1, P] token ids), each cut after its
    first stop token. Plain temperature sampling: no top-k, no top-p."""
    return sample_many(model, [prompt_ids], n, max_new_tokens=max_new_tokens, temperature=temperature,
                       stop_ids=stop_ids, generator=generator)[0]


@torch.no_grad()
def sample_many(model, prompts: list[torch.Tensor], n: int, *, max_new_tokens: int, temperature: float,
                stop_ids: tuple[int, ...], generator: torch.Generator | None = None,
                pad_id: int = 0) -> list[list[list[int]]]:
    """`n` completions of each prompt ([1, P_i] token ids), decoded as one
    batch of len(prompts) x n rows. Decoding is bound by kernel launches, not
    arithmetic (results/step5.md: ~20,000 ops a token at 3 passes), so k
    prompts cost about what one does.

    Prompts of unequal length are left-padded, masked, and given positions that
    start at 0 at each prompt's first real token: the model takes relative
    distance from cache indices, which padding shifts equally for query and key,
    so each row computes what it would alone (tests/test_prompt_step.py). The
    prefill keeps only the last position's logits."""
    device = prompts[0].device
    k, width = len(prompts), max(p.shape[1] for p in prompts)
    ids = torch.full((k, width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((k, width), dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        ids[i, width - p.shape[1]:] = p[0]
        mask[i, width - p.shape[1]:] = 1
    padded = not bool(mask.all())
    kw = {}
    if padded:
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        kw = {"attention_mask": mask, "position_ids": pos}
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1, **kw)
    name, cache = _cache_of(out)
    rows = torch.arange(k, device=device).repeat_interleave(n)
    cache.reorder_cache(rows)  # also carries the looped model's convolution state
    logits = out.logits[:, -1][rows]
    if padded:
        mask, pos = mask[rows], pos[rows, -1:]
    stop = torch.tensor(stop_ids, device=device)
    done = torch.zeros(k * n, dtype=torch.bool, device=device)
    tokens = []
    for _ in range(max_new_tokens):
        probs = torch.softmax(logits.float() / temperature, -1)
        nxt = torch.multinomial(probs.cpu(), 1, generator=generator).to(device)
        tokens.append(nxt)
        done |= torch.isin(nxt.squeeze(1), stop)
        if bool(done.all()):
            break
        if padded:
            mask = torch.cat([mask, torch.ones_like(nxt)], 1)
            pos = pos + 1
            kw = {"attention_mask": mask, "position_ids": pos}
        logits = model(input_ids=nxt, use_cache=True, **{name: cache}, **kw).logits[:, -1]
    cut = [_cut(r, stop_ids) for r in torch.cat(tokens, 1).tolist()]
    return [cut[i * n:(i + 1) * n] for i in range(k)]


def _cut(ids: list[int], stop_ids: tuple[int, ...]) -> list[int]:
    for i, t in enumerate(ids):
        if t in stop_ids:
            return ids[: i + 1]
    return ids


def pad(completions: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded ids and their mask. Padding sits after every real token, so
    no real token ever attends to it."""
    width = max(len(c) for c in completions)
    ids = torch.full((len(completions), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(completions), width), dtype=torch.float32, device=device)
    for i, c in enumerate(completions):
        ids[i, : len(c)] = torch.tensor(c, device=device)
        mask[i, : len(c)] = 1.0
    return ids, mask


def logps(model, prompt_ids: torch.Tensor, completion_ids: torch.Tensor,
          temperature: float = 1.0) -> torch.Tensor:
    """Log-probability of every completion token ([n, T]) given one prompt
    ([1, P]), with the prompt computed once and gradients through all of it."""
    n = completion_ids.shape[0]
    pre = model(input_ids=prompt_ids, use_cache=True)
    name, cache = _cache_of(pre)
    _fork(cache, n, prompt_ids.device)
    first = pre.logits[:, -1:].expand(n, -1, -1)
    if completion_ids.shape[1] > 1:
        rest = model(input_ids=completion_ids[:, :-1], use_cache=True, **{name: cache}).logits
        logits = torch.cat([first, rest], 1)
    else:
        logits = first
    lp = torch.log_softmax(logits.float() / temperature, -1)
    return lp.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)


def backward(model, prompt_ids: torch.Tensor, completion_ids: torch.Tensor, loss_of,
             temperature: float = 1.0) -> torch.Tensor:
    """`loss_of(logps(...)).backward()`, with the prompt under gradient checkpointing.

    Without it the prompt's activations stay alive until the backward pass: 23 GiB
    for a 900-token prompt at 1 pass, out of memory at 3 (results/step3.md). The
    library cannot checkpoint a layer that writes the cache (the backward replay
    would write it twice), so the backward is split where the prompt and the
    completions meet, the cache:

    1. The prompt, checkpointed, into a cache the layers may keep.
    2. That cache's tensors and the prompt's last logits, detached into leaves.
       The completions run against them without checkpointing (a few tokens a
       row) and their loss goes backward: the completions' share of the
       gradient, and the gradient at every leaf.
    3. The cache put back as it stood when the first layer ran (the model adds a
       copy of the loop layers' slots per extra pass before that), so that each
       layer's replay reads what it read the first time, and the leaves'
       gradients sent back through the prompt. Each layer call reads only its
       own slot, so the cache is put back again after every replay: what a
       replay writes there (keys, values, convolution states) is built from
       that layer's recomputed activations and would hold them all to the end
       of the backward pass, about 0.55 GiB a layer call for a 776-token prompt
       on the GPU (scripts/step3_memory.py).

    The chain rule through the cache makes this the same gradient as `logps`
    followed by `.backward()`. Returns the loss, detached. Models without
    checkpointing turned on get the same gradient and no memory saving."""
    from transformers import DynamicCache
    from transformers.modeling_layers import GradientCheckpointingLayer

    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    config = model.config.get_text_config()
    cache, start, replaying = DynamicCache(config=config), [], []

    def snapshot(module, args, kwargs):  # a hook runs outside the checkpoint: not on replay
        if not start and kwargs.get("cache") is cache:
            start.append(copy.deepcopy(cache))

    def put_back():
        cache.__dict__.clear()
        cache.__dict__.update(copy.deepcopy(start[0]).__dict__)

    checkpoint = getattr(layers[0], "_gradient_checkpointing_func", None) if layers else None

    def checkpoint_and_put_back(fn, *args):
        def run(*a):
            try:
                return fn(*a)
            finally:
                if replaying:
                    put_back()
        return checkpoint(run, *args)

    attrs = {"_can_checkpoint_with_cache": True}
    if checkpoint is not None:
        attrs["_gradient_checkpointing_func"] = checkpoint_and_put_back
    hooks = [m.register_forward_pre_hook(snapshot, with_kwargs=True) for m in layers]
    try:
        with _set(layers, **attrs):
            pre = model(input_ids=prompt_ids, cache=cache, use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    leaves = _Leaves()
    first = leaves(pre.logits[:, -1:])
    shared = leaves.copy_cache(cache)
    n = completion_ids.shape[0]
    _fork(shared, n, prompt_ids.device)
    logits = first.expand(n, -1, -1)
    if completion_ids.shape[1] > 1:
        with _set(layers, gradient_checkpointing=False):
            rest = model(input_ids=completion_ids[:, :-1], cache=shared, use_cache=True).logits
        logits = torch.cat([logits, rest], 1)
    lp = torch.log_softmax(logits.float() / temperature, -1)
    loss = loss_of(lp.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1))
    loss.backward()
    if start:
        put_back()
    replaying.append(True)
    leaves.send_back()
    return loss.detach()


class _Leaves:
    """Graph tensors swapped for detached leaves, and their gradients sent back."""

    def __init__(self):
        self.pairs = []

    def __call__(self, t):
        if not (isinstance(t, torch.Tensor) and t.requires_grad):
            return t
        leaf = t.detach().requires_grad_()
        self.pairs.append((t, leaf))
        return leaf

    def _swap(self, v):
        if isinstance(v, (list, tuple)):
            return type(v)(self._swap(x) for x in v)
        if isinstance(v, dict):
            return {k: self._swap(x) for k, x in v.items()}
        return self(v)

    def copy_cache(self, cache):
        """A shallow copy of `cache` whose layers hold leaves in place of its tensors."""
        out = copy.copy(cache)
        out.layers = []
        for layer in cache.layers:
            c = copy.copy(layer)
            for k, v in vars(layer).items():
                setattr(c, k, self._swap(v))
            out.layers.append(c)
        return out

    def send_back(self):
        sent = [(t, leaf.grad) for t, leaf in self.pairs if leaf.grad is not None]
        if sent:
            torch.autograd.backward([t for t, _ in sent], [g for _, g in sent])


@contextlib.contextmanager
def _set(modules, **attrs):
    """Instance attributes set on every module for the block, then put back."""
    missing = object()
    old = [{k: m.__dict__.get(k, missing) for k in attrs} for m in modules]
    for m in modules:
        for k, v in attrs.items():
            setattr(m, k, v)
    try:
        yield
    finally:
        for m, saved in zip(modules, old, strict=True):
            for k, v in saved.items():
                if v is missing:
                    delattr(m, k)
                else:
                    setattr(m, k, v)


def advantages(rewards: torch.Tensor) -> torch.Tensor:
    """TRL's `scale_rewards="group"`: centred on the group mean and divided by
    the group's standard deviation plus 1e-4. All zero when the group agrees."""
    if rewards.numel() < 2:
        return torch.zeros_like(rewards)
    return (rewards - rewards.mean()) / (rewards.std() + 1e-4)


def loss(token_logps: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor,
         prompts_per_step: int) -> torch.Tensor:
    """One prompt's share of the step's loss: minus the weighted log-probability
    of its completion tokens, averaged over those tokens (TRL's `dapo`
    normaliser with one prompt a generation), then over the step's prompts."""
    per_token = -(weights.unsqueeze(1) * token_logps) * mask
    return per_token.sum() / mask.sum().clamp(min=1.0) / prompts_per_step
