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
    out = model(input_ids=prompt_ids, use_cache=True)
    name, cache = _cache_of(out)
    _fork(cache, n, prompt_ids.device)
    logits = out.logits[:, -1].expand(n, -1)
    stop = torch.tensor(stop_ids, device=prompt_ids.device)
    done = torch.zeros(n, dtype=torch.bool, device=prompt_ids.device)
    tokens = []
    for _ in range(max_new_tokens):
        probs = torch.softmax(logits.float() / temperature, -1)
        nxt = torch.multinomial(probs.cpu(), 1, generator=generator).to(prompt_ids.device)
        tokens.append(nxt)
        done |= torch.isin(nxt.squeeze(1), stop)
        if bool(done.all()):
            break
        logits = model(input_ids=nxt, use_cache=True, **{name: cache}).logits[:, -1]
    rows = torch.cat(tokens, 1).tolist()
    return [_cut(r, stop_ids) for r in rows]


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
