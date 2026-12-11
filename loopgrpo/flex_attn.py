"""FlexAttention for the looped model's attention layers.

The library runs this model's attention eagerly only (`_supports_sdpa`,
`_supports_flash_attn` and `_supports_flex_attn` are all False). For every
sequence, each layer builds the full query-by-key score matrix, a relative-
position bias of the same size gathered from a per-query table, the mask, and
a 32-bit copy of all of it for the softmax that includes the sink logit. At a
1,900-token prompt and 24 heads that is about 1 GB of temporaries per sequence
per layer. It is what capped Phase 3 at 8 sequences per generation round
(results/phase3.md).

`install(model)` sends long query blocks through torch's FlexAttention
instead: one fused kernel that adds the bias from the per-query table as it
computes each score (`score_mod`), skips the key blocks the mask rules out
(causal, plus the 1,024-token window of 20 of the 24 layers), and never builds
the score matrix. The sink is one extra logit per query with a zero value, so
softmax over [scores, sink] is softmax over the scores times
sigmoid(lse - sink), where lse is the kernel's log-sum-exp of the scores.

Short query blocks (decoding, and the completion tokens in
prompt_step.logps) keep the library's eager path. The matrix there is a few
rows by the key length and costs little.

Nothing in the library is edited. Each bias module returns its table and the
distances instead of the gathered bias (`RelTable`), and a registered
attention implementation, "loop_flex", consumes them. Its masks are the
library's eager masks, so both paths apply the same mask.

On CPU, torch's FlexAttention has no backward pass, so CPU use is forward-only
(the tests). On a GPU the kernel is compiled once per shape class
(`dynamic=True`).
"""
import dataclasses
import types
import weakref

import torch
from torch.nn.attention.flex_attention import AuxRequest, create_block_mask, flex_attention
from transformers import AttentionInterface, PretrainedConfig
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
from transformers.models.inkling2_loop import modeling_inkling2_loop as M

NAME = "loop_flex"
# Query blocks shorter than this take the eager path. Tests lower it to reach
# the kernel with tiny inputs.
MIN_FLEX_Q = 128


@dataclasses.dataclass
class RelTable:
    """The relative-position bias before the gather: `table[b, h, i, d]` is the
    bias query i gives a key d positions back; `distance[i, j]` is query i's
    position minus key j's."""

    table: torch.Tensor  # [batch, heads, q_len, rel_extent]
    distance: torch.Tensor  # [q_len, kv_len]

    def dense(self) -> torch.Tensor:
        """The bias the library's module returns, [batch, heads, q_len, kv_len]."""
        extent = self.table.shape[-1]
        index = self.distance.clamp(0, extent - 1).expand(*self.table.shape[:2], -1, -1)
        bias = self.table.gather(-1, index)
        return bias.masked_fill((self.distance < 0) | (self.distance >= extent), 0.0)


def _table_forward(self, hidden_states, relative_distance, position_ids):
    """`Inkling2LoopRelativePositionBias.forward` up to the gather."""
    states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
    states = self.norm(states, position_ids)
    return RelTable((states @ self.proj).transpose(1, 2), relative_distance)


_compiled = None


def _kernel(device: torch.device):
    """Compiled FlexAttention on a GPU; the uncompiled reference on CPU, which
    is exact but materializes everything and has no backward."""
    global _compiled
    if device.type == "cpu":
        return flex_attention
    if _compiled is None:
        _compiled = torch.compile(flex_attention, dynamic=True)
    return _compiled


class _BlockMasks:
    """One block mask per mask tensor. Every layer of one attention type gets
    the same mask tensor within a forward (and again when gradient
    checkpointing recomputes it), so the block mask is built once per type and
    forward. The cache holds the mask weakly and matches it by identity: a new
    forward's mask is a new tensor, never a stale hit."""

    def __init__(self):
        self._entries: list[tuple[weakref.ref, torch.nn.attention.flex_attention.BlockMask]] = []

    def get(self, attention_mask: torch.Tensor, q_len: int, kv_len: int):
        self._entries = [(r, bm) for r, bm in self._entries if r() is not None]
        for ref, block_mask in self._entries:
            if ref() is attention_mask:
                return block_mask
        allowed = attention_mask[:, 0] == 0  # eager masks: 0 attends, the dtype's minimum does not
        batch = allowed.shape[0]

        def mask_mod(b, h, q, k):
            return allowed[b if batch > 1 else 0, q, k]

        block_mask = create_block_mask(mask_mod, batch, None, q_len, kv_len, device=attention_mask.device)
        self._entries.append((weakref.ref(attention_mask), block_mask))
        return block_mask


_block_masks = _BlockMasks()


def attention(module, query, key, value, attention_mask, scaling, dropout=0.0,
              position_bias=None, sinks=None, **kwargs):
    """Drop-in for the modeling file's `eager_attention_forward`, taking the
    bias as a RelTable. Returns ([batch, q_len, heads, head_dim], None)."""
    long = query.shape[2] >= MIN_FLEX_Q
    if not long or attention_mask is None or dropout or not isinstance(position_bias, RelTable):
        bias = position_bias.dense() if isinstance(position_bias, RelTable) else position_bias
        return M.eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout,
                                         position_bias=bias, sinks=sinks, **kwargs)
    q_len, kv_len = query.shape[2], key.shape[2]
    table, extent = position_bias.table, position_bias.table.shape[-1]
    # get_relative_distance builds distance[i, j] = offset + i - j from two aranges
    offset = position_bias.distance[0, 0]

    def score_mod(score, b, h, q, k):
        d = offset + q - k
        bias = table[b, h, q, d.clamp(0, extent - 1)]
        return score + torch.where((d >= 0) & (d < extent), bias, 0.0)

    block_mask = _block_masks.get(attention_mask, q_len, kv_len)
    out, aux = _kernel(query.device)(query, key, value, score_mod=score_mod, block_mask=block_mask,
                                     scale=scaling, enable_gqa=True, return_aux=AuxRequest(lse=True))
    if sinks is not None:
        keep = torch.sigmoid(aux.lse.float() - sinks.squeeze(-1).float())
        out = (out.float() * keep.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def install(model) -> int:
    """Route the model's attention through `attention`; returns how many
    attention layers now get a RelTable. Idempotent."""
    AttentionInterface.register(NAME, attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, eager_mask)
    n = 0
    for m in model.modules():
        if isinstance(m, M.Inkling2LoopRelativePositionBias):
            m.forward = types.MethodType(_table_forward, m)
            n += 1
    configs = {id(model.config): model.config}
    configs.update({id(m.config): m.config for m in model.modules()
                    if isinstance(getattr(m, "config", None), PretrainedConfig)})
    for cfg in configs.values():
        cfg._attn_implementation = NAME
    return n
