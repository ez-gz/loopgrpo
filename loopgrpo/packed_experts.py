"""Load the looped model with its routed experts left as the checkpoint stores them.

The checkpoint holds the experts in 4 bits (NVFP4, layers 0 to 19) and 8 bits
(MXFP8, the last four layers): about 16 GB. Transformers unpacks them to dense
BF16 when it loads, about 49 GB, which no 64 GB machine can hold next to the
rest of the model. Here each expert stack stays packed in memory and one
expert's matrix is unpacked when a token is routed to it, so the whole model
takes about 20 GB.

The arithmetic is the library's own: the unpacking repeats
`Inkling2LoopDequantizeExperts` one expert at a time, and the forward pass is
the library's eager experts forward, reused unchanged. tests/test_packed_experts.py
holds the two to the same logits.

Inference only, for checks on a machine without a large GPU. Set `model.experts:
packed` in a config to use it.
"""
import contextlib
import functools
import json
import re
from pathlib import Path

import torch
from torch import nn

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
EXPERT_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight"
                        r"(_scale|_amax|_outer_scale_denominator)?$")


@functools.cache
def tables(device: str):
    """Lookup tables, float32 on `device`: the two E2M1 values of a packed byte,
    the value of a float8 (E4M3) bit pattern, and 2 ** (byte - 127)."""
    byte = torch.arange(256)
    e2m1 = torch.tensor(E2M1)
    pairs = torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1)
    f8 = byte.to(torch.uint8).view(torch.float8_e4m3fn).float()
    pow2 = torch.exp2(byte.float() - 127)
    return pairs.to(device), f8.to(device), pow2.to(device)


def as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


class PackedStack(nn.Module):
    """One expert stack as stored. `stack[e]` is expert e's dense matrix."""

    def __init__(self, weight, scale, amax=None, denominator=None, *, interleave: bool, dtype):
        super().__init__()
        self.nvfp4, self.interleave, self.dtype = amax is not None, interleave, dtype
        self.register_buffer("codes", as_bytes(weight), persistent=False)
        self.register_buffer("scale", as_bytes(scale), persistent=False)
        # Python floats, so a later `.to(dtype)` on the model cannot round them.
        self.factor = (amax.float() / denominator.float()).tolist() if self.nvfp4 else None

    def __getitem__(self, expert) -> torch.Tensor:
        e = int(expert)
        codes, scale = self.codes[e].long(), self.scale[e].long()
        pairs, f8, pow2 = tables(str(codes.device))
        if self.nvfp4:  # two 4-bit values per byte, a float8 scale per 16, a factor per expert
            values = pairs[codes].view(*scale.shape, 16) * f8[scale][..., None]
            values = values * self.factor[e]
        else:  # float8 values, a power-of-two scale per 32
            values = f8[codes].view(*scale.shape, 32) * pow2[scale][..., None]
        rows = codes.shape[0]
        values = values.reshape(rows, -1)
        if self.interleave:  # stored as (gate, up) row pairs; the model wants all gates, then all ups
            values = values.view(rows // 2, 2, -1).transpose(0, 1).reshape(rows, -1)
        return values.to(self.dtype)


@functools.cache
def _experts_class():
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m

    class PackedExperts(nn.Module):
        """Stands in for the model's experts module. No parameters of its own."""
        _is_hf_initialized = True  # nothing for the loader to initialise
        forward = m.Inkling2LoopExperts.forward.__wrapped__  # the eager forward, as written
        _apply_gate = m.Inkling2LoopExperts._apply_gate

        def __init__(self, config):
            super().__init__()
            self.num_experts = config.n_routed_experts
            self.act_fn = m.Inkling2LoopSoftcappedSwiGLU(config)
            self.gate_up_proj = self.down_proj = None  # set by attach()

    return m, PackedExperts


@contextlib.contextmanager
def swapped():
    """While open, the model builds with packed experts in place of dense ones."""
    m, packed = _experts_class()
    original, m.Inkling2LoopExperts = m.Inkling2LoopExperts, packed
    try:
        yield
    finally:
        m.Inkling2LoopExperts = original


def weight_files(repo: str, revision: str | None) -> dict:
    """Checkpoint key -> local file holding it."""
    from safetensors import safe_open
    from transformers.utils import cached_file

    index = cached_file(repo, "model.safetensors.index.json", revision=revision,
                        _raise_exceptions_for_missing_entries=False)
    if index is None:
        path = cached_file(repo, "model.safetensors", revision=revision)
        with safe_open(path, "pt") as f:
            return dict.fromkeys(f.keys(), path)
    names = json.loads(Path(index).read_text())["weight_map"]
    paths = {n: cached_file(repo, n, revision=revision) for n in set(names.values())}
    return {key: paths[name] for key, name in names.items()}


def attach(model, repo: str, revision: str | None, dtype) -> int:
    """Read every layer's packed expert tensors into the model. Returns bytes held."""
    from safetensors import safe_open

    files = weight_files(repo, revision)
    found = {}  # (layer, w13 or w2) -> {suffix: checkpoint key}
    for key in files:
        hit = EXPERT_KEY.search(key)
        if hit:
            found.setdefault((int(hit[1]), hit[2]), {})[hit[3] or ""] = key
    stacks = [mod for _, mod in model.named_modules() if type(mod).__name__ == "PackedExperts"]
    if len(stacks) * 2 != len(found):
        raise SystemExit(f"{len(stacks)} expert modules, but the checkpoint has {len(found)} expert "
                         "stacks: expected two per module")
    held, handles = 0, {}
    for layer, experts in enumerate(stacks):  # named_modules walks the layers in order
        for ours, theirs, interleave in (("gate_up_proj", "w13", True), ("down_proj", "w2", False)):
            keys = found[layer, theirs]
            if "_scale" not in keys:
                raise SystemExit(f"layer {layer}: {theirs} is stored dense, not packed: this "
                                 "checkpoint needs model.experts: dense")
            got = {suffix: handles.setdefault(files[key], safe_open(files[key], "pt")).get_tensor(key)
                   for suffix, key in keys.items()}
            stack = PackedStack(got[""], got["_scale"], got.get("_amax"),
                                got.get("_outer_scale_denominator"), interleave=interleave, dtype=dtype)
            setattr(experts, ours, stack)
            held += stack.codes.numel() + stack.scale.numel()
    return held


def load(mc: dict, config, cls):
    """`cls.from_pretrained` with packed experts. `mc` is the config's model block."""
    dtype = getattr(torch, mc.get("dtype", "float32"))
    config.get_text_config()._experts_implementation = "eager"
    with swapped():
        # Renaming the expert tensors keeps the loader from unpacking them; they
        # are then keys the model does not have, which it skips.
        model = cls.from_pretrained(mc["id"], revision=mc.get("revision"), config=config, dtype=dtype,
                                    key_mapping={r"mlp\.experts\.w": "mlp.experts.packed_w"})
    held = attach(model, mc["id"], mc.get("revision"), dtype)
    print(f"experts held packed: {held / 2**30:.1f} GiB", flush=True)
    return model
