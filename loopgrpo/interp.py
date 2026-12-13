"""Pass-resolved readouts of the looped model, and the intervention its
architecture makes complete: replacing what a pass inherits (docs/interp_plan.md).

Every pass after the first restarts from the pre-loop residual stream and gets
the previous pass only through the "messages" each loop layer builds from it
(`Inkling2LoopMessageAttentionResidual`). So a pass's messages are everything
it inherits, and swapping them is a full intervention on that inheritance.

    with Recorder(model, positions=[n - 1], spans=line_spans) as rec:
        model(input_ids=ids, use_cache=False)
    rec.resid[(layer, call)]     # [positions, hidden]: the layer's output
    rec.routes[(layer, call)]    # [positions, top_k]: the experts it chose
    rec.attn[(layer, call)]      # [positions, heads, spans]: attention mass on each span
    rec.depth[(loop_layer, p)]   # [positions, 4, snapshots]: what pass p's messages read

`call` counts a layer's calls in the forward. A loop layer is called once a
pass, so for layers loop_layer_index_start .. end - 1 it is the pass number;
every other layer is called once. `p` (pass 2 on) is the pass the messages feed.

Pass `replace={(loop_layer, p): messages}` to give pass p's loop layer the
messages of another run, as captured with `capture={(loop_layer, p), ...}`
into `rec.messages`. Messages are [batch, tokens, 4, hidden], so donor and
receiver must have the same tokenised length. A replacement may instead be a
function of the layer's own messages that returns the ones to use: a splice.

Keys `("heads", layer, call)` do the same for a layer's attention heads: what
its output projection reads, after the gate, [batch, tokens, heads * head_dim]
with head h in columns h * head_dim .. (h + 1) * head_dim. Captured into
`rec.messages` under the same key; replaced by a tensor or a function of it.

Keys `("resid", layer, call)` replace a layer's output, the residual stream
[batch, tokens, hidden], by a tensor or a function of it (steering); the
records then read the replaced state.

With `rows=True` every record keeps the batch dimension first ([batch,
positions, ...]), for a batch of runs of one prompt under different
replacements. `positions` may then be a list per row instead, for a batch of
different prompts (right-padded: the model is causal, so padding cannot reach
the positions read); attention spans are not read then.

One forward, one prompt: the recorder counts calls, so it is built per forward.
"""
import torch


def text_model(model):
    """The module that runs the layers and builds the messages."""
    return next(m for m in model.modules() if hasattr(m, "message_input") and hasattr(m, "layers"))


class Recorder:
    def __init__(self, model, positions: list, spans: list[tuple[int, int]] | None = None,
                 capture: set | None = None, replace: dict | None = None, rows: bool = False):
        self.lm = text_model(model)
        cfg = self.lm.config
        self.loop = range(cfg.loop_layer_index_start, cfg.loop_layer_index_end)
        self.positions, self.spans, self.rows = list(positions), spans, rows
        self.index = None  # [rows, positions]: each row's own positions
        if positions and isinstance(positions[0], (list, tuple)):
            if not rows or spans is not None:
                raise ValueError("positions per row need rows=True and no spans")
            self.index = torch.tensor([list(p) for p in positions])
        self.capture, self.replace = set(capture or ()), dict(replace or {})
        self.resid, self.routes, self.attn, self.depth, self.messages = {}, {}, {}, {}, {}
        self.calls, self.message_calls, self.handles = {}, {}, []

    def __enter__(self):
        heads = {k[1] for k in self.capture | set(self.replace) if k[0] == "heads"}
        for i, layer in enumerate(self.lm.layers):
            self.handles.append(layer.register_forward_pre_hook(self._count(i)))
            if i in heads:
                self.handles.append(layer.self_attn.o_proj.linear.register_forward_pre_hook(self._heads(i)))
            self.handles.append(layer.register_forward_hook(self._resid(i)))
            self.handles.append(layer.self_attn.register_forward_hook(self._attn(i)))
            for m in layer.modules():
                if type(m).__name__.endswith("TopKRouter"):
                    self.handles.append(m.register_forward_hook(self._route(i)))
        self.handles.append(self.lm.message_input.register_forward_hook(self._message, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def _key(self, i):
        return (i, self.calls[i])

    def _count(self, i):
        def hook(module, args):
            self.calls[i] = self.calls.get(i, 0) + 1
            self.batch = args[0].shape[0]
        return hook

    def _take(self, t):
        """t [batch, tokens, ...] at the positions read."""
        if self.index is not None:
            idx = self.index.to(t.device)
            return t[torch.arange(len(idx), device=t.device)[:, None], idx]
        return t[:, self.positions] if self.rows else t[0, self.positions]

    def _at(self, t):
        return self._take(t).detach().float().cpu()

    def _resid(self, i):
        def hook(module, args, out):
            h, key = out[0] if isinstance(out, tuple) else out, ("resid", i, self.calls[i])
            rep = self.replace.get(key)
            if rep is not None:
                h = rep(h) if callable(rep) else rep.to(h.device, h.dtype)
            self.resid[self._key(i)] = self._at(h)
            if rep is None:
                return None
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return hook

    def _attn(self, i):
        def hook(module, args, out):
            w = out[1]  # [batch, heads, queries, keys], sink mass already left out
            if w is None or self.spans is None:
                return
            q = w[:, :, self.positions].float()  # [batch, heads, positions, keys]
            mass = torch.stack([q[..., a:b].sum(-1) for a, b in self.spans], -1).transpose(1, 2)
            self.attn[self._key(i)] = (mass if self.rows else mass[0]).cpu()  # [positions, heads, spans]
        return hook

    def _heads(self, i):
        def hook(module, args):
            key, x = ("heads", i, self.calls[i]), args[0]
            if key in self.capture:
                self.messages[key] = x.detach().cpu()
            if key in self.replace:
                rep = self.replace[key]
                return (rep(x) if callable(rep) else rep.to(x.device, x.dtype),)
            return None
        return hook

    def _route(self, i):
        def hook(module, args, out):
            idx = out[2].reshape(self.batch, -1, out[2].shape[-1])  # [batch, tokens, top_k]
            self.routes[self._key(i)] = self._take(idx).cpu()
        return hook

    def _message(self, module, args, kwargs, out):
        block_states, partial, loop_layer = (list(args) + [kwargs.get(k) for k in
                                             ("block_states", "partial_block_states", "loop_layer_idx")])[:3]
        p = self.message_calls.get(loop_layer, 1) + 1  # messages feed passes 2, 3, ...
        self.message_calls[loop_layer] = p
        self.depth[(loop_layer, p)] = self._at(depth_weights(module, block_states, partial, loop_layer)[0])
        if (loop_layer, p) in self.capture:
            self.messages[(loop_layer, p)] = out.detach().cpu()
        if (loop_layer, p) in self.replace:
            rep = self.replace[(loop_layer, p)]
            return rep(out) if callable(rep) else rep.to(out.device, out.dtype)
        return None


def depth_weights(module, block_states, partial, loop_layer) -> tuple[torch.Tensor, torch.Tensor]:
    """What `Inkling2LoopMessageAttentionResidual` attends to: weights
    [batch, tokens, 4, snapshots] over the previous pass's block snapshots and
    its last state, one row per message (query, key, value, MLP), and the
    normalised snapshots they average. The module throws the weights away."""
    stacked = module.norm(torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float())
    query = module.query[loop_layer].float()  # [4, hidden]
    logits = torch.einsum("btsh,mh->btms", stacked, query) * stacked.shape[-1] ** -0.5
    return torch.softmax(logits, -1), stacked
