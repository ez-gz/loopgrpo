"""Ops one decode token dispatches, on the tiny CPU copy of the model (results/step5.md).

    python scripts/decode_opcount.py

Kernel launches, not FLOPs, set decode time when a step's compute is tiny, so the
op count per layer call bounds the eager overhead on the GPU. Settings as the
trainer samples: LoRA (attention + experts), train mode, checkpointing on.
"""
from collections import Counter

import peft
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from loopgrpo import expert_lora
from loopgrpo import prompt_step as S
from loopgrpo import train_grpo as T


class Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[str(func.overloadpacket)] += 1
        return func(*args, **(kwargs or {}))


def decode_ops(model, passes, n=8, prompt_len=200):
    model.config.get_text_config().loop_num_passes = passes
    prompt = torch.randint(10, 1000, (1, prompt_len))
    with torch.no_grad():
        out = model(input_ids=prompt, use_cache=True)
        name, cache = S._cache_of(out)
        S._fork(cache, n, prompt.device)
        nxt = torch.randint(10, 1000, (n, 1))
        model(input_ids=nxt, use_cache=True, **{name: cache})  # warm
        c = Count()
        with c:
            model(input_ids=nxt, use_cache=True, **{name: cache})
    return c.ops


cfg = T.load_config("configs/week2.yaml")
mc = {**cfg["model"], "id": "runs/tiny_inkling", "revision": None, "dtype": "float32", "device": "cpu"}
base = T.load_model(mc)
text = base.config.get_text_config()
print("experts impl", getattr(text, "_experts_implementation", None),
      "loop", text.loop_layer_index_start, text.loop_layer_index_end)
rows = {}
for passes in (1, 3, 5):
    rows[("base eval", passes)] = decode_ops(base.eval(), passes)
model = peft.get_peft_model(base, T.lora_config(cfg["lora"]))
print("expert LoRA modules", expert_lora.install(model))
for passes in (1, 3, 5):
    rows[("lora eval", passes)] = decode_ops(model.eval(), passes)
model.train()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
for passes in (1, 3, 5):
    rows[("lora train+ckpt", passes)] = decode_ops(model, passes)
loop = text.loop_layer_index_end - text.loop_layer_index_start  # end is exclusive
for (kind, passes), ops in rows.items():
    calls = text.num_hidden_layers + loop * (passes - 1)
    total = sum(ops.values())
    print(f"{kind:16s} passes {passes}: {total:6d} ops a decode token, {total / calls:5.0f} a layer call ({calls} calls)")
print("top ops, lora train+ckpt at 3 passes:", rows[("lora train+ckpt", 3)].most_common(12))
