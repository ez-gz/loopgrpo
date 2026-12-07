"""Build a tiny random-weight copy of the looped model: the same classes, layer
count, loop layers, tokenizer and chat template, with small dimensions.

    python scripts/tiny_inkling.py runs/tiny_inkling

It answers nothing correctly. Its use is to run the real training config end to
end on a laptop or a small GPU, so that loading, the pass count, the LoRA
targets, generation, the loss and the adapter save are exercised before any
paid GPU time:

    python -m loopgrpo.train_grpo --config configs/phase4_draft.yaml \
        --set model.id=runs/tiny_inkling --set model.revision=null \
        --max-steps 2 --heldout-limit 4 --no-track --name p4_tiny

Downloads only the config and tokenizer of the pinned model (a few MB).
"""
import sys

import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

REPO, REV = "thinkingmachines/TML-d24-varloop-research", "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"


def tiny_config():
    cfg = AutoConfig.from_pretrained(REPO, revision=REV)
    t = cfg.text_config
    t.hidden_size = 48
    t.num_attention_heads = t.swa_num_attention_heads = 3
    t.num_key_value_heads = t.swa_num_key_value_heads = 1
    t.head_dim = t.swa_head_dim = 16
    t.moe_intermediate_size = 32
    t.n_routed_experts = 8
    t.num_experts_per_tok = 2
    t.dtype = cfg.dtype = "float32"
    cfg.vision_config.text_hidden_size = t.hidden_size
    # The real checkpoint stores its experts quantized; this copy is dense.
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    return cfg


def main(out: str) -> None:
    cfg = tiny_config()
    torch.manual_seed(0)
    model = getattr(transformers, cfg.architectures[0])(cfg)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(REPO, revision=REV).save_pretrained(out)
    print(f"{type(model).__name__}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
