# FlexAttention for the looped model: before and after

**The fused kernel makes the whole model 1.3–1.56× faster at 3 passes, and its numbers are as
close to the library's as the library is to itself.** Prefill is 1.40–1.56× faster and needs half
the memory. A LoRA training forward and backward is 1.30–1.43× faster and needs 6–12% less
memory. The attention operation alone is 2–3.6× faster forward, 1.9–2.5× faster forward and
backward, and needs 5–7× less memory. Measured on Modal's RTX PRO 6000 (96 GB), torch 2.15, for
$0.64 (`scripts/flex_gpu_check.sh`, commit `b12a551`).

Turn it on with `--set model.attention=flex` on any trainer or `stack_check`. Eager stays the
default. A real training step has not been timed with it yet; that is the next probe row.

## What changed

Transformers 5.26 runs this model's attention eager only. Each layer builds the full
`[batch, heads, query, key]` score matrix, adds a relative-position bias gathered to the same
shape, concatenates a sink column and takes the softmax in float32. At 2,662 tokens that matrix
dominates memory: it is why Phase 3 could not generate for two prompts at once.

`loopgrpo/flex_attn.py` routes the sequence attention through `torch.nn.attention.flex_attention`
(compiled on GPU):

- **The bias** becomes a `score_mod` that reads a `[batch, heads, query, 1024]` table. That is the
  library's own projection, before its gather.
- **Causal, sliding-window and padding masks** become one block mask, built once per mask tensor.
- **The sink** is applied after the kernel, as `out × sigmoid(lse − sink)`. That equals the
  library's concatenate-then-drop-the-column.

Query blocks under 128 tokens (decoding one token at a time against the cache) and the
depth-wise residual attention keep the eager path.

## Whole model, 3 passes

The real checkpoint has LoRA rank 16 on attention and experts, as the trainers set it. It runs
in BF16 with gradient checkpointing, and logits are kept for 32 positions. "train" is a forward
and a backward through a stand-in loss. Each number is the median of 3 runs after 2 warm-up runs,
so compile time is excluded (`results/flex_attn/model.csv`).

| Work | Tokens | Rows | Eager s | Flex s | Speedup | Eager GiB | Flex GiB |
|---|---|---|---|---|---|---|---|
| prefill | 1,907 | 8 | 4.29 | 3.07 | 1.40× | 14.3 | 8.7 |
| prefill | 2,662 | 8 | 6.70 | 4.30 | 1.56× | 25.0 | 12.2 |
| train | 1,907 | 2 | 4.15 | 3.16 | 1.31× | 11.1 | 10.2 |
| train | 1,907 | 4 | 7.68 | 5.91 | 1.30× | 22.9 | 21.0 |
| train | 2,662 | 2 | 6.06 | 4.24 | 1.43× | 16.5 | 14.5 |
| train | 2,662 | 4 | 12.04 | 8.40 | 1.43× | 33.8 | 29.8 |

1,907 tokens is the median training prompt and 2,662 the longest. Memory is the peak above what was
allocated before the timed runs (the loaded model and its gradients). Training memory falls less than prefill memory because, with checkpointing, the
peak is set by recomputation and the MoE, not by the score matrix alone.

## One attention layer

One layer at the real dimensions (24 query heads, 8 KV heads, head size 128, bias extent 1,024,
window 1,024), with a 2,662-token prompt (`results/flex_attn/layer.csv` has 1,907 tokens and
every row count):

| Layer | Rows | Forward | Forward + backward | Memory, forward + backward |
|---|---|---|---|---|
| sliding | 1 | 8.2 → 4.0 ms (2.0×) | 21.3 → 11.1 ms (1.9×) | 3.3 → 0.6 GiB |
| sliding | 4 | 32.9 → 9.3 ms (3.6×) | 86.8 → 34.4 ms (2.5×) | 12.8 → 2.3 GiB |
| sliding | 16 | 127.6 → 38.0 ms (3.4×) | 347.0 → 141.4 ms (2.5×) | 50.6 → 9.2 GiB |
| full | 1 | 8.4 → 4.6 ms (1.8×) | 22.5 → 12.2 ms (1.8×) | 3.4 → 0.8 GiB |
| full | 4 | 34.8 → 12.7 ms (2.7×) | 92.3 → 44.0 ms (2.1×) | 13.4 → 3.0 GiB |
| full | 16 | 135.0 → 51.1 ms (2.6×) | 368.7 → 179.8 ms (2.1×) | 53.1 → 11.6 GiB |

## Does it compute the same thing

- **Tests** (`tests/test_flex_attn.py`: 7 run on CPU, and 2 gradient tests run on Modal's GPU):
  - logits equal eager to 1e-5 at 1 and 3 passes, with left padding and sequences longer than
    both the window and the bias extent;
  - cached greedy decoding gives the same tokens and scores;
  - on the GPU, every parameter gradient of the small test model equals eager's to rtol 1e-4
    at 1 and 3 passes.
- **Real model, BF16** (`results/flex_attn/model_check.json`). Two rows of 1,907 tokens at
  3 passes, flex against eager. The noise floor is eager against itself with only the batch shape
  changed:

  | | Flex vs eager | Eager vs eager, batch shape changed |
  |---|---|---|
  | largest logit difference | 1.16 | 1.05 |
  | LoRA gradient, relative difference | 0.071 | 0.073 |

  Flex moves the numbers as much as changing the batch shape does. The cosine in that file reads
  1.003, which is float32 rounding over the whole gradient. The bench now computes it in float64.

## What it should buy a training step (not yet measured)

- **Today's trainer** spends most of a 3-pass step (165–205 s) in the forward and backward over
  64 sequences of about 2,000 tokens. The table puts that part at about 1.3–1.4× faster.
- **Prefill memory halves.** That may lift the one-prompt-per-generation limit Phase 3 hit.
- **The prompt-once step** computes each prompt once. Flex speeds up that one forward and backward.
- **Risk to measure:** prompt lengths vary from step to step. Compiling with dynamic shapes should
  avoid a recompile per length, but the bench used fixed lengths.

The next step-3 probe row times a real step with `model.attention=flex` on both trainers.
