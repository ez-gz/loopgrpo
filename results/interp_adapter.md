# Stage D: where the trained adapter acts

Stage D of `docs/interp_plan.md`, on the real model (Transformers, experts packed, this 32 GB Mac's GPU). Free; no paid compute. Tables: `results/interp_adapter/`.

**In short.**
- **The 1-pass adapter works in the loop layers.** With only loop layers 6–17 switched on, a1 keeps 0.83 of its effect on the right answer's log-probability (median 0.90). It also keeps 26 of the 36 sheets it fixes.
- **The layers after the loop carry almost none of it.** Layers 18–23, which write the answer, keep 0.05. Layers 0–5 keep 0.23.
- **Attention and the experts each carry part.** Attention alone keeps 0.50 and the experts alone 0.66. Their shares sum past 1, so they overlap rather than split the work.
- **Inside the loop it is spread out.** Layers 6–8, 9–11 and 12–14 each keep 0.26–0.30, and 15–17 keeps 0.12; these add up to about the whole loop. Per layer, the effect peaks mid-loop and fades toward the output.

## Setup

- **Adapter a1** (`runs/p3_smoke_p1/adapter`, not committed). The Phase-3 smoke run trained at 1 pass: GRPO, 30 steps, learning rate 1e-5, 8 prompts × 8 samples, on recheck_v2, recon and sudoku. It is LoRA r16 on attention q/k/v/o and on both expert stacks (gate_up and down) in every layer.
- **Sheets.** The 108 recheck sheets with the fault on the last line, from `configs/p1_twin_eval.yaml` (80 noref 3-line, 28 ref 4-line). On these, 1-pass training closed the 1→3-pass gap: closure 1.05 [0.81, 1.35] (`results/p1_twin.md`, addendum). Every run here is at 1 pass, a1's training depth.
- **Path.** `loopgrpo/packed_lora.py` runs the saved PEFT adapter as activations on the packed experts, attached by layer and part. On a tiny model it matches PEFT on dense experts. Base weights are BF16; attention factors run in FP32 and expert factors in BF16.
- **Conditions.** The whole adapter; only layers 0–5 (pre), 6–17 (loop) or 18–23 (post); only attention or only the experts, in all layers.
- **Measure.** Share of the whole adapter = (part − base) / (whole − base), per sheet, on the teacher-forced log-probability of the right answer. It is read over the 81 sheets where the whole adapter moves that log-probability by at least 1 nat. 0 is no effect and 1 is the whole adapter's effect.
- **"Fixed"** counts the sheets that are wrong under the base model and right under the condition. "Right" means teacher-forced greedy gives the answer's exact tokens.

**Check against the GPU runs.**

| | Mac right | GPU right | Same verdict |
|---|---:|---:|---:|
| base model | 14 | 19 | 99 of 108 |
| whole a1 | 50 | 59 | 91 of 108 |

- **The Mac's verdict is stricter than the GPU's.** The GPU parses a free 10-token answer and accepts any surface form; the Mac needs one exact form.
- **The disagreements are mostly close calls.** Under the whole adapter, 12 of 17 disagreeing sheets have log P between −0.6 and −2.6.
- **The adapter path carries the training.** On average, a1 lifts log P(right answer) by 2.48 nats (−5.45 → −2.97), and it fixes 36 sheets and breaks none.

## Round 1: layer ranges and parts

| a1 at 1 pass, 108 sheets | right | mean log P | share: mean (median), 81 sheets | fixed | broken |
|---|---:|---:|---|---:|---:|
| base model | 14 | −5.45 | 0 | 0 | 0 |
| whole adapter | 50 | −2.97 | 1 | 36 | 0 |
| **loop layers 6–17 only** | **40** | **−3.44** | **0.83 (0.90)** | **26** | 0 |
| layers 0–5 only | 22 | −4.90 | 0.23 (0.21) | 9 | 1 |
| layers 18–23 only | 17 | −5.34 | 0.05 (0.04) | 3 | 0 |
| experts only, all layers | 34 | −3.77 | 0.66 (0.73) | 20 | 0 |
| attention only, all layers | 31 | −4.24 | 0.50 (0.53) | 17 | 0 |

1. **The loop layers carry most of it.**
   - Loop layers 6–17 alone give 0.83 (median 0.90) and 26 of the 36 fixes.
   - Per layer, that is 0.069 a layer, against 0.039 for layers 0–5 and 0.009 for layers 18–23.
   - At 1 pass the loop layers run once, so here they are just the middle 12 layers. The adapter puts its effect in the layers the loop repeats at more passes.
2. **The output layers barely matter.** Layers 18–23 give 0.05 and fix 3 sheets. Whatever a1 changes, it changes upstream of the layers that write the answer.
3. **Attention and experts overlap.** Experts alone give 0.66 and attention alone 0.50. Their sum, 1.16, means the parts do not add. The layer ranges do not add either: pre + loop + post = 1.11. The parts are partly redundant: these shares rank them but do not split the effect.

## Round 2: inside the loop

| a1 at 1 pass, 108 sheets | right | mean log P | share: mean (median), 81 sheets | fixed | largest block on |
|---|---:|---:|---|---:|---:|
| loop layers 6–17 (round 1) | 40 | −3.44 | 0.83 (0.90) | 26 | |
| layers 6–8 only | 23 | −4.87 | 0.26 (0.24) | 9 | 24 sheets |
| layers 9–11 only | 22 | −4.80 | 0.27 (0.23) | 8 | 14 sheets |
| **layers 12–14 only** | 23 | −4.72 | **0.30 (0.27)** | 9 | **40 sheets** |
| layers 15–17 only | 18 | −5.20 | 0.12 (0.09) | 4 | 3 sheets |

4. **Within the loop, the blocks add up, and no block dominates.**
   - Layers 6–8, 9–11 and 12–14 each give 0.26–0.30, and 15–17 gives 0.12.
   - Their sum, 0.94 (median 0.80), is close to the whole loop's 0.83. Attention and experts did not add up this way (finding 3).
   - Layers 12–14 are the largest block on 40 of 81 sheets, and 6–8 on 24.
5. **The effect peaks mid-loop and fades toward the output.**

   | layers | 0–5 | 6–8 | 9–11 | 12–14 | 15–17 | 18–23 |
   |---|---:|---:|---:|---:|---:|---:|
   | share a layer | 0.04 | 0.09 | 0.09 | 0.10 | 0.04 | 0.01 |

   - Each layer's figure is its block's share divided by the block's size.
   - a1 changes the middle of the network most, and the six layers that write the answer least.
   - This is not the splice's layers 6–8. That was a different mechanism (messages between passes) on a different model state (3 passes, base weights).

## What this does and does not show

- **One small adapter.** a1 is a 30-step smoke run, not a week-2 adapter. Week 2's adapters (300 steps, three seeds) are the real test.
- **One depth, one fault position.** All runs are at 1 pass, on last-line faults, where a1 closed the depth gap. On earlier-line faults a1 closed only 0.19 of it, and these runs do not say why.
- **Activations, not weights.** This switches parts of the adapter on and off. It does not read the weight changes.
- **No messages at 1 pass.** The splice (`results/interp_pilot.md`) found that the inherited line enters through V and MLP messages into loop layers 6–8, at 3 passes. At 1 pass there are no messages, so this is a different mechanism. Testing the splice's prediction needs an adapter trained at 3 passes, run at 3 passes.
