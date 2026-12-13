# Stage D: where the trained adapter acts

Stage D of `docs/interp_plan.md`, on the real model (Transformers, experts packed, this 32 GB Mac's GPU). Free; no paid compute. Tables: `results/interp_adapter/`.

**In short.**
- **The 1-pass adapter works in the loop layers.** With only loop layers 6–17 switched on, a1 keeps 0.83 of its effect on the right answer's log-probability (median 0.90). It also keeps 26 of the 36 sheets it fixes.
- **The layers after the loop carry almost none of it.** Layers 18–23, which write the answer, keep 0.05. Layers 0–5 keep 0.23.
- **Attention and the experts each carry part.** Attention alone keeps 0.50 and the experts alone 0.66. Their shares sum past 1, so they overlap rather than split the work.
- **Inside the loop it is spread out.** Layers 6–8, 9–11 and 12–14 each keep 0.26–0.30, and 15–17 keeps 0.12; these add up to about the whole loop. Per layer, the effect peaks mid-loop and fades toward the output.
- **At 3 passes, neither adapter acts where the splice reads the line.** For a3 and for a1 run at 3 passes, layers 6–8 keep 0.19–0.20 of the effect and layers 9–17 keep 0.55–0.62, so per layer they are even. Layers 18–23 keep 0.03 of a3's. Both effects are small (0.19 and 0.33 nats on average) and go both ways.

## Setup

- **Adapter a1** (`runs/p3_smoke_p1/adapter`, not committed). The Phase-3 smoke run trained at 1 pass: GRPO, 30 steps, learning rate 1e-5, 8 prompts × 8 samples, on recheck_v2, recon and sudoku. It is LoRA r16 on attention q/k/v/o and on both expert stacks (gate_up and down) in every layer.
- **Sheets.** The 108 recheck sheets with the fault on the last line, from `configs/p1_twin_eval.yaml`: 80 noref and 28 ref, of 3 to 14 lines (24 three-line, 40 four-line, 22 six-line, 18 eight-line, 4 fourteen-line). On these, 1-pass training closed the 1→3-pass gap: closure 1.05 [0.81, 1.35] (`results/p1_twin.md`, addendum). Rounds 1 and 2 run at 1 pass, a1's training depth; round 3 runs a3 at 3 passes.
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

## Round 3: the 3-pass adapter at 3 passes

**The test.**
- **Adapter a3** (`runs/p3_smoke/adapter`, not committed): a1's recipe, trained at 3 passes. It runs here at 3 passes on the same 108 sheets, so passes 2 and 3 get messages.
- **The prediction.** The splice found the inherited line read in loop layers 6–8 on six-line sheets, and in 6–8 and 9–17 alike on eight-line sheets (`results/interp_pilot.md`, findings 10 and 15). If a3 works by changing how that channel is read, layers 6–8 should carry more of its effect than their 3 of 12 loop layers.
- **Conditions.** The whole adapter; only the loop layers; only layers 6–8; only layers 9–17; only layers 18–23.

**Check against the GPU runs.** At 3 passes the two paths agree better than at 1 pass.

| at 3 passes | Mac right | GPU right | Same verdict |
|---|---:|---:|---:|
| base model | 59 | 57 | 102 of 108 |
| whole a3 | 67 | 65 | 104 of 108 |

**a3's effect is small and goes both ways.**
- It lifts the mean log P by 0.19 nats (−3.260 → −3.075). a1 at 1 pass lifted it by 2.48.
- 36 sheets move by 1 nat or more, 18 up and 18 down. a3 fixes 8 sheets and breaks none.
- The shares below are read over those 36 sheets, so they are noisier than rounds 1 and 2.

| a3 at 3 passes, 108 sheets | right | mean log P | share: mean (median), 36 sheets | fixed | broken |
|---|---:|---:|---|---:|---:|
| base model | 59 | −3.260 | 0 | 0 | 0 |
| whole adapter | 67 | −3.075 | 1 | 8 | 0 |
| loop layers 6–17 only | 63 | −3.160 | 0.65 (0.65) | 6 | 2 |
| layers 6–8 only | 60 | −3.258 | 0.19 (0.21) | 3 | 2 |
| **layers 9–17 only** | **65** | **−3.142** | **0.62 (0.79)** | **7** | 1 |
| layers 18–23 only | 59 | −3.244 | 0.03 (0.03) | 0 | 0 |

6. **The prediction fails: layers 6–8 carry only their size's share.**
   - Layers 6–8 alone give 0.19 (median 0.21), and layers 9–17 alone give 0.62 (median 0.79). Per layer that is 0.065 and 0.069.
   - Layers 6–8 give more than 9–17 on 9 of the 36 sheets.
   - On sheets of 6 or more lines, the kind the splice ran on, layers 6–8 give 0.09 and 9–17 give 0.60 (21 sheets). On 3- and 4-line sheets layers 6–8 give 0.34 (15 sheets).
   - Of the whole adapter's 8 fixes, layers 9–17 alone keep 6 and layers 6–8 keep 3.
7. **Layers 9–17 alone do about what the whole loop does.**
   - They give 0.62 against the loop's 0.65, and 65 right against 63.
   - The two blocks' shares sum to 0.81, past the loop's 0.65, so they overlap.
8. **Less of a3's effect sits in the loop than of a1's.**
   - The loop layers keep 0.65 of a3's effect at 3 passes, and 0.83 of a1's at 1 pass.
   - Layers 18–23 alone give 0.03 and keep none of the 8 fixes, as for a1 at 1 pass (0.05). Layers 0–5 were not run alone, and shares do not add (finding 3), so where the rest sits is open.

**What this says.** a3 does not act where the splice reads the line. That does not rule out the channel. The messages every loop layer reads at pass 2 are built from pass 1's states at the loop's block boundaries and from its final state. Layers 9–17 feed both, so an adapter there also changes what is written into the messages. This test places the adapter's weights; it does not trace the path their effect takes. That takes the splice run on a3.

## Round 4: the 1-pass adapter at 3 passes

**The test.** a1, trained at 1 pass, run at 3 passes with round 3's conditions. At 3 passes its effect can reach the messages, which it never saw in training. If round 3's split comes from training at 3 passes, a1 should split differently. The base model run is round 3's (same sheets, same passes).

**Check against the GPU runs.** Whole a1 at 3 passes: 67 right on the Mac and 70 on the GPU, the same verdict on 95 of 108.

**a1's effect at 3 passes is also small and goes both ways.** It lifts the mean log P by 0.33 nats (−3.260 → −2.928). 33 sheets move by 1 nat or more, 18 up and 15 down. It fixes 10 sheets and breaks 2.

| a1 at 3 passes, 108 sheets | right | mean log P | share: mean (median), 33 sheets | fixed | broken |
|---|---:|---:|---|---:|---:|
| base model | 59 | −3.260 | 0 | 0 | 0 |
| whole adapter | 67 | −2.928 | 1 | 10 | 2 |
| loop layers 6–17 only | 64 | −3.080 | 0.56 (0.77) | 7 | 2 |
| layers 6–8 only | 61 | −3.255 | 0.20 (0.16) | 4 | 2 |
| **layers 9–17 only** | 64 | −3.233 | **0.55 (0.71)** | 7 | 2 |

9. **a1 splits like a3.**
   - Layers 6–8 alone give 0.20 (median 0.16), and layers 9–17 alone give 0.55 (median 0.71). Per layer that is 0.066 and 0.062.
   - On sheets of 6 or more lines, layers 6–8 give 0.05 and 9–17 give 0.56 (16 sheets).
   - Layers 6–8 give more than 9–17 on 11 of the 33 sheets.
10. **Per layer, the loop is even in every run.**
    - Layers 6–8 and 9–17 carry about the same a layer for a1 at 1 pass (0.09 and 0.08, from round 2's blocks), a3 at 3 passes (0.065 and 0.069) and a1 at 3 passes (0.066 and 0.062).
    - Training depth does not move this, at least for these two small adapters.
    - The loop's share of a1 falls from 0.83 at 1 pass to 0.56 at 3 passes. Shares do not add, so this does not say where the rest went.

## What this does and does not show

- **One small adapter.** a1 is a 30-step smoke run, not a week-2 adapter. Week 2's adapters (300 steps, three seeds) are the real test.
- **One depth, one fault position.** All runs are at 1 pass, on last-line faults, where a1 closed the depth gap. On earlier-line faults a1 closed only 0.19 of it, and these runs do not say why.
- **Activations, not weights.** This switches parts of the adapter on and off. It does not read the weight changes.
- **No messages at 1 pass.** The splice (`results/interp_pilot.md`) found that the inherited line enters through V and MLP messages into loop layers 6–8, at 3 passes. At 1 pass there are no messages, so this is a different mechanism. Round 3 tests the prediction with a3 at 3 passes, where it fails (finding 6); a1 at 3 passes gives the same (round 4).
