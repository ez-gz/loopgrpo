# Week-2 contract, v2

Written 2026-12-12, after step 5 (`results/step5.md`) and before any v2 run. It replaces
`docs/contract_week2.md` from step 6 on. Step 5's supervised result stands (+8.2 points
[+5.3, +11.0] on the primary pool at 3 passes: the task and adapter can move), and so do v1's
hypotheses, notation and rungs. What changes is how a GPU hour is spent.

Step 5 found three things:
- A step costs about twice what v1 priced.
- Most of that cost is idle decode: ~20,000 kernel launches a token at 3 passes.
- Most of each RL step's draws carry no signal: 68% of groups were all right or all wrong.

v2 attacks all three before buying more steps, more seeds and more eval items with the savings.
Changing anything below after a v2 run has started means saying so, with the reason, in that
step's gate report. Every step needs Griffin's go and ends with a gate report in `results/`.

## What changes, and why

| | v1 | v2 | Evidence |
|---|---|---|---|
| Completion cap | 32 tokens | 10 | Across step 5's 3,520 RL samples and 1,600 greedy eval answers, no parsed answer is longer than 7 tokens. A group decodes until its last completion stops, and early in RL 41% of groups ran to the cap. The cap changes no reward. |
| Sampling | 1 prompt a batch | 4 prompts a batch (`grpo.prompts_per_generation`, `prompt_step.sample_many`) | Decode is bound by kernel launches, not arithmetic, and the launch count does not depend on the batch. The distribution is unchanged: plain temperature sampling, the same stop tokens and cap. Prompts are left-padded, and on the tiny model each row's logits match the prompt run alone, at 1 and 3 passes, through the sliding window (`tests/test_prompt_step.py`). |
| Training stream | 480 items a rung, unscreened | 600 a rung, screened (below) | In the depth map's samples, 49% of stream items are 0/8 at 1, 3 and 5 passes alike, and none is 8/8 at all three. Dropping the 49% raises the mixed rate from 32% to 63% at 3 passes and from 12% to 23% at 1 pass. That estimate is optimistic: it is read on the samples that selected the items. |
| Steps | 60 (step 5), 100 (steps 6, 7) | 300, stream reshuffled each time it runs out, a checkpoint every 25 | Step 1's 30 steps and step 5's 60 are short for LoRA RL. Checkpoints make a killed job (step 5's fate) cost minutes, not the run, and let a finished run be lengthened (`--resume --max-steps`). |
| Learning rate | 1e-5, untested | swept: 1e-5, 3e-5, 1e-4 (step v2-1) | "LoRA Without Regret" (Thinking Machines, 2025) finds LoRA's best rate about 10× full fine-tuning's, for SFT and RL. 1e-5 is a full-fine-tuning rate. |
| Seeds | 1, more only for contrasts above 2σ | 3 for every RL arm at 1, 3 and 5 passes | H2 and H2b are differences of differences. One seed cannot say whether 5 points is depth or noise, and v1's 2σ rule needed σ from step 6 anyway. |
| Eval set | 200 a rung (800; pool 600), batch 4 | 750 a rung (3,000; pool 2,250), one batch size for every model, set at v2-0 | Paired interval ~±4 points on the pool → ~±2. Greedy stays: mean-of-8 is not uniformly sharper (paired t 7.9 vs 6.0 on 3→5 passes, but 12.5 vs 13.1 on 1→3 and 1.6 vs 4.7 on 4→5). |
| Depths | RL and supervised at 1, 3, 5 | RL at 1, 3, 5 and one past the plateau (6 or 7, seed 0); supervised at every depth 1–6 | The base curve is flat by 5 passes: a sixth moves pooled banks by at most 1 point (`results/depth_map.md`, addendum). The supervised curve is the backbone the RL gains are read against. A past-plateau arm asks whether training uses passes the base does not. |

### The screen

`configs/week2_screen.yaml` samples every stream item 8 times at temperature 1, capped at 10 tokens, at 1, 3 and 5 passes. It runs on the 64 GB machine's llama.cpp (Q8_0) through the queue, ~20 hours, free. An item is kept if any of the three depths gave a mixed group. Of the rest, a fixed 15% is kept, picked by a hash of the item id, so that a run can still show it learned an item the base never gets right. `train_groups.jsonl` labels every draw `mixed` or `no_signal`. The screen reads all three depths because a 5-pass-only screen would drop 26 of the 94 items that are mixed at 1 pass.

Every arm trains on the same kept items. Each still filters its own draws dynamically at its own depth. An item missing from the screen stops the run (`train_prompt.screen`), and `tests/test_week2_v2.py` checks that the screen and the training config name the same 4,800 items.

## Fixed for every run

| Setting | Value |
|---|---|
| Model, attention, trainer, adapter, objectives | as v1: `thinkingmachines/TML-d24-varloop-research` @ 422ff4f, BF16, dense experts, eager; `loopgrpo.train_prompt` with gradient checkpointing; LoRA r16 α32 on attention and experts; dapo loss, group-scaled rewards, beta 0 |
| Step | 8 prompts × 8 completions × 10 tokens, temperature 1. RL samples 4 prompts at a time and draws at most 32 a step. Supervised takes 8 prompts, unfiltered. |
| Length | 300 steps. A checkpoint every 25 steps and at the last. The final step is the readout: no checkpoint is selected by any eval. |
| Learning rate | per objective, from step v2-1 |
| Stream | `configs/week2_v2.yaml`: 8 rungs × 600 items, `train.seed_base: 100000`, screened. Lap 0 is the seed's shuffle; later laps are reshuffled by seed and lap. |
| Seeds | `seed` sets the LoRA init, the sampling and the stream order. Arms with the same seed share the stream order. |
| Eval | `stack_check tf`, greedy, 10 tokens, `configs/week2_v2_eval.yaml`, 750 a rung, at 1, 3 and 5 passes (and at the arm's own depth for 2, 4, 6 or 7). Every model is evaluated at the same batch size. Padding gives each row its own positions (`generate` derives them from the mask). |
| Dev set | `configs/week2_v2_dev.yaml`, 200 a rung from seed base 120000, sharing no problem with the eval set (tested). Used only by step v2-1. |
| Monitor | the trainer's held-out check (12 a rung) every 50 steps. A trace, never a readout. |
| Run card | git SHA, model revision, passes, seed, full config; a resumed run adds `runcard_resume<step>.json` |

## Contrasts

As v1, read on the 2,250-item primary pool (noref 6, 8, 14). Intervals are paired bootstraps over items, on the mean over seeds where an arm has three:

- **H1:** A^3_3 − B_3, and the same at 1 and 5.
- **H2a:** substitution, (A^1_1 − B_1) / (B_3 − B_1); and the gap after training, A^3_3 − A^1_1.
- **H2:** g_3 − g_1 and g_5 − g_3, where g_j = A^j_j − B_j.
- **H2b, unlock:** g_5 − g_3.
- **H3, transfer:** A^5_3 − A^1_3.

Each is computed for the supervised twins too. A contrast "moves" when the interval's lower end is above 0 **and** it exceeds twice the spread of the three seeds' values.

New, beside the primary contrasts:
- the supervised depth curve S^j_j − B_j, j = 1..6;
- the past-plateau arm's gain g_7 (or g_6) against g_5, where B barely moves;
- per arm, the training accuracy on `no_signal` items over steps: does RL learn items the base gets wrong at every depth?

v1's reporting lines stay: kept prompts by rung, the looped-layer share of the update norm, and noref accuracy by fault position.

## Steps

| Step | Runs | Decision rule | Predicted cost |
|---|---|---|---|
| v2-0 | `scripts/v2_bench.py`, one job. Sampling at 3 and 5 passes three ways (v1; the cap alone; v2). Backward peak memory at 5–8 passes. Eval at 5 passes, batch 4 vs 16. | The eval batch is 16 if its peak leaves 10% of the card free at 5 passes, else 4. The past-plateau depth is the deepest of 6 and 7 whose backward peak leaves 5% free; neither fits → no past-plateau arm. Steps v2-1 to v2-3 are re-costed from the measured times before asking for v2-1's go. | ~$2 |
| v2-1 | 3 passes, seed 0, 100 steps: RL and supervised at each of 1e-5, 3e-5 and 1e-4. Each read on the dev set at 3 passes. | Each objective takes its best dev-pool rate; a rate within 1.5 points of the best yields to the lower one. If supervised moves on dev and no RL rate does → stop and fix the RL signal before v2-2. The winners are resumed to 300 steps in v2-2 as the seed-0 3-pass arms. | ~$33 |
| v2-2 | Seed 0 everywhere. RL at 1 and 5, and the past-plateau depth; RL at 3 resumed. Supervised at 1, 2, 4, 5 and 6; supervised at 3 resumed. Base and every adapter evaluated. | H1–H3 read at one seed. If no RL arm moves at any depth (every interval includes 0), seeds would buy nothing: the gate report proposes what next instead of v2-3. | ~$165 |
| v2-3 | Seeds 1 and 2 for RL at 1, 3 and 5, and their evals. | none: the contrasts are read with three seeds. | ~$120 |

**Total: ~$320 predicted; ~$550 if sampling speeds up by less than 2×.** v2-0 replaces both figures with measured ones. The prediction comes from step 5's measured times:
- **RL draws:** a 3-pass draw cost 0.9 s plus 0.47 s per decoded token. With 10 tokens and 4 prompts sharing the decode, that is ~2 s a draw; ~14 draws a step at a 60% mixed rate, plus 30 s of backward, gives ~60 s a step against v1's ~150. Other depths are scaled by v1's ratios.
- **Supervised steps:** 15–50 s from 1 to 6 passes, unchanged by v2.
- **Evals:** 3,000 items at 1, 3 and 5 passes cost ~1 h a model at batch 4, less at 16.
- **Prices:** the RTX PRO 6000 at ~$3.90 an hour all in (step 5: $7.52 for ~1.9 h).

## Before any v2 GPU time (free, done or running)

- The cap, batched sampling, the screen filter, stream laps, and checkpoint/resume are in
  `loopgrpo/train_prompt.py` and `prompt_step.py`, with tests.
- `scripts/resume_smoke.sh` runs the v2 trainer end to end on the tiny model on CPU:
  - 4 straight steps against 2 + resume + 2;
  - every output must match but the timings.
- The screen is queued on the 64 GB machine (`queue-64gb`, jobs `week2_screen_smoke` and
  `week2_screen`). Its `items.csv` lands on `results-64gb` and is copied to
  `results/week2_screen/` before v2-1.
- Modal disabled the workspace when the month's free credit ran out (step 5). It needs a card or
  a spend limit before v2-0.

## Not in v2

- **Groups of 16:** the beta-binomial fit puts mixed groups at 38% vs 31% at 3 passes, a smaller
  gain than the screen's, for twice the decode.
- **CUDA-graph decode:** it needs a static cache for the looped model. It is the next speed lever
  if v2-0 shows decode still dominating.
- **Training on the chain bank:** rule B still excludes it; flat across depth.
- **8 passes:** projected ~97 GiB at the backward peak (step 3: 59.1, 73.8 and 83.5 GiB at 1, 3
  and 5 passes), over the card. v2-0 measures it.
- **The knowledge-bank control:** as v1.
