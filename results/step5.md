# Step 5: does the task move, and does RL?

Review 2 (docs/reviews/2026-12-10-review-2.md), step 5, run to the week-2 contract
(`docs/contract_week2.md`): 3-pass arms, RL and supervised, seed 0, 60 steps; the base at 1, 3 and 5
passes and both adapters at 3, on the 800-item eval set. Stop rules: supervised under +8 points on
the 600-item primary pool (noref 6, 8 and 14) → the task or adapter is wrong, stop; supervised moves
and RL doesn't → fix the RL signal before step 6. "Moves" means the 95% interval's lower end is above
0. Budget ~$13.

**Answer: half read. Supervised clears the gate: +8.2 points [+5.3, +11.0] on the pool at 3 passes,
at least 6.3 of them wrong answers turned right rather than answers formatted better. The RL arm
stopped at step 18 of 60, when Modal disabled the workspace: the month's $30 free credit ran out
(metered $30.80, all of it this project's runs since Dec 10). There is no RL adapter, so H1 and the
second stop rule are unread.** The job cost $7.52 (Modal's billing report). Finishing step 5 means
rerunning `scripts/step5.sh`, which skips the finished stages and retrains RL: ~2.6 h, ~$11.

The step also found that week-2 steps cost about twice what the contract priced, and why (below).

## What ran

One Modal job on an RTX PRO 6000, `scripts/step5.sh` at commit b03ed67:

| stage | UTC | minutes |
|---|---|---|
| base eval, 800 items at 1, 3 and 5 passes | 17:17–17:33 | 15.5 |
| supervised, 60 steps at 3 passes | 17:33–18:07 | 34 |
| supervised adapter eval at 3 passes | 18:07–18:15 | 7.5 |
| RL, 60 steps at 3 passes | 18:15–19:04 | stopped at step 18 |
| RL adapter eval at 3 passes | not run | |

Readouts (`scripts/week2_summary.py`): `results/step5/accuracy.csv`, `contrasts.csv`,
`training.csv`; the RL run's 18 step lines are `results/step5/rl_partial_steps.csv`. Intervals are
95% paired bootstraps over items, 10,000 resamples.

## The base

| rung | 1 pass | 3 passes | 5 passes |
|---|---|---|---|
| noref 4 | 11.0% | 60.5% | 63.0% |
| noref 6 | 3.0% | 50.0% | 56.5% |
| noref 8 | 3.0% | 36.0% | 38.0% |
| noref 14 | 0.5% | 27.5% | 34.0% |
| primary pool (6, 8, 14) | 2.2% | 37.8% | 42.8% |

This is the depth map's pool (3%, 35% and 42% under llama.cpp Q8_0) to within 3 points, on new
items in BF16.

## Supervised at 3 passes

| rung | base | supervised | gain |
|---|---|---|---|
| noref 4 | 60.5% | 74.5% | +14.0 |
| noref 6 | 50.0% | 60.5% | +10.5 |
| noref 8 | 36.0% | 42.5% | +6.5 |
| noref 14 | 27.5% | 35.0% | +7.5 |
| primary pool | 37.8% | 46.0% | **+8.2 [+5.3, +11.0]** |

The gate passes on its point estimate, by 0.2 points; the interval's lower end is under +8. What the
gate guards against, a task or adapter that cannot move, is ruled out either way: the lower end is
+5.3.

On the pool the adapter wins 63 items and loses 14. Format could explain at most 11 of the wins:
the base's greedy answer failed to parse on 12 pool items (2.0%), all of them an answer followed by
more text ("336\n\nWait, let me re-evaluate…"), and the adapter got 11 of those right. So at least
+6.3 points are wrong answers turned right. The 96-item training monitor (all eight rungs) went
34.4% → 41.7% → 46.9% at steps 0, 50 and 60.

## RL at 3 passes, first 18 steps

Nothing here reads H1; that needs the adapter. What the partial run does show:

- **Kept prompts match the depth map.** 139 of 439 draws (32%) had mixed rewards, against the
  depth map's 32% at 3 passes. By rung, of the first 440 draws:

  | rung | drawn | kept | kept rate |
  |---|---|---|---|
  | noref 4 | 61 | 28 | 46% |
  | noref 6 | 56 | 18 | 32% |
  | noref 8 | 48 | 11 | 23% |
  | noref 14 | 49 | 15 | 31% |
  | noref 22 | 53 | 6 | 11% |
  | ref 4 | 55 | 24 | 44% |
  | ref 6 | 66 | 17 | 26% |
  | ref 8 | 52 | 21 | 40% |

- **Early RL teaches the model to stop after its answer.** Completions that ran on past the answer
  and failed to parse fell from 12.0% of samples (steps 1–6) to 6.4% (7–12) and 5.2% (13–18). This
  is a small part of the signal: 12 of the first 608 completions had the right number before running
  on, and no group was mixed on format alone. Under greedy decoding the base runs on for 2.0% of
  pool items, so format can move H1 by at most ~2 points.
- One gradient-norm spike (68.9 at step 14), clipped to 1.0 as every step is.

## Cost: twice the priced step time, and why

| step at 3 passes | priced (contract) | measured |
|---|---|---|
| supervised | ~14 s | 30 s |
| RL | ~116 s (25 draws) | 193 s (steps 1–6), 160 s (7–12), 124 s (13–18); ~25 draws |

The contract took its step times from step 3's 2-step probes, whose groups ended after a few tokens.
A group decodes until every one of its 8 completions has stopped, so one completion that runs on
costs the whole group the 32-token cap. In steps 1–6, 41% of groups ran to the cap (mean 16.3 tokens
decoded per group); by steps 13–18, 15% (8.8 tokens), and a draw fell from 8.5 s to 5.0 s.

A decode token costs ~0.3–0.38 s at 3 passes and batch 8, about 7 ms per layer call. That is
dispatch, not arithmetic: on the tiny copy of the model (same 24 layers, same code path, LoRA on),
one decode token dispatches 19,868 ops at 3 passes, 414 per layer call, and 31,594 at 5
(`scripts/decode_opcount.py`). At the 15–20 µs per op typical of eager PyTorch, that is 0.3–0.4 s a
token, the measured figure. The op count does not depend on the batch, so 32 rows should cost about
what 8 do (a prediction, not yet measured): the GPU idles through decode.

Re-costed at the measured rates (RL at 140–159 s a step at 3 passes; 5- and 1-pass rates scaled
from step 3's ratios):

| | contract | measured rates |
|---|---|---|
| step 5 | ~$13 | $7.52 so far, ~$11 to finish |
| step 6 (1 pass, 3 RL seeds and supervised) | ~$16 | ~$24 |
| step 7 (3 and 5 passes, seed 0) | ~$42 | ~$58–63 |

By my job-level count review 2 has spent ~$16.80 (the $9.30 before step 5 and $7.52 here), so steps
5–7 at seed 0 come to ~$110–115 of the $120. Step 7's extra seeds, which the contract buys for
contrasts above 2σ (~$60 more), no longer fit.

**Recommendation: speed up decode before step 7.** Step 6, at 1 pass, gains least from it. Two
levers, both leaving the sampling distribution unchanged (plain temperature sampling, the same stop
tokens and cap):

1. Decode several prompts' groups as one batch: 4 prompts × 8 completions should cost about what 8
   rows cost now, so sampling would fall ~3–4×. Prompts differ in length, so this needs left padding
   through the model's convolution and loop caches; on the tiny model, the batched logits must
   match batch-1 logits.
2. Capture the decode step as a CUDA graph, which removes most of the dispatch cost, but needs a
   static cache for the looped model.

Lever 1 is the smaller change. Either is checked on the tiny model first, then benchmarked
before/after in one short GPU job (under $1).

## To finish step 5

1. Re-enable the Modal workspace (a card, or a spend limit above the free credit). Griffin's call.
2. `env -u WANDB_API_KEY LOOPGRPO_TIMEOUT_MIN=300 uvx --from modal==1.7.0 modal run --detach
   scripts/modal_app.py::job --cmd scripts/step5.sh`: base, supervised and their evals are done on
   the volume and are skipped; RL retrains from step 0 and is evaluated; the readouts are rewritten
   with both arms.

## Files

`scripts/step5.sh`, `scripts/week2_summary.py`, `scripts/decode_opcount.py`,
`configs/week2.yaml`, `configs/week2_eval.yaml`, `results/step5/`.
