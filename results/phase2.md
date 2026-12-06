# Phase 2: the GRPO loop on a small model

**Gate 2: PASS on every check but one, which needs a decision**

| Check | Result | Detail |
|---|---|---|
| Held-out reward rises at least 10 points over the base model | pass | `phase2_small`: 13.0% to 71.0% on 200 held-out items (+58.0 points; mean of the last three evals 71.3%) |
| Every rollout appears in Weave with all fields filled | pass | `phase2_small`: 6400 of 6400 rollouts in Weave; empty fields: none |
| Both sanity checks pass | pass | zero reward: 100.0% equal-reward groups, largest weight change 0 over 10 steps; same seed: first batch `19602118d814c59c` twice (the item stream is covered by `tests/test_train_grpo.py`) |
| The Phase 4 config runs with only model id, device and pass count changed | partial | `p4_parity_fp16` ran 3 steps of `configs/phase4_draft.yaml`; it differs in `grpo.max_steps`, `model.dtype`, `model.id`, `model.passes`, `model.revision`, `name` |

The parity run changed `model.dtype` as well, which the gate does not allow. See the caveats.

## Runs

| Run | Learning rate | Steps | Held-out base | Held-out final | Rise | Last 3 evals | KL per token | Train reward, first 10 groups | Last 10 | Groups with no signal | Peak GPU GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `p2_seed_a` | 1e-05 | 1 | 0.0% | 0.0% | +0.0 | 0.0% | 0.0013 | 9.4% | 9.4% | 50.0% | 5.5 |
| `p2_seed_b` | 1e-05 | 1 | 0.0% | 0.0% | +0.0 | 0.0% | 0.0013 | 9.4% | 9.4% | 50.0% | 5.5 |
| `p4_parity_fp16` | 1e-05 | 3 | 18.8% | 18.8% | +0.0 | 18.8% | 0.0225 | 7.5% | 11.2% | 62.5% | 4.81 |
| `phase2_small` | 1e-05 | 200 | 13.0% | 71.0% | +58.0 | 71.3% | 0.5570 | 6.2% | 71.2% | 76.1% | 6.36 |
| `phase2_small_lr2e-4` | 0.0002 | 200 | 13.0% | 12.0% | -1.0 | 13.2% | 0.6418 | 5.0% | 10.0% | 89.2% | 6.36 |
| `phase2_small_lr5e-5` | 5e-05 | 200 | 13.0% | 70.5% | +57.5 | 67.8% | 2.6311 | 7.5% | 76.2% | 76.2% | 6.38 |
| `phase2_small_zero_reward` (zero reward) | 1e-05 | 10 | 6.2% | 6.2% | +0.0 | 6.2% | 0.0000 | 0.0% | 0.0% | 100.0% | 6.37 |

## Held-out reward by step

`phase2_small`

| Step | Reward | recheck_short | sudoku_4x4 | KL per token | Shot echo |
|---|---|---|---|---|---|
| 0 | 13.0% | 1.0% | 25.0% | 0.0000 | 60.5% |
| 25 | 22.0% | 1.0% | 43.0% | 0.4155 | 56.5% |
| 50 | 35.0% | 27.0% | 43.0% | 0.4287 | 46.5% |
| 75 | 62.0% | 82.0% | 42.0% | 0.4970 | 44.5% |
| 100 | 64.5% | 86.0% | 43.0% | 0.4926 | 44.0% |
| 125 | 65.0% | 86.0% | 44.0% | 0.4073 | 45.5% |
| 150 | 73.5% | 92.0% | 55.0% | 0.3365 | 47.0% |
| 175 | 69.5% | 93.0% | 46.0% | 0.5347 | 44.0% |
| 200 | 71.0% | 93.0% | 49.0% | 0.5570 | 44.0% |

`phase2_small_lr2e-4`

| Step | Reward | recheck_short | sudoku_4x4 | KL per token | Shot echo |
|---|---|---|---|---|---|
| 0 | 13.0% | 1.0% | 25.0% | 0.0000 | 60.5% |
| 25 | 48.0% | 59.0% | 37.0% | 0.3395 | 50.0% |
| 50 | 42.5% | 61.0% | 24.0% | 0.6383 | 40.5% |
| 75 | 21.0% | 18.0% | 24.0% | 0.6412 | 40.0% |
| 100 | 45.0% | 66.0% | 24.0% | 0.6499 | 40.0% |
| 125 | 50.0% | 76.0% | 24.0% | 0.6368 | 40.0% |
| 150 | 15.5% | 7.0% | 24.0% | 0.6379 | 40.0% |
| 175 | 12.0% | 0.0% | 24.0% | 0.6380 | 40.0% |
| 200 | 12.0% | 0.0% | 24.0% | 0.6418 | 40.0% |

`phase2_small_lr5e-5`

| Step | Reward | recheck_short | sudoku_4x4 | KL per token | Shot echo |
|---|---|---|---|---|---|
| 0 | 13.0% | 1.0% | 25.0% | 0.0000 | 60.5% |
| 25 | 50.0% | 67.0% | 33.0% | 0.8797 | 35.0% |
| 50 | 63.0% | 85.0% | 41.0% | 0.5599 | 44.5% |
| 75 | 59.5% | 81.0% | 38.0% | 2.6905 | 43.5% |
| 100 | 63.5% | 89.0% | 38.0% | 2.6404 | 46.0% |
| 125 | 60.0% | 81.0% | 39.0% | 2.6767 | 46.5% |
| 150 | 66.5% | 85.0% | 48.0% | 2.6175 | 47.5% |
| 175 | 66.5% | 86.0% | 47.0% | 2.6600 | 45.5% |
| 200 | 70.5% | 87.0% | 54.0% | 2.6311 | 47.5% |

## What the model learned

Held-out items are 200 freshly generated problems (100 a task), none of which shares its problem
text with a training item. Held-out answers are greedy; training rollouts sample at temperature 1.

- **Short recheck sheets, 1% to 93%.** The gain is a real computation, not a copy: the correct
  answer never appears as a number in the problem (0 of 500 generated items). The base model
  answered with a number from one of the ten shots (60% of all its answers echoed a shot); the
  trained model finds the faulty line and recomputes it.
- **4x4 sudoku, 25% to 49%.** Partly real. Gold answers are balanced across the four digits, and
  the base model sits at the 25% guess rate. The trained model answers "4" on 59 of 100 held-out
  items, which can be right at most 24 times, so it is right on at least 25 of the 41 items where
  it answers something else. It solves some cells and falls back to one digit on the rest. The
  held-out sudoku number also moves by a few points between evals (42% to 55%); 100 items give a
  standard error near 5 points.

## Learning rate

Two more runs changed only the learning rate. At 5e-5 reward climbs sooner (50% by step 25) but
ends where 1e-5 does (70.5% against 71.0%), with about five times the drift from the base model
(2.6 nats per answer token against 0.56). At 2e-4 training is unstable: held-out reward peaks
near 50%, then falls to 12%, below the base model, and 30% of answers stop parsing. The plan's
1e-5 is the setting to carry forward.

## Caveats

- **Where it ran.** The plan puts Phase 2 on the M1 Max. The trainer ran on the RTX 2080 box
  instead: under MPS the 1,400-token prompts need more memory than this 32 GB Mac can spare, and
  the first attempts there did not finish a step. The MPS path is untested beyond held-out
  evaluation.
- **Config parity is weaker than the gate's wording.** `p4_parity_fp16` ran `configs/phase4_draft.yaml`
  for 3 steps on the small model, with the differences listed in the table. Two go beyond model
  id, device and pass count: `grpo.max_steps` (a short run) and `model.dtype`. The same config at
  float32 (`p4_parity`) failed on the 8 GB card when a 2,700-token recon prompt was sampled 8 at a
  time; half precision fits (peak 4.81 GB). The Phase 4 file itself is a draft: mix weights, LoRA
  targets and step count are still open.
- **Most training groups carried no signal.** 76% of the main run's groups had 8 equal rewards:
  all wrong early on, all right on recheck once it was learned. Gate 3 asks for at least 30% of
  groups with signal at every step; these two easy tasks would not meet that late in training.
- **KL is unconstrained and large.** With the coefficient at 0 as the plan asks, the trained model
  ends 0.56 nats per answer token from the base model. KL here is per generated token, with the
  base model scored on the trained model's own tokens.
- **The main run's card has no git SHA.** It was written before run cards could read the SHA on a
  copy synced without `.git`. The tree it ran was commit `b12d58e`. Later runs record it.
- **An earlier attempt left 32 rollouts in Weave** under the same run name. It stopped after one
  step when held-out evaluation left too little GPU memory for the optimizer. The Weave count
  above leaves those out by start time.
- Four prompts go into each optimizer step here (32 rollouts), not the 8 that Phase 4 plans.
