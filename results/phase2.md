# Phase 2: the GRPO loop on a small model

**Gate 2: PASS**

| Check | Result | Detail |
|---|---|---|
| Held-out reward rises at least 10 points over the base model | pass | `phase2_small`: 13.0% to 71.0% on 200 held-out items (+58.0 points; mean of the last three evals 71.3%) |
| Every rollout appears in Weave with all fields filled | pass | `phase2_small`: 6400 of 6400 rollouts in Weave; empty fields: none |
| Both sanity checks pass | pass | zero reward: 100.0% equal-reward groups, largest weight change 0 over 10 steps; same seed: first batch `19602118d814c59c` twice (the item stream is covered by `tests/test_train_grpo.py`) |
| The Phase 4 config runs with only model id, device and pass count changed | pass | `p4_parity_tiny` ran 2 steps of `configs/phase4_draft.yaml`; it differs in `grpo.max_steps`, `model.device`, `model.id`, `model.revision`, `name` |

## Runs

| Run | Learning rate | Steps | Held-out base | Held-out final | Rise | Last 3 evals | KL per token | Train reward, first 10 groups | Last 10 | Groups with no signal | Peak GPU GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `p2_seed_a` | 1e-05 | 1 | 0.0% | 0.0% | +0.0 | 0.0% | 0.0013 | 9.4% | 9.4% | 50.0% | 5.5 |
| `p2_seed_b` | 1e-05 | 1 | 0.0% | 0.0% | +0.0 | 0.0% | 0.0013 | 9.4% | 9.4% | 50.0% | 5.5 |
| `p4_parity_fp16` | 1e-05 | 3 | 18.8% | 18.8% | +0.0 | 18.8% | 0.0225 | 7.5% | 11.2% | 62.5% | 4.81 |
| `p4_parity_tiny` | 1e-05 | 2 | 0.0% | 0.0% | +0.0 | 0.0% | 0.0000 | 0.0% | 0.0% | 100.0% | n/a |
| `phase2_small` | 1e-05 | 200 | 13.0% | 71.0% | +58.0 | 71.3% | 0.5570 | 6.2% | 71.2% | 76.1% | 6.36 |
| `phase2_small_beta0.04` | 1e-05 | 200 | 13.0% | 72.5% | +59.5 | 72.5% | 0.4383 | 6.2% | 71.2% | 63.0% | 6.36 |
| `phase2_small_lr2e-4` | 0.0002 | 200 | 13.0% | 12.0% | -1.0 | 13.2% | 0.6418 | 5.0% | 10.0% | 89.2% | 6.36 |
| `phase2_small_lr5e-5` | 5e-05 | 200 | 13.0% | 70.5% | +57.5 | 67.8% | 2.6311 | 7.5% | 76.2% | 76.2% | 6.38 |
| `phase2_small_seed1` | 1e-05 | 200 | 13.0% | 68.5% | +55.5 | 70.7% | 0.4025 | 40.0% | 66.2% | 79.6% | 6.36 |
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

`phase2_small_beta0.04`

| Step | Reward | recheck_short | sudoku_4x4 | KL per token | Shot echo |
|---|---|---|---|---|---|
| 0 | 13.0% | 1.0% | 25.0% | 0.0000 | 60.5% |
| 25 | 27.5% | 13.0% | 42.0% | 0.3903 | 45.5% |
| 50 | 59.5% | 77.0% | 42.0% | 0.3022 | 47.5% |
| 75 | 64.5% | 85.0% | 44.0% | 0.3620 | 44.5% |
| 100 | 72.0% | 88.0% | 56.0% | 0.2919 | 47.0% |
| 125 | 71.5% | 88.0% | 55.0% | 0.2702 | 47.5% |
| 150 | 72.5% | 88.0% | 57.0% | 0.3835 | 46.0% |
| 175 | 72.5% | 90.0% | 55.0% | 0.4184 | 46.0% |
| 200 | 72.5% | 92.0% | 53.0% | 0.4383 | 46.5% |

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

`phase2_small_seed1`

| Step | Reward | recheck_short | sudoku_4x4 | KL per token | Shot echo |
|---|---|---|---|---|---|
| 0 | 13.0% | 1.0% | 25.0% | 0.0000 | 60.5% |
| 25 | 40.5% | 34.0% | 47.0% | 0.3021 | 45.0% |
| 50 | 67.0% | 83.0% | 51.0% | 0.2887 | 47.0% |
| 75 | 69.0% | 85.0% | 53.0% | 0.4621 | 44.5% |
| 100 | 71.0% | 88.0% | 54.0% | 0.4614 | 46.5% |
| 125 | 72.5% | 88.0% | 57.0% | 0.4791 | 47.0% |
| 150 | 72.0% | 87.0% | 57.0% | 0.4584 | 47.0% |
| 175 | 71.5% | 87.0% | 56.0% | 0.4685 | 47.0% |
| 200 | 68.5% | 88.0% | 49.0% | 0.4025 | 48.0% |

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

## Second seed and a KL penalty

Two more runs kept the learning rate at 1e-5.

- **Seed 1** (`phase2_small_seed1`) draws a different item order and different samples. It ends
  at 68.5% against the main run's 71.0%, after peaking at 72.5% at step 125. The two runs' last
  three evals average 70.7% and 71.3%, so the two seeds agree. Two seeds are too few to put an
  interval on it.
- **KL coefficient 0.04** (`phase2_small_beta0.04`), same seed as the main run, ends at 72.5%
  against 71.0%, with drift from the base model of 0.44 nats per answer token against 0.56. On
  200 held-out items a 1.5 point gap is 3 items, well inside the noise, so the penalty cost
  nothing measurable here and bought a modest cut in drift. It also left more groups with signal
  (37% against 24%). The plan sets the coefficient to 0; this is one run's worth of evidence that
  0.04 is a safe alternative if drift becomes a problem on the looped model.

## Caveats

- **Where it ran.** The plan puts Phase 2 on the M1 Max. The trainer ran on the RTX 2080 box
  instead: under MPS the 1,400-token prompts need more memory than this 32 GB Mac can spare, and
  the first attempts there did not finish a step. A separate 200-step run under MPS is recorded
  in `results/phase2_mps/` (pull request 5, another trainer revision): held-out reward went from
  13.0% to 75.5%, and a one-step zero-reward control left the adapter unchanged.
- **Config parity was closed on the tiny looped model, not the small one.** `p4_parity_tiny` ran
  `configs/phase4_draft.yaml` for 2 steps under MPS with only `model.id`, `model.revision` and
  `model.device` changed, plus the run's name and length (and 4 held-out items, a command-line
  limit). The model is a random-weight copy of the looped architecture; the run made 128 rollouts
  across all three banks. It shows the file runs end to end as written: targets, precision, group
  size, generation, evaluation, adapter save. It shows nothing about learning: a random model
  scores 0 on every rollout, so every group had equal rewards, the loss was 0 and the adapter
  did not move. On the small model the file does not run unchanged: float32 (`p4_parity`) failed
  on the 8 GB card when a 2,700-token recon prompt was sampled 8 at a time, and `p4_parity_fp16`
  ran 3 steps at half precision (peak 4.81 GB). Griffin accepted the tiny-model run as closing this check on
  2026-12-06. The Phase 4 file is still a draft: LoRA targets and step count are open.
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
