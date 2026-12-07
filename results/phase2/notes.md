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
