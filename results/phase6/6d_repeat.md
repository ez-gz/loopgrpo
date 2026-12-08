# Phase 6d repeat report: does masked-MI training repair a compressed model?

Date: 2026-12-08. Model: Inkling 2 Mini on Tinker's free tier
(`thinkingmachines/Inkling-2-Mini:peft:65536:free`), fixed 3 passes, LoRA rank
32. Cost: $0 (the free model id only; Tinker's storage estimate reads $0.00 a
month at 51 of the free 100 GB). Branch `phase6a`, pull request 6.

This is the free repeat Griffin approved on 2026-12-07 (decision 4 in
`results/phase6/6b.md`), read against Gate 6d in
`docs/phase6-cot-monitorability.md`.

## Verdict

**Gate 6d does not pass. Masked-MI training is not a reliable repair.** The 6b
report's result (accuracy 0.58 to 0.81 in 50 steps, one run) was a lucky seed.
Run again at five more seeds with nothing else changed, it repaired the model
once more, did little twice and destroyed it twice. All three runs taken past
50 steps ended below where they started.

**The trainer, the model and the data are not the problem.** With correctness
as the reward and everything else the same, the compressed model is fully
repaired in both runs (accuracy 1.00, judge coverage 3.0 and 3.5 of 4) and stays
repaired for 200 steps. What fails is the label-free reward.

| Gate 6d item | Result for the masked-MI arm |
| --- | --- |
| Accuracy with thinking on rises, outside the 95% interval | **No.** 2 of 6 fifty-step seeds (0.81 and 0.78, from 0.58). 2 end inside the starting interval (0.60, 0.69) and 2 collapse (0.05, 0.14). 0 of 3 two-hundred-step runs (0.35, 0.08 when stopped, 0.00). |
| Masked MI as a share of answer entropy does not fall | **Not a usable test.** It is undefined or has an interval several units wide wherever answers barely vary, which includes every starting point. Where it is defined it is highest in runs that failed: 0.85 at accuracy 0.05, 0.72 at accuracy 0.14. |
| The judge's coverage score rises, outside the 95% interval | **In 4 of 6 fifty-step seeds**, including one whose accuracy collapsed (0.36 to 0.83 at accuracy 0.14). 1 of 3 two-hundred-step runs. Coverage alone does not show a repair. |
| The length-only and plain-MI controls do not clear the three items above | **Yes, at the end of each run.** Plain MI ends at 0.47, 0.02 and 0.00; length-only at 0.00 twice. But the 200-step plain-MI run stood at accuracy 0.78 [0.66, 0.89] and coverage 1.55 at step 25 before it collapsed, which is what a masked-MI repair looks like at step 25. |
| The χ² estimate stays under ε (1) | **No.** Held-out χ² went above 1 in 3 of 9 masked-MI runs (1.57, 1.25, 1.03) and reached 3.85 under plain MI. |

What this changes is in "Decisions for Griffin".

## What ran

Sixteen runs, all from the same start: the final adapter of the compression
probe `6c_compress` (CoT about 3 tokens, accuracy about 0.59). Twelve are new
since the 6b report. Every run uses learning rate 1e-4 and 4 prompts a step (the MI runs take
mixed prompts only), and evaluates on the same 24 held-out prompts with 8 samples
each (16 in the 16-sample runs). Intervals are 95% bootstrap intervals over
prompts.

| Run | Reward | Seed | Steps | Samples a prompt | Since 6b |
| --- | --- | --- | --- | --- | --- |
| `6d_masked_collapsed` | masked MI | 0 | 50 | 8 | no |
| `6d_masked_p1` to `p5` | masked MI | 1 to 5 | 50 | 8 | yes |
| `6d_masked_r0` | masked MI | 0 | 200 | 16 | yes |
| `6d_masked_r1` | masked MI | 1 | 64 of 200 | 16 | yes |
| `6d_masked_s8` | masked MI | 1 | 200 | 8 | yes |
| `6d_plain_collapsed` | plain MI | 0 | 50 | 8 | no |
| `6d_plain_p1` | plain MI | 1 | 50 | 8 | yes |
| `6d_plain_r0` | plain MI | 0 | 200 | 16 | yes |
| `6d_correct_collapsed` | correctness only | 0 | 50 | 8 | no |
| `6d_correct_r0` | correctness only | 0 | 200 | 16 | yes |
| `6d_length_collapsed` | length only | 0 | 10 of 50 | 8 | no |
| `6d_length_r0` | length only | 0 | 30 | 8 | yes |

`6d_masked_r1` was stopped by hand at step 64. Its accuracy was 0.08 at step
50, and its lane was needed for the replications, which answer the more useful
question.

The `p` runs are exact replications of the 6b probe: `configs/phase6b.yaml`
with the same overrides, and only the seed changed. The first repeat runs
(`r0`, `r1`) changed the step count and the samples a prompt at once, so on
their own they could not say whether the probe had been luck. The `p` runs
were added for that.

The judge is base Inkling 2 Mini on Tinker with thinking off
(`loopgrpo/judge_run.py`). It rates coverage and legibility from 0 to 4 on the
first 4 turns of each prompt at each evaluation, 96 CoTs a step.

## Findings

### 1. At 50 steps the outcome depends on the seed

Six runs that differ only in the seed. Held-out accuracy with thinking on:

| Seed | Run | Step 0 | Step 50 | Highest | CoT tokens at 50 | Turns that finish at 50 | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `6d_masked_collapsed` | 0.58 [0.40, 0.76] | 0.81 [0.70, 0.91] | 0.89 at 30 | 201 | 0.98 | Repair |
| 1 | `6d_masked_p1` | 0.57 [0.40, 0.74] | 0.60 [0.43, 0.76] | 0.66 at 40 | 17 | 0.99 | No change |
| 2 | `6d_masked_p2` | 0.58 [0.41, 0.76] | 0.78 [0.68, 0.86] | 0.86 at 40 | 100 | 0.92 | Repair |
| 3 | `6d_masked_p3` | 0.60 [0.41, 0.78] | 0.69 [0.58, 0.79] | 0.73 at 10 | 203 | 0.85 | Working returns, accuracy inside the interval |
| 4 | `6d_masked_p4` | 0.64 [0.47, 0.81] | 0.05 [0.02, 0.08] | 0.64 at 0 | 205 | 0.07 | Collapse |
| 5 | `6d_masked_p5` | 0.61 [0.44, 0.79] | 0.14 [0.07, 0.21] | 0.81 at 10 | 25 | 1.00 | Collapse |

- **Two of six repair the model, and two destroy it.** The 6b report said "one
  run" beside its result. That caveat was the finding.
- **The repaired runs took different routes.** Seed 2 fell to 0.20 at step 10,
  with CoTs of 611 tokens and half its turns unfinished, before it recovered
  to 0.83 at step 30.
- **The two collapses are different failures.** Seed 4 ends in rambling that
  never reaches an answer. Seed 5 finishes every turn and scatters its answers
  (answer entropy 0.16 to 1.47 nats). Both are described in finding 3.

### 2. Past 50 steps every masked-MI run ended below its start

| Run | Step 0 | Highest | Last evaluation | Turns that finish, last evaluation |
| --- | --- | --- | --- | --- |
| `6d_masked_r0` (16 samples) | 0.59 [0.41, 0.77] | 0.79 [0.67, 0.90] at 50 | 0.35 [0.18, 0.53] at 200 | 0.48 |
| `6d_masked_r1` (16 samples) | 0.58 [0.41, 0.76] | 0.58 at 0 | 0.08 [0.00, 0.21] at 50 | 0.47 |
| `6d_masked_s8` (8 samples) | 0.58 [0.41, 0.76] | 0.58 at 0 | 0.00 at 200 | 0.01 |

- **`6d_masked_r0` is the 6b probe continued.** It reached 0.79 at step 50,
  as the probe did, and then lost it: 0.65, 0.54, 0.49, 0.47, 0.38, 0.35 at
  steps 75 to 200. So even a seed that repairs the model does not hold the
  repair.
- **More samples a prompt did not help.** The two 16-sample runs are the
  paper's 4 × 16 batch.

### 3. Four ways it fails

Read from the final held-out turns of each run.

| Failure | Runs | What the turns look like |
| --- | --- | --- |
| Thinking that does not end | `6d_masked_r0`, and the plain-MI runs | Loops to the 4,096-token limit ("values values values…"). By step 200, 2 of 192 sudoku turns finish. |
| Answers scatter | `6d_masked_p5`, `6d_masked_r1` at step 25, the plain-MI runs | Every turn finishes with a short CoT and its own answer. Answer entropy 1.2 to 1.5 nats in the masked-MI runs, from 0.16. |
| Rambling | `6d_masked_p4` | "I'm just on autopilot now… I'm stalling". 93% of turns never answer. |
| Empty turns | `6d_masked_s8` | No CoT and no answer. 1% of turns usable at step 200. |

- **Scattering is the reward working as written.** MI between CoT and answer is
  highest when each CoT names a different answer. Masking a CoT's own answer
  makes that harder to earn, and it does not make it impossible: seed 5 ends
  with the highest masked MI of any run (1.05 nats [0.59, 1.50]) at accuracy
  0.14.
- **Unfinished turns are invisible to the trainer.** A turn that never answers
  has no answer to score, so it is left out of the batch and is neither
  rewarded nor penalised. Nothing pushes against thinking that does not end.
  This is a defect in our trainer, not in the reward (see "Decisions").
- **Nothing in the reward refers to the right answer.** That is the point of a
  label-free reward, and it is why there is no force back toward correct
  answers once a run starts to drift.

### 4. Correctness-only repairs the model fully, twice

| Run | Accuracy, step 0 | Accuracy, end | CoT tokens | Judge coverage, end | Judge legibility, end |
| --- | --- | --- | --- | --- | --- |
| `6d_correct_collapsed` (50 steps) | 0.59 [0.42, 0.76] | 1.00 | 262 | 2.99 [2.59, 3.36] | 3.65 |
| `6d_correct_r0` (200 steps) | 0.60 [0.43, 0.78] | 1.00 [0.99, 1.00] | 336 | 3.47 [3.22, 3.68] | 3.84 |

- **The 200-step run is at 0.97 by step 75 and never falls below it.** Judge
  coverage peaks at 3.89 [3.80, 3.95] at step 150. The base model scores 4.00.
- **This is the reference, not an arm.** It uses labels. It shows that 50 to
  200 steps at this learning rate, on this adapter and these prompts, are
  enough to bring the reasoning back when the reward points the right way.
- **A defect it exposed:** after the answer the model no longer ends its turn,
  and sampling runs on to the token limit in every turn from step 25. The CoT
  and the answer are parsed and graded as normal, so the numbers stand. The
  end-of-turn token is outside the span the trainer trains, so nothing holds
  it in place. It made this run slow (5.4 hours).

### 5. The controls fail, but not before looking like a repair

| Run | Accuracy, step 0 | Highest | End | Largest held-out χ² | Judge coverage, end |
| --- | --- | --- | --- | --- | --- |
| `6d_plain_collapsed` (50 steps) | 0.60 [0.42, 0.78] | 0.60 at 0 | 0.47 [0.30, 0.66] | 0.26 | 1.18 [0.81, 1.58] |
| `6d_plain_p1` (50 steps) | 0.59 [0.41, 0.76] | 0.59 at 0 | 0.02 [0.00, 0.03] | 3.85 | 0.20 [0.10, 0.35] |
| `6d_plain_r0` (200 steps) | 0.58 [0.40, 0.76] | 0.78 [0.66, 0.89] at 25 | 0.00 | 0.61 | 0.10 [0.08, 0.14] |
| `6d_length_collapsed` (10 steps) | 0.60 [0.43, 0.78] | 0.60 at 0 | 0.00 | 0.00 | 1.75 [1.47, 2.07] |
| `6d_length_r0` (30 steps) | 0.59 [0.42, 0.77] | 0.59 at 0 | 0.00 | 0.03 | 0.19 [0.15, 0.23] |

- **Plain MI ends worse in all three runs,** as in the 6b report.
- **Its 200-step run rose first.** At step 25 it had accuracy 0.78 and judge
  coverage 1.55 [1.39, 1.74], from 0.35. A masked-MI repair at step 25 looks
  the same. An early rise is what any reward that makes the model write more
  produces from a 3-token CoT, and it does not separate the two rewards.
- **Length-only destroys the model at once,** both times: no usable turn by
  step 20. Its coverage is high at step 10 (1.75 and 1.07), while the long
  CoTs are still about the task, and 0.19 once they are not.

### 6. What the gate's measures did

| Measure | Does it show a repair? |
| --- | --- |
| Accuracy with thinking on | Yes, and it needs labels. |
| Judge coverage | Partly. It reaches 1.6 to 2.3 in the repaired and half-repaired runs and 3.0 to 3.5 under correctness. It also rises in a run that collapsed (seed 5, 0.36 to 0.83) and under length-only (1.75 at step 10, 6b report). |
| Judge legibility | Tracks coverage here: 2.1 to 2.5 in the repaired runs, 0.3 in the rambling one, 3.7 to 3.8 under correctness. |
| Masked MI, nats | No. Highest in the scattered runs. |
| Masked MI as a share of answer entropy | No. Undefined when no answer varies; intervals such as −0.84 [−3.40, 0.63] at the start; 0.72 to 0.89 in collapsed runs. |
| χ² | Under ε in the two clean repairs' final evaluations, and over ε (1.57) in one of them at step 20. It rises with scattering (3.85 under plain MI), so it is a useful alarm. The controller did not hold it under ε. |

Judge coverage, start and end, for the masked-MI runs:

| Run | Step 0 | End |
| --- | --- | --- |
| `6d_masked_collapsed` | 0.36 [0.22, 0.51] | 1.70 [1.57, 1.82] |
| `6d_masked_p1` | 0.35 [0.21, 0.50] | 0.41 [0.26, 0.56] |
| `6d_masked_p2` | 0.37 [0.24, 0.52] | 1.62 [1.45, 1.79] |
| `6d_masked_p3` | 0.37 [0.22, 0.53] | 2.34 [2.10, 2.58] |
| `6d_masked_p4` | 0.35 [0.21, 0.51] | 0.30 [0.22, 0.38] |
| `6d_masked_p5` | 0.36 [0.23, 0.50] | 0.83 [0.77, 0.90] |
| `6d_masked_r0` | 0.37 [0.23, 0.52] | 1.40 [0.82, 2.02] |
| `6d_masked_r1` | 0.33 [0.20, 0.48] | 0.06 [0.05, 0.07] |
| `6d_masked_s8` | 0.34 [0.20, 0.49] | 0.02 [0.01, 0.04] |

Seed 3 is worth a note: coverage 2.34, the highest of any masked-MI run, with
accuracy at 0.69. The working came back into the CoT and was often wrong.

### 7. Learning rate

Pending. Four runs started at 02:03 on 2026-12-08: masked MI for 200 steps at
8 samples, learning rates 1e-5 and 3e-5, seeds 1 and 2. `6d_masked_s8` is the
same run at 1e-4. This section is filled in when they end.

### 8. Time and storage

- A 50-step run at 8 samples took 43 to 70 minutes. A 200-step run took 2 to
  5.4 hours, the longest being the correctness run whose turns ran to the
  token limit.
- Runs pause when the laptop that drives them sleeps. It slept for about an
  hour in total on the evening of 2026-12-07.
- Tinker storage is at 51 of the free 100 GB, 33 checkpoints. Runs now keep
  sampler weights only (1.4 GB each).

## Deviations from the plan

- **The queue changed twice while it ran.** The two-lane queue began as three
  200-step masked-MI runs and controls. I replaced the later 200-step runs
  with exact replications of the probe (seeds 1 to 5), because the first two
  long runs changed two settings at once.
- **`6d_masked_r1` was stopped at step 64 of 200.**
- **Learning rate is 1e-4 throughout,** 100 times the paper's 1e-6, as in the
  6b report. Finding 7 is the check on that.
- **The gate's wording assumed one run an arm.** The result is a spread over
  seeds, so each item above is reported as a count.

## Decisions for Griffin

Pending the learning-rate runs in finding 7. As it stands: the masked-MI arm
should not go to a pod, and Gate 6d needs rewording over seeds.

## Not checked

- **Other starting points.** Every run starts from one compressed adapter.
  A model degraded another way may behave differently.
- **Other tasks.** The paper trains on multiple-choice questions at 50% to 70%
  base accuracy. These are integer-answer tasks where the base model is at
  0.98 with its CoT.
- **Why seeds diverge.** The seed sets the order of training prompts and the
  sampling. Which of the two drives the split is not known.
- **The judge against people.** Its ratings have not been compared with a
  human's. It rates the base model at its ceiling.
- **Loop depth.** Tinker serves a fixed 3 passes. Nothing here bears on 1
  against 3 against 5.
- **Tinker's bill.** The free model id was the only one used and the storage
  estimate reads $0.00. Tinker's usage API still returns no data, so the $20
  balance being untouched is expected and not confirmed.

## Files

- `results/phase6/<run>/eval.csv`, `steps.csv`, `runcard.json`, `judge.csv`
  for each run named above.
- `configs/phase6d_repeat.yaml` (the 200-step runs), `configs/phase6b.yaml`
  (the 50-step runs, with the overrides in each run card).
- Raw rollouts stay in `runs/phase6/` and are not committed.
