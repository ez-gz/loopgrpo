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

**A lower learning rate slows the collapse and does not prevent it**
(finding 7). Everything in the table is at 1e-4. At 3e-5 for 200 steps, six
seeds split the way the six 50-step seeds did at 1e-4: two repair the model
(0.90 and 0.82, from 0.58 and 0.59), two end inside their starting interval
(0.52, 0.63) and two collapse (0.07, 0.24). Both collapses happened with χ²
under ε. An earlier version of this report said the learning rate explained
the collapses; that was read from two seeds and is withdrawn.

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

Finding 7 adds eight runs at lower learning rates, all masked MI for 200
steps at 8 samples: `6d_masked_lr3e5_s1` to `_s6`, `6d_masked_lr1e5_s1` and
`_s2`.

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

Every run above used 1e-4. The paper uses 1e-6 on full weights; these are
rank-32 adapters, so the two are not directly comparable, but 1e-4 was never
checked. Eight more runs: masked MI for 200 steps at 8 samples, six seeds at
3e-5 and two at 1e-5. `6d_masked_s8` is seed 1 at 1e-4.

| Learning rate | Seed | Accuracy, step 0 | Highest | Step 200 | CoT tokens at 200 | Turns that finish at 200 | Largest held-out χ² | Judge coverage, step 0 to 200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-4 | 1 | 0.58 [0.41, 0.76] | 0.58 at 0 | 0.00 | 4 | 0.01 | 1.03 | 0.34 to 0.02 [0.01, 0.04] |
| 3e-5 | 1 | 0.58 [0.41, 0.75] | 0.96 at 150 | 0.90 [0.80, 0.98] | 74 | 1.00 | 0.05 | 0.37 to 2.30 [2.00, 2.59] |
| 3e-5 | 2 | 0.60 [0.42, 0.78] | 0.71 at 150 | 0.52 [0.34, 0.70] | 2 | 0.62 | 0.45 | 0.36 to 0.24 [0.14, 0.36] |
| 3e-5 | 3 | 0.59 [0.41, 0.77] | 0.74 at 50 | 0.07 [0.04, 0.11] | 1,794 | 0.46 | 0.19 | 0.39 to 0.98 [0.81, 1.16] |
| 3e-5 | 4 | 0.61 [0.43, 0.79] | 0.67 at 25 | 0.24 [0.12, 0.36] | 59 | 0.67 | 0.97 | 0.34 to 0.77 [0.50, 1.03] |
| 3e-5 | 5 | 0.61 [0.44, 0.78] | 0.82 at 25 | 0.63 [0.48, 0.77] | 84 | 0.94 | 0.27 | 0.35 to 0.96 [0.74, 1.21] |
| 3e-5 | 6 | 0.59 [0.41, 0.77] | 0.82 at 200 | 0.82 [0.72, 0.92] | 23 | 1.00 | 0.59 | 0.34 to 0.70 [0.57, 0.83] |
| 1e-5 | 1 | 0.59 [0.41, 0.78] | 0.71 at 100 | 0.66 [0.52, 0.81] | 36 | 0.98 | 0.15 | 0.35 to 1.26 [0.95, 1.60] |
| 1e-5 | 2 | 0.61 [0.44, 0.78] | 0.68 at 200 | 0.68 [0.54, 0.81] | 69 | 0.94 | 0.21 | 0.40 to 0.92 [0.66, 1.20] |

- **Six seeds at 3e-5 split as the six 50-step seeds at 1e-4 did: two repair
  the model, two do little, two collapse.** Seeds 1 and 6 end above their
  starting interval (0.90, 0.82). Seeds 2 and 5 end inside it (0.52, 0.63).
  Seeds 3 and 4 end below it (0.07, 0.24).
- **The lower rate delays the collapse.** At 1e-4 the collapsed runs were near
  their floor by step 50. At 3e-5 seed 3 stood at 0.74 at step 50, 0.28 at
  step 100 and 0.07 at step 200; seed 4 fell at every evaluation after step
  25. A 50-step run at 3e-5 would have counted seed 3 as a repair.
- **Both collapses are kinds already seen at 1e-4** (finding 3). Seed 3
  rambles: its CoT reaches 1,794 tokens, 27% of turns hit the token limit,
  another 26% are empty and fewer than half finish. Seed 4 scatters its
  answers: answer entropy goes from 0.13 to 1.18 nats, the working is short
  and wrong, and a third of turns skip the CoT (63 of 192, nearly all on the
  recheck prompts).
- **The χ² constraint caught neither.** Held-out χ² was at most 0.19 in seed 3
  and 0.97 in seed 4, under ε (1) at every evaluation. It was higher in seed 6,
  which repaired the model (0.59), than in seed 3. χ² under ε does not show a
  run is safe.
- **Seed 1 at 3e-5 is the cleanest repair of any masked-MI run.** Accuracy is
  0.88 at step 100 and 0.90 at step 200, every turn finishes, χ² is at most
  0.05 and judge legibility ends at 3.11. Its CoTs are short and real: `Row1:
  _ _ _ 2 -> missing 1,3,4. Col2 … missing 1,2. intersect = 1.`
- **Seed 2 at 3e-5 never left the compressed state.** Its CoT is 2 tokens at
  every evaluation (the answer, written early). By step 200, 38% of turns are
  malformed and accuracy has slipped to 0.52.
- **Seed 6 at 3e-5 repairs accuracy with a short CoT.** 23 tokens at step 200,
  every turn finishes, and judge coverage rises only to 0.70.
- **Judge coverage rose outside its starting interval in five of the six
  seeds at 3e-5,** both collapsed ones included (0.98 and 0.77). Only seed 1
  ends above 1. As in finding 6, a rise in coverage alone does not show a
  repair.
- **At 1e-5 the model moves slowly.** Both seeds end inside the starting
  interval on accuracy (0.66 and 0.68), while the CoT grows (36 and 69 tokens)
  and judge coverage rises outside its starting interval (1.26 and 0.92). Two
  hundred steps do not show where it ends, and seed 3 at 3e-5 also looked fine
  at step 50, so this is not evidence that 1e-5 is safe.
- **So the learning rate sets the speed and not the outcome.** An earlier
  version of this finding, written with seeds 1 and 2 only, said the learning
  rate caused the collapses. Seeds 3 and 4 show it does not.

### 8. Time and storage

- A 50-step run at 8 samples took 43 to 70 minutes. A 200-step run took 2 to
  5.4 hours, the longest being the correctness run whose turns ran to the
  token limit.
- Runs pause when the laptop that drives them sleeps. It slept for about an
  hour in total on the evening of 2026-12-07.
- Tinker storage is at 63 of the free 100 GB, 42 checkpoints, after the eight
  learning-rate runs. Runs now keep sampler weights only (1.4 GB each).

## Deviations from the plan

- **The queue changed twice while it ran.** The two-lane queue began as three
  200-step masked-MI runs and controls. I replaced the later 200-step runs
  with exact replications of the probe (seeds 1 to 5), because the first two
  long runs changed two settings at once.
- **`6d_masked_r1` was stopped at step 64 of 200.**
- **Learning rate is 1e-4 in findings 1 to 6,** 100 times the paper's 1e-6,
  as in the 6b report. Finding 7 is the check on that, and it was not in the
  queue Griffin approved: I added it because it is free and decides how to
  read the rest.
- **The gate's wording assumed one run an arm.** The result is a spread over
  seeds, so each item above is reported as a count.

## Decisions for Griffin

**Decided 2026-12-08.** Griffin: no more Tinker runs unless one is needed
(storage is at 63 of the free 100 GB), fix the trainer defects, drop what this
table recommends dropping, and put the 64 GB machine on results. What was done:

- The trainer penalises a failed turn (`failed_penalty` in
  `configs/phase6b.yaml`, tests in `tests/test_train_mi.py`). It is tested on
  fake turns only; no run on Tinker has used it.
- Gate 6d is reworded over seeds at step 200 and the share-of-entropy item is
  dropped (`docs/phase6-cot-monitorability.md`).
- The masked-MI arm is parked: the six-seed round with the fix is not run. It
  comes back only if that round is run and passes the reworded gate.
- The default learning rate in `configs/phase6d_repeat.yaml` is 3e-5.

The table below is as it stood when Griffin answered. Nothing in it needs
money.

| Decision | Recommendation |
| --- | --- |
| Keep the masked-MI arm? | **For one more free round only.** As it stands it repairs a third of seeds and destroys a third, at both learning rates. The round is the two trainer fixes below, then six seeds at 3e-5 again. If fewer than 4 of 6 then repair the model, or any collapses, drop masked MI from 6d and keep correctness-only as the repair reference. |
| Reword Gate 6d over seeds | **Yes.** Proposed: at step 200, on at least 4 of 6 seeds, accuracy ends above the starting interval and judge coverage rises with it; no seed ends below the starting interval; χ² under ε at every evaluation; the plain-MI and length-only controls do not meet the first item. The step is named because seed 3 at 3e-5 looked like a repair at step 50. |
| Drop "masked MI as a share of answer entropy" from the gate | **Yes.** It is undefined at the start and highest in failed runs (finding 6). |
| Fix the two trainer defects | **Yes, now that seeds 3 to 6 are in.** Give an unfinished turn the lowest reward of its group, and put the end-of-turn token inside the trained span. Seed 3's collapse at 3e-5 (rambling to the token limit) is the kind the first fix targets; seed 4's (scattered answers) is not. Code and free runs only: six 200-step runs take about 11 hours on two lanes. |
| Change the default learning rate in `configs/phase6d_repeat.yaml` to 3e-5 | **Yes.** It is not safer, but the six-seed baseline is at 3e-5, so the reruns after the fixes compare against it. A line on the learning rate is added to the saved rationale in that file. |
| Start any pod or Modal time for 6c and 6d | **No.** A reward that repairs the model on a third of seeds is not ready for paid arms at 1, 3 and 5 passes. |

The compression arm (6c) is unaffected: it worked the first time and the judge
sees it (6b report).

## Not checked

- **Other starting points.** Every run starts from one compressed adapter.
  A model degraded another way may behave differently.
- **Other tasks.** The paper trains on multiple-choice questions at 50% to 70%
  base accuracy. These are integer-answer tasks where the base model is at
  0.98 with its CoT.
- **Why seeds diverge.** The seed sets the order of training prompts and the
  sampling. Which of the two drives the split is not known.
- **Whether the two trainer defects cause the collapses.** One collapse at
  3e-5 fits the first defect and one does not. No run has the fixes.
- **Where 1e-5 ends.** Two seeds, 200 steps, neither repaired nor collapsed.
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
