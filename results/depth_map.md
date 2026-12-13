# Step 2: the depth map (gate report)

Step 2 of `docs/reviews/2026-12-10-review-2.md`. Its job is to name the week-2 rungs and to decide
whether `chain` enters training.

**Untrained, extra passes buy finding the faulty line, not the sum or serial steps.**
- At 1 pass the base fixes a fault only when it sits on the last line. At 3 passes it finds
  faults further back, less often the further back they sit.
- On `chain`, a state machine run for 1 to 8 steps, passes buy nothing at any step count.
  From 2 steps on it is at or below always giving the most common answer.
- 5 passes still beat 3 by 4 to 11 points on sheets of 6 lines or more.
- *Added 2026-12-12:* the gain sits mostly on faults in short multiplications. Faults in 4-digit
  additions and subtractions gain under 10 points at any depth (see "By operation and operand
  size").

**Decisions:**
- `chain` stays out of week 2.
- The contract's rules pick the primary pool: **noref sheets of 6, 8 and 14 lines**.
- The training stream is noref sheets of 4–22 lines and ref sheets of 4–8 lines.
- `max_draws_per_step` is 32.

Two findings change the contract:
- **Rule B is amended** to ignore one-step chains.
- **Week 2 costs more than the contract said.** Only about a third of the base's sampled groups
  are mixed at 3 and 5 passes, so dynamic sampling draws about three times the prompts I assumed.

## What ran

- **Where:** the 64 GB Mac, on llama.cpp. The model is the Q8_0 GGUF of the pinned revision, at
  4K context, passes 1, 3 and 5. Job `depth_map_p135_b`, 10.9 hours, $0.
- **Items:** 1,800 fresh ones, from seed 90000 up, 100 a rung:
  - noref sheets of 3, 4, 6, 8, 14 and 22 lines;
  - ref sheets of 4, 6, 8 and 14 lines;
  - `chain` at 1 to 8 steps.
- **Sampling:** one greedy answer and 8 samples at temperature 1 per item, 32 tokens.
- **Parse rate:** greedy answers parse 99–100% of the time at every depth, so no depth effect
  below is a formatting failure.
- **Files:** `results/depth_map/sweep_summary.csv` (cells) and `items.csv` (right answers per
  item, never samples). Tables from `scripts/depth_map_report.py results/depth_map`.
- **Passes 2, 4 and 6** ran afterwards (`depth_map_p24_b`, `depth_map_p6_b`) and are in the
  addendum at the end. They cannot move the picks: the rules read only 1, 3 and 5 passes, the
  depths week 2 trains and evaluates at.
- **Cross-check with the GPU stack:** on step 1's five sheet rungs of 6+ lines, this map's base
  scores 5.4%, 32% and 39% at 1, 3 and 5 passes. Step 1 measured 3.8%, 32.9% and 39.2% on
  Modal in BF16. The two stacks agree.

## Sheets

Accuracy %, greedy. "Mixed" is the share of items whose 8 samples did not all earn the same
reward: the RL signal.

| Sheet | Lines | Greedy 1 | Greedy 3 | Greedy 5 | Mixed 1 | Mixed 3 | Mixed 5 | Week 2 |
|---|---|---|---|---|---|---|---|---|
| noref | 3 | 38 | 74 | 73 | 57 | 61 | 49 | out |
| noref | 4 | 12 | 61 | 65 | 21 | 49 | 50 | stream |
| noref | 6 | 6 | 46 | 56 | 10 | 40 | 38 | primary |
| noref | 8 | 3 | 34 | 41 | 3 | 28 | 25 | primary |
| noref | 14 | 0 | 26 | 30 | 2 | 22 | 21 | primary |
| noref | 22 | 0 | 16 | 27 | 1 | 16 | 21 | stream |
| ref | 4 | 27 | 49 | 51 | 36 | 45 | 50 | stream |
| ref | 6 | 12 | 34 | 44 | 17 | 38 | 36 | stream |
| ref | 8 | 6 | 20 | 25 | 4 | 20 | 20 | stream |
| ref | 14 | 0 | 6 | 11 | 3 | 3 | 16 | out |

## Where the fault sits (noref)

Greedy accuracy %, by how far the faulty line is from the end.

| Sheet | Fault | Items | 1 pass | 3 passes | 5 passes |
|---|---|---|---|---|---|
| 3–4 lines | last line | 150 | 31 | 71 | 71 |
| 3–4 lines | 1 back | 50 | 6 | 56 | 62 |
| 6–8 lines | last line | 39 | 21 | 51 | 59 |
| 6–8 lines | 1 back | 44 | 0 | 45 | 55 |
| 6–8 lines | 2–3 back | 82 | 1 | 39 | 49 |
| 6–8 lines | 4+ back | 35 | 0 | 23 | 29 |
| 14+ lines | last line | 14 | 0 | 14 | 14 |
| 14+ lines | 2–3 back | 30 | 0 | 33 | 37 |
| 14+ lines | 4+ back | 144 | 0 | 21 | 31 |

(14+ lines, 1 back: 12 items, 0 right at every depth.)

## By operation and operand size (added 2026-12-12)

Greedy accuracy %, noref and ref sheets together, cells of 20+ items. "Digits" gives the faulty
line's operand lengths: 2×1 is a two-digit number times a one-digit number.

| Fault | Digits | Items | 1 pass | 3 passes | 5 passes |
|---|---|---|---|---|---|
| × | 2×1 | 220 | 6 | 67 | 81 |
| × | 3×1 | 51 | 24 | 67 | 75 |
| × | 2×2 | 40 | 35 | 70 | 72 |
| × | 4×1 | 41 | 7 | 29 | 41 |
| + | 3×3 | 155 | 17 | 43 | 42 |
| − | 3×3 | 120 | 22 | 31 | 40 |
| + | 4×3 | 67 | 1 | 10 | 16 |
| − | 4×3 | 40 | 8 | 12 | 18 |
| + | 4×4 | 113 | 2 | 12 | 11 |
| − | 4×4 | 83 | 1 | 6 | 7 |
| − | 5×4 | 21 | 5 | 0 | 5 |

- **Depth helps short multiplications most.** All four multiplication cells gain 34 to 75 points
  from 1 to 5 passes. Addition and subtraction gain 6 to 25, and nothing past 3-digit operands.
- **Both the operation and the operand size matter.** The bank pairs short multiplications with
  long sums, so the two are not fully separable. At similar result lengths multiplication still
  gains more: 2×2 gains 37 points against 3×3 sums' 22, and 4×1 gains 34 against 4×4 sums' 7.
- **References are not the cause.** Noref sheets have none, and the gap is widest there. On
  noref, × faults go 11 → 67 → 79% and ± faults 9 → 25 → 27%.
- **The fault position still matters within each operation.** On 6–8 line noref sheets, ×
  faults are right at 1 pass only on the last line. By 5 passes they reach 82–92% wherever they
  sit. ± faults reach 42% on the last line and 4% four or more lines back.
- **For week 2.** The reward signal at the deeper rungs comes almost entirely from × faults. A
  ± fault on an 8+ line sheet is right ≤15% of the time at every depth. H1 and H2 should be
  reported by fault operation too, or the gain is averaged against items that cannot move.

Script: `scripts/depth_map_report.py` (the operation table).

## chain

Greedy accuracy %, 100 items a step count.

| Steps | Most common answer | Greedy 1 | Greedy 3 | Greedy 5 |
|---|---|---|---|---|
| 1 | 17 | 65 | 54 | 65 |
| 2 | 17 | 19 | 22 | 28 |
| 3 | 14 | 12 | 13 | 13 |
| 4 | 15 | 11 | 8 | 9 |
| 5 | 11 | 12 | 14 | 12 |
| 6 | 13 | 9 | 9 | 9 |
| 7 | 21 | 4 | 2 | 3 |
| 8 | 22 | 1 | 0 | 0 |

## What it says

1. **One pass redoes the last line; more passes find the faulty one.**
   - At 1 pass, accuracy is 31% when the fault is on the last line of a 3–4 line sheet, and 6%
     one line back.
   - On 6–8 line sheets it is 21% on the last line and 0–1% anywhere else.
   - At 3 passes, faults one line back reach 45–56%. Accuracy then falls with distance from the
     end: 51, 45, 39 and 23% on 6–8 line sheets.
   - This is review 2's "the loops may be buying the search, not the sum", now on 100 items a
     rung instead of 48.
2. **Passes 4–5 help where the search is longer.**
   - From 3 to 5 passes, 6–8 line sheets gain 6–10 points wherever the fault sits, and 14+ line
     sheets gain 10 points when it is 4+ lines back.
   - Last-line faults on 3–4 line sheets gain nothing.
   - Pooled over noref sheets of 6+ lines, 5 passes beat 3 by 8 points (39% against 31%).
   - "Base p5 ≈ p3" is false here, as review 2 suspected. H2b's unlock contrast already
     subtracts the base's own 3→5 gain.
3. **`chain` shows no depth effect, and the base can't do two serial steps.**
   - At 1 step it scores 65%, 54% and 65% at 1, 3 and 5 passes.
   - From 2 steps on it never beats the most common answer by more than 11 points, at any depth.
   - The bank was in the map to ask whether loops buy serial steps. On this model, untrained,
     they don't.
4. **The 1-pass base has almost no RL signal on long sheets.**
   - Mixed groups are 10% at 6 lines, 3% at 8 and 1–2% beyond.
   - At 3 and 5 passes they are 16–50%.

## What it decides (docs/contract_week2.md)

`contract_picks` in `scripts/depth_map_report.py` applies the contract's rules A to D:

| Rule | Pick |
|---|---|
| A, training stream | noref 4, 6, 8, 14, 22 and ref 4, 6, 8. Ref 14 never reaches 20% mixed; 3-line sheets never enter |
| B, chain | out (see below) |
| C, primary pool | noref 6, 8, 14: base 1→3 gains of +40, +31 and +26. Base pooled 3%, 35% and 42% at 1, 3 and 5 passes |
| D, draw cap | the stream's 1-pass mixed rate is 12%, so `max_draws_per_step: 32` |

**Rule B, amended.** Review 2 says `chain` enters "only if" the base beats the most common answer
by 15 points at some step count. That is a necessary condition. The contract made it sufficient,
and only 1-step chains clear it (65% against 17%).
- A 1-step chain has no serial steps, which are what the bank is for.
- It has no depth effect, so it can't be read for H2.
- Its 1-pass mixed rate is 67%. It would have been about 40% of the 1-pass arm's kept prompts,
  diluting the arm that H2a reads.

The amended rule counts step counts of 2 or more only, so `chain` is out. This changed after the
depth map, so it is flagged here and can be reversed before step 5.

**What the draw cap does to each arm.** At the base's mixed rates:
- **1-pass arm:** hits the cap every step and keeps about 3.8 prompts a step, 376 over 100 steps.
  Most come from 4-line sheets (ref 144, noref 84) and 6-line ones (ref 68, noref 40). Only 24
  come from noref sheets of 8+ lines.
- **3- and 5-pass arms:** keep 8 from about 25 draws.

## Correction to the contract's costs

The contract priced RL steps at step 3's 40 and 58 s, on the assumption that most groups would be
mixed at 3 and 5 passes. They aren't: about 32% are.

**Step times:**
- 3 passes: about 25 draws × 4.1 s of sampling plus 8 backward passes, ~116 s a step.
- 5 passes: ~135 s a step.
- 1 pass: ~20 s a step.

**Re-costed:**

| Step | Contract said | Now |
|---|---|---|
| 5: p3 RL and supervised, 60 steps; 4 evals | ~$8 | ~$13 |
| 6: p1 RL × 3 seeds and supervised, 100 steps; 4 evals | ~$12–18 | ~$16 |
| 7: p3 and p5 RL and supervised, 100 steps; 4 evals | ~$24 | ~$42 |
| 7, seeds 1–2 if the 2σ rule calls for them | up to ~$31 more | up to ~$67 more |

- Week 2 without step 7's extra seeds: **~$71**. With the $9.30 spent, that is ~$80 of the $120.
- With every extra seed: ~$147 in all, over the envelope.
- The stop rules decide the seeds, so the envelope binds only if both step-7 arms clear twice
  step 6's spread.

The lever, if it does bind: sampling is now ~85% of an RL step at 3 and 5 passes, and each draw is one prompt's
prefill plus 32 decode steps at batch 8. Batching prompts per draw, or capturing the decode step
as a CUDA graph, would cut it. Neither is built or measured.

## Addendum: passes 2, 4 and 6

Same items, same settings: `depth_map_p24_b` and `depth_map_p6_b` on the 64 GB Mac (the 4- and
6-pass legs took 4.5 and 5.9 hours), $0. Greedy answers parse 96–100% of the time at every depth.
The picks are unchanged: `scripts/depth_map_report.py` prints the same stream, primary pool and
draw cap with all six pass counts in the files.

Sheets of 6 lines or more, pooled, %:

| Sheet | | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| noref | greedy | 2 | 19 | 30 | 34 | 38 | 39 |
| noref | sampled | 1 | 11 | 19 | 26 | 26 | 28 |
| noref | mixed | 4 | 18 | 26 | 27 | 26 | 26 |
| ref | greedy | 6 | 12 | 20 | 22 | 27 | 26 |
| ref | sampled | 2 | 5 | 11 | 14 | 16 | 15 |
| ref | mixed | 8 | 12 | 20 | 23 | 24 | 23 |

Greedy accuracy %, faults 4+ lines from the end:

| Sheet | Items | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| noref, 6–8 lines | 35 | 0 | 6 | 23 | 26 | 29 | 29 |
| noref, 14+ lines | 144 | 0 | 10 | 21 | 27 | 31 | 31 |

1. **The untrained curve is concave and flat by 5 passes.** Each extra pass buys less: on noref
   sheets of 6+ lines, +17, +11, +4, +4 and +1 points greedy from 1 to 6 passes. A sixth pass
   moves each bank's pooled greedy accuracy by 1 point at most; single rungs move up to 4 points
   either way, inside their noise at 100 items.
2. **Far-back faults keep gaining longest.** Faults 4+ lines back gain 6–10 points from 3 to 5
   passes and none from 5 to 6; last-line faults on short sheets are flat from 3 passes.
3. **Mixed groups plateau by 3–4 passes.** On long sheets they are 26–27% (noref) and 20–24%
   (ref) from 3 to 6 passes, so a 5-pass arm draws about as many prompts a step as a 3-pass arm
   (step 5: ~25 a step, 32% kept).
4. **`chain` stays flat.** Step counts of 2 or more never beat the most common answer by more
   than 11 points at any of the six depths (best: 2 steps at 5 passes, 28% against 17%). One step
   is 65, 49, 54, 61, 65 and 68%.

For week 2 this sharpens what H2's unlock contrast asks. The base's own gain from 3 to 5 passes
is +8 points on these sheets and from 5 to 6 is +1. If training at 5 passes does better than
training at 3, beyond that base gain, the adapter has used depth the base could not.

