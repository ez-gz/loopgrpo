# Interp stage B: where the faulty line becomes readable, layer by layer and pass by pass

Stage B of `docs/interp_plan.md`, made smaller: 128 sheets instead of about 600. Run on the real
model (Transformers, experts packed, this 32 GB Mac's GPU). Free; no paid compute. Tables:
`results/interp_probe/`.

**In short.**
- **Before the loop, a line does not give its fault away.** Probes on layers 0–5 at a line's end do
  about as well as line number alone: AUC 0.68–0.76 against 0.71.
- **The loop computes "this line is wrong" on the line's own tokens, better with each pass.** In
  the loop's layers the probe finds the faulty line on 0.55–0.62 of sheets at pass 1, and on
  0.73–0.74 at pass 5.
- **The clearest verdict sits after the loop, at any pass count.** At post-loop layers 21–22 it is
  0.81–0.88 (AUC 0.93–0.95). That includes the 1-pass model, which answers 5 of 128 sheets right.
  Those layers come after the loop, so no later pass sees them.
- **At the answer position, which line is faulty appears only with passes.**
  - At pass 1 it is no better than line number alone (0.27–0.30 against 0.32).
  - It reaches 0.46 (layers 6–11) and 0.51 (layers 12–16) at pass 5, and up to 0.56 at single
    layers.
  - It is gone again at layer 17 and after the loop.
- **Right answers come with a readable verdict; wrong ones split about evenly.**
  - When the model answers right, the line probe finds the line on 91–99% of sheets.
  - When it answers wrong at 3 or 5 passes, it finds the line on 38–48% in loop layers 8–17, and
    on 63–74% at layers 21–22.
  - About half of the wrong answers are not a failure to spot the line.

**Line probe** (from each line's end: is this the faulty line?). Mean over the layers of each group,
with the range of single layers in brackets. A pass is shown only where the run has that layer at
that pass.

| layers | pass 1 | pass 2 | pass 3 | pass 4 | pass 5 |
|---|---|---|---|---|---|
| 0–5, before the loop (one value: no passes yet) | AUC 0.71, found 0.33 [0.27–0.40] | | | | |
| 6–11, loop first half: AUC | 0.82 | 0.85 | 0.86 | 0.88 | 0.89 |
| 6–11: found | 0.55 [0.48–0.60] | 0.64 | 0.68 | 0.71 | 0.73 [0.71–0.75] |
| 12–17, loop second half: AUC | 0.85 | 0.87 | 0.90 | 0.89 | 0.91 |
| 12–17: found | 0.62 [0.61–0.64] | 0.68 | 0.71 | 0.72 | 0.74 [0.72–0.76] |
| 18–20, after the loop: found | 0.60 | | 0.70 | | 0.74 |
| **21–22: AUC, found** | **0.94, 0.86** | | **0.93, 0.81** | | **0.95, 0.88** |
| 23, the last layer: found | 0.54 | | 0.60 | | 0.57 |

Baselines:
- **Line number alone:** AUC 0.71, found 0.32.
- **Shuffled labels:** found 0.11–0.20 in every group, against 1/6 by chance.

**Answer probe** (from the answer position: which line is faulty?), found, by the same groups:

| layers | pass 1 | pass 2 | pass 3 | pass 4 | pass 5 |
|---|---|---|---|---|---|
| 0–5 (no passes yet) | 0.24 | | | | |
| 6–11 | 0.27 | 0.34 | 0.38 | 0.43 | 0.46 [0.36–0.55] |
| 12–16 | 0.29 | 0.35 | 0.34 | 0.43 | **0.51** [0.47–0.56] |
| 17, the loop's last layer | 0.33 | 0.27 | 0.31 | 0.30 | 0.30 |
| 18–23, after the loop | 0.23–0.32 | | 0.28–0.31 | | 0.28–0.32 |

Line number alone gives 0.32. With 128 sheets, a single value has a standard error of about 0.04.

**Split by whether the model answers right** (line probe, found):

| pass count | right: sheets | found (loop layers 8–17) | wrong: sheets | found (loop layers 8–17) | found (layers 21–22) |
|---|---|---|---|---|---|
| 1 | 5 | 1.00 | 123 | 0.54–0.63 | 0.84–0.86 |
| 3 | 68 | 0.91–0.99 | 60 | 0.40–0.48 | 0.63 |
| 5 | 75 | 0.95–0.99 | 53 | 0.38–0.47 | 0.74 |

The probe's margin for the faulty line also ranks with the answer's preference for the corrected
digits over the faulty line's printed ones. Spearman is 0.54–0.70 at 3 and 5 passes (layers
6–23), and −0.07 to 0.16 at 1 pass, where nearly every answer is wrong.

## What it says

1. **Checking a line is cheap; acting on it takes passes.**
   - The model's late layers recognise the faulty line from that line's own tokens even at 1 pass
     (0.86 at layers 21–22).
   - The answer position learns which line it is only over passes (0.27 at pass 1 → 0.46–0.51 at
     pass 5).
   - That matches the pilot (attention onto the faulty line grows with passes) and the splice
     test. The question's tokens carry where to look, and the sheet's tokens carry what the lines
     amount to.
2. **The loop feeds back a weaker verdict than the model has.**
   - The messages a pass inherits are built from the previous pass's loop states: after layer 11
     and after layer 17. At pass 1 those states find the faulty line on 0.58 and 0.62.
   - The sharper verdict at layers 21–22 (0.86 at 1 pass) is never fed back.
   - Each pass sharpens the loop's own verdict (0.72 and 0.73 by pass 5). That is one concrete
     thing the extra passes do.
3. **Two kinds of wrong answer.** At 3 or 5 passes, about half the wrong answers come with the
   faulty line readable in the loop's states, and the rest without.
   - The first kind is a failure to use a verdict the model has.
   - The second is a failure to reach one.
   - GRPO can earn reward on both, and they call for different fixes: carrying the verdict to the
     answer, or computing it at all.
4. **Before the loop there is little to find.** Layers 0–5 give about what line number alone
   gives, and shuffled labels give chance. So the loop's numbers measure computation, not a feature of how faulty lines
   are printed.

## What this does and does not show

- **A probe shows information, not use.** The patch and splice tests (`results/interp_pilot.md`)
  are the causal side. Nothing here shows that the answer reads the line-end verdict.
- **Line ends see only the lines above them.** The line probe reads a local check of that line, not
  a comparison across the sheet.
- **Selection.** The sheets still wrong at 3 or 5 passes are the harder ones. Most sheets wrong at
  pass 1 are right by pass 3, so the pass-1 and pass-3 wrong groups are different sets.
- **Small, one rung.** 128 sheets of one 6-line rung. The answer probe is 6-way on 128 sheets, so
  its single-layer values are noisy. The group means are the safer read.
- **Batch noise** (see Setup). Batch shape alone flips 4 of 54 pilot cases, so single sheets near
  the boundary can change label. The group-level differences above are far larger.

## For the main research

- **Depth's job here looks like carrying a verdict to the answer, not checking lines.** That gives
  H2 (the gain grows with pass count) a mechanism to test.
  - Prediction: GRPO at more passes improves how the answer position reads the line verdict more
    than the verdict itself.
  - Check: rerun these probes on a trained adapter. Answer-probe values should rise; line-probe
    values should move less.
- **A falsifiable prediction for stage D.** If GRPO's gains come from carrying the verdict, its
  weight changes should concentrate in loop layers 6–16, not in layers 18–23 where the verdict is
  already sharp. The splice test points to layers 6–11, and this probe to 6–16.
- **Eval noise floor.** bf16 batch shape alone flips greedy correctness on 4 of 54 pilot cases, on
  sheets near the boundary. Compare pass counts and adapters on the same batching, and treat small
  greedy-accuracy differences on borderline items as noise.

## Setup

- **Sheets.** 128 six-line sheets with no references from the depth map's rung
  `recheck_v2:noref@d0.75`. The first 100 are the ones the depth map ran, and the other 28 come
  from the same generator with its seeds walked further. Each has one faulty line, always on line
  3, 4, 5 or 6.
- **Forwards** (`loopgrpo/interp_probe.py collect`):
  - **5 passes.** One forward at 5 passes over the prompt plus the corrected answer. Pass k of it
    is exactly the k-pass model (`tests/test_interp.py`), so it gives the pre-loop layers 0–5 and
    loop layers 6–17 at passes 1 to 5.
  - **3 and 1 passes.** Forwards at 3 and 1 passes add those models' post-loop layers 18–23.
    Their loop states match the 5-pass run's first passes exactly (gap 0 on every batch).
  - **Answers.** Each forward also gives the teacher-forced corrected answer: right means greedy
    reproduces it.
- **What is read.** The residual stream after each layer, at two places:
  - the position that predicts the answer's first digits ("answer position");
  - each sheet line's last token ("line end"). Attention is causal, so a line end sees its own line
    and the lines above it, never the lines below.
- **Batches.** 4 sheets a forward, right-padded. Batch 8 took the Mac under its memory floor.
  - The run is bound by reading experts from disk, and a batch reads them once. 128 sheets took
    about 2.4 hours.
  - **Caveat: bf16 rounding depends on batch shape.** On the pilot's sheets, batched states differ
    from single runs. The gap is 0 at layer 0 and grows to 5–10% (relative norm) by the last pass.
    Greedy correctness agrees on 50 of the 54 (sheet, pass count) cases. log P(corrected answer)
    differs by a median of 0.18 nats, mean 0.53 and max 4.1.
  - Each sheet's states and its right/wrong label come from the same forward, so the analysis is
    self-consistent.
- **Probes** (`interp_probe.py report`). Ridge regression on standardised states:
  - **Folds.** 5 folds by sheet. The strength is picked on each training fold by an inner 4-way
    split, also by sheet.
  - **Line probe.** From a line end: is this the faulty line? Scored by AUC over all lines, and by
    "found": the sheet's top-scoring line is its faulty line.
  - **Answer probe.** From the answer position: which line is faulty (6-way).
- **Baselines.**
  - **Line number alone.** Faults sit on lines 3–6 only, so the most common faulty line (line 6)
    is right on 0.32 of sheets, and line number alone gives AUC 0.71.
  - **Shuffled labels.** A random line per sheet: what the probe finds in noise.
  - **Pre-loop layers.** What a line's own tokens give away before any loop computation.
