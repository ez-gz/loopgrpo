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
- **On 8-line sheets** (128 more, from the 64 GB machine), the line verdict replicates.
  - After the loop it is sharper: 0.93 by pass 5.
  - The answer position never learns which line: group means 0.15–0.23, against 0.16 for line number alone.
  - Wrong answers there have the verdict after the loop (87–90%), but not in the loop's states (21–41%).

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

## Replication on the 8-line rung (added 2026-12-13)

**The run.** On the 64 GB machine (queue job `interp_probe_d1`, same code; tables `results/interp_probe_d1/`):
- **Sheets.** 128 eight-line noref sheets from `recheck_v2:noref@d1`, with faults on lines 3–8.
- **Baselines.** Chance is 1/8, and line number alone finds 0.16 (AUC 0.65).
- **Accuracy.** The model is right on 43 sheets at 3 passes and 49 at 5 (six-line: 68 and 75). 76 sheets are never right.

| found, mean over the layer group | six-line: pass 1 → 5 | eight-line: pass 1 → 5 |
|---|---|---|
| line probe, loop layers 6–11 | 0.55 → 0.73 | 0.40 → 0.55 |
| line probe, loop layers 12–17 | 0.62 → 0.74 | 0.48 → 0.60 |
| **line probe, layers 21–22** (AUC) | 0.86 → 0.88 (0.94–0.95) | **0.86 → 0.93** (0.96–0.98) |
| line probe, layer 23 | 0.54 → 0.57 | 0.72 → 0.84 |
| answer probe, loop layers 6–11 | 0.27 → 0.46 | 0.23 → 0.20 |
| **answer probe, layers 12–16** | 0.29 → **0.51** | 0.19 → **0.19** |
| line number alone | 0.32 | 0.16 |

| line probe, found, at 3 and 5 passes | six-line | eight-line |
|---|---|---|
| right answers, loop layers 8–17 | 0.91–0.99 | 0.91–0.98 |
| wrong answers, loop layers 8–17 | 0.38–0.48 | 0.21–0.41 |
| **wrong answers, layers 21–22** | 0.63–0.74 | **0.87–0.90** |

5. **The line verdict replicates, and after the loop it is sharper.**
   - Before the loop, the line probe finds about what line number alone gives.
   - In the loop it grows with passes, by 0.12–0.15 from pass 1 to 5, as on six-line sheets.
   - After the loop, layers 21–22 find the faulty line on 0.86–0.93 of sheets (AUC up to 0.99), and layer 23 on 0.72–0.84.
6. **On 8-line sheets the answer position never learns which line.**
   - Group means of the answer probe stay at 0.15–0.23 at every pass (single layers 0.14–0.29), the level of line number alone (0.16).
   - On six-line sheets it rose to 0.46–0.51 by pass 5.
   - Part of this may be the probe: 8 classes on 128 sheets leaves 16 sheets a class. And the model is right far less often here.
7. **Wrong answers have the verdict after the loop, but not in it.**
   - At 3 and 5 passes, layers 21–22 find the faulty line on 87–90% of wrong answers. Loop layers 8–17 find it on 21–41%.
   - Right answers come with the loop's verdict (91–98%).
   - So what separates right from wrong is the loop's own verdict, not whether the model can check a line. The sharp post-loop verdict is never fed back.
   - This is finding 2 with a wider gap: the longer the sheet, the more the loop's verdict is the bottleneck.

## Across pass counts (added 2026-12-14)

Does a probe fit at one pass count read another? `scripts/interp_cross_pass.py` (CPU, this
section's 128 six-line records; `results/interp_probe/cross_pass.csv`) fits the line probe at one
pass count and reads each held-out sheet at every pass count. "Found" is the share of sheets whose
top-scoring line is the faulty one; line number alone gives 0.32.

| Layer | Fit at | Read at 5 | Read at 3 | Read at 1 |
|---|---|---:|---:|---:|
| 21 (post-loop) | 5 | **0.88** | 0.84 | 0.76 |
| | 3 | 0.84 | **0.80** | 0.82 |
| | 1 | 0.82 | 0.80 | **0.87** |
| 17 (loop end) | 5 | **0.73** | 0.70 | 0.57 |
| | 3 | 0.76 | **0.70** | 0.55 |
| | 1 | 0.66 | 0.66 | **0.62** |

- **3 and 5 passes share one code.** A probe fit at one reads the other within 0.04 of a probe fit
  there, at every layer here, in the loop and after it.
- **1 pass is partly its own.** Between 1 pass and 3 or 5, a probe loses 0.05–0.15 against one fit
  at the pass count it reads, at every layer here (layer 13 up to 0.14, layer 22 up to 0.15).
- **After the loop the transfer still works.** Every post-loop read stays at 0.71 or more, against
  0.32 from line number alone; inside the loop, reads of the 1-pass state fall to 0.48–0.57.
- **For monitors:** a post-loop probe fit at one pass count can watch a model run at another, at
  some cost; fit it at the pass count it will watch when that is possible. For GLM-5.4's 1-pass
  ablation (`docs/glm-loop-interp-plan.md`), expect a probe fit on the 2-pass model to read it, with
  a loss to measure there.

## What this does and does not show

- **A probe shows information, not use.** The patch and splice tests (`results/interp_pilot.md`)
  are the causal side. Nothing here shows that the answer reads the line-end verdict.
- **Line ends see only the lines above them.** The line probe reads a local check of that line, not
  a comparison across the sheet.
- **Selection.** The sheets still wrong at 3 or 5 passes are the harder ones. Most sheets wrong at
  pass 1 are right by pass 3, so the pass-1 and pass-3 wrong groups are different sets.
- **Small, two rungs.** 128 sheets each of one 6-line and one 8-line rung. The answer probe is 6-
  or 8-way on 128 sheets, so its single-layer values are noisy. The group means are the safer read.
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
  - The 1-pass smoke adapter fits this, at activation level. Its effect sits in loop layers 6–14, peaking at 12–14, with 0.01 a layer in 18–23 (`results/interp_adapter.md`). It is trained at 1 pass, so it is not yet the test.
  - The 3-pass smoke adapter, run at 3 passes, keeps 0.65 of its effect in loop layers 6–17, about evenly per layer between 6–8 and 9–17. Layers 18–23 alone keep 0.03. Its effect is small (0.19 nats on average), so this is a weak test (`results/interp_adapter.md`, round 3).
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
