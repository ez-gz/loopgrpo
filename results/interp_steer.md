# Interp: steering the 1-pass model with what the true hint changes

The true hint ("the wrong result is on line F", `results/interp_hint.md`) makes the 1-pass model
right on sheets it otherwise gets wrong. Can one vector in one place do the same? The place is the
residual stream at the answer position (the position that predicts the answer's first digits),
after one layer of the 1-pass model.
- If a vector that only says "line F" rescues the answer, then what 1 pass lacks is a pointer to
  the line, not the arithmetic.
- It is also the first weak-point test: a direction that repairs a known failure, found from the
  model's own states. A targeted fine-tune could aim at it later.

Run on the real model (Transformers, experts packed, this 32 GB Mac's GPU). Free; no paid compute.
Code: `loopgrpo/interp_steer.py`. Tables will go in `results/interp_steer/`.

## Setup

- **Sheets steered:** the first 64 of the 128 interp sheets (`recheck_v2:noref@d0.75`) that the
  1-pass model gets wrong without a hint (123 are wrong).
  - **never:** also wrong at 3 and 5 passes.
  - **looped:** right at 3 or 5 passes.
- **The difference:** for each sheet j and layer L, d_j[L] is the 1-pass state with the true hint
  minus the state without it, at the answer position. It comes from the saved records
  (`runs/interp_hint`, `runs/interp_probe`); no new forward is needed.
- **Conditions,** each added after one layer, at the answer position only, in the run without a hint:
  - **line:** the mean of d_j over the other sheets whose fault is on the same line. It says "the
    fault is on line F" and carries nothing else about this sheet.
  - **away:** the same mean for line g, the hint test's false line (lines 3 or 6, far from F). This
    is the control: it holds the hint's generic part and points at a wrong line.
  - **own:** the sheet's own d. Everything the hint changed in that place: an upper bound.
  - **none:** no vector. It must reproduce interp stage B's 1-pass answer.
- **Layers:** 5 (the last before the loop), 9, 13 and 17 (loop, pass 1), and 21 (after the loop).
- **Reads:**
  - greedy right (every answer token);
  - first digits right (the top token at the answer position);
  - the top token's class (corrected / line g's result / the fault's printed result / another
    line's / other);
  - the change in log P of the corrected answer against the unsteered row.

## Predictions, written before any steered run

1. **own repairs what the hint repairs, more so the later the layer.** At layer 21 only two layers
   remain, so the hinted state is nearly the hinted answer.
   - Prediction: first digits right under own@21 on at least 80% of the sheets the true hint
     itself gets right at 1 pass.
   - Prediction: fewer at layer 5, where the loop still has to use the pointer.
2. **line rescues some sheets, and away does not.** Stage B found that the 1-pass model's
   post-loop layers mark the faulty line on its own tokens (line probe 0.81–0.88) while its answer
   is wrong. So 1 pass may lack only the pointer at the answer position.
   - Prediction: at its best layer, line gets first digits right on at least 15% of the 64 sheets.
   - Prediction: away gets first digits right on under 5%, and it moves the top token toward line
     g's result, as the false hint does.
   - Against it: if line rescues no more than away, the hint's effect is not one shared direction
     per line. It would depend on the sheet's own values, which only own carries.
3. **line works on looped sheets more than on never sheets.** On never sheets 5 passes fail too, so
   finding the line is not their only gap.

## Results

64 sheets (26 never, 38 looped), run on the 64 GB Mac (queue job `interp_steer`, 2026-12-14, 85 minutes).
Tables are in `results/interp_steer/`.
- The unsteered row reproduces the saved 1-pass answer on 63 of 64. One never sheet turns right in
  this batch shape (log P gap up to 1.8 nats), so its unsteered row reads 1/64.
- The true hint itself gets 62 of these 64 right at 1 pass.

| Right of 64 (first digits right) | layer 5 | 9 | 13 | 17 | 21 |
|---|---|---|---|---|---|
| line ("the fault is on line F") | 1 (1) | 1 (1) | 2 (2) | 4 (4) | 0 (0) |
| away (control: line g) | 1 (1) | 1 (1) | 1 (1) | 4 (4) | 0 (0) |
| own (the sheet's own change) | 1 (1) | 2 (2) | 2 (2) | **52 (54)** | **47 (52)** |

1. **Prediction 1 holds, with a cliff.**
   - From layer 17 on, own gives the first digits right on 54 and 52 of 64. Of the 62 sheets the
     true hint gets right, that is at least 50 at layer 21 (81%, just over the 80% bar).
   - Before that it does nothing: 1–2 of 64 at layers 5, 9 and 13.
   - So the hint's effect reaches the answer position between layers 13 and 17, at the end of the
     loop. Before that it lives at other positions (the hint sentence, the lines), and copying the
     answer position alone carries none of it.
   - This fits stage A's heads at layer 17 (1, 2, 8) and the head swaps: the answer position reads
     the line late.
   - At layers 17–21 own may simply carry the hinted answer itself, so its rescue there is close
     to a transplant. The informative part is the cliff.
2. **Prediction 2 fails.**
   - line rescues no more than the away control at any layer (4 against 4 at layer 17, at most 2
     elsewhere); predicted at least 15%.
   - The shared vector is not inert. At layer 17 it changes which line's result gets copied: line
     g's result is the top token on 5 sheets under line against 20 under away (17 unsteered).
     Mostly it pushes the answer somewhere else wrong.
   - So "the fault is on line F", averaged over sheets, is not what repairs the answer. What the
     hint writes into the answer position is specific to the sheet (the values to use, or the
     digits themselves), and only own carries it.
   - In a dry run on the 16 pilot sheets the two means already looked alike: at layer 17 their
     cosine with own was 0.62 for line and 0.58 for away.
3. **Prediction 3 is moot.** line does nothing on either group. own repairs never sheets as well as
   looped ones (21 of 26 against 31 of 38 at layer 17): the hint fixes sheets 5 passes cannot.

**What it means for the weak-point idea.**
- The 1-pass model's failure is not one missing direction at the answer position. It is a route:
  getting the right line's values to the answer position, which happens late (layers 13 → 17).
- A targeted fix should aim at that route: attention into the answer position from layers 14–17,
  where the layer-17 heads sit. An additive steering vector does not do it.
- Untested: steering at the line tokens or the hint tokens instead of the answer position, and a
  vector learned for the purpose (for instance a probe direction) instead of a mean difference.
