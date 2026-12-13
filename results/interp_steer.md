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

Pending: runs after the full hint run finishes, since it needs that run's records.
