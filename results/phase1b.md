# Phase 1b: the loop-sensitive rungs at 48 items each

**The Phase 1 training mix stands.** The same three rungs clear the 30% mixed-reward bar at 1, 3
and 5 passes, now on 48 items a rung instead of 11, and no other rung joins them.

Phase 1 passed its gate, but it picked the recheck_v2 and recon rungs from 11 items each, close
enough to the bar that one item could flip a rung. This sweep reran those rungs on fresh items:
480 items, 8 samples each, at 1, 3 and 5 passes (11,520 samples), on the 64 GB machine with the
same Q8_0 model and sampling as Phase 1. The config is `configs/phase1b_mix.yaml` and the numbers
are in `results/phase1b/sweep_summary.csv`.

"Mixed" is the share of items whose 8 samples do not all get the same reward, which is what gives
GRPO a gradient. A rung goes in the mix when that share is at least 30% at every trained pass count.

| Rung | Mixed at 1 pass | 3 passes | 5 passes | Accuracy at 1 pass | 3 passes | 5 passes | In the mix |
|---|---|---|---|---|---|---|---|
| `recheck_v2:noref@d0.25` | 56% | 50% | 46% | 23% | 38% | 44% | yes |
| `recheck_v2:noref@d0.5` | 23% | 52% | 42% | 11% | 40% | 59% | no: 1 pass |
| `recheck_v2:noref@d0.75` | 6% | 31% | 40% | 2% | 33% | 47% | no: 1 pass |
| `recheck_v2:noref@d1` | 6% | 35% | 38% | 3% | 24% | 46% | no: 1 pass |
| `recheck_v2:noref@d2` | 2% | 40% | 40% | 0% | 19% | 33% | no: 1 pass |
| `recheck_v2:ref@d0.5` | 44% | 42% | 54% | 21% | 31% | 42% | yes |
| `recheck_v2:ref@d0.75` | 10% | 27% | 42% | 6% | 18% | 28% | no: 1 and 3 passes |
| `recheck_v2:ref@d1` | 0% | 27% | 27% | 0% | 12% | 18% | no: every pass count |
| `recon:tier1` | 81% | 79% | 71% | 19% | 70% | 81% | yes |
| `recon:t4core` | 12% | 50% | 50% | 3% | 24% | 33% | no: 1 pass |

## What this says

- **The two borderline rungs from Phase 1 are out, clearly.** `recheck_v2:ref@d0.75` had 3 of 11
  items mixed at 1 pass and `recon:t4core` had 10 of 34. On 48 items they are at 10% and 12%.
- **One pass is the binding constraint.** Every rung but `recheck_v2:ref@d0.75` and `ref@d1` has
  signal at 3 and 5 passes. A mix for the 3-pass and 5-pass arms alone could use eight rungs; the
  1-pass arm limits all three arms to the same three, because the plan trains every arm on one mix.
- **All three chosen rungs respond to depth.** Accuracy from 1 to 5 passes roughly doubles on the
  two recheck rungs (23% to 44%, 21% to 42%) and quadruples on `recon:tier1` (19% to 81%).
- **At 3 passes about a quarter of recheck answers keep going after the answer** (25% to 31%
  against 1% to 7% at 1 pass), and the share of clean answers falls to between 67% and 83%. This
  is the model's behaviour at that depth, not a harness fault, and training at 3 passes will be
  rewarded for fixing it. A reward gain there is partly format, so the report for that arm should
  separate the two.

## What it changes

Nothing in `configs/train_mix.yaml`. `configs/phase4_draft.yaml` already draws equally from the
three banks (recheck_v2, recon, sudoku) on these rungs; equal weight per bank is still a
recommendation waiting on Griffin's decision, since the Phase 1 mix by item count is 200 sudoku
items to 55 from the two loop-sensitive banks.
