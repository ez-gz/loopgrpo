# Step 1: the 1-pass twin of the smoke run (gate report)

Step 1 of `docs/reviews/2026-12-10-review-2.md`. It has no kill line; it sets priors for H2a.

**1-pass training closes most of the depth gap on the banks it trained on, and about a third of it
on the harder sheets it never saw.** On `recon:tier1`, the primary readout, the 1-pass adapter at
1 pass reaches 85% of what the untrained model gains from 1 to 3 passes [50%, 150%]. On the five
held-out sheet rungs of 6 lines or more, which review 2 names as the honest H2a readout, it reaches
30% [18%, 45%]. The depth advantage survives training: the 3-pass adapter at 3 passes still beats
the 1-pass adapter at 1 pass by 23 points on those sheets [17, 30].

**Recommendation: do not spend the +$6 extension now.** The rule says to extend the 1-pass run to
100 steps if recon is ambiguous. Recon is ambiguous between partial and full closure, but the
readout H2a actually uses (6+ line sheets) is not, and step 6 is this same 1-pass arm at 100 steps
with 3 seeds. A separate single-seed extension would duplicate one of its seeds.

**Spend: $5.69 of the ~$8 budgeted**, from Modal's ledger: training $2.89 (`p3_smoke_p1`) and the
three cross-pass evals $2.80 (base $0.78, each adapter $1.01). The 3-pass adapter is `p3_smoke`
from Phase 3, already paid for.

## What ran

- `p3_smoke_p1`: `p3_smoke`'s config with `model.passes=1`. Same seed (0), same item stream, same
  30 steps. The two run cards differ only in `model.passes` and `name`.
- The base model and both adapters were evaluated at 1, 3 and 5 passes on 480 items
  (`configs/p1_twin_eval.yaml`, run on Modal, greedy decoding, eval batch 4). The 480 are:
  - the 144 held-out items of the three trained tasks (recon 48, sudoku 48, recheck 3- and 4-line
    sheets 24 each);
  - seven harder rungs that neither adapter trained on, 48 items each: noref sheets of 4, 6, 8 and
    14 lines, ref sheets of 6 and 8 lines, and recon `t4core`.
- Intervals are 95% paired bootstrap intervals over items. Closure is
  (a1 at 1 pass − base at 1 pass) / (base at 3 passes − base at 1 pass).

Tables: `results/p1_twin/accuracy.csv`, `contrasts.csv`, `training.csv`, `adapter_layers.csv`,
written by `scripts/p1_twin_summary.py`.

## Accuracy

Columns are eval passes. "a3" is the adapter trained at 3 passes and "a1" the one trained at 1 pass.

| Items | n | base 1 | base 3 | base 5 | a3 1 | a3 3 | a3 5 | a1 1 | a1 3 | a1 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| recon:tier1 (primary) | 48 | 25.0 | 66.7 | 83.3 | 33.3 | 93.8 | 100.0 | 60.4 | 81.2 | 95.8 |
| trained mix (3 tasks) | 144 | 26.4 | 57.6 | 61.1 | 31.9 | 70.1 | 71.5 | 55.6 | 66.0 | 71.5 |
| sheets of 6+ lines | 240 | 3.8 | 32.9 | 39.2 | 6.2 | 35.8 | 41.2 | 12.5 | 40.0 | 41.7 |
| harder rungs (all 7) | 336 | 4.8 | 35.1 | 42.0 | 7.7 | 40.8 | 46.4 | 15.2 | 42.6 | 47.3 |
| all 480 | 480 | 11.2 | 41.9 | 47.7 | 15.0 | 49.6 | 54.0 | 27.3 | 49.6 | 54.6 |

## Readouts

| Readout | recon (48) | trained mix (144) | 6+ line sheets (240) | harder rungs (336) |
|---|---|---|---|---|
| Closure | **0.85** [0.50, 1.50] | 0.93 [0.70, 1.26] | **0.30** [0.18, 0.45] | 0.34 [0.24, 0.46] |
| Base gap, 3 − 1 passes | +41.7 | +31.2 | +29.2 [23.3, 35.4] | +30.4 |
| Left after training: base at 3 − a1 at 1 | +6.2 [−14.6, +25.0] | +2.1 [−6.2, +10.4] | +20.4 [13.8, 26.7] | +19.9 [14.9, 25.3] |
| Gap after training: a3 at 3 − a1 at 1 | +33.3 [20.8, 47.9] | +14.6 [6.9, 22.2] | +23.3 [16.7, 30.0] | +25.6 [19.9, 31.2] |

What this says:

1. **Substitution works in-distribution.** Thirty steps at 1 pass take the trained mix from 26% to
   56% at 1 pass, against 58% for the untrained model at 3 passes. Of the 45 items a1 gains at
   1 pass, 3 go the other way.
2. **It does not carry to harder sheets.** On the 6+ line sheets, a1 at 1 pass goes from 3.8% to
   12.5%. The untrained model at 3 passes has 32.9%. Most of what loops buy on long sheets is not
   something 30 steps of 1-pass RL can learn. That is the result H2a needs, at one seed.
3. **The depth advantage survives training.** H2a's second readout, the gap after training, is
   +23 points on 6+ line sheets against +29 before. RL lifted both arms and the gap shrank by about
   6 points.
4. **Training at 1 pass helps 3-pass inference as much as training at 3 passes**, except on recon.
   Over all 480 items, a1 at 3 passes and a3 at 3 passes are both 49.6% (+7.7 over base each). On
   recon, a3 at 3 passes is better: 93.8% against 81.2%, +27.1 against +14.6 over base. One seed,
   so this is a prior, not a finding.
5. **Recon is the noisy rung.** The base model gains 42 points from 1 to 3 passes on recon, but
   the closure interval runs from 0.5 to 1.5 on 48 items. Recon is also the "identity, no
   arithmetic" control tier, so the review already ruled it out as H2 evidence.

## Training and the adapters

| Run | Steps | Reward | Groups with signal | Peak GPU |
|---|---|---|---|---|
| a3 `p3_smoke` | 1–10 / 11–20 / 21–30 | 0.47 / 0.52 / 0.61 | 81% / 64% / 58% | 82.0 GiB |
| a1 `p3_smoke_p1` | 1–10 / 11–20 / 21–30 | 0.21 / 0.24 / 0.41 | 69% / 71% / 76% | 78.8 GiB |

- The 1-pass run starts lower and keeps its signal: the share of groups with signal rises as the run
  goes on, where the 3-pass run's falls. A 100-step 1-pass run is less likely to run out of signal
  than a 3-pass one.
- Update norm in the looped core (layers 6–17, half the layers) as a share of the whole adapter:
  61.0% for a3, 57.3% for a1. The largest per-layer update is at layer 16 for a3 and layer 12 for
  a1. The per-layer profiles correlate at 0.68. Both arms move the core more than the rest; the
  3-pass arm only a little more.

## Caveats

- One seed, 30 steps. Step 6 has 3 seeds at 100 steps and gives the seed-to-seed spread that this
  run lacks.
- 48 items per rung. Pooled readouts (240 and 336 items) are the ones to trust.
- Greedy decoding at eval batch 4. Phase 3 checked this path against llama.cpp only to within one
  item on 24 items.
- Both adapters trained on recheck sheets of 3 and 4 lines. The "noref sheets of 4 lines" rung is
  a different generator setting from the trained `ref_4` bank, but it is close to it. The 6+ line
  readout leaves it out.
- `first_batch` hashes differ between the two runs by design: the hash covers sampled completion
  tokens. The two runs' item streams match (run cards).

## Addendum (2026-12-13): split by where the fault is

**1-pass training learned to repair last-line faults, not to find earlier ones.** One pass already
repairs some faults on a sheet's last line. Finding an earlier faulty line is what extra passes buy
(`results/depth_map.md`; the interp pilot's causal test). Splitting the same eval rows by the
faulty line's position shows which of the two the adapters learned. Table:
`results/p1_twin/by_fault.csv`, from `scripts/p1_twin_by_fault.py` (no new compute).

| All recheck sheets | n | base 1 | base 3 | a1 1 | a1 3 | a3 1 | a3 3 | closure (a1 at 1 pass) |
|---|---|---|---|---|---|---|---|---|
| fault on the last line | 108 | 17.6 | 52.8 | 54.6 | 64.8 | 27.8 | 60.2 | **1.05** [0.81, 1.35] |
| fault on an earlier line | 228 | 2.2 | 35.1 | 8.3 | 39.5 | 3.5 | 37.7 | **0.19** [0.09, 0.30] |

- **Last-line faults.** On these, the 1-pass adapter at 1 pass matches the untrained model at 3 passes.
  - The held-out 6+ line sheets give 1.00 [0.41, 3.0], on 44 sheets.
  - The held-out 4-line sheets give 0.80 [0.50, 1.17], on 28 sheets.
- **Earlier-line faults.** It closes about a fifth of the gap.
  - The held-out 6+ line sheets give 0.21 [0.09, 0.34], on 196 sheets.
  - The 20 held-out 4-line sheets with an earlier fault give 0.00: none right at 1 pass before
    training or after. The untrained model at 3 passes gets 45% of them.
- **The 3-pass adapter shows the same tilt.**
  - At 3 passes it gains 7.4 points on last-line faults and 2.6 on earlier ones.
  - At 1 pass it gains 10.2 points on last-line faults and 1.3 on earlier ones.
- **The training mix explains part of it.**
  - 75% of the trained rungs' sheets have the fault on the last line: every 3-line noref sheet, and
    half of the 4-line ref sheets (36 of the 48 held-out sheets of those rungs).
  - So 30 steps trained mostly on faults that 1 pass can already reach. "1-pass RL cannot learn
    to find the line" is not shown. What is shown is "it did not, on this mix".
- **For week 2 (H2a).** The v2 stream spreads faults over lines 3 to n, so it can test this
  properly.
  - Report closure separately for last-line and earlier-line faults. A pooled closure mixes a
    repair the loop does not need with the search it does.
  - On the earlier-line split, "1-pass training substitutes for loops" means finding the line in
    one pass.

## Next

- Step 2 (the depth map on the 64 GB Mac) is running: p1/p3/p5, then p2/p4, then p6.
- Step 3, the prompt-once step on the GPU (~$3), comes next. It is the last spend before the week-2
  report.
