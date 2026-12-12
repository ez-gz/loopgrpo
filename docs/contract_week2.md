# Week-2 contract (step 4)

> **From step 6 on, `docs/contract_week2_v2.md` replaces this contract's runs and costs** (written
> 2026-12-12 after step 5). The hypotheses, notation and rungs below still hold.

Step 4 of `docs/reviews/2026-12-10-review-2.md`. Written 2026-12-10, before the depth map (step 2)
landed. Everything below is fixed before any week-2 result exists. The rungs are chosen from the
depth map by rules written here and applied by code (`contract_picks` in
`scripts/depth_map_report.py`), not by reading the results. Three amendments followed the depth
map, before any week-2 run; they are listed, with reasons, at the end. Changing anything here after
a week-2 run has started means saying so, with the reason, in that step's gate report.

## Fixed for every run

| Setting | Value | Why |
|---|---|---|
| Model | `thinkingmachines/TML-d24-varloop-research` @ 422ff4f, BF16, dense experts | as every phase |
| Attention | eager, training and eval | flex moves ~3% of eval answers (`results/eval_speed.md`) and does not speed the step (`results/step3.md`) |
| Trainer | `loopgrpo.train_prompt`, gradient checkpointing on | `results/step3.md`: gradient equal to trl's, 5 passes fit |
| Step | 8 prompts × 8 completions × 32 tokens, temperature 1 | as `configs/phase4_draft.yaml` |
| Optimiser | lr 1e-5, dapo loss, group-scaled rewards, beta 0 | as phase 3 |
| Adapter | LoRA r16 α32 on attention q/k/v/o in all 24 layers and on the experts | as phase 3 |
| RL objective | right/wrong reward; dynamic sampling, `max_draws_per_step` by rule D | review 2, critique 5 |
| Supervised objective | loss on the gold answer, weight 1; 8 prompts a step, no filter | review 2, critique 4 |
| Training stream | one stream over the rungs of rule A, equal items a rung, `train.seed_base: 100000`, at least steps × draw cap items | fresh items; `seed` only reorders them |
| Seeds | `seed` sets the LoRA init, the sampling and the stream order; every arm with the same seed shares the stream order | |
| Eval | `stack_check tf`, greedy, batch 4, 32 tokens, at 1, 3 and 5 passes | `results/eval_speed.md` |
| Eval items | 200 a rung, `heldout.seed_base: 110000`, any item that is also a training item dropped | about ±7 points on one rung, ±4 on the 600-item pool |
| Base model | evaluated once on the eval items, shared by every contrast | |
| Run card | git SHA, model revision, passes, seed, full config, for every run | spec |
| Configs | `configs/week2.yaml` (every arm), `configs/week2_eval.yaml` (the eval set), with the depth map's picks | dry-run and tiny-model smoke, RL and supervised |

## Rungs, by rule

- **A, training stream:** noref and ref sheets of 4 or more lines whose base mixed-group rate (8
  samples, temperature 1) reaches 20% at 1, 3 or 5 passes. 3-line sheets never enter: there the
  fault is always the last line.
- **B, chain:** `chain` enters only if the base greedy beats always giving the most common answer
  by 15 points at some step count of 2 or more, at 1, 3 or 5 passes (review 2, step 2; amended,
  see below). It then brings those step counts, both into the stream and into the eval set.
- **C, primary pool:** the three rung-A sheets of 6 or more lines with the largest base greedy gain
  from 1 to 3 passes, fewer lines first on ties. 600 items. Every primary contrast is pooled over
  them.
- **D, draw cap:** `max_draws_per_step` is 8 × ⌈1 / m⌉, at most 32, where m is the base 1-pass
  mixed rate averaged over the stream's rungs. It is the same cap for every RL arm.
- **Eval set:** the primary pool, plus 200 noref sheets of 4 lines (in distribution), plus 200 of
  `chain` if B holds.

**The depth map's picks** (`results/depth_map.md`):

| Rule | Pick |
|---|---|
| A, stream | noref 4, 6, 8, 14, 22 and ref 4, 6, 8 |
| B, chain | out: no step count of 2 or more clears the margin |
| C, primary pool | noref 6, 8, 14: base 1→3 gains of +40, +31 and +26; base pooled 3%, 35% and 42% at 1, 3 and 5 passes |
| D, draw cap | 32: the stream's 1-pass mixed rate is 12% |
| Eval set | 800 items: noref 4, 6, 8 and 14 |

## Primary contrasts

Notation: B_k is the base model at k passes; A^j_k is the RL adapter trained at j passes and
evaluated at k; g_j = A^j_j − B_j is an arm's gain at its own depth. All contrasts are paired by
item on the primary pool, with 95% paired bootstrap intervals over items. Each is also computed
for the supervised adapters (S^j_k) and reported beside its RL twin. `scripts/week2_summary.py`
computes all of them; on step 1's rows it reproduces step 1's column below.

| Hypothesis | Primary contrast | Read in | Step 1 (30 steps, 6+ line sheets) |
|---|---|---|---|
| H1, RL raises accuracy at the trained depth | A^3_3 − B_3 | step 5 (60 steps), step 7 | +2.9 |
| H2a, substitution | closure (A^1_1 − B_1) / (B_3 − B_1) | step 6 | 0.30 [0.18, 0.45] |
| H2a, gap after training | A^3_3 − A^1_1 | step 7 | +23.3 [16.7, 30.0] |
| H2, the gain grows with depth | g_3 − g_1 | step 7 | −5.8 [−11.3, −0.8] |
| H2b, unlock | g_5 − g_3 = (A^5_5 − A^3_3) − (B_5 − B_3) | step 7 | none |
| H3, transfer | A^5_3 − A^1_3 | step 7 | none (A^3_3 − A^1_3 was −4.2) |

How an RL null is read against its supervised twin:
- **Supervised moves and RL doesn't:** the RL signal is the limit, not the depth.
- **Neither moves:** the depth or the adapter can't learn it at this size.

Reported beside the contrasts, never as primary:
- each arm's kept prompts by rung;
- the share of each adapter's update norm in the looped layers 6–17 (review 2, critique 6: an
  adapter that learns outside the loop makes H3 say nothing about it);
- noref accuracy by fault position.

## Runs and stop rules

The stop rules are review 2's. "Moves" means the 95% interval's lower end is above 0.

| Step | Arms | Steps | Eval | Stop or decision rule | Cost |
|---|---|---|---|---|---|
| 5 | p3: RL and supervised, seed 0 | 60 | base at 1, 3, 5; adapters at 3 | supervised under +8 points on the 600-item pool → the task or adapter is wrong; stop. Supervised moves and RL doesn't → fix the RL signal before step 6 | ~$13 |
| 6 | p1: RL seeds 0, 1, 2 and supervised seed 0 | 100 | 1, 3, 5 | none. The spread σ is the SD of A^1_1 − B_1 over the three RL seeds | ~$16 |
| 7 | p3 and p5: RL and supervised, seed 0 | 100 | 1, 3, 5 | seeds 1–2 only for contrasts above 2σ; otherwise reported as one seed | ~$42, up to ~$109 with seeds |

The costs come from `results/step3.md`'s step times and the depth map's mixed rates:
- **RL draws:** at 3 and 5 passes about 32% of groups are mixed, so a step draws ~25 prompts to keep
  8. That is ~116 s a step at 3 passes and ~135 s at 5. At 1 pass every step draws the cap of 32
  and keeps ~4, ~20 s a step.
- **Supervised** steps cost 8 backward passes: ~7, 14 and 20 s at 1, 3 and 5 passes.
- Each eval at 1, 3 and 5 passes is ~24 min for 800 items.
- Each job adds ~5 min of loading.
- Week-2 prompts average 864 tokens against step 3's 773; 22-line sheets are the longest at
  1,084. So step 3's times carry over to within ~12%, and step 3's 5-pass mix rows, with longer
  prompts, fit in memory.

Week 2 totals ~$71 without step 7's extra seeds, ~$138 with all of them. $9.30 of review 2's $120
is spent (steps 1 and 3, plus the eval speed check), so the plan fits unless both step-7 arms
clear the 2σ rule. Each step needs Griffin's go before it starts, and each ends with a gate report
in `results/`.

## Not in week 2

- Training on recon, sudoku and 3-line sheets (reviews 1 and 2).
- Eval at 2, 4 and 6 passes: the depth map covers the base model there.
- The spec's knowledge-bank control. Week 2 trains on recheck only, so H1's control says little.
  It can be added to the eval set for ~$0.35 a model if wanted.
- Flex attention, and batching the sampling of a step's prompts: the latter is the next speed
  lever (sampling is ~85% of an RL step at 3 and 5 passes), but nothing here needs it.

## Amendments

Made after the depth map and before any week-2 run (`results/depth_map.md`):

1. **Rule B counts step counts of 2 or more.** Review 2's condition is necessary ("enters only
   if"); the first draft made it sufficient. Only 1-step chains cleared it, and a 1-step chain
   has no serial steps and no depth effect (65%, 54% and 65% at 1, 3 and 5 passes). At a 67%
   1-pass mixed rate, it would have been ~40% of the 1-pass arm's kept prompts.
2. **Rules A and B read passes 1, 3 and 5 only**, the depths week 2 trains and evaluates at. The
   depth map's 2-, 4- and 6-pass runs cannot move the picks.
3. **Costs corrected.** The first draft priced RL steps as if most groups were mixed at 3 and 5
   passes. They aren't, so RL arms cost about three times as much at those depths.
