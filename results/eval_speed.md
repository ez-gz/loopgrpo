# Eval speed: attention and batch size, for step 4's contract

Step 4 fixes one eval setting for every week-2 arm. Evals are now the largest week-2 cost line
(step 1: about $1 an adapter for 480 items at 1, 3 and 5 passes, eager attention, batch 4), so
before fixing the setting this measured the alternatives. `scripts/eval_speed.sh`, one Modal job,
$0.37: greedy, 3 passes, the same 120 held-out items of `configs/p1_twin_eval.yaml` (12 a task:
recheck ladder, recon tier 1 and tier 4, sudoku).

| setting | eval seconds | peak GiB | accuracy | answers that differ from eager batch 4 |
|---|---|---|---|---|
| eager, batch 4 (step 1's) | 57 | 63.1 | 42.5% | |
| eager, batch 16 | out of memory | | | |
| flex, batch 16 | 41 (1.39×) | 75.3 | 39.2% | 21 of 120 |
| flex, batch 32 | out of memory | | | |

Of the 21 changed answers, 17 go from one wrong number to another (5650 to 6590, 192 to 251):
items the model is guessing on, where any change in rounding moves the guess. 4 change
correctness, all from right under eager to wrong under flex. 4 to 0 is weak evidence (sign test
p = 0.125) but not none. The flips sit in recon tier 4 (5 of 12), the longer recheck sheets and
`ref_8`; none on sudoku or the 3- and 4-line sheets.

**Decision: week 2 evaluates with eager attention at batch 4**, the setting step 1 used, so step
1's base and adapter numbers stay comparable with week 2's. Flex would save about 30% of eval time,
some $4 over week 2, which does not pay for a setting that may move accuracy by a few points
one way.

**What it says about the experiment.** Greedy answers on items the model gets wrong are fragile:
a change of batch shape or attention kernel moves about 1 in 6 of them, and about 3% of items
change correctness. So every arm and the base must be scored with one setting (attention, batch
size, item order), which the contract states, and contrasts must be paired item by item.
