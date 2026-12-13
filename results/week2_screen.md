# Week-2 v2 screen (64 GB machine, finished 2026-12-13 01:33)

`configs/week2_screen.yaml` on the 64 GB Mac's llama.cpp (Q8_0): every v2 stream item (8 rungs × 600) sampled 8 times at temperature 1, 10 tokens, at 1, 3 and 5 passes. Queue job `week2_screen`, exit 0, ~25 h. Files: `results/week2_screen/items.csv` (per item and depth: samples right, parsed, distinct) and `sweep_summary.csv` (per rung and depth).

## What the trainer keeps

`train_prompt.screen` with `configs/week2_v2.yaml` (`keep_no_signal: 0.15`) keeps **2,611 of 4,800** items: 2,177 mixed at one depth or more, plus 434 kept by hash. `tests/test_week2_v2.py` pins these counts.

| Rung | Mixed | Kept by hash | Dropped |
|---|---:|---:|---:|
| noref_4 | 364 | 39 | 197 |
| noref_6 | 332 | 40 | 228 |
| noref_8 | 266 | 62 | 272 |
| noref_14 | 213 | 56 | 331 |
| noref_22 | 179 | 79 | 342 |
| ref_4 | 382 | 32 | 186 |
| ref_6 | 273 | 59 | 268 |
| ref_8 | 168 | 67 | 365 |

All 4,800 items at each depth:

| Passes | 0 of 8 right | Mixed | 8 of 8 | Sample accuracy |
|---:|---:|---:|---:|---:|
| 1 | 4,420 | 374 | 6 | 2.6% |
| 3 | 2,875 | 1,476 | 449 | 25.7% |
| 5 | 2,642 | 1,503 | 655 | 31.8% |

## A risk for the 1-pass arm

Each RL arm filters its own draws at its own depth: a step draws until 8 prompts are mixed or 32 have been drawn. Among the kept items, 14% were mixed at 1 pass in the screen, against 57% at 3 and 58% at 5.
- If the screen counts held exactly, a 1-pass step would fill only ~4.6 of its 8 prompts.
- If 0-of-8 items give a mixed group on a fresh draw at a light prior (p ≈ 0.03), a step fills ~7.6 and 79% of steps are full (simulated, 3,000 steps).
- At 3 and 5 passes every simulated step is full, after ~14 draws.

The cost is small, because 1-pass draws are the cheapest. The risk is to the comparison: if the 1-pass arm trains on fewer signal groups a step, part of any H2 slope (gain growing with passes) would come from that. v2-1 trains only at 3 passes, so the first 1-pass RL arm is v2-2's. The screen cannot settle this without a code change: its sample seeds are fixed by item, depth and index, and it samples llama.cpp Q8_0, not the trainer's BF16.

**Recommendation for v2-2:** read the 1-pass arm's kept-per-step from its `train_groups.jsonl` after the first checkpoint (25 steps, minutes). If it averages under ~7, either raise `max_draws_per_step` for the 1-pass arm and resume (64 costs about 30 more 1-pass draws a step), or keep it and report the H2 contrasts alongside signal groups seen per arm. Either is a contract change, so it is Griffin's call.
