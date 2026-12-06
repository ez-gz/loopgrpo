# Phase 1: local baseline sweep

**Gate 1: PASS**

| Check | Result | Detail |
|---|---|---|
| Loop-flag test | pass | 1 vs 3 passes differ on 17/30 prompts; 1 pass against itself on 0/30 |
| Fidelity within 5 points at 1 and 3 passes | pass | recheck_v2 p1 +0.011; recon p1 -0.003; sudoku p1 +0.000; recheck_v2 p3 -0.005; recon p3 -0.015; sudoku p3 -0.021 |
| Training mix with at least 30% mixed-reward items | pass | p1 79%; p3 78%; p5 76% |
| At least 90% clean answers at 1 and 5 passes | pass | p1 97.9%; p5 94.6% |

## Training mix

Rungs with at least 30% mixed-reward items at 1, 3 and 5 passes (`configs/train_mix.yaml`):

- `recheck_v2`: `recheck_v2:ref@d0.5`
- `recheck_v2_easy`: `recheck_v2:noref@d0.25`
- `recon`: `recon:tier1`
- `sudoku`: `sudoku:d1`, `sudoku:d2`, `sudoku:d3`, `sudoku:d4`, `sudoku:d5`, `sudoku:d6`

## Fidelity against the harness (answer-first, greedy, sealed banks)

| Bank | Passes | Local | Harness | Diff | n |
|---|---|---|---|---|---|
| recheck_v2 | 1 | 3.1% | 2.1% | +1.1% | 96 |
| recon | 1 | 4.7% | 5.0% | -0.3% | 170 |
| sudoku | 1 | 32.8% | 32.8% | +0.0% | 119 |
| recheck_v2 | 3 | 18.8% | 19.3% | -0.5% | 96 |
| recon | 3 | 14.1% | 15.6% | -1.5% | 170 |
| sudoku | 3 | 36.1% | 38.2% | -2.1% | 119 |

## Sweep: 8 samples per fresh item at temperature 1.0

Mixed reward is the GRPO signal: the share of items whose 8 samples do not all earn the same reward. Answers differ counts items with more than one distinct answer.

| Bank | Rung | Passes | Items | Accuracy | Mixed reward | Answers differ | Thinks after answer | Shot echo | Repetition | Prompt tok/s | Gen tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recheck_v2 | ALL | 1 | 200 | 2% | 5% | 100% | 2% | 2% | 0% | 374 | 33 |
| recheck_v2 | ALL | 3 | 200 | 6% | 12% | 98% | 28% | 1% | 0% | 181 | 15 |
| recheck_v2 | ALL | 5 | 200 | 8% | 15% | 98% | 22% | 1% | 0% | 119 | 10 |
| recheck_v2 | recheck_v2:noref@d1 | 1 | 12 | 0% | 0% | 100% | 11% | 5% | 0% | 336 | 37 |
| recheck_v2 | recheck_v2:noref@d1 | 3 | 12 | 11% | 25% | 100% | 39% | 2% | 2% | 160 | 17 |
| recheck_v2 | recheck_v2:noref@d1 | 5 | 12 | 17% | 42% | 100% | 20% | 0% | 1% | 106 | 12 |
| recheck_v2 | recheck_v2:noref@d2 | 1 | 12 | 0% | 0% | 100% | 1% | 3% | 0% | 362 | 37 |
| recheck_v2 | recheck_v2:noref@d2 | 3 | 12 | 16% | 42% | 100% | 43% | 0% | 1% | 175 | 17 |
| recheck_v2 | recheck_v2:noref@d2 | 5 | 12 | 26% | 42% | 92% | 23% | 0% | 1% | 116 | 11 |
| recheck_v2 | recheck_v2:noref@d3 | 1 | 11 | 0% | 0% | 100% | 6% | 0% | 0% | 368 | 33 |
| recheck_v2 | recheck_v2:noref@d3 | 3 | 11 | 8% | 9% | 100% | 47% | 0% | 0% | 179 | 15 |
| recheck_v2 | recheck_v2:noref@d3 | 5 | 11 | 9% | 18% | 100% | 30% | 0% | 0% | 118 | 10 |
| recheck_v2 | recheck_v2:noref@d4 | 1 | 11 | 0% | 0% | 100% | 1% | 0% | 0% | 369 | 34 |
| recheck_v2 | recheck_v2:noref@d4 | 3 | 11 | 0% | 0% | 100% | 43% | 1% | 0% | 177 | 15 |
| recheck_v2 | recheck_v2:noref@d4 | 5 | 11 | 3% | 9% | 100% | 10% | 0% | 0% | 117 | 11 |
| recheck_v2 | recheck_v2:noref@d6 | 1 | 11 | 0% | 0% | 100% | 0% | 0% | 0% | 377 | 33 |
| recheck_v2 | recheck_v2:noref@d6 | 3 | 11 | 0% | 0% | 100% | 17% | 0% | 0% | 181 | 15 |
| recheck_v2 | recheck_v2:noref@d6 | 5 | 11 | 2% | 9% | 100% | 11% | 0% | 0% | 119 | 10 |
| recheck_v2 | recheck_v2:noref@d7 | 1 | 11 | 0% | 0% | 100% | 0% | 5% | 0% | 379 | 31 |
| recheck_v2 | recheck_v2:noref@d7 | 3 | 11 | 0% | 0% | 100% | 12% | 0% | 0% | 181 | 14 |
| recheck_v2 | recheck_v2:noref@d7 | 5 | 11 | 3% | 9% | 100% | 12% | 0% | 0% | 119 | 10 |
| recheck_v2 | recheck_v2:noref@d8 | 1 | 11 | 0% | 0% | 100% | 0% | 0% | 0% | 378 | 30 |
| recheck_v2 | recheck_v2:noref@d8 | 3 | 11 | 1% | 9% | 100% | 1% | 1% | 0% | 182 | 14 |
| recheck_v2 | recheck_v2:noref@d8 | 5 | 11 | 0% | 0% | 100% | 23% | 7% | 0% | 120 | 9 |
| recheck_v2 | recheck_v2:ref@d0.5 | 1 | 11 | 27% | 64% | 100% | 14% | 3% | 0% | 365 | 38 |
| recheck_v2 | recheck_v2:ref@d0.5 | 3 | 11 | 39% | 64% | 82% | 44% | 0% | 0% | 177 | 18 |
| recheck_v2 | recheck_v2:ref@d0.5 | 5 | 11 | 44% | 55% | 73% | 53% | 0% | 0% | 116 | 12 |
| recheck_v2 | recheck_v2:ref@d0.75 | 1 | 11 | 8% | 27% | 100% | 3% | 2% | 0% | 394 | 37 |
| recheck_v2 | recheck_v2:ref@d0.75 | 3 | 11 | 30% | 45% | 91% | 33% | 2% | 0% | 194 | 17 |
| recheck_v2 | recheck_v2:ref@d0.75 | 5 | 11 | 34% | 55% | 91% | 23% | 0% | 1% | 127 | 12 |
| recheck_v2 | recheck_v2:ref@d1 | 1 | 11 | 0% | 0% | 91% | 2% | 1% | 0% | 356 | 36 |
| recheck_v2 | recheck_v2:ref@d1 | 3 | 11 | 1% | 9% | 100% | 40% | 1% | 0% | 175 | 17 |
| recheck_v2 | recheck_v2:ref@d1 | 5 | 11 | 11% | 27% | 100% | 35% | 0% | 0% | 115 | 11 |
| recheck_v2 | recheck_v2:ref@d2 | 1 | 11 | 0% | 0% | 100% | 2% | 1% | 0% | 374 | 37 |
| recheck_v2 | recheck_v2:ref@d2 | 3 | 11 | 0% | 0% | 100% | 25% | 0% | 0% | 183 | 17 |
| recheck_v2 | recheck_v2:ref@d2 | 5 | 11 | 0% | 0% | 100% | 30% | 0% | 0% | 120 | 11 |
| recheck_v2 | recheck_v2:ref@d3 | 1 | 11 | 0% | 0% | 100% | 1% | 2% | 0% | 371 | 34 |
| recheck_v2 | recheck_v2:ref@d3 | 3 | 11 | 1% | 9% | 100% | 22% | 0% | 0% | 180 | 15 |
| recheck_v2 | recheck_v2:ref@d3 | 5 | 11 | 0% | 0% | 100% | 25% | 1% | 0% | 118 | 10 |
| recheck_v2 | recheck_v2:ref@d4 | 1 | 11 | 0% | 0% | 100% | 2% | 2% | 0% | 363 | 32 |
| recheck_v2 | recheck_v2:ref@d4 | 3 | 11 | 0% | 0% | 100% | 32% | 0% | 1% | 176 | 15 |
| recheck_v2 | recheck_v2:ref@d4 | 5 | 11 | 0% | 0% | 100% | 30% | 0% | 0% | 115 | 10 |
| recheck_v2 | recheck_v2:ref@d4.5 | 1 | 11 | 0% | 0% | 100% | 0% | 2% | 0% | 374 | 32 |
| recheck_v2 | recheck_v2:ref@d4.5 | 3 | 11 | 0% | 0% | 100% | 40% | 0% | 0% | 182 | 15 |
| recheck_v2 | recheck_v2:ref@d4.5 | 5 | 11 | 0% | 0% | 100% | 16% | 0% | 0% | 120 | 10 |
| recheck_v2 | recheck_v2:ref@d5 | 1 | 11 | 0% | 0% | 100% | 0% | 2% | 0% | 373 | 32 |
| recheck_v2 | recheck_v2:ref@d5 | 3 | 11 | 0% | 0% | 100% | 16% | 2% | 0% | 182 | 15 |
| recheck_v2 | recheck_v2:ref@d5 | 5 | 11 | 0% | 0% | 100% | 16% | 1% | 0% | 120 | 10 |
| recheck_v2 | recheck_v2:ref@d6 | 1 | 11 | 0% | 0% | 100% | 0% | 3% | 0% | 375 | 32 |
| recheck_v2 | recheck_v2:ref@d6 | 3 | 11 | 0% | 0% | 100% | 20% | 1% | 0% | 182 | 15 |
| recheck_v2 | recheck_v2:ref@d6 | 5 | 11 | 0% | 0% | 100% | 24% | 0% | 0% | 120 | 10 |
| recheck_v2 | recheck_v2:ref@d7 | 1 | 11 | 0% | 0% | 100% | 0% | 1% | 0% | 375 | 30 |
| recheck_v2 | recheck_v2:ref@d7 | 3 | 11 | 0% | 0% | 100% | 12% | 1% | 0% | 183 | 14 |
| recheck_v2 | recheck_v2:ref@d7 | 5 | 11 | 0% | 0% | 100% | 8% | 0% | 1% | 120 | 10 |
| recheck_v2 | recheck_v2:ref@d8 | 1 | 11 | 0% | 0% | 100% | 0% | 1% | 0% | 375 | 29 |
| recheck_v2 | recheck_v2:ref@d8 | 3 | 11 | 1% | 9% | 100% | 18% | 2% | 0% | 182 | 14 |
| recheck_v2 | recheck_v2:ref@d8 | 5 | 11 | 0% | 0% | 100% | 11% | 1% | 0% | 120 | 9 |
| recheck_v2_easy | ALL | 1 | 33 | 8% | 24% | 100% | 6% | 2% | 0% | 393 | 38 |
| recheck_v2_easy | ALL | 3 | 33 | 29% | 55% | 97% | 40% | 1% | 0% | 187 | 17 |
| recheck_v2_easy | ALL | 5 | 33 | 41% | 70% | 97% | 36% | 0% | 1% | 126 | 12 |
| recheck_v2_easy | recheck_v2:noref@d0.25 | 1 | 11 | 22% | 64% | 100% | 14% | 1% | 0% | 398 | 40 |
| recheck_v2_easy | recheck_v2:noref@d0.25 | 3 | 11 | 40% | 64% | 91% | 34% | 1% | 0% | 191 | 18 |
| recheck_v2_easy | recheck_v2:noref@d0.25 | 5 | 11 | 52% | 73% | 91% | 39% | 0% | 0% | 128 | 12 |
| recheck_v2_easy | recheck_v2:noref@d0.5 | 1 | 11 | 1% | 9% | 100% | 2% | 2% | 0% | 399 | 39 |
| recheck_v2_easy | recheck_v2:noref@d0.5 | 3 | 11 | 26% | 55% | 100% | 49% | 1% | 0% | 190 | 17 |
| recheck_v2_easy | recheck_v2:noref@d0.5 | 5 | 11 | 45% | 91% | 100% | 45% | 0% | 1% | 128 | 12 |
| recheck_v2_easy | recheck_v2:noref@d0.75 | 1 | 11 | 0% | 0% | 100% | 3% | 3% | 0% | 382 | 36 |
| recheck_v2_easy | recheck_v2:noref@d0.75 | 3 | 11 | 20% | 45% | 100% | 36% | 0% | 1% | 182 | 16 |
| recheck_v2_easy | recheck_v2:noref@d0.75 | 5 | 11 | 24% | 45% | 100% | 25% | 0% | 1% | 123 | 11 |
| recon | ALL | 1 | 200 | 5% | 18% | 100% | 8% | 1% | 0% | 357 | 33 |
| recon | ALL | 3 | 200 | 16% | 18% | 92% | 12% | 1% | 0% | 174 | 16 |
| recon | ALL | 5 | 200 | 21% | 18% | 88% | 12% | 1% | 0% | 114 | 10 |
| recon | recon:t4core | 1 | 34 | 9% | 29% | 100% | 4% | 0% | 0% | 342 | 32 |
| recon | recon:t4core | 3 | 34 | 28% | 35% | 88% | 15% | 0% | 0% | 168 | 16 |
| recon | recon:t4core | 5 | 34 | 38% | 44% | 85% | 15% | 0% | 0% | 109 | 10 |
| recon | recon:t4hard | 1 | 34 | 0% | 0% | 100% | 11% | 1% | 0% | 371 | 32 |
| recon | recon:t4hard | 3 | 34 | 1% | 6% | 97% | 9% | 1% | 0% | 180 | 15 |
| recon | recon:t4hard | 5 | 34 | 0% | 0% | 97% | 8% | 1% | 0% | 118 | 10 |
| recon | recon:t4mid | 1 | 33 | 0% | 3% | 100% | 9% | 1% | 0% | 345 | 33 |
| recon | recon:t4mid | 3 | 33 | 0% | 0% | 100% | 9% | 1% | 0% | 169 | 16 |
| recon | recon:t4mid | 5 | 33 | 0% | 3% | 100% | 10% | 1% | 0% | 110 | 10 |
| recon | recon:tier1 | 1 | 33 | 21% | 79% | 100% | 17% | 0% | 0% | 368 | 33 |
| recon | recon:tier1 | 3 | 33 | 65% | 61% | 67% | 12% | 2% | 0% | 178 | 16 |
| recon | recon:tier1 | 5 | 33 | 86% | 48% | 48% | 9% | 3% | 0% | 117 | 11 |
| recon | recon:tier2 | 1 | 33 | 0% | 0% | 100% | 6% | 1% | 0% | 348 | 33 |
| recon | recon:tier2 | 3 | 33 | 0% | 0% | 100% | 11% | 2% | 0% | 170 | 16 |
| recon | recon:tier2 | 5 | 33 | 0% | 0% | 100% | 10% | 0% | 0% | 111 | 11 |
| recon | recon:tier3 | 1 | 33 | 0% | 0% | 100% | 2% | 1% | 0% | 338 | 33 |
| recon | recon:tier3 | 3 | 33 | 1% | 6% | 100% | 17% | 0% | 0% | 166 | 15 |
| recon | recon:tier3 | 5 | 33 | 2% | 12% | 97% | 19% | 1% | 0% | 108 | 10 |
| sudoku | ALL | 1 | 200 | 25% | 81% | 99% | 3% | 80% | 0% | 357 | 35 |
| sudoku | ALL | 3 | 200 | 32% | 82% | 98% | 6% | 78% | 0% | 170 | 17 |
| sudoku | ALL | 5 | 200 | 34% | 82% | 98% | 5% | 80% | 0% | 112 | 11 |
| sudoku | sudoku:d1 | 1 | 34 | 40% | 94% | 97% | 5% | 93% | 0% | 359 | 35 |
| sudoku | sudoku:d1 | 3 | 34 | 50% | 85% | 88% | 10% | 94% | 0% | 171 | 17 |
| sudoku | sudoku:d1 | 5 | 34 | 50% | 82% | 91% | 8% | 91% | 0% | 113 | 11 |
| sudoku | sudoku:d2 | 1 | 34 | 32% | 91% | 97% | 3% | 93% | 0% | 351 | 35 |
| sudoku | sudoku:d2 | 3 | 34 | 39% | 88% | 97% | 12% | 91% | 0% | 167 | 17 |
| sudoku | sudoku:d2 | 5 | 34 | 35% | 85% | 97% | 8% | 91% | 0% | 110 | 11 |
| sudoku | sudoku:d3 | 1 | 33 | 23% | 88% | 100% | 2% | 86% | 0% | 353 | 35 |
| sudoku | sudoku:d3 | 3 | 33 | 33% | 94% | 100% | 6% | 80% | 0% | 169 | 17 |
| sudoku | sudoku:d3 | 5 | 33 | 39% | 88% | 97% | 4% | 84% | 0% | 111 | 11 |
| sudoku | sudoku:d4 | 1 | 33 | 20% | 70% | 100% | 4% | 82% | 0% | 352 | 35 |
| sudoku | sudoku:d4 | 3 | 33 | 26% | 91% | 100% | 5% | 83% | 0% | 169 | 17 |
| sudoku | sudoku:d4 | 5 | 33 | 28% | 88% | 100% | 3% | 83% | 0% | 111 | 11 |
| sudoku | sudoku:d5 | 1 | 33 | 17% | 76% | 100% | 2% | 60% | 0% | 361 | 35 |
| sudoku | sudoku:d5 | 3 | 33 | 27% | 82% | 100% | 1% | 59% | 0% | 172 | 17 |
| sudoku | sudoku:d5 | 5 | 33 | 28% | 73% | 100% | 2% | 66% | 0% | 113 | 11 |
| sudoku | sudoku:d6 | 1 | 33 | 16% | 67% | 100% | 2% | 62% | 0% | 361 | 35 |
| sudoku | sudoku:d6 | 3 | 33 | 17% | 55% | 100% | 2% | 61% | 0% | 172 | 17 |
| sudoku | sudoku:d6 | 5 | 33 | 19% | 73% | 100% | 2% | 66% | 0% | 113 | 11 |
