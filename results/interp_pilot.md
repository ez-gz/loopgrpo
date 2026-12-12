# Interp pilot: what the extra passes do on a recheck sheet (partial: 8 of 18 sheets)

Stage A of `docs/interp_plan.md`, on the real model (Transformers, experts packed, this 32 GB Mac's GPU).
Free; no paid compute. **Status:** 8 of 18 sheets done. I stopped the run on this Mac when it began to
swap while the Mac was in use. The full 18 and the causal test (stage C) are queued on the 64 GB Mac after
`week2_screen` (queue-64gb `9e7b795`). Their tables will land in `results/interp_pilot/` on
`results-64gb`. Tables for the 8 done here: `results/interp_pilot/partial_32gb/`.

## Setup

- **Sheets.** 6-line noref sheets from the depth map (`recheck_v2:noref@d0.75`). They are picked by
  llama.cpp's greedy answer at 1, 3 and 5 passes. "gain3" is wrong, right, right. "never" is wrong at all
  three. The 8 done are 3 gain3 and 5 never. Still to come: 5 more gain3, 4 "gain5" (right only at 5) and
  1 more never.
- **What is run.** Each sheet runs at 5 passes over the prompt plus the corrected answer, with hooks on
  every layer (`loopgrpo/interp.py`). It also runs at 4, 3, 2 and 1 passes.
- **Why no lens is needed.** Every later pass restarts from the layer-6 input and gets the previous pass
  only through the loop layers' messages. So pass k of a 5-pass run is the k-pass model. The 1- to 4-pass
  runs check that on every sheet: their loop states equal the 5-pass run's first passes **bit for bit**
  (gap 0.0). The post-loop layers see only the last pass, so the k-pass run's output is exactly pass k's
  answer.
- **Where it is read.** Everything is read where the answer's first digits are predicted (the "digit
  position"). The answer opens with a lone space token.
- **Sanity check.** Transformers agrees with llama.cpp's greedy right/wrong on 8/8 sheets at 1 pass, 7/8
  at 3 and 8/8 at 5.

## What changes from pass to pass (8 sheets)

| | pass 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| **gain3** (3 sheets): log P(corrected answer) | -5.64 | -1.83 | -0.33 | -0.42 | -0.41 |
| first digits are the corrected result's | 0/3 | 2/3 | 3/3 | 3/3 | 3/3 |
| attention share on the faulty line (chance 0.16) | 0.22 | 0.38 | **0.55** | 0.55 | 0.57 |
| **never** (5 sheets): log P(corrected answer) | -6.67 | -6.95 | -6.97 | -9.26 | -9.86 |
| first digits copy *another* line's printed result | 2/5 | 2/5 | 4/5 | 5/5 | 5/5 |
| attention share on the faulty line (chance 0.17) | 0.24 | 0.22 | 0.24 | 0.14 | 0.13 |
| **all**: final loop layer's change from the previous pass (relative) | n/a | 0.46 | 0.51 | 0.27 | 0.21 |
| top-8 experts kept from the previous pass | n/a | 71% | 73% | 74% | 78% |

**How to read the attention row.** "Attention share on the faulty line" sums, over all 12 loop layers and
24 heads, the digit position's attention on the faulty line's tokens. It divides that by the attention on
all six lines. Chance is the line's share of the sheet's tokens.

1. **The depth gain here is finding the line.**
   - On the sheets that get better with depth, the loop's attention moves onto the faulty line from pass 2.
     It reaches 3.4 times chance at pass 3, where the answer turns right.
   - On the sheets that never get it, attention stays at chance at every pass.
2. **The failure is a confident wrong choice, not bad arithmetic.**
   - Wrong answers are mostly another line's printed result, copied.
   - With more passes, the never sheets commit harder to the wrong line: 2/5 copies at pass 1, 5/5 at pass
     5. Log P(correct) falls from -6.7 to -9.9.
   - Extra passes sharpen whatever line the model has picked. They do not keep searching.
3. **The same heads behave differently by pass.**
   - A few loop heads aim at the faulty line only from pass 2 or 3 on. Layer 7 head 1 has lift 0.92, 2.38,
     3.63, 2.71 and 3.12 over passes 1 to 5. Layer 7 head 17 goes from 1.09 at pass 1 to 3.47 at pass 3.
   - Their weights are identical on every pass, and the messages are all that differs. These heads are the
     first candidates for the causal tests.
   - The best pre-loop and post-loop heads reach about 2.2 and 2.7 times chance, against 3.6 in the loop.
4. **The messages mostly carry the previous pass's end state.**
   - Each loop layer's messages put 60-85% of their weight on the previous pass's final state. The rest goes
     on its mid-loop snapshot.
   - Later passes lean more on the snapshot (keys and values: 0.73 to 0.60).
   - Loop layers 8 and 9 split about evenly.
5. **The loop settles, but its routing never freezes.** The final loop layer moves less each pass (0.46 to
   0.21). Yet a fifth to a quarter of the top-8 experts at the digit position still change between
   passes 4 and 5.

## What this does and does not show

- **Small sample.** 8 sheets, 3 of them gains. These are signatures to test, not results.
- **Attention is not use.** The queued fault-moving test checks this (`interp_pilot.py patch`).
  - It builds a twin sheet that differs only in two printed results, which moves the fault from line f to
    line g.
  - It swaps the twin's pass-2 or pass-3 messages into the original sheet.
  - If the messages carry where the fault is, the answer and the attention should move toward g. All 12
    gain sheets can take a twin.
- **"Copies another line" is approximate.** It compares the predicted first-digits token with each
  line's result written without commas. Those tokens are the whole number for results under 1,000.
- **No neuron view.** "Neuron by neuron" is not the unit used here. In a model this size, single neurons
  mix many features (superposition), and the field reads heads, experts and directions instead (survey in
  the plan). Stage B probes directions (is this line wrong, which line, the corrected digits) on about
  600 sheets. Stage D reads the trained adapters' weight changes once week-2 v2 has adapters.

## For the main research

- The depth effect we train for (H1/H2) looks like a search for the faulty line, done across passes and
  steered by the messages. Correct arithmetic follows once the line is found.
- Two consequences, both cheap to check against week-2 v2 results:
  - Depth should help most where finding the line is hard: more lines, faults on lines that look
    ordinary.
  - Reward on wrong-line copies is where GRPO has signal to move.
- Extra passes also harden wrong picks. The never sheets get *less* likely to be right from pass 3 to 5.
  A pass-5 policy could lose the items a pass-3 policy gets.

## Next

- **Queued, free.** The full 18 sheets and the patch test on the 64 GB Mac, after `week2_screen`, about
  3.5 hours. Then rewrite this page from `results/interp_pilot/`.
- **Stage B (probes).** About 600 sheets at one 5-pass forward each: about 20 hours on a Mac, or minutes
  on a GPU. It needs a 5-pass-only mode in `collect` and a probe fit.
- **Known gap.** `scripts/guarded.sh` cannot see swap thrash: `kern.memorystatus_level` read 35% while
  swap was 11.5 of 12.3 GB. Long real-model runs belong on the 64 GB Mac.
