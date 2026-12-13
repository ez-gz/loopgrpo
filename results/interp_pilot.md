# Interp pilot: what the extra passes do on a recheck sheet

Stage A and the causal test (stage C) of `docs/interp_plan.md`, on the real model (Transformers,
experts packed, this 32 GB Mac's GPU). Free; no paid compute. Tables: `results/interp_pilot/`.

**In short.**
- **Gain sheets.** Extra passes help when the loop's attention moves onto the faulty line.
- **Never sheets.** On sheets the model never solves, attention drifts off the faulty line. The
  model then commits harder to copying another line's result.
- **Causal test.** Swapping in a twin sheet's inter-pass messages makes the sheet give the twin's
  answer and look at the twin's faulty line. A control twin that keeps the fault leaves the answer
  alone. So the messages, not the prompt, carry where the fault is.
- **Splice.** That conclusion enters through the messages into loop layers 6–11, using Q, K, V and
  MLP together. It is spread over the prompt, not written at the faulty line. The question's
  tokens carry where to look; the sheet's tokens carry what it finds (10 sheets, a lead).
- **Depth map (eval design).** The gain is concentrated on short multiplications.

## Setup

- **Sheets.** 18 six-line noref sheets from the depth map (`recheck_v2:noref@d0.75`), picked by
  llama.cpp's greedy answer at 1, 3 and 5 passes:
  - 8 "gain3": wrong, right, right.
  - 4 "gain5": right only at 5.
  - 6 "never": wrong at all three.
- **What is run.** Each sheet runs at 5 passes over the prompt plus the corrected answer, with hooks
  on every layer (`loopgrpo/interp.py`). It also runs at 4, 3, 2 and 1 passes.
- **Why no lens is needed.** Every later pass restarts from the layer-6 input and gets the previous
  pass only through the loop layers' messages. So pass k of a 5-pass run is the k-pass model.
  - The 1- to 4-pass runs check this on every sheet: their loop states equal the 5-pass run's first
    passes **bit for bit** (gap 0.0 on all 18).
  - The post-loop layers see only the last pass, so the k-pass run's output is exactly pass k's
    answer.
- **Where it is read.** Everything is read where the answer's first digits are predicted (the "digit
  position").
- **Engines.** Transformers (bf16) agrees with llama.cpp (Q8_0) on greedy right or wrong for 17 of 18
  sheets at 1 pass, 14 at 3 and 17 at 5. Two "gain5" sheets are already right at 3 passes in bf16
  (log P −0.02 and −0.08), so that group is partly gain3 here.

## What changes from pass to pass

| | pass 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| **gain3** (8): log P(corrected answer) | −5.56 | −2.30 | −0.55 | −0.31 | −0.25 |
| first digits are the corrected result's | 1/8 | 5/8 | 7/8 | 8/8 | 8/8 |
| attention share on the faulty line (chance 0.16) | 0.19 | 0.33 | **0.53** | 0.52 | 0.54 |
| **gain5** (4): log P(corrected answer) | −6.83 | −5.74 | −2.62 | −2.05 | −1.19 |
| first digits are the corrected result's | 0/4 | 0/4 | 2/4 | 3/4 | 3/4 |
| attention share on the faulty line (chance 0.16) | 0.13 | 0.14 | 0.26 | **0.41** | 0.38 |
| **never** (6): log P(corrected answer) | −6.55 | −6.95 | −6.94 | −8.77 | −9.17 |
| first digits copy the faulty line's printed result | 3/6 | 1/6 | 0/6 | 0/6 | 0/6 |
| first digits copy *another* line's result | 2/6 | 3/6 | 4/6 | 5/6 | 5/6 |
| attention share on the faulty line (chance 0.17) | 0.23 | 0.21 | 0.24 | 0.15 | 0.15 |
| **all 18**: final loop layer's change from the previous pass (relative) | n/a | 0.47 | 0.52 | 0.28 | 0.19 |
| top-8 experts kept from the previous pass | n/a | 71% | 71% | 73% | 76% |

**How to read the attention row.**
- It sums the digit position's attention on the faulty line's tokens over all 12 loop layers and
  24 heads.
- It divides that sum by the attention on all six lines.
- Chance is the line's share of the sheet's tokens.

1. **Attention onto the faulty line comes with the depth gain.**
   - On gain3 sheets the loop's attention moves onto the faulty line from pass 2. It reaches 3.3
     times chance at pass 3, where the answer turns right.
   - On gain5 sheets the same move comes a pass or two later, at pass 3 to 4, which is also when
     they turn right.
   - On never sheets attention never rises, and falls below chance by pass 4.
2. **The failure is a wrong line, not bad arithmetic.**
   - Wrong first digits are almost always a printed result copied from the sheet.
   - On gain sheets the path is often staged: another line's result, then the faulty line's printed
     result, then the corrected one. Three of the 12 gain sheets show the middle step.
   - On never sheets it runs the other way. Half start by copying the faulty line's printed result
     at pass 1. By pass 4 all but one copy another line, and log P(correct) falls from −6.5 to −9.2.
   - One never sheet is right at passes 2 and 3 and loses it by pass 4. So extra passes can
     unlearn.
3. **The same heads behave differently by pass.**
   - Averaged over loop heads, the share on the faulty line goes 0.19, 0.23, 0.31, 0.32, 0.31.
   - A few heads switch on with depth. Layer 7 head 1's lift over chance goes 0.66, 1.66, 3.59,
     3.45, 3.81 over passes 1 to 5; layer 7 head 17 goes 0.70 to 4.06. Layer 17 heads 1, 2 and 8
     reach about 3.7 from pass 3.
   - Their weights are identical on every pass; only the messages differ.
   - The best pre-loop head reaches 2.1 times chance. Post-loop heads, which read only the last
     pass, reach 3.2.
4. **The messages mostly carry the previous pass's end state.**
   - Messages read two snapshots of the previous pass: its state after loop layers 6–11 and its
     final state.
   - On average by type and pass, 61–86% of the weight goes on the final state.
   - Keys and values lean more on the mid-loop snapshot as passes go on (0.72 to 0.62 and 0.75 to
     0.61).
   - It differs by layer: layers 8 and 9 split about evenly (0.48, 0.46), and layer 12 reads almost
     only the previous pass (0.99).
5. **The loop settles, but its routing never freezes.**
   - The final loop layer moves less each pass (0.52 at pass 3 to 0.19 at pass 5).
   - Yet a quarter of the top-8 experts at the digit position still change between passes 4 and 5.

## Do the messages carry it? (causal test)

**The test** (`interp_pilot.py patch`; tables `patch.csv`, `patch_items.csv`):
- **The twin.** Each of the 12 gain sheets gets a twin that differs in two printed results only. Line
  f is printed right and line g, at the far end of the sheet, is printed wrong by f's error. So the
  twin's fault is on g, and the token count is the same.
- **The swap.** The twin runs at 3 passes and its messages are kept. The original sheet then runs
  twice:
  - at 2 passes, with pass 2's messages taken from the twin;
  - at 3 passes, with pass 3's.
- **What is swapped.** A pass's "messages" are every loop layer's message at every token: the whole
  channel from one pass to the next.

| 12 gain sheets | 2 passes: own | twin's messages | 3 passes: own | twin's messages | the twin itself (3) |
|---|---|---|---|---|---|
| first digits = f's corrected result | 5 | **0** | 9 | **1** | 1 |
| first digits = g's corrected result | 2 | **5** | 0 | **4** | 4 |
| log P(f's result), mean | −3.4 | −7.1 | −1.2 | −8.4 | −7.9 |
| log P(g's result), mean | −6.8 | −3.5 | −9.0 | −3.8 | −5.4 |
| attention share on line f | 0.27 | 0.11 | 0.44 | 0.08 | 0.08 |
| attention share on line g | 0.18 | 0.28 | 0.09 | 0.31 | 0.32 |

1. **With pass 3's messages swapped, the sheet gives the twin's answer.**
   - The top first-digits token falls in the same class as the twin's (f, g or neither) on 12 of 12
     sheets.
   - The patched log-probabilities sit within 0.95 (for f's result) and 1.7 (for g's) of the twin's
     on average. The unpatched run is 7.1 and 5.1 away.
   - The original sheet's own tokens still say line f is wrong, yet they barely count once the
     messages say otherwise.
2. **The messages carry which line to read, not only the answer.**
   - The twin's attention moves to its new faulty line: share on g 0.32 on average, about twice
     chance. Yet it answers g's result on only 4 of 12.
   - The patched sheet inherits that attention: 0.31 on g, against 0.09 unpatched.
   - On 2 sheets the patched original puts more weight on g's result than the twin itself does:
     log P −2.3 and −3.6, against the twin's −7.6 and −8.9.
   - On the original sheet, line g is printed right, so reading line g gives its result directly.
     That fits messages that say which line to read, with the digits coming from the sheet in hand.
3. **One pass of messages is enough to move the line.**
   - Pass 2's messages carry only what the twin's first pass worked out. They already remove f's
     result as the top answer on all 5 sheets that had it.
   - They make g's result the top answer on 5 of 12 sheets.

**The control** (`--twin null`; tables `patch_null.csv`, `patch_null_items.csv`).
- **What it asks.** Does any swap of another sheet's messages break the answer?
- **The null twin.** It keeps the fault on line f but prints the opposite slip: corrected minus the
  error instead of plus. So it differs from the sheet in one printed number, and its right answer is
  the same. 9 of the 12 sheets can take one at the same token count.
- **Same 9 sheets, swap at 3 passes:**

| 9 sheets, swap at 3 passes | twin moves the fault | null twin (same fault) |
|---|---|---|
| change in log P(correct answer): mean, median | −7.9, −8.7 | −1.9, −0.04 |
| sheets right before the swap that stay right | 0 of 7 | 6 of 7 |
| change in attention share on line f | −0.38 | −0.06 |

4. **The swap is harmless when the twin reaches the same conclusion.**
   - On the 5 sheets where the null twin gives the original's answer, its messages leave the answer
     in place on 5 of 5. log P(correct) moves by −0.01 on average.
   - The fault-moving twin's messages cost −9.0 on those same 5 sheets.
5. **Where the null swap does cost something, the model does worse on the null twin itself.**
   - The 3 sheets that lose most (−1.7, −3.0, −12.5) have null twins the model is less sure of. Its
     log P is −2.8, −6.2 and −12.2 on them, against −0.02, −2.9 and −0.01 on the sheets.
   - Across all 9, the patched log P sits within 0.24 of the null twin's on average. The unpatched
     sheet is 2.1 away.
   - That one printed number can decide whether the model solves a sheet shows how fragile the
     search is.

**What the causal test says.** At pass 2 and pass 3, the messages carry the loop's conclusion so
far: which line it is reading and the answer that follows. The post-loop layers report that
conclusion even when the sheet's own tokens say otherwise. That is a strong form of "depth computes
in the messages": on these sheets at 3 passes, the inter-pass channel decides the answer, not the
prompt. Swapping in a different sheet's channel does nothing when that sheet concluded the same
thing.

## Where the line is written (splice)

**The test** (`interp_pilot.py splice`; tables `splice.csv`, `splice_items.csv`; added 2026-12-12):
- **Sheets.** The same fault-moving twins, swapped at pass 3. The test keeps the 10 gain sheets where
  the whole swap moves log P(f's result) or log P(g's result) by at least 2 nats.
- **A splice** takes the twin's pass-3 messages only at chosen tokens, message slots or loop layers.
  Every other message stays the sheet's own. The token regions are:
  - line f and line g;
  - the sheet's other lines;
  - "rest": the question after the sheet, the answer prefix and the digit position;
  - "before": the instruction and the shots.
- **The measure.** Share of the whole swap = (splice − own) / (whole swap − own), per sheet, on log
  P(f's result) and on log P(g's result). 0 is no effect and 1 is the whole swap's effect. The g
  share covers 9 sheets; on the 10th the whole swap moves log P(g) by under 2 nats. "Top class"
  counts the sheets whose top first-digits class (f, g or neither) is the whole swap's.

| 10 gain sheets, swap at pass 3 | share for f's result: mean (median) | share for g's result | top class as whole swap | attention share on f, g |
|---|---|---|---|---|
| own messages | 0 | 0 | 0 of 10 | 0.47, 0.08 |
| whole swap | 1 | 1 | 10 of 10 | 0.05, 0.36 |
| **messages into loop layers 6–11** | **0.70 (0.72)** | **0.84 (0.88)** | **9 of 10** | 0.08, 0.33 |
| messages into loop layers 12–17 | 0.00 (0.00) | 0.14 (0.10) | 0 of 10 | 0.46, 0.09 |
| one slot only: Q / K / V / MLP | 0.03 / 0.03 / 0.07 / 0.14 | −0.06 / 0.05 / 0.13 / 0.34 | 0 / 0 / 1 / 2 | |
| line f only | 0.23 (0.03) | 0.31 (0.22) | 2 of 10 | 0.39, 0.09 |
| line g only | 0.04 (0.00) | 0.08 (0.01) | 0 of 10 | 0.45, 0.09 |
| lines f and g | 0.25 (0.04) | 0.47 (0.35) | 3 of 10 | 0.38, 0.11 |
| other sheet lines | 0.12 (0.01) | 0.16 (0.08) | 1 of 10 | 0.49, 0.10 |
| rest (question, answer prefix) | 0.34 (0.46) | 0.35 (0.21) | 3 of 10 | 0.16, 0.30 |
| before (instruction, shots) | −0.01 (0.00) | −0.03 (−0.01) | 0 of 10 | 0.47, 0.08 |
| everything but rest | 0.59 (0.85) | 0.83 (0.96) | 6 of 10 | 0.33, 0.16 |
| everything but lines f and g | 0.59 (0.77) | 0.68 (0.57) | 6 of 10 | 0.10, 0.31 |

6. **The first half of the loop reads it.**
   - The twin's messages into loop layers 6–11 do most of the whole swap: 0.53 to 0.99 of it on 9
     of 10 sheets. The top class matches on 9 of 10.
   - Its messages into layers 12–17 do almost nothing (top class 0 of 10). Those layers work from
     what layers 6–11 computed earlier in the same pass.
7. **No single message slot carries it.**
   - Q, K, V or MLP alone gives at most 0.14 of the swap for f's result and 0.34 for g's (MLP).
     All four together give the whole.
   - The four act jointly, not as one channel with three passengers.
8. **It is not written at the faulty line.**
   - The twin's messages on line f alone carry most of the swap on 2 sheets (0.62 and 0.92), some
     on 2 (0.29 and 0.43) and none on 6.
   - Line g alone carries none on 8 sheets (0.28 and 0.09 on the others). The instruction and
     shots carry none.
   - A large share needs most of the prompt: everything but the rest gives a median of 0.85.
9. **Where the model looks and what it concludes ride on different tokens.**
   - **Where it looks.** The rest tokens are where the question and answer are read from. Their
     messages alone move attention on every sheet: the share on line f falls by 47% or more,
     0.47 to 0.16 on average.
     - On the 4 sheets where the whole swap makes g's result the top answer, attention on line g
       rises to 0.34–0.55. The whole swap gives 0.42–0.69.
     - On those 4 sheets the answer follows too: share 0.46 to 0.74.
   - **What it concludes.** On the 6 sheets where the whole swap makes neither line's result the
     top answer, the rest tokens move the answer on only 1 (0.93; line f alone also gives 0.92
     there).
     - The sheet's own tokens carry it there: everything but the rest gives 0.85 to 0.96 on 4 of
       the 6.
   - **Reading.** Moving the model onto line g changes where it looks, and that is written at the
     question's tokens. Taking away f's answer without a new line changes what the sheet's tokens
     say, and that is written on the sheet. With 4 sheets against 6, this is a lead, not a result.

**What the splice says.** The inter-pass channel that decides the answer:
- is read in the first half of the loop;
- uses all four message types together;
- is spread over the prompt rather than written at the faulty line.

Where to look rides on the question's tokens, and what the lines amount to rides on the sheet's own
tokens. Stage 2 (queued) splits layers 6–11 one at a time, drops one slot at a time from the whole
swap, and splits rest from sheet within layers 6–11.

## The operation behind the groups

- **The groups split by operation.** All 6 never sheets have a faulty addition or subtraction; 9 of
  the 12 gain sheets have a faulty multiplication.
- **The attention finding holds within ± sheets.** The 3 ± gain sheets still move attention onto the
  faulty line (0.31 to 0.72, 0.29 to 0.54). The 6 ± never sheets go from 0.24 to 0.15.
- **The depth map shows this is general.** Over its 1,000 noref and ref sheets, depth helps faults in
  short multiplications far more than faults in sums. For example, 2×1 goes 6 → 81% greedy from 1 to
  5 passes, and 4×4 sums go 2 → 11% (`results/depth_map.md`, "By operation and operand size").

## What this does and does not show

- **Small sample.** 18 sheets, 12 of them gains, one rung. These are signatures to test at scale
  (stage B), not effect sizes.
- **Attention is not use.**
  - The causal test shows the messages are used; no single head was ablated.
  - The splice narrows the channel to the messages into loop layers 6–11, all four types together,
    spread over the prompt. It tests what is enough, plus two complements; single layers and
    leave-one-slot-out are in stage 2.
- **"Copies a line" is approximate.** It compares the predicted first-digits token with each line's
  result written without commas. Those tokens are the whole number for results under 1,000.
- **No neuron view.** "Neuron by neuron" is not the unit used here.
  - In a model this size, single neurons mix many features (superposition). The field reads heads,
    experts and directions instead (survey in the plan).
  - Stage B probes directions (is this line wrong, which line) on 128 sheets
    (`loopgrpo/interp_probe.py`, results in `results/interp_probe.md`).
  - Stage D reads the trained adapters' weight changes once week-2 v2 has adapters.

## For the main research

- **Depth gains come from finding the line.**
  - The depth effect we train for (H1/H2) looks like a search for the faulty line, done across
    passes through the messages. Correct arithmetic follows once the line is found.
  - The causal test backs this: the messages carry which line, and the answer follows them.
  - LoRA never touches the message gates or queries. So GRPO can change what gets written into the
    messages and how it is read, but not the channel's mixing.
- **Where to look for what GRPO changed.** The inherited conclusion enters through the messages
  into loop layers 6–11 (splice). If GRPO raises depth gains by changing how the loop reads its
  messages, stage D should find the adapters' weight changes concentrated in layers 6–11, not
  12–17. That is a prediction to check, not a result.
- **Wrong-line copies are where reward can move.** Most wrong answers copy another line's result,
  so that is where GRPO has signal to move.
- **Extra passes also harden wrong picks.** Never sheets get *less* likely to be right from pass 3
  to 5, and one loses a right answer. A pass-5 policy could lose items a pass-3 policy gets.

## For eval design (not a study finding)

- **Balance or stratify by fault operation.** Depth helps short multiplications, and 4-digit sums
  barely move (`results/depth_map.md`). An eval average over both hides the depth effect, and GRPO's
  signal at the deep rungs comes almost only from × faults.

## Next

- **Stage B (probes), done.** `results/interp_probe.md`, from 128 sheets of the same rung.
  - The late layers recognise the faulty line from its own tokens even at 1 pass.
  - The answer position learns which line it is only over passes.
- **Splice stage 2, queued after it.** Loop layers 6–11 one at a time and in halves, the whole swap
  with one slot left out, and rest against sheet within layers 6–11.
- **Head ablation.** Resample-ablate layer 7 heads 1 and 17 and layer 17 heads 1, 2 and 8 at passes
  2–3 on the gain sheets. If they carry the search, gain3 sheets should stay wrong. This is cheap on
  the same 12 sheets.
- **Known gap.** `scripts/guarded.sh` cannot see swap thrash: `kern.memorystatus_level` read 35%
  while swap was 11.5 of 12.3 GB. Long real-model runs on this Mac need it otherwise idle. A batch
  of 8 rows of ~810 tokens took it under its 20% floor; batch 4 stays above 25%.
