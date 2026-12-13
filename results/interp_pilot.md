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
- **Splice.** That conclusion enters through the V and MLP messages into loop layers 6–11; Q and
  K can be left out. V and MLP alone carry 0.79–0.87 of the swap's effect, on 43 six-line and 34
  eight-line sheets. On six-line sheets layers 6–8 carry more than 9–17; on eight-line sheets the
  two halves carry about the same, and many sheets hold a copy in each. It is spread over the
  prompt, not written at the faulty line. The sheet keeps copies of its old answer in later layers
  and at both the question's and the sheet's tokens, so a partial swap often moves nothing.
- **Heads.** Five of the loop's 288 heads, the ones stage A saw turn onto the faulty line with
  depth, carry about a third of the swap's effect on the answer, on 33 held-out sheets. Three of
  them, in layer 17, carry most of that. Random heads of the same layers carry almost none, even
  ones that also look at the faulty line.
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
   - **Corrected by stage 2 (finding 11):** this first read said the four act jointly. They do
     not: Q and K can be left out, and V and MLP carry it.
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

### Stage 2: which layer, which slot (splice2)

**The test** (tables `splice2/splice.csv`, `splice2/splice_items.csv`; added 2026-12-12):
- **Same setup.** The same 10 sheets and the same pass-3 swap as stage 1, with three new kinds of
  splice:
  - loop layers 6–11 one at a time and in halves;
  - the whole swap with one slot left out;
  - rest against the rest of the prompt, within layers 6–11 only;
  - added 2026-12-13: V and MLP together (Q and K left as the sheet's own), and loop layers 9–17
    together (6–8 left as the sheet's own).
- **Noise.** Batch shape moves log P between the two runs: by up to 0.5 nats for the whole swap and
  0.28 for the sheet's own messages. Shares under about 0.05 are within that noise.
- **Copies.** "Holds a copy" means: when the splice leaves that part as the sheet's own messages,
  the sheet keeps its old answer.

| 10 gain sheets, swap at pass 3 | share for f's result: mean (median) | share for g's result | top class as whole swap | attention share on f, g |
|---|---|---|---|---|
| own messages | 0 | 0 | 0 of 10 | 0.47, 0.08 |
| whole swap | 1 | 1 | 10 of 10 | 0.05, 0.36 |
| loop layer 6 only | 0.10 (0.01) | 0.21 (0.06) | 0 of 10 | 0.31, 0.17 |
| one of layers 7 / 8 / 9 / 10 / 11 only | 0.04 / 0.02 / 0.02 / 0.01 / −0.00 | 0.01 / 0.00 / −0.02 / −0.04 / 0.01 | 0 of 10 each | 0.42–0.47, 0.08–0.10 |
| **loop layers 6–8** | **0.45 (0.39)** | **0.62 (0.59)** | **6 of 10** | 0.17, 0.29 |
| loop layers 9–11 | 0.01 (0.00) | −0.09 (−0.04) | 0 of 10 | 0.42, 0.10 |
| loop layers 9–17 (6–8 left as own) | 0.23 (0.04) | 0.48 (0.33) | 3 of 10 | 0.37, 0.14 |
| loop layers 6–11 (stage 1) | 0.70 (0.72) | 0.84 (0.88) | 9 of 10 | 0.08, 0.33 |
| whole swap but Q | 1.01 (0.99) | 1.02 (1.00) | 9 of 10 | 0.09, 0.32 |
| whole swap but K | 0.97 (0.99) | 1.00 (1.00) | 9 of 10 | 0.06, 0.35 |
| whole swap but V | 0.74 (0.92) | 0.89 (0.94) | 9 of 10 | 0.15, 0.29 |
| whole swap but MLP | 0.61 (0.75) | 0.78 (0.89) | 8 of 10 | 0.10, 0.33 |
| **V and MLP only (Q and K left as own)** | **0.80 (0.89)** | **0.95 (1.00)** | **8 of 10** | 0.13, 0.28 |
| rest, layers 6–11 only | 0.22 (0.04) | 0.23 (0.11) | 2 of 10 | 0.20, 0.27 |
| everything but rest, layers 6–11 only | 0.24 (0.08) | 0.63 (0.62) | 3 of 10 | 0.38, 0.14 |

10. **No single layer carries it; layers 6–8 carry most.**
    - Any one of layers 7–11 alone gives 0.04 or less on average and moves no top class. Per
      sheet, the most is 0.28 (layer 7, on the sheet layer 6 moves).
    - Layer 6 alone gives 0.83 on one sheet and at most 0.08 on the other 9.
    - Layers 6–8 together give 0.45 for f's result and 0.62 for g's; the top class matches on 6
      of 10.
      - On 4 sheets that is nearly all that layers 6–11 give: 0.82–0.97, against 0.81–0.99.
      - On 2 sheets it is about half: 0.38 and 0.39, against 0.57 and 0.73.
    - Layers 9–11 alone give nothing: at most 0.02 on 9 sheets and 0.17 on one.
    - On 3 sheets, layers 6–8 alone give 0.09 or less while layers 6–11 give 0.53–0.71. There the
      sheet's own messages into layers 9–11 hold a copy.
    - Layers 9–17 together, with layers 6–8 left as the sheet's own, give 0.23 (median 0.04) for
      f's result and 0.48 (median 0.33) for g's, and move the top class on 3 of 10 (added
      2026-12-13).
      - On 2 of those 3 they give 0.75 and 0.77, where layers 6–8 alone give 0.82 and 0.91. Those
        sheets carry the line twice, in layers 6–8 and again in 9–17.
      - Neither 9–11 nor 12–17 alone moves any top class, so the later copy needs both.
      - On 2 more sheets, layers 9–17 move g's result fully (1.17 and 1.24) but leave f's alone
        (0.00 and 0.04). The twin's line gains, but the sheet's own line is not pushed down.
      - On the 3 sheets that need both halves of layers 6–11, layers 9–17 give 0.01 or less.
11. **V and MLP carry it; Q and K do not.**
    - Leaving Q or K out of the whole swap keeps all of it: 1.01 and 0.97 (medians 0.99).
    - Leaving V out keeps 0.74 (median 0.92). It loses nearly all on 2 sheets (0.01 and 0.18).
    - Leaving MLP out keeps 0.61 (median 0.75). It loses nearly all on 3 sheets (0.01, 0.03 and
      0.14).
    - With stage 1 (V alone 0.07, MLP alone 0.14), neither is enough alone, and each is needed on
      some sheets.
    - Together they are close to enough (added 2026-12-13).
      - V and MLP, with Q and K left as the sheet's own, give 0.80 (median 0.89) for f's result
        and 0.95 (median 1.00) for g's. The top class matches on 8 of 10.
      - Eight sheets get 0.77 or more, and a ninth 0.60.
      - On one sheet V and MLP give 0.80, but the top class becomes g's result instead of neither.
      - One sheet gets 0.01. There V and MLP need Q or K as well: leaving out only Q keeps 1.34,
        and leaving out only K keeps 1.20. No layer set moves it either (6–8, 9–11 and 9–17 all
        give 0.00). That sheet holds its line everywhere: any part left as its own keeps the old
        answer.
    - Attention moves without Q and K too: the share on line f is 0.09 without Q and 0.06 without
      K (0.05 for the whole swap). So the new attention pattern comes from what the V and MLP
      messages feed, not from incoming queries and keys.
12. **Inside layers 6–11, the question's tokens and the sheet's tokens each hold a copy.**
    - Rest alone gives 0.22 (median 0.04), top class 2 of 10.
    - Everything but rest gives 0.24 (median 0.08) for f's result and 0.63 for g's; top class 3
      of 10.
    - Both together (layers 6–11, finding 6) give 0.70 and 9 of 10.
    - On 3 sheets, each part gives 0.08 or less while both give 0.53–0.71. These are the same 3
      sheets that need both halves of layers 6–11 (finding 10).
    - Layers 12–17 add to partial swaps.
      - Everything but rest gives 0.59 over all layers (finding 8), against 0.24 in layers 6–11
        only.
      - Yet layers 12–17 alone move nothing (finding 6). So they hold a copy as well.
13. **Moving where the model looks does not move what it concludes.**
    - Rest in layers 6–11 cuts attention on line f on all 10 sheets: 0.47 to 0.20 on average.
    - The answer follows on 2 of them (0.85 and 0.82), and partly on 2 (0.30 and 0.20).
    - Layer 6 alone cuts attention on line f to 0.31 on average, yet moves the answer on 1 sheet.
    - So finding 9's split holds for attention. For the answer, rest's effect in finding 9 (0.46
      to 0.74 on the 4 g sheets) needs layers 12–17 as well: in layers 6–11 alone it is 0.00,
      0.20, 0.30 and 0.82.

### Stage 3: the 8-line rung (splice_d1)

**The test** (tables `splice_d1/splice.csv`, `splice_d1/splice_items.csv`; added 2026-12-13; run on
the 64 GB machine):
- **Sheets.** Every gain sheet of the 8-line noref rung in the depth map: 38, picked by `collect
  --pick-only`, with faults on lines 3–8. 34 pass the 2-nat filter. The f share covers 32 sheets
  and the g share 26.
- **Splices.** A subset of stages 1–2: loop layers 6–11, 6–8 and 9–17; V and MLP only; the whole
  swap but V, and but MLP; line f; rest; everything but rest.
- **Baseline.** On 4 of the 34 sheets, the sheet's own messages already give the whole swap's top
  class, so the top-class counts start from 4.

| splice, swap at pass 3 | 34 eight-line sheets: f share mean (median) | g share | top class | 10 six-line sheets: f share | g share | top class |
|---|---|---|---|---|---|---|
| loop layers 6–11 | 0.64 (0.82) | 0.80 | 28 of 34 | 0.70 (0.72) | 0.84 | 9 of 10 |
| loop layers 6–8 | 0.34 (0.31) | 0.50 | 14 | 0.45 (0.39) | 0.62 | 6 |
| loop layers 9–17 | 0.31 (0.22) | 0.56 | 16 | 0.23 (0.04) | 0.48 | 3 |
| **V and MLP only** | **0.79 (0.87)** | **0.91** | **31** | **0.80 (0.89)** | **0.95** | **8** |
| whole swap but MLP | 0.53 (0.66) | 0.67 | 22 | 0.61 (0.75) | 0.78 | 8 |
| whole swap but V | 0.58 (0.75) | 0.78 | 23 | 0.74 (0.92) | 0.89 | 9 |
| line f only | 0.24 (0.08) | 0.25 | 7 | 0.23 (0.03) | 0.31 | 2 |
| rest | 0.12 (0.03) | 0.27 | 6 | 0.34 (0.46) | 0.35 | 3 |
| everything but rest | 0.57 (0.74) | 0.83 | 22 | 0.59 (0.85) | 0.83 | 6 |

14. **The channel replicates: V and MLP messages into loop layers 6–11.**
    - V and MLP alone give 0.79 (median 0.87) for f's result and 0.91 (median 1.00) for g's. The
      top class matches on 31 of 34. The 10 six-line sheets gave 0.80 and 0.95.
    - Leaving either out costs about half: 0.53 without MLP and 0.58 without V.
    - Loop layers 6–11 give 0.64 (median 0.82), against 0.70 on six-line sheets.
    - Line f alone gives 0.24 (median 0.08). The line is still not written at the faulty line.
15. **On 8-line sheets, layers 9–17 matter as much as 6–8.**
    - Alone, layers 6–8 give 0.34 (median 0.31) and layers 9–17 give 0.31 (median 0.22). On
      six-line sheets they gave 0.45 and 0.23.
    - Per sheet, counting an f share of 0.5 or more as carrying the line (32 sheets):
      - 9 sheets: each block alone carries it, so there are two copies;
      - 5 sheets: only layers 6–8; 1 sheet: only layers 9–17;
      - 17 sheets: neither block alone. Layers 6–11 together reach 0.5 on 8 of them, and not on
        the other 9.
    - So the pilot's "layers 6–8 carry most" came from 10 short sheets. On 8-line sheets the line is
      written in both halves of the loop, and more sheets hold it everywhere.
16. **The question's tokens matter less on 8-line sheets.**
    - Rest alone gives 0.12 (median 0.03), against 0.34 (median 0.46) on six-line sheets.
    - Everything but rest gives 0.57 (median 0.74) for f and 0.83 for g, as on six-line sheets
      (0.59 and 0.83).

### Stage 4: 33 more six-line sheets (splice_d075)

**The test** (tables `splice_d075/splice.csv`, `splice_d075/splice_items.csv`; added 2026-12-13; run on
the 64 GB machine). Stage 3 left open whether the 8-line results differ from the pilot because of the
rung or because the pilot had 10 sheets. This runs stage 3's splices on the six-line rung again, on new
sheets.
- **Sheets.** 39 gain sheets of the six-line noref rung (30 gain3, 9 gain5), the pilot's sheets left
  out (`pick_d075_runcard.json`). 33 pass the 2-nat filter, with faults on lines 3–6. The f share covers
  32 sheets and the g share 30.
- **Baseline.** On 3 of the 33, the sheet's own messages already give the whole swap's top class.

| splice, swap at pass 3 | 33 new six-line sheets: f share mean (median) | g share | top class | 34 eight-line sheets: f share | top class | 10 pilot six-line sheets: f share | top class |
|---|---|---|---|---|---|---|---|
| loop layers 6–11 | 0.74 (0.82) | 0.86 | 27 of 33 | 0.64 (0.82) | 28 of 34 | 0.70 (0.72) | 9 of 10 |
| loop layers 6–8 | 0.46 (0.59) | 0.60 | 19 | 0.34 (0.31) | 14 | 0.45 (0.39) | 6 |
| loop layers 9–17 | 0.38 (0.38) | 0.58 | 17 | 0.31 (0.22) | 16 | 0.23 (0.04) | 3 |
| **V and MLP only** | **0.87 (0.94)** | **0.96** | **30** | **0.79 (0.87)** | **31** | **0.80 (0.89)** | **8** |
| whole swap but MLP | 0.61 (0.74) | 0.73 | 25 | 0.53 (0.66) | 22 | 0.61 (0.75) | 8 |
| whole swap but V | 0.73 (0.85) | 0.84 | 27 | 0.58 (0.75) | 23 | 0.74 (0.92) | 9 |
| line f only | 0.22 (0.04) | 0.23 | 5 | 0.24 (0.08) | 7 | 0.23 (0.03) | 2 |
| rest | 0.26 (0.17) | 0.44 | 14 | 0.12 (0.03) | 6 | 0.34 (0.46) | 3 |
| everything but rest | 0.58 (0.72) | 0.83 | 23 | 0.56 (0.74) | 22 | 0.59 (0.85) | 6 |

A median here, as in every splice table, is the upper of the two middle sheets when the count is
even. For layers 6–8 on the new sheets the two middle values are 0.41 and 0.59.

17. **The V and MLP channel holds on 77 sheets over two rungs.** On the new sheets V and MLP alone
    give 0.87 (median 0.94), and the top class matches on 30 of 33. Line f alone gives 0.22: the line
    is still not written at the faulty line.
18. **Both rung and sample size were at work.**
    - Layers 6–8 still lead on six-line sheets, narrowly: 0.46 against 0.38 for layers 9–17. Alone,
      they carry the line on 16 and 14 of 32 sheets. On eight-line sheets 6–8 falls to 0.34. That
      part is the rung.
    - Layers 9–17 give 0.38 here, against 0.23 on the pilot's 10 sheets. The pilot undercounted the
      second copy. That part is sample size.
    - Per sheet (an f share of 0.5 or more carries the line; 32 sheets):
      - 10 sheets have two copies, 6 only layers 6–8, 4 only layers 9–17;
      - 12 have neither block alone; layers 6–11 reach 0.5 on 8 of them.
      - On eight-line sheets the counts were 9, 5, 1 and 17.
19. **The question's tokens matter less than the pilot showed.** Rest alone gives 0.26 (median 0.17)
    here, between the pilot's 0.34 and the eight-line 0.12. Everything but rest gives 0.58, as on
    both other sets.

### Stage 5: five heads (heads_d075)

**The test** (tables `heads_d075/splice.csv`, `heads_d075/splice_items.csv`; added 2026-12-13; run on
the 64 GB machine). Stage A found five loop heads whose attention on the faulty line grows with
passes: layer 7 heads 1 and 17, and layer 17 heads 1, 2 and 8 (finding 3; at pass 3 their lift over
chance averages 3.6). Do they carry the answer, or only look?
- **Swap.** The splice's `h:LAYER.HEAD` specs swap in the twin's pass-3 output of the chosen heads,
  after the output gate and at every token. Messages and the prompt stay the sheet's own.
- **Sheets.** The 33 sheets of stage 4. Shares are against the same whole message swap.
- **Held out.** Stage A chose the five on the pilot's sheets; these 33 sheets leave those out.
- **Comparisons.** Two draws of five heads at random from the rest of layers 7 (two) and 17 (three),
  seed 20261213. Their stage-A lift at pass 3 averages 1.1 and 2.4: the second draw's three layer-17
  heads look at the faulty line at 2.5–2.8 times chance. Also the five split by layer, every head of
  layers 7 and 17 (48), and every one of the loop's 288 heads.

| heads swapped at pass 3, 33 six-line sheets | f share mean (median) | g share | top class | carries f's result (≥ 0.5) |
|---|---|---|---|---|
| **stage A's five** | **0.29 (0.31)** | **0.45** | **12 of 33** | **6 of 32** |
| their three in layer 17 | 0.23 (0.17) | 0.32 | 10 | 4 |
| their two in layer 7 | −0.02 (0.00) | 0.00 | 3 | 0 |
| five random, same layers (lift 1.1) | 0.04 (0.00) | 0.10 | 4 | 0 |
| five random, same layers (lift 2.4) | 0.02 (0.00) | 0.04 | 3 | 0 |
| every head of layers 7 and 17 (48) | 0.45 (0.43) | 0.54 | 14 | 10 |
| every loop head (288) | 1.15 (1.01) | 1.02 | 31 | 32 |
| none (baseline) | 0 | 0 | 3 | 0 |

20. **Stage A's five heads carry about a third of the swap.**
    - Swapping only their output gives 0.29 (median 0.31) of the whole message swap for f's result and
      0.45 for g's. Against the twin's own run, it is 0.35 and 0.39.
    - The top class follows the whole swap on 12 of 33 sheets, against 3 with no swap.
    - They are 5 of the loop's 288 heads.
21. **Random heads of the same layers do almost nothing, even ones that look at the line.**
    - The two draws give 0.04 and 0.02 for f, and 0.10 and 0.04 for g. The five beat them on 30
      and 31 of 32 sheets.
    - The second draw's layer-17 heads look at the faulty line at 2.5–2.8 times chance and still
      carry nothing. Looking at the line is not enough.
22. **Layer 17's three heads carry most of it; layer 7's two carry nothing alone.**
    - Layer 17 heads 1, 2 and 8 give 0.23 (median 0.17) for f and 0.32 for g.
    - Layer 7 heads 1 and 17 give −0.02 and 0.00 alone, but lift the five above the three: 0.29
      and 0.45.
23. **The five carry most of what their two layers carry.** All 48 heads of layers 7 and 17 give
    0.45 for f and 0.54 for g. The five give about two thirds and five sixths of that.
24. **The five move the answer, not where the loop looks.** Of the loop layers' attention on the
    sheet's lines at pass 3, 0.47 falls on line f with no swap and 0.46 with the five swapped. The
    whole message swap takes it to 0.09.

**Caveats.**
- A head's output at pass 3 depends on its prompt as well as on what the pass inherited. The twin's
  sheet has the fault on another line, so these swaps carry both. That is why every loop head
  together gives 1.15, past the message swap. The message swap carries only what is inherited.
- Both random draws come from layers 7 and 17 only. Heads in other loop layers were swapped only
  all together.

**What the splice says** (all four stages). The inter-pass channel that decides the answer:
- is read in loop layers 6–11;
  - on 43 six-line sheets more by layers 6–8 (0.46 alone on the 33 new ones) than by 9–17 (0.38);
  - on 34 eight-line sheets about as much by layers 9–17 as by 6–8;
  - many sheets hold a copy in each half, so swapping one half alone often moves nothing;
- rides on the V and MLP messages (0.79–0.87 of the swap alone, on three sheet sets), while the Q
  and K messages can be left out;
- is spread over the prompt rather than written at the faulty line, on both rungs;
  - it is held at both the question's and the sheet's tokens, mostly the sheet's.

Where the model looks moves with the question's tokens alone. What it concludes moves only once most
copies are overwritten: 3 of the 10 sheets need all of layers 6–11 at every token at once.

## The operation behind the groups

- **The groups split by operation.** All 6 never sheets have a faulty addition or subtraction; 9 of
  the 12 gain sheets have a faulty multiplication.
- **The attention finding holds within ± sheets.** The 3 ± gain sheets still move attention onto the
  faulty line (0.31 to 0.72, 0.29 to 0.54). The 6 ± never sheets go from 0.24 to 0.15.
- **The depth map shows this is general.** Over its 1,000 noref and ref sheets, depth helps faults in
  short multiplications far more than faults in sums. For example, 2×1 goes 6 → 81% greedy from 1 to
  5 passes, and 4×4 sums go 2 → 11% (`results/depth_map.md`, "By operation and operand size").

## What this does and does not show

- **Small sample.** Stages A and C: 18 sheets, 12 of them gains, one rung. These are signatures to
  test at scale (stage B), not effect sizes. The splice has since run on 34 eight-line and 33 more
  six-line gain sheets (stages 3 and 4).
- **Attention is not use.**
  - The causal test shows the messages are used. Stage 5 swaps heads: the five that look at the
    faulty line also carry about a third of the answer's move.
  - The splice narrows the channel to the V and MLP messages into loop layers 6–11, with copies
    in later layers and across the prompt. It tests what is enough plus a few complements. V and
    MLP together are close to enough on both rungs. Which half of the loop carries more differs
    by rung: 6–8 on six-line sheets (0.46 against 0.38 on 33 new ones), both halves about equally
    on 34 eight-line sheets.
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
- **Where to look for what GRPO changed.** The inherited conclusion enters through the V and MLP
  messages into loop layers 6–11 (splice). If GRPO raises depth gains by changing how the loop
  reads its messages, a 3-pass adapter should act mostly in the loop layers, not in 18–23. The
  1-pass smoke adapter already acts mostly in loop layers 6–17 at 1 pass, where there are no
  messages (`results/interp_adapter.md`).
  - The 3-pass smoke adapter, at 3 passes, keeps 0.65 of its effect in the loop layers, but not
    out of proportion in layers 6–8, where the splice reads the line. Per layer, 6–8 and 9–17 are
    even, and on sheets of 6 or more lines 6–8 keeps 0.09. Layers 18–23 alone keep 0.03, so the
    prediction's "not in 18–23" holds. a1 run at 3 passes splits the same way
    (`results/interp_adapter.md`, rounds 3 and 4).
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
- **Splice stage 2, done** (findings 10–13). Layers 6–8 and the V and MLP messages carry the
  line; copies elsewhere hold it against partial swaps.
- **Splice stage 3, done** (findings 14–16). On 34 eight-line sheets the V and MLP channel
  replicates; layers 9–17 matter as much as 6–8.
- **Splice stage 4, done** (findings 17–19). On 33 more six-line sheets, layers 6–8 still lead
  (0.46 against 0.38), so the 8-line difference is partly the rung. The pilot's 10 sheets
  undercounted the copy in layers 9–17 (0.23 there).
- **Head swap, done** (stage 5, findings 20–24). Stage A's five heads carry about a third of the
  swap, mostly layer 17's three; random heads of the same layers carry almost none.
- **Next for heads.** What do layer 17 heads 1, 2 and 8 write? Read their output direction against
  the probes' line verdict (`results/interp_probe.md`), and swap them on the 8-line rung.
- **Known gap.** `scripts/guarded.sh` cannot see swap thrash: `kern.memorystatus_level` read 35%
  while swap was 11.5 of 12.3 GB. Long real-model runs on this Mac need it otherwise idle. A batch
  of 8 rows of ~810 tokens took it under its 20% floor; batch 4 stays above 25%.
