# What does each pass compute? An interpretability spike

Written 2026-12-12. A side track: it uses no GPU spend and does not touch week 2's runs. The
question: when Inkling runs its loop layers 1, 3 or 5 times, what does the extra depth add, and
why can depth stand in for a written chain of thought? The goal is to name the extra information
each pass adds and show that the model uses it, not only that it is there.

## The task makes the question concrete

A recheck sheet lists 4 to 22 lines of arithmetic. Exactly one line's printed result is wrong.
The model must give the corrected result, with no chain of thought. That is two sub-problems:

- **Find the faulty line:** check each line's arithmetic.
- **Correct it:** compute the right result.

`loopgrpo/sheet.py` recovers both from the text: `fault_line`, `corrected`, and the operands
and operation of every line. That gives ground-truth labels for everything a probe might look
for.

The behavioural facts so far (`results/depth_map.md`):

- Accuracy rises steeply from 1 to 3 passes and is flat by 5.
- Faults far back in the sheet gain the longest. On 14+ line sheets, faults 4 or more lines back
  go 0, 10, 21, 27, 31, 31% at 1 to 6 passes.
- Mixed-group rates plateau by 3–4 passes.

## Why this model is unusually open to it

Inkling's loop is not a plain recurrence (`modeling_inkling2_loop.py`, `Inkling2LoopModel.forward`):

- **Every pass after the first restarts from the pre-loop residual stream** (the input to layer
  6). It does not continue from the last pass's output.
- **The only path from pass k to pass k+1 is the "messages".** At each loop layer, a learned
  attention over the previous pass's block snapshots builds four messages
  (`Inkling2LoopMessageAttentionResidual`). Each message is gated into that layer's query, key,
  value or MLP input as `(1 − f)·h + g·message` (`Inkling2LoopMessageGate`, gates from a rank-64
  projection).
- **Each pass has its own KV cache.** So pass k's attention sees only pass k's states.
- **The post-loop layers see only the last pass.**

So the messages carry everything one pass hands the next. Replacing a pass's messages is a
complete intervention on what that pass inherits. Most looped models offer no such handle:
Ouro's and Huginn's state flows through the whole residual stream. The message weights over depth
also show, per token, which part of the last pass each layer reads.

One consequence: decoding pass k of a 5-pass run through the post-loop layers gives exactly the
k-pass model's answer, because passes never look ahead. The depth map already measures that
behaviour. The open questions are *inside* the passes.

## What the field does now (late 2026)

- **Looped language models:**
  - Wang & Reid (arXiv 2609.01924): a looped model needs one lens per iteration. Ouro rebuilds
    its state every loop. Huginn recomputes its answer from re-injected input each recurrence
    rather than carrying it.
  - Blayney et al. (2604.11791): recurrent blocks approach fixed points, and their attention heads
    then behave the same across recurrences.
  - Olszowiec et al. (2610.18127): pass-by-pass "settling", top-1 flips, and attention to the answer span.
  - Lu et al. (2507.02199): the logit lens on Huginn is discontinuous, with little sign of a
    latent chain of thought.
- **Small looped models on algorithmic tasks:** the clearest positive results.
  - Sesodia et al. (2610.24135) find a "staircase": about one reasoning hop per iteration, shown
    three ways. Linear probes are scored by selectivity against shuffled-label controls. A logit
    lens stops the loop early. Donor patching shows the model finishes whichever walk its state
    holds.
  - Wu et al. (2609.39892) show the entering state picks what a shared loop computes, through
    attention patterns.
- **Circuit methods:** transcoders (cross-layer or per-layer) and attribution graphs, with
  open tooling (`circuit-tracer`, CLT-Forge). They need transcoders trained on the model:
  17 h on 8 H100s for Llama-3.2-1B. They explain one prompt at a time, freeze attention, and leave
  error nodes.
- **Weight-based methods:** parameter decomposition (APD, SPD, and VPD on language models,
  2610.20748) is still costly at scale. The SVD of a fine-tune's weight difference does find its
  new behaviours (WeightWatch, 2508.00161), which suits our rank-16 adapters.
- **Units of analysis:** single neurons are a poor unit, because of superposition. Practice is to
  analyse directions (probes), components (attention heads, MoE experts, gates) and features.
  "Neuron by neuron" is done well as attribution patching over components: one forward and one
  backward give every unit's approximate effect on the answer, checked by real patching on the
  top units.

## Methods, cheapest signal first

**A. Pass-resolved readouts.** Descriptive; one 5-pass forward a prompt gives all five passes.
1. Settling: how far each loop layer's state moves from pass to pass, and the last pass's
   direction.
2. Expert routing: the overlap of top-8 experts between passes, and experts that fire only in
   later passes.
3. Message depth weights: which snapshot of the previous pass each layer reads, per pass.
4. Attention at the answer position to each line's tokens, per pass and head. Does attention reach
   the faulty line, and reach further back with each pass?

**B. Probes.** What is linearly readable, where and when.

| Label | Read at | Prediction |
|---|---|---|
| this line is wrong (binary) | each line's result tokens | onset moves earlier with each pass, faults far back last |
| faulty line index | answer position | onset tracks accuracy |
| corrected result, digit by digit | answer position | appears after the fault line |
| the operands' product or sum | each line's result tokens | if present at pass 1, the check is cheap and the search is what needs depth |

Every probe is scored by selectivity against a shuffled-label control, held out by sheet, at
every layer of every pass.

**C. Causal tests.** Does the model use what B finds?
1. **Message resample ablation:** give pass k the messages of a different sheet. The drop in
   accuracy says how much of pass k's gain is inherited, not recomputed.
2. **Donor patching:** two copies of one sheet with the fault on different lines. Patch pass k's
   messages, or its state at the answer position, from donor to receiver. If the receiver then
   answers the donor's line, the line decision had been made by pass k.
3. **Attribution patching over components:** every expert, attention head and message gate, per
   pass, scored on the answer logit with gradient × activation, then checked by real patching on
   the top units. This is the "which units matter at which pass" map.

**D. Weights, once RL adapters exist.**
1. The SVD of each LoRA ΔW, and the share of the update in loop layers against the rest. The
   adapters never touch the message gates or queries (LoRA targets the attention projections and
   the experts, `configs/phase4_draft.yaml`), so whether RL changes the inter-pass channel itself
   would need an adapter on the gates.
2. Activations along the top ΔW directions, per pass.
3. The question that ties this to H1–H3: does RL move the onsets of B earlier by a pass?

**Deferred: transcoders, attribution graphs, parameter decomposition.** All three are expensive
on a 24-layer, 128-expert MoE and explain one prompt at a time. Worth it later for one site
that C singles out, such as one loop layer's MLP on the task's distribution.

## Hypotheses

- **H-reach:** each pass extends how far back the check reaches. Prediction: the "line is wrong"
  probe at the answer position decodes lines within some distance at pass 1, further at pass 2,
  and so on. That would give the depth map's far-back gains a mechanism.
- **H-carry:** later passes inherit the line decision through the messages, rather than
  rediscovering it. Prediction: message ablation at pass k costs about the accuracy gained after
  pass k−1.
- **H-plateau:** by pass 5 the loop is at a fixed point. Pass-to-pass movement falls toward 0,
  routing stops changing, and the probes stop improving. That would explain the flat curve
  past 5.

## Where it runs

| Stage | Where | Cost |
|---|---|---|
| Hooks, ablations and their tests | tiny random-weight model, CPU | free |
| Pilot: A on a handful of sheets | real model with packed experts on the 32 GB Mac, run while it is otherwise idle (it swaps while in use) | free; 6.5 min a sheet for all five pass counts, about 2 min for one 5-pass forward, 5.7 min a sheet for the patch test |
| Collection for B and C, ~1,000 sheets at 5 passes | Modal (RTX PRO 6000, dense), or the 64 GB Mac after the screen | under $3 on Modal; free on the Mac |
| D | after week-2 v2 adapters exist | free (CPU) |

## Pitfalls we plan around

- A probe shows information is present, not that it is used; C is the check.
- A logit lens shared across passes misreads early passes (Wang & Reid). We need no lens for
  the answer: the post-loop layers see only the last pass, so the k-pass run's output *is*
  pass k's answer, and a 5-pass run's loop states are the smaller runs' (checked on every
  pilot item). For the inner states we prefer probes.
- Zero ablation pushes a model off its input distribution; we resample instead.
- An attribution graph is one prompt's trace, not an algorithm; we aggregate over many sheets.
