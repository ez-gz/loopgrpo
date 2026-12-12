# Loop transformers, told as an audit office

A primer for anyone joining the interpretability work in this repo. It explains what a loop
transformer is, how the looped model we study passes information from one pass to the next, and
why that makes the model unusually easy to take apart. The model is Inkling
(`thinkingmachines/TML-d24-varloop-research`).

The story comes first. The exact mechanism, a map of the code and the papers are at the end.

## What a loop transformer is

An ordinary transformer is a stack of different layers, and each token goes through each layer
once. A loop transformer reuses a block of its layers. A token goes through the same block
several times, one **pass** each time. The model gets more computation per token without more
parameters and without writing out a chain of thought.

That is the bet this repo tests. When the model must answer with no chain of thought, can running
the block more times stand in for thinking out loud? And can RL teach it to use its passes
better? The interpretability spike (`docs/interp_plan.md`) asks the question underneath: what does
each extra pass actually add?

## The office

### The page and the clerks

Picture the prompt laid out as a long row of desks, one per token, in reading order. At each desk
sits a clerk who looks after that one token. On a recheck sheet there is a clerk for every number
on every line, and one at the very end, where the answer goes. Call that one the **answer
clerk**.

A clerk can call out to clerks seated **earlier** in the row, never later. (That is causal
attention.)

### Three rooms

The work moves through three rooms.

- **The front office** (layers 0–5) reads the page once and gives every clerk a first impression
  of their token.
- **The audit room** (layers 6–17) is where the checking happens. The room works in **rounds**,
  one round per pass. A round has 12 steps, one per loop layer.
- **The reporting desk** (layers 18–23) writes the answer. It sees the page, the front office's
  first impression and the final round's work. Nothing from earlier rounds reaches it directly.

### A round in the audit room

At each of a round's 12 steps, every clerk does two things:

- **Asks around.** The clerk calls out a question to the desks before them and listens most to
  whoever matches it best. At 10 of the 12 steps a voice carries 1,024 desks. At the other two
  (layers 11 and 17) it carries the whole row. A recheck sheet is a few hundred tokens, so in
  practice every clerk on the sheet can hear every clerk before them at every step. Each clerk
  also glances at the three desks just before their own. (Attention, and a short convolution.)
- **Works alone.** The clerk does private scratch work, consulting 8 specialists out of a pool of
  128. (The mixture-of-experts MLP.)

Within a round, a clerk hears only what others say *in that round*. Each round gets fresh
whiteboards. (Each pass has its own KV cache.)

### The bell, and the sticky notes

When a round ends, a bell rings and every clerk in the audit room forgets the round. The next
round starts again from the front office's first impression, exactly as round 1 did.

One thing survives. Each clerk keeps **two sticky notes** on their desk from the round just
finished:

- one jotted at the midday break, after the round's first six steps;
- one jotted at the end of the round.

These notes are the **messages**. Three things about them matter.

- **They are the only thing that crosses the bell.** Without them every round would be identical
  to round 1: the same clerks, starting from the same impression. So everything rounds 2, 3 and
  on add over round 1 travels on the notes. This is not a hypothesis. It follows from how the
  office is built. What we don't yet know is what the notes say, and at which desks.
- **Each clerk reads only their own notes.** Line 3's notes don't reach line 7 directly. They
  travel when line 3 reads its own notes in the next round and line 7 then hears from line 3.
  Notes cross desks only through conversation.
- **Notes keep what was written, not how large it was written.** They are normalised: the content
  survives, the volume doesn't.

### Reading the notes: four uses and a trust dial

At every step of the next round, each clerk consults their notes four separate ways:

| Use | What it changes | In the model |
|---|---|---|
| **The question I ask** | what I'm looking for when I call out | query input |
| **The sign on my desk** | what others see when deciding whom to listen to | key input |
| **What I hand over** | what I pass to anyone who listens to me | value input |
| **My scratch work** | what I compute alone | MLP input |

Each of these 48 readings (12 steps × 4 uses) has its own habit for which note to favour, midday
or end of round, nudged by what the two notes say.

Then comes the **trust dial**. For each piece of what they're about to use, the clerk sets two
dials: how much of the fresh first impression to keep, and how much of the note to add. The clerk
sets them by looking at both. It can lean on the note, ignore it, or turn the fresh impression
down in the note's favour. (The message gate.)

### A recheck sheet, round by round

A recheck sheet lists lines of arithmetic. Exactly one line's printed result is wrong, and the
model must give the corrected result straight away. That is two jobs: **find** the wrong line,
then **fix** it.

What we have measured (`results/depth_map.md`):

- After 1 round, the model fixes a fault only when it sits on the **last line**, the one nearest
  the answer clerk.
- After 3 rounds it finds faults further back, less often the further back they sit. 5 rounds
  still beat 3 by 4 to 11 points on sheets of 6 lines or more.
- Extra rounds buy finding the line, not longer chains of steps. On `chain`, a state machine run
  for 1 to 8 steps, rounds add nothing.

What we think happens. These are the hypotheses the spike tests, not findings:

- **Round 1.** Each line's clerks roughly check their own sum. The answer clerk asks around but
  can only work out a fix for the line right next to it.
- **Round 2.** Line 4's clerk starts the round with a note that says "my sum looked wrong", so
  its desk sign says so from the first step. The answer clerk's question finds it sooner, even far
  back. (H-reach and H-carry in the plan.)
- **Round 3 on.** The answer clerk's own note already says "it's line 4", so it can spend the
  round on the fix. Past some round the notes stop changing and extra rounds add nothing.
  (H-plateau.)

## Other offices

Every loop design must decide what crosses from one round to the next. Olszowiec et al. sort
released looped models into two families: **carry loops**, where the prompt reaches later
iterations only through the looped state, and **re-read loops**, where the prompt is supplied
again at every iteration. Inkling is a re-read loop with a twist.

| Design | What crosses the bell | Models |
|---|---|---|
| **Carry** | Everything. Clerks keep their whole memory. The page is not handed back. | Ouro, LoopUS |
| **Re-read** | Everything, and the page is handed back each round as well. | Huginn, Parcae, Rec-OLMo |
| **Re-read with notes** | Only the sticky notes. Each round starts from the page. | Inkling |

When everything crosses, the inheritance is everywhere, which makes it hard to study. Wang & Reid
show that in Ouro each later loop first erases most of the state it was handed, then writes the
content back. An answer they planted in the second loop survived to the output on only 18.7% of
questions. Inkling does the erasing by design (the bell), so whatever it keeps is in one place.

## Why this office is good for detectives

- **Swapping notes swaps everything a round inherits.** Give a round another sheet's notes and
  you have replaced all of its inheritance, not part of it. `Recorder(replace=...)` in
  `loopgrpo/interp.py` does this, and `tests/test_interp.py` checks that a self-swap is exact.
- **Stopping early is exact.** Nothing in a later round reaches back to an earlier one, and the
  reporting desk reads only the last round. So round 2 of a 5-round audit *is* a 2-round audit.
  The pilot checks this bit for bit (gap 0.0). That gives exact per-round answers with no lens.
- **You can swap by desk and by use.** Notes sit at single desks and split into four uses. A swap
  can target only the answer clerk's notes, or only the desk signs, and so ask *where*
  information is handed on and *what kind* it is.
- **The notes are small.** Two vectors per desk per round. A probe on the notes reads the whole
  channel between rounds.
- **The catch is the trust dial.** A planted note passes through the receiving clerk's dials. If
  a swap changes nothing, either the information wasn't on the notes, or the clerk rejected notes
  that clashed with what it saw. Logging the dials tells which.

The spike's stages in office terms:

| Stage (`docs/interp_plan.md`) | In the office |
|---|---|
| A. Per-pass readouts | Listen in on every round: who calls to whom, which specialists, which note each reading favours. |
| B. Probes | Train a detector that reads a clerk's mind: "does this clerk think its line is wrong?" |
| C. Causal patching | Swap notes between twin sheets and see whether the answer follows. |
| D. Adapter weight diffs | See how RL training changed the clerks' habits. |

## What the field has found

- **A lens must be fitted per iteration.** One readout fitted to the last layer misreads earlier
  loops (Wang & Reid). On Huginn, logit-lens readings are inconsistent across blocks, with little
  sign of a latent chain of thought (Lu et al.).
- **Loops settle.** In several looped LMs each layer of the cycle converges to its own fixed
  point, and attention heads then behave the same from one recurrence to the next (Blayney
  et al.).
- **On toy algorithmic tasks, loops climb a staircase.** A small looped model following pointers
  moves through the intermediate hops gradually, a staircase that adapts to its iteration budget.
  Probes and interventions show it (Sesodia et al.). Our depth map points the other way for
  Inkling on `chain`: rounds buy search, not serial steps.
- **The entering state picks the computation.** One shared loop can do different steps depending
  on the state it starts from, and the choice works through attention (Wu et al.). In Inkling the
  only part of the entering state that changes between rounds is the notes.
- **A swap at one position can redirect an answer.** Replacing a probe-defined component at a
  single prompt position redirects a looped model's multi-hop answer (Massoli et al.). That is a
  precedent for swapping one desk's notes.
- **More iterations can hurt.** An update can point the right way and still go too far (Guo
  et al.).

## The same thing, exactly

The mechanism without the office. Line references are to `modeling_inkling2_loop.py` (appendix
A).

**Layout.** 24 layers, hidden size 2,304, 128 routed experts with 8 per token. Layers 0–5 run
once, layers 6–17 run `loop_num_passes` times, layers 18–23 run once. The config default is 3
passes; this repo runs 1 to 6. Layers 5, 11, 17 and 23 attend over the whole context; the rest
use a 1,024-token window.

**No single residual stream.** Inkling keeps a list of block outputs (a block is 6 layers) and
builds each layer's input as a learned attention over them (`Inkling2LoopBlockAttentionResidual`).
One pass of the loop holds two blocks: layers 6–11, output `B1`, and layers 12–17, output `B2`.

**Passes.** Pass 1 runs the loop layers normally. Pass k ≥ 2 resets the hidden state and the
block list to their pre-loop values and uses its own KV cache. At each loop layer ℓ it receives
messages built from pass k−1, separately at every token:

```
n1 = rmsnorm(B1 of pass k-1)            # the midday note
n2 = rmsnorm(B2 of pass k-1)            # the end-of-round note
for s in (query, key, value, mlp):
    w = softmax([q[l,s] . n1, q[l,s] . n2] / sqrt(2304))   # q: learned constants, 12 x 4
    m[l,s] = w[0] * n1 + w[1] * n2
```

**Gate.** Each slot mixes its message into the layer's input:

```
x' = (1 - f) * x + g * m                      # elementwise
f = tanh(W_f z),  g = tanh(W_g z),  z = W_down [rmsnorm(x); rmsnorm(m)]    # rank 64
```

The attention's query, key and value inputs each get their own `x'`. The MLP input gets the
fourth.

**Consequences.**
- Messages are position-local: token t's messages depend only on token t's states in the previous
  pass.
- Pass k never reads pass k+1, and the post-loop layers read only the last pass. So a K-pass
  run's first k passes equal a k-pass run.
- `rec.depth` in `Recorder` is the weight `w` above, per slot.

## Appendix A: where to look in the code

**The model** comes from upstream `transformers` 5.26.0, the version this repo installs. The
installed files match upstream byte for byte, and the links below are pinned to that tag. To open
your local copy:

```
uv run python -c "import transformers.models.inkling2_loop.modeling_inkling2_loop as m; print(m.__file__)"
```

| What | Where |
|---|---|
| The rounds: pre-loop, first pass, later passes with messages, post-loop | [`Inkling2LoopTextModel.forward`, L1396–L1494](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1396-L1494) |
| The sticky notes, built from the previous pass | [`Inkling2LoopMessageAttentionResidual`, L147](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L147-L175) |
| The trust dial | [`Inkling2LoopMessageGate`, L81](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L81-L98) |
| Where notes enter query, key, value and MLP | [`Inkling2LoopSlidingLoopDecoderLayer.forward`, L1007–L1038](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1007-L1038); the full-attention version is [`Inkling2LoopFullLoopDecoderLayer`, L1111](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1111) |
| The same mechanism within a pass | [`Inkling2LoopBlockAttentionResidual`, L874](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L874-L899) |
| Loop defaults, and which layers attend over the whole context | [`configuration_inkling2_loop.py`, L134–L148](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/inkling2_loop/configuration_inkling2_loop.py#L134-L148) |

**This repo.** The interpretability files are on the `interp-spike` branch and the branches built
on it.

| What | Where |
|---|---|
| The spike's plan: stages A–D, hypotheses, pitfalls | [`docs/interp_plan.md`](interp_plan.md) |
| The behavioural facts the story leans on | [`results/depth_map.md`](../results/depth_map.md) |
| Recording a forward pass round by round | [`Recorder`](../loopgrpo/interp.py#L35) in `loopgrpo/interp.py` |
| Capturing and swapping a round's notes | [`Recorder._message`](../loopgrpo/interp.py#L94) |
| Which note each reading favours (`rec.depth`) | [`depth_weights`](../loopgrpo/interp.py#L107) |
| Exact per-round answers on chosen sheets | [`collect_one`](../loopgrpo/interp_pilot.py#L113), [`collect`](../loopgrpo/interp_pilot.py#L504), [`report`](../loopgrpo/interp_pilot.py#L272) |
| The twin-sheet note swap | [`move_fault`](../loopgrpo/interp_pilot.py#L349), [`PATCHES`](../loopgrpo/interp_pilot.py#L376), [`patch_one`](../loopgrpo/interp_pilot.py#L379) |
| Setting the number of rounds at run time | [`set_passes`](../loopgrpo/train_grpo.py#L319) |
| Reading a sheet: fault line, corrected result, operands | [`sheet.fault`](../loopgrpo/sheet.py#L19) |
| Running the real model on a Mac, experts left packed | [`loopgrpo/packed_experts.py`](../loopgrpo/packed_experts.py) |
| What RL trains: attention q/k/v/o and the experts, not the message gates | [`configs/phase4_draft.yaml`](../configs/phase4_draft.yaml#L84-L94), [`loopgrpo/expert_lora.py`](../loopgrpo/expert_lora.py) |
| Tests that pin the facts above | [`tests/test_interp.py`](../tests/test_interp.py): a pass never looks ahead (L23), depth weights rebuild the notes (L37), a swap is exact (L54). [`tests/test_interp_pilot.py`](../tests/test_interp_pilot.py): the swap end to end on the tiny model (L110). |

To try it:

```
uv run pytest tests/test_interp.py tests/test_interp_pilot.py -q     # tiny random model, CPU
python -m loopgrpo.interp_pilot collect --out runs/interp_pilot      # real model, about 6.5 min a sheet on a Mac
python -m loopgrpo.interp_pilot report --run runs/interp_pilot --out results/interp_pilot
python -m loopgrpo.interp_pilot patch --run runs/interp_pilot
```

## Appendix B: papers

- Wang & Reid, [Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive
  Recurrence?](https://arxiv.org/abs/2609.01924) (2026)
- Olszowiec et al., [Monitoring latent reasoning in looped language
  models](https://arxiv.org/abs/2610.18127) (2026)
- Blayney et al., [A Mechanistic Analysis of Looped Reasoning Language
  Models](https://arxiv.org/abs/2604.11791) (2026)
- Sesodia et al., [Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation
  Traversal](https://arxiv.org/abs/2610.24135) (2026)
- Wu et al., [Shared Weights, Selected Computations: How Looped Transformers Route What Each Loop
  Does](https://arxiv.org/abs/2609.39892) (2026)
- Massoli et al., [When do stored facts become available in looped
  transformers?](https://arxiv.org/abs/2611.28808) (2026)
- Guo et al., [Right Direction, Wrong Step: Geometric Analysis of Finite-Step Failure in Looped
  Transformers](https://arxiv.org/abs/2609.16665) (2026)
- Lu et al., [Latent Chain-of-Thought? Decoding the Depth-Recurrent
  Transformer](https://arxiv.org/abs/2507.02199) (2025)
- Le et al., [Looped Transformers: Architecture, Training, and
  Inference](https://arxiv.org/abs/2611.35712) (2026), a survey of designs
