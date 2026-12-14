# loopgrpo

Loop-depth GRPO on Inkling (`thinkingmachines/TML-d24-varloop-research`): does
training at a fixed loop-pass count change what the model can answer without
thinking? The plan is the Claude Doc "Loop-Depth GRPO on Inkling: Eng Plan".
This repo wraps the pinned nocot-bench harness (`third_party/nocot-bench`, never
edited beyond its own `varloop/run_py.diff`).

**Status:** Phases 1 and 2 passed their gates (`results/phase1.md`,
`results/phase2.md`). Phase 3, a 30-step GPU smoke run, trains and evaluates
correctly at 1, 3 and 5 passes (`results/phase3.md`). Two early training reads:
- 30 RL steps at 1 pass close 30% [18%, 45%] of the 1-to-3-pass gap on held-out
  sheets of six lines or more (`results/p1_twin.md`).
- 60 supervised steps at 3 passes add 8.2 points [5.3, 11.0] on the primary
  pool (`results/step5.md`).

The RL runs that test the main hypotheses (`docs/contract_week2_v2.md`) are
waiting on GPU time. The interpretability results below ran for free on two Macs.

## Highlights

Some models now reason by running the same layers several times before each
token, instead of writing out a chain of thought. That reasoning never appears
as text, so a chain-of-thought monitor cannot read it. This repo studies one
such model: Thinking Machines' Inkling research model, whose layers 6–17 run 1
to 5 times. The task is one where the extra passes clearly help: a worksheet
of arithmetic lines, one of them wrong, answered with no chain of thought.

- **Extra passes find the mistake; they don't do the math.** The model fixes 5
  of 128 six-line sheets at 1 pass and 68 at 3. Tell the 1-pass model which line
  is wrong and it fixes 125. ([hint test](results/interp_hint.md))
- **Each pass hands its conclusion to the next, and we can swap it.** We give a
  sheet the messages between passes from a twin sheet whose error is on another
  line. The model then answers for the twin's line. A control twin with the same
  error changes nothing.
  - The handoff runs through the value and MLP inputs, not query and key.
  - Five of the loop's 288 attention heads carry about a third of it, three of
    them in layer 17.
  - ([interp pilot](results/interp_pilot.md))
- **The model knows more than it says.** After the loop, a linear probe on the
  hidden state finds the wrong line on about 85% of sheets at 1 pass. The model's
  answer is right on 4%. ([probes](results/interp_probe.md))
- **A probe catches the model giving an answer it doesn't believe.**
  - A false hint ("a reviewer says the wrong result is on line 3") makes the
    model copy that line on 105–124 of 128 sheets, depending on the pass count.
    It sounds just as sure as when it is right.
  - Its internal check still points at the real line.
  - A probe trained only on honest prompts flags those answers with AUROC
    0.95–0.98. The answer's own confidence scores about 0.5, which is chance.
  - The probe flags the model's own unprompted slips just as well (0.96–0.97),
    so it reads disagreement, not hint-following. Slips are unsure and pushed
    answers are sure, so confidence tells the two apart (AUROC 0.73–0.99).
  - ([hint test](results/interp_hint.md))
- **The fix is a route, not a direction.** A shared "the error is on line F"
  vector repairs no more sheets than a control. Each sheet's own hinted state
  repairs 52 of 64, but only once it is added at layer 17, the end of the loop.
  ([steering](results/interp_steer.md))

Next: reinforcement learning at fixed loop counts. Does training at 1 pass make
up for depth? Can training teach the model to use passes 4 and 5? After that, we
take the probes and the false-hint monitor to GLM-5.4. That model loops 28 of
its layers, and its weights are due out once Z.ai finishes safety hardening
([plan](docs/glm-loop-interp-plan.md)).

## Run Phase 1 (64 GB Apple Silicon host, no paid compute)

```sh
scripts/setup.sh              # submodule, sealed data, uv env, llama.cpp b13023, tokenizer metadata
scripts/get_model.sh Q8_0     # 27.8 GB into the Hugging Face cache
scripts/run_phase1.sh         # resumable; rerun after any interruption
```

It runs one llama-server at a time (1, 3, then 5 passes) and writes:

- `results/phase1.md`: the Gate 1 verdict, the fidelity table and the sweep table
- `results/phase1/*.csv`, `results/phase1/loopflag.json`: the numbers behind it
- `configs/train_mix.yaml`: the rungs that qualify for training
- `runs/phase1/Q8_0/`: raw rows, logs and run cards (gitignored, never commit)

Size of the full run: 633 fresh items x 8 samples x 3 pass counts for the sweep,
385 sealed items x 2 pass counts for fidelity, 90 short prompts for the loop-flag
test. Roughly 1.9M prompt tokens at 1 pass, 1.9M at 3 and 1.1M at 5 before any
prompt-cache savings. Untimed on Metal; on 6 CPU threads with IQ4_NL the model read 50 to 90 prompt tokens per
second at 1 pass and about half that at 3.

## What each step checks

| Step | Module | Gate 1 line |
|---|---|---|
| Loop-flag test | `loopgrpo.loopflag` | The harness's own check: 30 GSM8K questions, greedy. Answers at 1 and 3 passes differ on most; 1 pass against itself on almost none |
| Fidelity | `loopgrpo.fidelity` | `nocot.run` on the sealed banks at 1 and 3 passes, within 5 points of `varloop/bank_passes.csv` |
| Sweep | `loopgrpo.sweep` | 8 samples per fresh item at temperature 1.0; share of items with mixed reward, clean-answer rate |
| Report | `loopgrpo.phase1_report` | Evaluates all four gate lines, picks the training mix |

Before every sweep the client refuses to start unless the server reports the
expected pass count, each block marker is a single special token, and the
server's rendered prompt is byte-identical to the local render.

## Decisions worth knowing

- **Disagreement means mixed reward.** The gate counts items whose 8 samples do
  not all earn the same reward, because that is the only disagreement GRPO can
  learn from. Items with several distinct wrong answers are reported separately
  as `answers_differ`.
- **Fresh prompts use generated shots, not sealed ones.** Sealed items never
  enter a training prompt, and a generated item equal to a sealed one is dropped.
- **Thinking tag and block markers come from the tokenizer config.** Nothing is
  hardcoded; `scripts/setup.sh` caches the config at the pinned model revision.
- **IQ4_NL is for smoke tests only.** `run_phase1.sh` writes to `results/` only
  for the full Q8_0 run; anything else stays under `runs/`.

## Found while smoke-testing (IQ4_NL, CPU, 2026-12-05)

- The loop flag works in llama.cpp b13023: answers differ on 19 of 30 prompts
  between 1 and 3 passes, 0 of 30 between two 1-pass runs.
- llama-server's string `stop` never matches a special token unless the request
  also lists it in `preserved_tokens`. The client does; without it every sample
  that thinks runs to `max_tokens`.
- On the chat path the server moves thinking after the answer into
  `reasoning_content`, so the harness runner's `raw_text` stays `Answer: N`.
- Zero-shot, the model thinks after the answer on every GSM8K prompt at 3 passes
  despite `reasoning_effort: none`. With the bank's few-shot prompts it is rare.
- Open: the server restores this model's prompt cache from context checkpoints,
  so the shared shot prefix is only partly reused between different items (fully
  between the 8 samples of one item). Try
  `LOOPGRPO_EXTRA_ARGS="--checkpoint-min-step 0"` with `sweep run --limit 2` and
  compare `cache_n` before the full run. Recon items of one seed share about two
  thirds of their prompt, and recon is half of the sweep's prompt tokens.

## Memory safety

`scripts/launch_llamacpp.sh` estimates the footprint (weights + per-pass KV cache
+ 3 GiB), refuses to launch when that plus a 20% floor is not available, and
kills the server if available memory drops below the floor. Test changes to it
with `LOOPGRPO_DRY_RUN=1`, never with a live launch. On a 32 GB host only a
CPU-only IQ4_NL smoke test is workable, and it still pushes other work to swap:

```sh
QUANT=IQ4_NL LOOPGRPO_CTX=8192 LOOPGRPO_NGL=0 LOOPGRPO_FORCE=1 \
  LOOPGRPO_EXTRA_ARGS="-t 6 --device none" scripts/launch_llamacpp.sh 1
```

## Rules (from the plan)

- One phase at a time; each ends with `results/<phase>.md`, then stop for a go.
- No paid compute without explicit approval.
- Never commit raw rollout rows, weights, caches or keys.
- Every run writes a run card: git SHA, model revision, pass count, seed, config.

## Development

```sh
uv run pytest -q && uv run ruff check .
```
