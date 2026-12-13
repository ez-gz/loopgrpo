# Step 3: can a step be cheap?

Review 2 (docs/reviews/2026-12-10-review-2.md), step 3: the first 2 steps of today's trainer
on recheck only, which is what short prompts buy alone; then a step whose unit is a prompt and its
completions, with a gradient equal to TRL's on the tiny model. Rule: not equal by day 4 → week 2
runs on TRL with short prompts and 2 seeds. Budget $3.

**Answer: yes. The prompt-once step gives TRL's gradient, fits at 5 passes on the long-prompt mix,
and takes 7 s, 39 s and 59 s a step at 1, 3 and 5 passes. TRL's fastest settings take 33 s and 78 s
at 1 and 3 passes. Week 2 runs on `loopgrpo.train_prompt` with eager attention.** Spend $3.22 on
Modal, $0.22 over the estimate, most of it the run that found the memory leak below.

## The rows

2-step probes on one RTX PRO 6000 (96 GB), `scripts/step3_probe.sh`; all rows are in
`results/step3/step3.csv` (`step3_before_fix.csv` holds the rows from before the fix below;
`po_ckpt_recheck_p3_flex` was not rerun after it, and the two `po_recheck_*_flex` failures were an
unknown config key, which `--check` now catches before launch). A
step is 8 prompts × 8 completions of up to 32 tokens. "Peak" is the most memory allocated since
the process started, held-out eval and sampling included.

| trainer | task | passes | s a step (step 2) | peak GiB | note |
|---|---|---|---|---|---|
| TRL, Phase 3 settings | mix (recheck, recon, sudoku) | 3 | 165 (205 over 30 steps) | 78.1 | results/phase3.md |
| TRL | recheck only | 3 | 89.6 | 59.8 | short prompts alone: 1.84× |
| TRL, 4 prompts a generation, micro-batch 8 | recheck only | 3 | 77.8 | 73.3 | |
| TRL, same | recheck only | 1 | 33.4 | 66.8 | |
| prompt-once, checkpointed | recheck only | 1 | 7.2 | 59.1 | 4.6× TRL |
| prompt-once, checkpointed | recheck only | 3 | 39.7 | 73.8 | 2.0× TRL |
| prompt-once, checkpointed | recheck only | 5 | 58.3 | 82.2 | |
| prompt-once, checkpointed | mix | 3 | 38.1 | 73.8 | 4.3× TRL |
| prompt-once, checkpointed | mix | 5 | 59.5 | 83.5 | |
| prompt-once, not checkpointed | recheck only / mix | 3, 5 | out of memory | | |

The prompt-once step's time is mostly sampling. A recheck step at 3 passes took 38.0 s with 3
prompts trained and 39.7 s with 4: about 1.7 s a prompt for the backward pass, about 33 s to sample
8 prompts' completions one prompt and one token at a time. Prompts whose 8 samples all earn the same
reward skip the backward pass, where TRL runs it on a zero gradient, so a step's time moves with
the share of prompts that have signal. Sampling a step's prompts together is the next speed-up if
one is needed; week 2 doesn't need it.

## The gradient

`tests/test_prompt_step.py`: the step's gradient equals a TRL training step's on the tiny random
model (1 and 3 passes), and the checkpointed backward's equals `logps` + `backward` at 1, 3 and 5
passes, with and without a sliding window shorter than the prompt. 170 tests pass.

## The memory leak the probe found

Unchecked, the prompt-once step held the prompt's activations: 23 GiB above the weights for a
900-token prompt at 1 pass, out of memory at 3. With the prompt checkpointed
(`prompt_step.backward`), it still ran out of memory at 5 passes and on the mix.
`scripts/step3_memory.py` ($0.07) measured where: the checkpointed forward held 0.2 GiB (1 pass) and
1.5 GiB (3 passes), but the prompt's backward grew about 0.55 GiB with every layer it replayed, one
layer's activations kept for every layer call.

The cause: torch's non-reentrant checkpoint lets the replay's graph keep the tensors it recomputes,
freed when that graph goes. The replay writes the cache (keys, values, convolution and recurrent
states), and the cache lived to the end of the backward pass, so every replayed graph did too. The
fix puts the cache back to its snapshot after each replay; each layer call reads only its own slot,
so the gradient is unchanged. A test counts live tensor bytes across the replays: flat with the fix,
+415 MiB without it. Peaks fell from 88.6 to 73.8 GiB (recheck, 3 passes) and 70.3 to 59.1 GiB
(1 pass).

## Attention: eager, not flex

The fused attention (`model.attention: flex`, results/flex_attn.md) is faster in TRL once compiled:
75 s against 82 s for the second step on recheck; about 120 s for the second step on the mix, where
eager averaged 165 s over its two steps (it has no compile step to exclude). In the
prompt-once step it isn't: 40.0 s against 38.1 s on the mix at 3 passes. There, only the prompt runs
through it once forward and once in the replay; the completions' 31-token queries are below its
128-token floor and stay eager. So the earlier plan to make flex the default on CUDA is withdrawn:
week 2's trainer gains nothing from it. It stays a switch, worth measuring for the evals, whose
prefill it speeds 1.4–1.56×.

## Decision for week 2 (step 4's contract)

- Trainer: `loopgrpo.train_prompt`, `grpo.gradient_checkpointing: true`, rl and supervised arms on
  the same step and item stream.
- Attention: eager, every arm.
- Step: 8 prompts, 8 completions each, 32 tokens, learning rate 1e-5, dapo loss, no KL, as in
  Phase 3.
- Dynamic sampling, where step 4 asks for it: `grpo.max_draws_per_step` (new): an rl step draws
  until 8 prompts have mixed rewards, at most N, and the run reports drawn and kept prompts by
  rung.
- Expected cost per 100-step rl run, before evals: about 12 min at 1 pass, 65 min at 3, 100 min at
  5; more with dynamic sampling, which samples every prompt it draws.

## Files

`loopgrpo/prompt_step.py` (`backward`), `loopgrpo/train_prompt.py`, `scripts/step3_probe.sh`
(`--check` applies each row's overrides without training), `scripts/step3_memory.py`,
`configs/step3_recheck.yaml`, `results/step3/`.
