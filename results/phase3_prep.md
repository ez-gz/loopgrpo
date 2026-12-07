# Phase 3 preparation: what was settled before any paid GPU time

**Nothing has been spent and nothing has been launched on Modal.** This is not the Phase 3 gate
report; that is `results/phase3.md`, after the GPU smoke test. This records what was checked for
free first, on this Mac (32 GB), the GPU box (RTX 2080, 8 GB) and a tiny random-weight copy of the
looped model, so that the 4 paid GPU-hours go to questions only the paid GPU can answer.

**The real model now runs in Transformers on a Mac.** The pinned checkpoint
(`thinkingmachines/TML-d24-varloop-research` at `422ff4f`) loads in 5 seconds, holds 3.6 GiB, and
answers held-out items at 1 and 3 passes. The pass count changes its logits. That was the plan's
first paid step.

**It agrees with llama.cpp, the stack Phase 1 measured on.** On the 64 GB machine the two
answered the same 24 held-out items at temperature 0 from byte-identical prompts: 29% right
against 25% at 1 pass, 67% against 63% at 3 passes, the same answer on 79% and 92% of items.
Gate 3 allows 5 points; 24 items is a small sample of its 100 per bank.

**Sampled groups carry signal in Transformers as often as Phase 1 found on llama.cpp.** At the
trainer's temperature, 8 samples for each of 24 held-out items at 3 passes: 17 of 24 groups had
mixed reward (71%), against the 30% Gate 3 asks for. Accuracy per bank is 34%, 66% and 42%
(recheck, recon, sudoku), within sampling noise of the llama.cpp sweeps. The all-wrong
with-reference groups seen on this Mac were a small-sample accident.

## What was checked

| Check | Where | Result |
|---|---|---|
| The Phase 4 config runs end to end on the looped model class: load, pass count, LoRA on attention and experts, generation, reward, loss, backward, held-out eval, adapter save | Tiny random model, CPU and CUDA | Pass, after fixes 2 to 4 below |
| A step changes the adapter and leaves every weight finite | Tiny model with a coin-flip reward, CUDA float32 and Apple GPU BF16 | Pass: largest weight change 2.0e-5, held-out KL from the base model above zero |
| Real experts unpack to the library's values | Real checkpoint, layers 0, 19, 20, 23 | Bit for bit equal, both storage formats |
| Real weights load in Transformers and the loop flag works | This Mac, BF16 | Pass: next-token logits differ by 8.8 between 1 and 3 passes and 3.0 between 3 and 5, all finite |
| Real weights give sensible greedy answers | This Mac, 6 held-out items at 1 and 3 passes | Yes, after the scoring fix: 3 of 6 right at 1 pass, 5 of 6 at 3 passes. Every answer parses and stops after 3 or 4 tokens. Six items is a smoke test, not an accuracy figure |
| A GRPO step runs end to end on the real weights: generation, real reward, loss, backward, held-out eval, adapter save | This Mac, BF16, experts packed, LoRA on attention only, 2 recheck_v2 prompts (780 tokens) with 4 samples each | Runs, 29 minutes for the step. Neither group had mixed reward (0 of 8 samples right, 7 of 8 parsed), so the loss was zero and nothing changed. Phase 1b has about half of 8-sample groups mixed on this bank, so two groups of 4 without signal is unremarkable |
| The same on the long prompts, in generation and in the loss | 64 GB machine, BF16, experts packed with an 8 GiB cache, LoRA on attention only, 2 steps of 2 prompts with 2 samples each from all three banks (about 1,780 tokens a sequence on average; `results/phase3_prep/real_grpo_mps/`) | Runs: 13 minutes a step, 34 minutes in all, no memory stop. All four groups had equal reward (two with both samples right, two with both wrong), so the loss was zero and nothing moved, as on this Mac. Held-out answers 4 of 6 right before and after |
| An update on the real weights is finite and changes the model | The same step with a coin-flip reward, which guarantees mixed reward | Pass: largest weight change 1.0e-5, every weight finite, held-out KL from the base model 0.0 before and 0.0044 after, held-out answer still right |
| A saved adapter reloads and reproduces the trainer's result | This Mac, the adapter from the coin-flip step, loaded into a fresh process with `stack_check tf --adapter --like` | Pass: same answer, and the same KL from the base model to every digit (0.004418046455612057). Attention LoRA only; expert LoRA needs the dense load |
| Sampled answers, at the trainer's temperature, are right and mixed as often as Phase 1 and 1b measured on llama.cpp | 64 GB machine, Transformers, 24 held-out items with 8 samples each at temperature 1.0, 3 passes (`results/phase3_prep/sampled.csv`) | Yes, on a small sample. Mixed-reward groups: 17 of 24. recheck no-reference rung: accuracy 0.41, 2 of 4 groups mixed (Phase 1b: 0.375 and 0.50). recheck with-reference rung: 0.28, 2 of 4 mixed (Phase 1b: 0.31 and 0.42). recon: 0.66, 6 of 8 mixed (Phase 1b: 0.70 and 0.79). sudoku: 0.42, 7 of 8 mixed (Phase 1: 0.32 and 0.83 over 200 items). Samples that parse: 92%, 98% and 100%. An earlier look on this Mac (6 recheck prompts) saw 0 of 24 right on the with-reference rung; at scale that rung is where Phase 1b put it |
| Gradient checkpointing is effective through the trainer | Tiny model, GPU box | Pass: peak GPU memory 4.4 GB with it, 10.1 GB without, on the same run |
| Transformers and llama.cpp give the same greedy answers on the same items | 64 GB machine, 24 held-out items (8 per bank), BF16 in Transformers against Q8_0 in llama.cpp (`results/phase3_prep/stack_check.csv`) | Pass at this sample size. Prompts byte-identical on all 24. Accuracy 0.292 against 0.250 at 1 pass and 0.667 against 0.625 at 3 passes: one item apart, 4.2 points, each time. Same answer on 19 of 24 items at 1 pass and 22 of 24 at 3. Per bank the largest gap is one item of 8 |

## Defects found for free

Each of these would have cost paid time, or produced a wrong result without an error. The first
two are the serious ones: both are silent.

1. **Every reward would have been 0.** The first real answers were well formed, for example
   ` 139<|end_message|>`, and every one scored as unparsed. The trainer looked up the model's
   end-of-answer token by name in the place `tokenizer_config.json` puts it, and Transformers 5.26
   keeps those names somewhere else. Only the end-of-sequence token was found, with no error. So
   generation ran past the answer to the 32-token limit, the answer text kept the token, the
   integer did not parse, and a paid run would have had no signal at any step. Only the real
   model shows this: a random model never emits the token. The lookup is fixed, and the trainer
   now refuses to start if the token the chat template writes after an answer is not one it
   stops on.
2. **The pass count was silently ignored.** `from_pretrained(text_config={"loop_num_passes": N})`,
   the plan's method, does nothing: every arm would have trained at 3 passes. The count is now set
   on the config object and checked after the load.
3. `AutoModelForCausalLM` rejects this checkpoint's config class. The trainer loads the class the
   checkpoint names.
4. LoRA `all-linear` skips the routed experts, which are 3-D parameters, and wraps the unused
   vision tower instead. Targets are now a full-name pattern for attention plus PEFT
   `target_parameters` for the experts.
5. The checkpoint is 20 GB on disk but about 53 GB loaded: the experts are stored in 4 and 8 bits
   and Transformers unpacks them to BF16. Modal jobs now ask for 80 GiB of RAM instead of 64, and
   the trainer refuses a dense load that cannot fit the device before it downloads anything.
6. TRL's loss kernel fails in BF16 on the RTX 2080 (it needs CUDA compute capability 8.0). The paid
   card has it and Apple's GPU backend runs it; the GPU box must use float32.

## The real model on a Mac

`loopgrpo/packed_experts.py` leaves the experts as the checkpoint stores them, memory-mapped from
the file, and unpacks one expert on the GPU when a token is routed to it. The arithmetic and the
forward pass are the library's own. Tests hold a packed model to the library's dense load: the same
logits at 1, 3 and 5 passes and the same greedy decoding, on a tiny checkpoint written in the real
4-bit and 8-bit layout. It is for inference and for LoRA on attention; the experts cannot take
LoRA while packed.

Measured on this Mac (M1 Max, BF16, real weights, one prompt at a time):

| | |
|---|---|
| Load | 5 s, 3.6 GiB held; the 14.6 GiB of packed experts stay in the file |
| One forward pass, 776-token prompt | 36 to 49 s at 1 pass, 75 to 89 s at 3 passes, before the faster lookup below |
| Generation, 2,824-token prompt, 3 passes | 112 s for the prompt, then 5 s a token |
| Memory per prompt in the batch, 2,824 tokens, 3 passes | about 8 GiB beyond the weights |
| Greedy answers for 6 held-out items (776 to 2,824 tokens), no cache | 396 s at 1 pass, 623 s at 3 passes, 3.8 GiB held |
| One GRPO step, 8 sequences of 780 tokens, 3 passes, gradient checkpointing | 29 to 32 minutes; GPU memory peaks at 7.7 GiB in use, 9.3 GiB held |
| Unpacking one expert | 6.5 ms (was 11.8 ms before the lookup went through the embedding kernel) |

Three things had to be fixed to get there, all found by the memory watchdog stopping a run and
none of them visible on the tiny model:

- Sending one expert's bytes to Apple's GPU as a view made the backend take hold of the whole
  19.5 GB mapped file. Each expert is now copied out first.
- Apple's GPU allocator keeps every freed buffer until memory is nearly full, and the per-expert
  forward frees a different size for every expert. The pool is now trimmed when it passes 2 GiB.
- Memory grows steeply with prompt length. The model's attention is the plain kind, quadratic in
  length, with 24 heads, and the library offers no other for this model (`_supports_sdpa` and
  `_supports_flash_attn` are both false), so the paid GPU pays the same. Two 2,800-token prompts
  at once did not fit in 32 GB. Checks on a Mac run one prompt at a time.

Prompt length in tokens, by bank (64 training items each; the held-out items run to 2,824):

| Bank | Shortest | Median | Longest |
|---|---|---|---|
| recheck_v2 | 761 | 780 | 803 |
| sudoku | 1,873 | 1,908 | 1,991 |
| recon | 2,330 | 2,512 | 2,799 |

A forward pass that returns logits for every position costs a further 2.7 MiB of GPU memory per
token on the Mac (vocabulary of 200,000, in float32 for the logit cap). Generation asks for the
last position only and TRL's loss scores only the completion, so neither pays it; a plain
`model(**inputs)` on a batch does.

`model.expert_cache_gib` keeps recently unpacked experts on the GPU and pays for itself during
generation, where each token touches few experts. It does not help a long prompt, which touches
every expert in every layer.

## What this means for the paid run

- **Prompt length, not model size, will set the batch size.** One 2,800-token sequence costs
  about 8 GiB for inference alone on the Mac. The paid card has 96 GB and the dense model takes
  53. Phase 3's memory step should start at the config's micro-batch of 1 and measure upward.
- **Generation is the first thing to watch, not the loss.** TRL generates for a whole group at
  once: 8 samples of one prompt is the smallest unit, and `micro_batch` only splits the loss. For
  a recon prompt that is 8 sequences of 2,500 to 2,800 tokens, with a full attention matrix per
  layer call. An estimate, not a measurement: 10 to 25 GB on top of the 53 GB of weights at 3
  passes, more at 5. If it does not fit, the only knobs are a smaller group or shorter prompts.
- **Gradient checkpointing is required.** A sequence at 3 passes makes 50 layer calls and at 5
  passes 76; each call's attention and expert-LoRA state cannot all be held. On the tiny model it cut the trainer's peak GPU memory from 10.1 GB to 4.4 GB, so it does reach the loop layers through TRL and PEFT.
- **Expert LoRA has a fixed cost per layer call.** PEFT rebuilds the full weight plus update for
  all experts once per call. Measured on the RTX 2080 at real width with 64 experts: 26 ms more
  on the forward pass and 17 ms on the backward, 0.84 GB, the same at 512 and 2,048 tokens. At
  128 experts expect about double. It is paid per call, so larger micro-batches dilute it.
- The trainer prints and records which experts implementation the model uses. The fast one
  (`grouped_mm`) is the default; the fallback (`eager`) is 8 times slower with expert LoRA at 32
  experts and worse beyond.
- Cost, at prices of 2026-12-06: $4.22 an hour for the GPU with 4 cores and 80 GiB of RAM. The
  Phase 3 cap of 4 GPU-hours is $16.88.

## Next, still free: the 64 GB machine

The Phase 1 sweep at 2 and 4 passes finished there at 18:15 on 2026-12-06 (branch
`results-64gb`, `results/phase1_p24/sweep_summary.csv`). Three jobs follow it. The first
finished at 20:34 and the second at 22:22. A Phase 6a pilot (free, llama.cpp) ran before the third, which finished at 02:36 on 2026-12-07.

1. `stack_check`: the real model in Transformers and llama.cpp (Q8_0) answer the same 24 held-out
   items at temperature 0, at 1 and 3 passes. Output: `results/phase3_prep/stack_check.csv`, with
   accuracy on each stack, the share of identical answers and whether the prompts were byte for
   byte the same. This is Gate 3's fidelity check on a small sample, without the GPU.
   **Done: the stacks agree** (table above). The loop flag passes there too: logits differ by
   up to 8.8 between 1 and 3 passes and by 3.0 between 3 and 5, all finite. Transformers held
   15.4 GiB with an 8 GiB cache of unpacked experts and took 146 s an item at 1 pass and 135 s
   at 3; llama.cpp took 3.5 s and 7 s. Evaluation that can use llama.cpp should stay there.
2. `sampled_check`: 8 samples at temperature 1.0 for each of 24 held-out items at 3 passes, in
   Transformers. Output: `results/phase3_prep/sampled.csv`, accuracy and the share of groups
   with mixed reward per rung, in the columns of `results/phase1b/sweep_summary.csv`. Gate 3
   asks for at least 30% of groups with signal at every step and Phase 4's budget assumes
   Phase 1b's rates; the greedy comparison above cannot confirm them.
   **Done at 22:22: the rates hold** (table above), 17 of 24 groups mixed. With 4 to 8 groups a
   rung the intervals are wide: this rules out a broken sampling path, not a shift of 10
   points. A group of 8 took 270 s on average (about 120 s at 780 prompt tokens, 430 s at 2,650), so
   Transformers on a Mac stays a checking tool, not a training one.
3. `real_grpo_mps`: two GRPO steps on the real weights with LoRA on attention only and groups of
   2 instead of 8, which is what fits. Beyond the steps already run on this Mac it adds the long
   prompts (sudoku and recon, up to 2,800 tokens) in generation and in the loss, and a second
   look at whether real groups carry mixed reward. With groups of 2 there is roughly a one in
   three chance that none of its four groups is mixed; the trainer now keeps every sampled row
   under `runs/` (`train_samples.jsonl`, not committed), so such a step can be told from a
   scoring fault. Its memory need is an estimate; the watchdog stops it if the estimate is
   wrong, and then that question waits for the paid GPU.
   **Done: the steps run, and none of the four groups was mixed.** Memory held on the long
   prompts and each step took 13 minutes. The group summaries show answers that parse (7 of 8) and
   grade (4 of 8 right), so this was the one-in-three draw, not a scoring fault. A real-reward
   update on the real weights is therefore still unseen; the coin-flip step above shows the
   update path, and `sampled_check` shows groups of 8 are mixed 71% of the time.

## Still unverified until the paid GPU

- The dense load in BF16 on CUDA, and its real memory.
- Memory and speed with LoRA rank 16 on attention and experts at 1, 3 and 5 passes.
- The 30-step run: no NaNs, reward not falling, at least 30% of groups with signal at every step.
- Whether a saved adapter with expert LoRA reloads and reproduces its answers. The command is
  the one already checked with attention LoRA on the Mac: `stack_check tf --experts dense
  --adapter runs/NAME/adapter --like runs/NAME/heldout_samples/stepN.jsonl`. It is also Gate 3's
  zero-update check, on the adapter of a `--zero-reward` run.
- On Modal itself: the image build, the driver against the CUDA 13 build of torch, and the
  weights cache on a volume.

## CoT observability (Phases 5 and 6)

The plan exists: Phase 5 (CoT length, in the eng plan) and Phase 6 (monitorability, draft PR #1,
`docs/phase6-cot-monitorability.md`). Checked against what the paid runs must leave behind:

- Phases 5 and 6c need the Phase 4 adapters. The trainer saves one per run under
  `runs/<name>/adapter`, which stays on the Modal runs volume. Nothing else from Phases 3 and 4 is
  needed: the CoT rollouts are generated in Phase 5.
- An adapter with LoRA on the experts is not expected to load in llama.cpp (untested). Phase 5 and 6c should therefore plan to
  score in Transformers on the GPU, not on the 64 GB machine. Their cost estimates should assume
  that.
- Phase 6's sanity check "log-probs of a fixed answer from llama.cpp match Transformers" was
  untestable without a GPU. It now has a free route: the packed model scores the same items on a
  Mac.
- Step 6a (metric harness and base-model baseline on llama.cpp) needs nothing from Phases 3 to 5
  and costs nothing. Starting it before the Modal spend would mean the monitorability metrics
  exist before the first adapter does.

## Decisions

Griffin decided the last three on 2026-12-06. The first is still open.

| Decision | Status |
|---|---|
| Start Phase 3 on Modal | `stack_check` is back and the stacks agree. `sampled_check` is back too: sampled groups carry mixed reward in Transformers as often as Phase 1b found (17 of 24). Both free checks this decision waited on have passed. Recommendation: go. Open: nothing paid starts without Griffin's go. |
| Gate 2's open item, config parity | Decided: close it on the tiny looped model. No earlier run was strict (each changed precision, targets or group size), so `p4_parity_tiny` ran `configs/phase4_draft.yaml` for 2 steps with only model id, revision and device changed. Gate 2 now reads PASS (`results/phase2.md`). The run shows the file runs as written, not that it learns: a random model earns no reward. |
| Pull Phase 6a forward | Decided: yes. The harness is on branch `phase6a` (pull request 6) and a pilot is queued on the 64 GB machine. |
| Equal weight per bank in the training mix | Decided: yes, as in `configs/phase4_draft.yaml`. |
