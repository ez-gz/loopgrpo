# Phase 3: GPU smoke test on Modal (Gate 3 report)

**Stopped here for Griffin's go. Phase 4 has not been started and is not approved.**

**Gate 3 does not pass as written: three lines hold, one misses on a single step, and the Phase 4
cost does not fit its budget.** The model loads, trains and evaluates correctly at 1, 3 and 5
passes, and 30 steps of GRPO at 3 passes moved held-out accuracy from 55.6% to 72.2%. Phase 4 as
planned (6 runs of 300 steps) would take about 105 to 120 GPU-hours against a cap of 50. The
decision needed is the step count and the number of seeds; my recommendation is at the end.

**Spend: 2.903 of the 4 GPU-hours, $12.25, in 19 jobs** (`results/phase3/jobs.csv`, from Modal's
ledger). Phase 3 ran on Modal, one RTX PRO 6000 (96 GB) at $4.22 an hour, not on RunPod at $1.69 to
$2.69 as the plan priced it. Four jobs failed: three ran out of memory while I looked for the
largest batch that fits, and the first probe stopped after 70 seconds for a cause I did not record.

## Gate 3, line by line

| Gate line | Result | Evidence |
|---|---|---|
| Loads, and the loop flag passes, at 1, 3 and 5 passes in BF16 | **Holds** | Dense BF16 load in 41 s, 61.5 / 63.1 / 64.2 GiB held. The same prompt's next-token logits differ by 8.0 (1 against 3 passes) and 3.0 (3 against 5), all finite |
| Temperature-0 accuracy within 5 points of `bank_passes.csv` at 1 and 3 passes | **Holds on a substitute, thin** | Against llama.cpp on the 24 held-out items both stacks answered: 29.2% against 25.0% at 1 pass, 58.3% against 62.5% at 3 passes. Each gap is one item. Not the 100 sealed items per bank the line asks for (deviation 1) |
| 30-step run: no NaNs | **Holds** | Every weight finite; largest weight change 3.0e-4 |
| 30-step run: reward does not fall | **Holds** | Held-out greedy accuracy 55.6% to 72.2% on 144 items: 25 items went from wrong to right and 1 from right to wrong. Sampled training accuracy 47%, 52%, 61% over steps 1 to 10, 11 to 20, 21 to 30 |
| 30-step run: at least 30% of groups carry signal at every step | **Misses on 1 step of 30** | 29 steps had 50% or more (mean 67.5%). Step 26 had 12.5%: 7 of its 8 groups were answered correctly by all 8 samples |
| A freshly initialised adapter reproduces the base model's temperature-0 answers exactly | **Holds, on the Transformers path** | Decoding with a fresh adapter is bit-identical to the adapter switched off (384 expert-block calls equal, KL 0). The saved adapter reloaded gives the run's final answers on 144 of 144 items. Not merged and served through SGLang (deviation 2) |
| The Phase 4 cost estimate fits the budget | **Does not hold** | About 105 to 120 GPU-hours as planned against 50 |

The step that missed the signal line was a step the policy had nearly solved, not one where it
had collapsed: its sampled accuracy was 97%. It does say something about longer runs. The share of
groups with signal fell from 81% to 64% to 58% across the three thirds of the run as groups the
policy gets entirely right grew from 5 to 16 to 26 of 80. A 150-step run will spend a growing part
of each step on prompts that no longer teach it anything.

## What the 30 steps did

Run `p3_smoke`: 3 passes, seed 0, the Phase 4 draft config with `grpo.micro_batch=2`, commit
`7be7ef6`. Held-out items are 48 per bank, greedy, before step 1 and after step 30
(`results/phase3/heldout.csv`, `heldout_paired.csv`).

| Bank | Right before | Right after | Wrong to right | Right to wrong |
|---|---|---|---|---|
| recon | 29 of 48 (60%) | 46 of 48 (96%) | 17 | 0 |
| recheck_v2 | 30 of 48 (63%) | 35 of 48 (73%) | 5 | 0 |
| sudoku | 21 of 48 (44%) | 23 of 48 (48%) | 3 | 1 |
| all | 80 of 144 (55.6%) | 104 of 144 (72.2%) | 25 | 1 |

The behaviour rates Phase 4 uses to reject a false gain did not move with it: answers that copy
a few-shot answer went from 40 to 36 of 144 (all of them sudoku, whose answers are single digits),
no answer was followed by thinking, and every answer parsed. The policy moved 0.18 nats per answer
token from the base model. Most of the gain is recon, which is close to its ceiling after 30
steps; recheck_v2 and sudoku moved by 5 and 2 items of 48.

One number I gave earlier was wrong. I reported training reward as 0.55 rising to 0.79 over the
"first 10" and "last 10". Those summary fields average 10 groups, which at 8 prompts a step is
little more than one step. Over 10 whole steps the figures are 47% and 61%. The summary now also
writes `train_reward_first10_steps` and `train_reward_last10_steps`.

## Memory and speed

Measured with LoRA rank 16 on attention and routed experts, BF16 base, 8 items × 8 samples a
step, gradient checkpointing on (`results/phase3/probes.csv`).

| Train passes | Seconds per step | Peak GPU memory | Groups with signal |
|---|---|---|---|
| 1 | about 80 (2-step probe) | 75.1 GiB | 62.5% |
| 3 | 165 in a 2-step probe, **205 over the 30-step run** | 78.1 GiB, 82.0 GiB over 30 steps | 75%, 67.5% over 30 steps |
| 5 | about 250 (2-step probe) | 80.0 GiB | 75% |

The 2-step probe understated the 3-pass step by a fifth, so the 1- and 5-pass figures are
probably low by as much. The cost model below carries both.

Three things had to be found and fixed to get here.

**PEFT rebuilt every expert's full weight on every call.** The experts are bare 3-D parameters,
and PEFT 0.22 handles those by building `W + scale·A·B` for all 128 experts (about 2 GiB in BF16)
each time the block runs, 48 times per forward at 3 passes. A step took about 300 seconds, and 4
completions per backward pass ran out of memory. `loopgrpo/expert_lora.py` keeps PEFT's
parameters, so adapters save and load unchanged, and applies the low-rank term to each row's own
expert instead. Logits and gradients match PEFT's path in the tests. On a single block, forward
and backward together went from 23 to 17 ms and memory from 5.1 to 2.4 GB.

**The library switches the experts' implementation while decoding.** `generate` replaces the
grouped kernel with a batched one for single-token steps on a GPU, and the two round differently
by one BF16 step. My first version followed only the grouped kernel, and a fresh adapter drifted
from the base model by a KL of 0.0008. I first blamed the grouped kernel and wrote a third
formulation; a GPU check disproved that and I removed it. The path now reads the library's choice
at every call and is bit-identical to the base model with a fresh adapter.

**The memory ceiling is the prompt length, in generation.** Prompts run from 751 to 2,662 tokens
(median 1,907), and the attention's relative-position bias builds tensors that grow with the
square of that. Generating for 2 prompts at once (16 sequences) needs one 8.7 GiB allocation and
fails; 8 sequences per round is the ceiling on this card. `configs/phase4_draft.yaml` now carries
`micro_batch: 2`. On the new path 4 completions per backward pass also fit (`p3_probe_p3_mb4act`,
2 steps): steps of 177 and 133 seconds against 187 and 146, about 7% faster, at a peak of 86.9 GiB
against 78.1. The 30-step run peaked 4 GiB above its own probe, so 4 would leave about 5 GiB on a
96 GB card over a long run; I kept 2. The micro-batch size also changes the update a little: the
probe's first step sampled exactly what the micro_batch 2 runs sampled, and its second step did not
(3 of 8 groups with signal against 5 of 8). I did not isolate the cause (the candidates are the
loss being averaged per micro-batch and BF16 arithmetic depending on batch shape, as in the reload
check below), so the 30-step result stands for micro_batch 2 only. Each step still
processes about 120,000 prompt tokens to score answers of about 4 tokens, and that is what a step
costs.

## The saved adapter, reloaded

`stack_check tf --adapter runs/p3_smoke/adapter --like .../step30.jsonl` loads the base model, puts
the saved adapter on it and answers the same 144 items (`results/phase3/reload.csv`).

| Eval batch size | Same answer as the run's last eval | KL from base | In the run |
|---|---|---|---|
| 4, as in the run | 144 of 144 | 0.18199037628 | 0.18199037628 |
| 8 | 136 of 144 | 0.146 | |

Saving and reloading is exact. The second row is a finding for Phase 4: with a different batch
size, 8 of 144 greedy answers change (net one more item right). Padding is not the cause: on the
tiny model a left-padded prompt gives bit-identical logits to the same prompt alone. It is GPU
BF16 arithmetic that depends on the shape of the batch, on items close to a tie, and I have not
isolated which kernel. Phase 4 must evaluate the base model and every adapter with one batch size
and one item order, and a difference of an item or two in 144 between evals is noise.

## Deviations from the plan

1. **Fidelity was checked on held-out items against llama.cpp, not on sealed items against
   `bank_passes.csv`.** The harness's runner needs a server and there is no Transformers path for
   the sealed banks. The 24 shared items make each gap one item, so "within 5 points" is weak
   evidence. Phase 4 compares adapters with the base model inside one stack, so it does not depend
   on this; linking Phase 4 numbers to Phase 1's does.
2. **SGLang was not tried.** The plan's step 6 says to try serving the adapter with the harness's
   SGLang recipe and to merge if that fails. The eval path built and verified here is Transformers
   with the adapter on, the same code for the base model and for adapters. It is exact, and at
   about 0.6 to 0.8 seconds per item it is fast enough for Phase 4. Whether SGLang can load this
   adapter is still unknown, and that matters in Phase 5, which needs a fast engine for long
   rollouts.
3. **Modal, not RunPod.** The GPU is the same; the hourly price is 1.6 to 2.5 times higher. The
   plan's Phase 4 budget of $85 to $135 for 50 GPU-hours is $211 at Modal's price.
4. **`micro_batch` 2 instead of 1**, from the measurements above.

## An incident on the Mac

I ran the expert-LoRA benchmark's path check on the Mac twice. Its batched branch copies one
expert's weights per routed row, tens of GiB at 2,000 tokens. The Mac went to 16.7 of 18.4 GB of
swap and a load average above 300 before the process died; it recovered on its own. The second
run was my mistake: the first had died silently and I reran it without asking why. The benchmark
now refuses a batched run over 4 GiB and limits that branch to small inputs.

## Phase 4 cost model

Training, from the measured step times (`results/phase3/cost_model.csv`). The low figure takes the
2-step probes as they are; the high one raises the 1- and 5-pass probes by the fifth that the
3-pass probe was off.

| Steps per run | p1, per run | p3, per run | p5, per run | One seed (3 runs) | Two seeds (6 runs) |
|---|---|---|---|---|---|
| 300, as planned | 6.7 to 8.3 h | 17.1 h | 20.8 to 25.9 h | 44.6 to 51.2 h | 89 to 103 h |
| 150 | 3.3 to 4.1 h | 8.5 h | 10.4 to 12.9 h | 22.3 to 25.6 h | 45 to 51 h |
| 100 | 2.2 to 2.8 h | 5.7 h | 6.9 to 8.6 h | 14.9 to 17.1 h | 30 to 34 h |

Evaluation comes on top. The held-out eval inside a run (144 items every 50 steps) takes 1 to 3
minutes, under 0.2 GPU-hours a run. The final matrix is the larger part and is an estimate: an
adapter answers an item at all five pass counts in about 3.5 seconds, so 11 banks of about 100
items, two draws, is about 2.2 GPU-hours per adapter and 1.7 for the base model. That is about 15
GPU-hours for six adapters and 8 for three. The item counts and prompt lengths of the held-out
and control banks are not fixed yet, so this could be off by half in either direction.

| Design | GPU-hours | At Modal's $4.22 | At RunPod's $1.69 to $2.69 |
|---|---|---|---|
| As planned: 300 steps, two seeds | 105 to 120 | $440 to $505 | $180 to $320 |
| 150 steps, two seeds | 60 to 67 | $255 to $285 | $100 to $180 |
| 100 steps, two seeds | 45 to 50 | $190 to $210 | $77 to $135 |
| **150 steps, one seed** | **31 to 35** | **$130 to $150** | $52 to $94 |
| The sentinel alone: p3, seed 0, 150 steps | about 9 | about $37 | $15 to $24 |

## Recommendation

**Superseded 2026-12-10.** Two reviews of the project (`docs/reviews/2026-12-10-review-1.md`,
`2026-12-10-review-2.md`) found that Phase 4 as drafted compares pass counts on tasks where the
comparison is confounded, and that this recommendation rested on a gain that came mostly from a
copy task (`recon:tier1`, 17 of the 25 items). The recommendation below is withdrawn; it is kept
as written for the record.

**Set every arm to 150 steps, run one seed first, and approve only the sentinel now.**

- The plan already makes p3 seed 0 for 150 steps the first run, and lets the step count be cut
  once for every arm. The sentinel costs about 9 GPU-hours, about $37 on Modal.
- 150 steps is enough to see an effect: 30 steps moved held-out accuracy by 17 points. Later
  steps buy less, because the share of groups with signal is already falling as recon saturates.
- One seed of all three arms with its eval matrix is 31 to 35 GPU-hours, inside the 50-hour cap.
  The second seed does not fit under it. Decide it on the first seed's result, when you know
  whether the arms separate by more than a seed could explain.
- The sentinel's first 30 steps will repeat `p3_smoke` (same seed, same item stream). I would
  rerun them, not resume, so every arm is produced the same way.

Two other levers exist and I have started neither. The 8 samples of a group share one 1,900-token
prompt, and computing it once per group instead of 8 times would cut a step severalfold with the
same gradient; it restructures the trainer and can be proven equal on the tiny model for free
before any GPU time. And the same GPU on RunPod costs 36% to 60% less per hour, at the price of
porting the Modal tooling.

Before Phase 4 spends anything, and at no cost: build the eval-set configs for the held-out,
harder and control banks and measure their prompt lengths, which fixes the eval estimate above.

## Reproduce

```
M="uvx --from modal==1.7.0 modal"
env -u WANDB_API_KEY $M run scripts/modal_app.py::job --cmd "loopgrpo.stack_check tf \
    --config configs/phase4_draft.yaml --passes 1 3 5 --limit 16 --experts dense --device cuda \
    --batch-size 4 --out runs/p3_stack"
env -u WANDB_API_KEY $M run scripts/modal_app.py::job --cmd "scripts/zero_init_check.py \
    --config configs/phase4_draft.yaml"
env -u WANDB_API_KEY LOOPGRPO_TIMEOUT_MIN=120 $M run scripts/modal_app.py::job --cmd \
    "loopgrpo.train_grpo --config configs/phase4_draft.yaml --max-steps 30 --no-track --name p3_smoke"
env -u WANDB_API_KEY $M run scripts/modal_app.py::job --cmd "loopgrpo.stack_check tf \
    --config configs/phase4_draft.yaml --passes 3 --experts dense --device cuda --batch-size 4 \
    --adapter runs/p3_smoke/adapter --like runs/p3_smoke/heldout_samples/step30.jsonl \
    --out runs/p3_reload_b4"
uvx --from modal==1.7.0 python scripts/modal_app.py pull   # small files and the spend
python scripts/phase3_summary.py                           # results/phase3/*.csv
```

The 1- and 5-pass probes add `--set model.passes=N --max-steps 2 --heldout-limit 6`. Every run
wrote a run card (`runs/<name>/runcard.json`: git SHA, model revision, pass count, seed, config).
Raw rows, the adapter and the trainer checkpoint stay on the Modal volume `loopgrpo-runs` and are
not committed.
