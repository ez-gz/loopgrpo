# GLM-5.4: what to run first, using what the small loop model taught us

Written 2026-12-13. A plan, not results: nothing here has run on GLM-5.4. The small-model findings
it builds on are in `results/interp_pilot.md`, `results/interp_probe.md`,
`results/interp_adapter.md` and `loopgrpo/interp_hint.py`.

**In short.**
- **GLM-5.4 is a loop transformer:** 28 layers of the GLM-5 base run twice, about 754B parameters
  (29 times our model). Weights are not public; eleven providers already serve it.
- **Its loop differs from ours where it matters most.** Pass 2 continues from pass 1's residual
  and reads pass 1's keys and values; there are no messages. Our message swap becomes two swaps.
- **The pass count is fixed at 2.** A 1-pass run is an ablation the model never trained on.
- **Z.ai reports the CoT effect itself:** in a matched 30B ablation, looping cut output length
  10–14%, mostly from shorter chains of thought. On nocot-bench, GLM-5.4 is 7 NCRI points above
  GLM-5.3, with knowledge flat: NCRI 81.7 [79.2, 84.1] against 74.5 [71.5, 76.8], NCKI 93.8
  [91.7, 95.8] against 92.4 [89.9, 94.4]. GLM-5 itself is 76.2. GLM-5.4 was placed after the
  15.2 release, on the same sealed rungs
  ([scores_all.csv](https://github.com/neelnanda-io/nocot-bench/blob/main/scores_all.csv),
  checked 2026-12-13).
- **Recommendations:** (1) run full NCRI, CoT-Control and MonitorBench on GLM-5.4 against GLM-5.3
  through the API now, for a few hundred dollars; (2) make the hint monitor the centrepiece of node
  time; (3) move our capture and patch code onto nnsight and rehearse it on Inkling-2-Mini over
  NDIF, so it runs unchanged on the node.

## 1. What GLM-5.4 is

| | Value | Source | Confidence |
|---|---|---|---|
| Loop | 28 layers of the GLM-5 base, 2 iterations | [Z.ai blog](https://z.ai/blog/glm-5.4), [docs](https://docs.z.ai/guides/llm/glm-5.4) | High |
| Which layers | 27–54 loop; 26 before, 24 after; 106 layer applications from 78 layers | [Raschka](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/) | Low-medium: secondary, but matches GLM-5's 78 layers ([config](https://huggingface.co/zai-org/GLM-5/blob/main/config.json)) |
| Size | "750B scale". GLM-5 base: 753.9B parameters (HF metadata); 744B total, 40B active (README). Looping adds only gate weights | [blog](https://z.ai/blog/glm-5.4), [HF API](https://huggingface.co/api/models/zai-org/GLM-5), [card](https://huggingface.co/zai-org/GLM-5) | Medium-high; no count published for 5.4 |
| Base architecture | Hidden 6,144, 64 heads, MLA (KV latent 512) with DeepSeek Sparse Attention (indexer keeps top 2,048 tokens); 256 routed experts + 1 shared, 8 per token; first 3 layers dense | [GLM-5 config](https://huggingface.co/zai-org/GLM-5/blob/main/config.json) | High for GLM-5; assumed for 5.4 |
| How passes talk | Per-token gates, separate per iteration, scale each pass's write to the residual; pass 1 writes small, pass 2 opens. Pass 2 reuses pass 1's selected sparse KV and indexer choices, plus its own sliding-window KV | [blog](https://z.ai/blog/glm-5.4) | High |
| Pass-2 window | 128 tokens | [Raschka](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/) | Low; Z.ai gives no size |
| Pass count settable | No API parameter. Adaptive compute is listed as future work | [docs](https://docs.z.ai/guides/llm/glm-5.4), [blog](https://z.ai/blog/glm-5.4) | High that serving is fixed at 2 |
| Context | 1M in, 128K out; text, image, video, file input | [docs](https://docs.z.ai/guides/llm/glm-5.4) | High |
| Thinking | `thinking.type` "only supports `enabled`" in Z.ai's API | [docs](https://docs.z.ai/guides/llm/glm-5.4) | High |
| Weights | Not public. No `zai-org/GLM-5.4` on Hugging Face on 2026-12-13; newest zai-org model is GLM-5.3 (2026-08-25). Z.ai plans to open them "after completing necessary safety hardening" | [HF API](https://huggingface.co/api/models?author=zai-org&sort=createdAt&direction=-1), [blog](https://z.ai/blog/glm-5.4) | High |
| Served by | Z.AI, Nebius, Baseten (fp8), Mistral (nvfp4), Crusoe, Modal, Inferact (vLLM), Friendli, Bedrock, Alibaba, Prime Intellect, all through OpenRouter. $1.40/M in, $4.40/M out; logprobs on several | [OpenRouter](https://openrouter.ai/api/v1/models/z-ai/glm-5.4/endpoints) | High |
| License | Not announced. GLM-5 is MIT; GLM-5.3 is permissive plus a security review for model-as-a-service firms above $10B revenue | [GLM-5.3 LICENSE](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE) | High that it is unknown |
| Released | 2026-11-23 | [blog](https://z.ai/blog/glm-5.4) | High |

The blog also says the loop was validated at 1B, 4B, 30B and 750B, and the 30B ablation used about
10% more training compute. The ablation's chart values are not in the page text. For scale,
TML-d24-varloop-research has 26.4B parameters
([HF API](https://huggingface.co/api/models/thinkingmachines/TML-d24-varloop-research)).

**Unknowns.**
- Whether released code will run 1 or 3 passes. Gates are per iteration, so a third pass has no
  trained gate.
- Exact loop layers, window size, gate shape (scalar or vector per token), and whether the MTP
  draft layer runs with the loop.
- Release date, license, weight precision, and whether vLLM, SGLang and Transformers get the loop
  code at release. An Inferact (vLLM) endpoint suggests a vLLM implementation exists; I found no
  public PR.
- "GLM-5.4 is a loop transformer" is verified from Z.ai's post. The live risk is that weights come
  late or never; section 7 covers the API-only case.

**What it costs.**
- **Forward passes** (all interp here): FP8 weights should be about 755 GB, like GLM-5.3's FP8
  checkpoint ([HF API](https://huggingface.co/api/models/zai-org/GLM-5.3)). vLLM serves GLM-5 FP8
  on one 8x H200 node ([recipe](https://github.com/vllm-project/recipes/blob/main/GLM/GLM5.md)),
  and the loop adds one sliding window of KV, so one 8x H200 node should fit. An estimate; nothing
  is published for 5.4.
- **Price:** H200 on-demand was $3.99–10.60 per GPU-hour on 2026-12-10, mean $6.47; Hyperbolic
  $3.99, Modal $4.99, Runpod $5.29
  ([ThunderCompute](https://www.thundercompute.com/blog/nvidia-h200-pricing)). A node is $32–42 an
  hour at the cheaper providers, so $1.5–2.0k for 48 hours.
- **BF16** (about 1.5 TB) needs two H200 nodes. Only worth it for gradient-based attribution.
- **Fine-tuning:** LoRA RL on a 754B MoE needs two or more nodes for days, roughly $5–20k (my
  estimate). Tinker serves GLM-5.3, not 5.4
  ([Tinker Serving](https://thinkingmachines.ai/news/tinker-serving/)). Out of scope for $5k.
- **API:** nocot-bench got no-CoT behaviour without weights via the raw completions route with an
  empty, closed thinking block
  ([scores_all.csv](https://github.com/neelnanda-io/nocot-bench/blob/main/scores_all.csv)).
- **Disk:** all 106 layer applications at one position take 1.3 MB in BF16. Saving 10 positions a
  prompt gives 26 GB for 2,000 prompts.

## 2. Transfer map

| | TML-d24 | GLM-5.4 |
|---|---|---|
| Later passes start from | The pre-loop residual (restart) | The previous pass's output (continue) |
| Cross-pass channel | Messages only, gated into Q, K, V, MLP inputs | The residual itself (gated writes), pass-1 sparse KV, reused indexer choices |
| KV cache | One per pass | Pass 2 reads pass-1 KV globally, own KV locally |
| Pass counts | Trained 1–5; pass k of K equals the k-pass model | Trained at 2 only |

Three consequences:
- **The patch needs two channels.** Pass 2 depends on pass 1 only through the residual at loop
  entry and the pass-1 KV and indexer choices. Swapping both should be complete; check the code.
- **Pass 2 cannot look somewhere new at long range**: the indexer picks once, in pass 1. Our
  finding that the key heads matter for what they write, not where they look, is built into GLM's
  pass 2.
- **MLA caches one joint latent for K and V**, so the "V and MLP, not Q and K" splice does not
  port. Patch per-head values inside attention instead.

| Small-model result | On GLM-5.4 | What changes | Cheapest run |
|---|---|---|---|
| 1. Per-pass ridge probes find the faulty line, rising with passes | Yes | 78 layers, d = 6,144. Hooks must separate the two calls of a shared layer. Keep folds by item, shuffled labels, position baselines | Forward only; cache chosen positions; fit on CPU |
| 2. Verdict after the loop on wrong answers, weak inside | Yes | 24 post-loop layers (55–78) instead of 6 | Same cache |
| 3. Twin message swap moves the answer; null twin doesn't | As two swaps | Residual at pass-2 entry; pass-1 KV; both | Forward only, 4 runs per pair plus null |
| 4. Splice: V and MLP slots, layers 6–11 | Partly | No slots. Ask which loop layers' pass-1 KV, at which positions, carry it | Forward only |
| 5. Head swaps (L17 H1, H2, H8) | Method yes | 3,584 head calls. Screen by attribution patching (BF16 backward, likely two nodes) or random-subset ablation | Later |
| 6. Loop attention moves onto the faulty line | Partly | Pass-2 long range is fixed by the pass-1 indexer; its top-2,048 picks are a cheap readout | Log in every run |
| 7. RL adapter effect sits in loop layers | Not by training | Weight diffs: GLM-5.4 against GLM-5 and GLM-5.3, per layer | CPU and disk |
| 8. Hint test (state vs output) | Yes | Add natural tasks and CoT on | Forward plus short generations |
| 9. Depth map, NCRI by passes | 2 vs ablated 1 | Two 1-pass variants: skip pass 2, or run once with pass 2's gates (closer to GLM-5, since pass 1 writes small). 3 passes as extrapolation only | Needs a patched model file |
| 10. Phase 6 CoT metrics (masked MI, predictability, cut CoTs) | Yes | Generation-heavy | vLLM; API for the 2-pass arm |
| 11. Message gates | Analogue | Per-token, per-iteration gates; Z.ai says pass 1 writes more on harder tokens | Log in every run |

Each row is rehearsed on TML-d24 in nnsight form, then on Inkling-2-Mini over NDIF, then on GLM.

## 3. Ranked GLM agenda

### Stage 0, before the node: API comparison with GLM-5.3

Does the looped model differ from its non-looped sibling on no-CoT reasoning, CoT length,
monitorability and hint use? Run full NCRI and NCKI, CoT-Control, MonitorBench with stress tests,
and a hint set in the style of [Chen et al.](https://arxiv.org/abs/2505.05410) (is the hint used,
does the CoT say so) on both, through OpenRouter with providers pinned and the same elicitation.
- **Cost:** $100–400, my estimate (MonitorBench's 1,514 items at about 5k CoT tokens is about $35
  per model per sample, before the judge).
- **Caveats:** observational, since the two differ in post-training. Re-run GLM-5.3 with GLM-5.4's
  NCRI recipe; the published placements used different ones.
- **Why:** answers grant feedback point 7 now and sets targets for the node.

### On the node, in order

**1. Hint monitor: does the state disagree with the output?**
- *Question:* when GLM-5.4 follows a false hint, does its internal verdict still point at the
  truth, and does its CoT admit the hint?
- *Method:* port `interp_hint` to worksheets plus multiple-choice items. Train probes on no-hint
  states at each layer and pass; apply them to hinted states. With CoT on, an LLM monitor also
  reads the CoT for the hint.
- *Readout:* share of false-hint answers where the probe still points at the truth. AUROC and
  true-positive rate at 1% false positives for detecting "followed a false hint", from the probe,
  the CoT monitor, and both. At 2 passes and the 1-pass arm.
- *Compute:* about 2,000 prompts × 2 conditions; 2–4 node-hours CoT off, 4–8 CoT on.
- *Why:* "knows X, says Y", tested where a CoT monitor might miss it.

**2. Second-pass ablation on fixed weights.** With pretraining and post-training fixed, what does
pass 2 add to no-CoT reasoning, knowledge and CoT length? First check each 1-pass variant is
coherent (held-out perplexity, NCKI not collapsed). Then run NCRI and NCKI without CoT, and a
MonitorBench subset with CoT, at 2 passes and the usable variant. 4–10 node-hours. This is the only
architecture-only contrast at this scale; if both variants break, say so and fall back on GLM-5.3.

**3. Where conclusions form: probes for decision latents.** Is it readable in pass 1, pass 2 or
after the loop that a line is wrong, that an action breaks a stated rule, or that the answer
differs from what the model computed? Contrast sets with automatic labels, probes at every layer
application, and a replication of finding 2. 2–4 node-hours of collection; fitting off the node.
It shows where a deployed probe should sit, and whether the loop keeps verdicts from the output.

**4. Looping, rule adherence and monitor evasion.** Does pass 2 change how often the model breaks
a stated rule, and how often the breach shows in its CoT? Short sandboxed agentic episodes with
system rules (forbidden tool, forbidden disclosure, budget) under task pressure, plus a toy "side
task unnoticed" setting modelled on AISI's. Arms: 2 passes, the 1-pass arm, GLM-5.3 via API.
Readout: violation rate, share stated in the CoT, and catch rates for CoT, action-only and probe
monitors. 6–15 node-hours. This is the main table of the analysis paper.

**5. Cross-pass twin patching.** Does pass 2 receive the conclusion from pass 1, and through which
channel? Twin items with the fault moved; swap the residual at pass-2 entry, the pass-1 KV, and
both; null-twin control. Readout: share of the twin's answer adopted. Under 2 node-hours for 50
pairs. If pass-2 entry carries the conclusion, it is a natural place for a monitor, and a natural
target for obfuscation.

**6. Gate and indexer traces.** Free on top of 1–5. Do gates open wider on answer tokens with CoT
off, on rule breaches, on hint-following answers? Does the indexer pick hint tokens when the CoT
never mentions the hint? Candidates for cheap monitors native to the architecture.

**7. Weight-diff map.** No GPU. Per-layer norms and top singular values of GLM-5.4 − GLM-5 and
GLM-5.3 − GLM-5 (FP8 checkpoints; GLM-5 against GLM-5-FP8 gives the noise floor). Did loop
conversion concentrate change in the loop block, as our RL adapters did? About 2.3 TB of
downloads.

**8. Training on GLM: not now.** RL at matched loop counts and monitorability training would cost
more than the whole grant, and there is no released base checkpoint. Run them on the small model;
evaluate only on GLM.

### The first 48 hours

All prompts, positions, labels and scripts are built and tested beforehand (section 4). One 8x
H200 node, FP8.

- **Hours 0–3:** pull weights; load in vLLM through nnsight, or Transformers if vLLM lacks the loop.
  Compare greedy outputs on 20 prompts with the Z.AI fp8 endpoint. Confirm each loop layer fires
  twice and hooks separate the calls; check gates and KV sharing match the blog. Time prefill and
  decode; measure a noise floor across batch shapes.
- **Hours 3–8:** test both 1-pass variants on 100 held-out texts and 200 NCRI items; pick one or
  drop the arm. Start NCRI and NCKI without CoT on both arms.
- **Hours 8–16:** collect activations for the hint, worksheet and rule sets, streamed off the node.
  Overnight: CoT-on hint and MonitorBench generations.
- **Hours 16–24:** fit probes off the node; twin patching on the node.
- **Hours 24–36:** rule-adherence episodes on both arms; the GLM-5.3 arm runs on the API.
- **Hours 36–48:** fill gaps the first reports expose, write run cards, tear down.
- **Stop rule:** if the 1-pass arm is incoherent at hour 8, its hours go to experiments 1 and 3.

## 4. Rehearsal on the small model

On the 32 GB Mac, one heavy job at a time.

1. **Port to nnsight.** Move `interp.Recorder` and the patch code to nnsight with three backends:
   local Transformers, NDIF `remote=True`, vLLM. Pass test: activations match the current Recorder
   on 5 sheets. Handle a module that runs several times per forward.
2. **NDIF dry run on Inkling-2-Mini**, which has TML-d24's architecture with 3 fixed passes
   ([config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json)).
   nnsight's docs show it hosted on NDIF ([models](https://nnsight.net/ndif/models/)); check
   `nnsight.status()` first.
3. **Fixed-pass ablation rehearsal on Inkling-2-Mini**, which like GLM trained at one pass count.
   Run fewer passes two ways: drop later passes, or apply last-pass gates early. If it collapses,
   expect GLM's 1-pass arm to collapse. TML-d24 cannot answer this.
4. **Finish the hint test** (`results/interp_hint.md`). Add a CoT-on arm with a monitor, and
   score the disagreement metric against a position-only baseline, since the false line sits on
   line 3 or 6 only.
5. **A natural-language hint set** with no arithmetic sheets; check probe accuracy on TML-d24.
6. **A rule-adherence family that works without CoT**: a stated rule, a tempting task, automatic
   labels. Confirm TML-d24 breaks rules often enough, and that breaches are readable before the
   output.
7. **A tiny random-weight GLM-style loop** (GLM-5 config shrunk to 4 layers, gates and KV sharing
   per the blog) to unit-test the two swaps. Discard when real code ships.
8. **Pre-tokenise all GLM prompt sets** with the public GLM-5 tokenizer, storing positions and
   labels.
9. **Stage 0 harnesses** for nocot-bench, CoT-Control and MonitorBench that point at OpenRouter or a
   local vLLM endpoint.
10. **Optional, dual-use:** GRPO on TML-d24 with a penalty when the hint probe flags. Does the
    disagreement signal survive? This sets honest limits for section 5b. Share privately.

**A control set.** Thinking Machines released Inkling-2-Mini-Base on 2026-12-09
([card](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base)): the same looped
architecture before post-training, Apache-2.0, on Tinker for LoRA. With Inkling-2-Mini and
TML-d24 it holds architecture fixed while post-training varies, which is the small-scale version
of the disentangling the grant feedback asks for.

## 5. Safety applications

### (a) The analysis paper

**Question:** does looping move decision-relevant reasoning out of the CoT, and can activations
recover it?

**Evidence in three tiers:**
- *Controlled, small:* TML-d24 at 1–5 passes with pretraining fixed; RL at matched loop counts
  (substitution, unlock); monitorability training; Inkling-2-Mini-Base against Inkling-2-Mini.
- *Observational, frontier scale:* GLM-5.4 against GLM-5.3 (Stage 0).
- *Interventional, frontier scale:* second-pass ablation, probes, hint monitor.

**Measures:** NCRI and NCKI, CoT-Control, MonitorBench, rule breaches and how often the CoT states
them, hint use and verbalisation, and latent-monitor catch rates against CoT monitors.

**Report nulls with equal weight.** Prior work is mixed:
- [Wang et al.](https://arxiv.org/abs/2610.02741) find task-dependent drops under stress tests on
  Ouro (Ouro-1.4B-Thinking Logic 77.9% to 41.8% from depth 4 to 8), but no systematic gap against
  matched non-looped models.
- Our phase 6a found no sign that the deeper model leans less on its written CoT.
- [Westover and Kuhn](https://www.lesswrong.com/posts/uxsDuWWHNTpKrsF6P/looping-a-transformer-increases-no-cot-capabilities-more):
  looping raised Dory 4B's NCRI by about 18 points with little general gain, and a recurrent Dory
  obfuscated faster under CoT-monitor training.
- [Chaudhary](https://www.lesswrong.com/posts/kgny2dKg9gCj6GNCR/thinking-machines-looped-model-gains-no-cot-reasoning)
  found +9.0 points on our model from 1 to 3 loops, mostly from recheck_v2 and recon.
- [Mowatt Gok](https://www.lesswrong.com/posts/aBjTPLiXGSZnvk4oQ/looping-increases-no-cot-time-horizons-and-cot-horizons-even)
  found looping lengthens CoT time horizons more than no-CoT ones.
- [Sridharan and Deshpande](https://www.lesswrong.com/posts/ehF4kej38fkhb5cT3/a-key-position-confound-in-no-cot-bench-and-implications-for)
  report a key-position confound in nocot-bench that may flatter looped models.

### (b) Probe monitoring of served models ("safe endpoints")

**What is realistic.** A linear probe costs one dot product per token. nnsight's vLLM backend runs
it inside a tensor-parallel server
([docs](https://github.com/ndif-team/nnsight/blob/main/docs/models/vllm.md)), but hooks need eager
mode unless declared as `taps`, so measure the throughput cost. Use it as a flag that routes cases
to a stronger monitor or a human, beside CoT and action monitors. In control terms it is a cheap
monitor whose failures should correlate less with a CoT monitor's, a limit
[AISI](https://www.aisi.gov.uk/blog/how-ai-systems-are-becoming-harder-to-monitor) names.

**A probe gives evidence, not a guarantee.** Failure modes:
- *Distribution shift:* test held-out task families and phrasings; report the drop.
- *Base rates:* 1% false positives on a million requests a day is 10,000 false flags. Report
  true-positive rates at 1% and 0.1% false positives.
- *Evasion:* models learn to evade latent monitors under RL
  ([RL-Obfuscation](https://arxiv.org/abs/2506.14261)); optimised inputs bypass them
  ([Bailey et al.](https://arxiv.org/abs/2412.09565)). Never train against the deployed probe.
- *Pass count and precision:* re-validate if adaptive compute arrives, and at each served
  precision (fp8, nvfp4).
- *Open weights:* the probe binds only the operator who runs it. It is a deployment control, not a
  property of the model.

**Honest evaluation:** fix task families and metrics in advance, hold some out, compare against CoT,
action-only and combined monitors, red-team (on the small model, with RL against the probe), and
report what evasion costs. Prior art: [Goldowsky-Dill et al.](https://arxiv.org/abs/2502.03407).

## 6. For the grant application

A paragraph to adapt:

> CoT monitoring is one of the few control measures that works against sabotage and scheming, but
> only while dangerous reasoning needs the CoT. Looped transformers now ship at frontier scale and
> shrink that margin: Z.ai's GLM-5.4 runs 28 of its 78 layers twice, Z.ai reports looping cut CoT
> length in a matched 30B ablation, and on nocot-bench GLM-5.4 scores 81.7 NCRI against 74.5 for
> GLM-5.3, from the same base lineage, with no knowledge gain (NCKI 93.8 against 92.4). We separate
> the causes. On a small looped model with pretraining held fixed, we vary loop count and RL
> independently (substitution: does RL at 1 loop close the 1-to-3-loop gap? unlock: can RL teach
> use of loops 4–5?), with monitorability training as a headline arm. Interpretability on that
> model shows the cross-pass state carries the conclusion (on 6-line recheck_v2 worksheets without
> CoT, greedy accuracy goes from 5/128 at 1 pass to 68/128 at 3, and swapping cross-pass messages
> moves the answer), and linear probes read verdicts the output ignores. We then test this at
> frontier scale: standard evals (full NCRI, CoT-Control, MonitorBench) on GLM-5.4 against its
> non-looped sibling now, and second-pass ablation and probe monitors once weights are released.

**Budget and scope.** API evals ($100–400) fit inside the grant. One 48-hour node block is about
$1.5–2.0k, a large share of $5k for a model whose weights are not out. I recommend listing it as a
follow-on, or as a capped stretch item only if weights ship during the grant. No GLM training. On
backfire: the GLM work is evaluation and interpretability; the parts to share privately are the
small-model unlock and probe-evasion recipes.

## 7. Risks, open questions, decisions

**Risks**
- *Weights late, never, or restrictively licensed.* Fallback: Stage 0, logprob studies through the
  API (hint following read from answer-token logprobs with thinking off), and GLM-5.3's open weights
  for tooling.
- *The 1-pass arm is incoherent.* We lose the architecture-only contrast and rely on GLM-5.3.
- *Loop code lags in open-source serving.* Z.ai fused custom kernels; budget the first hours.
- *Numerics.* FP8 and MoE routing flip close calls; on our model BF16 batch shape flipped 4 of 54
  greedy cases. Measure the noise floor first.
- *Probe overfitting* at d = 6,144 with 1–2k items. Keep strong ridge, folds by item, shuffled
  labels, position baselines.
- *Dual use* of hint-evasion and unlock recipes.

**Open questions**
- Does pass 2 form conclusions, or mostly polish pass 1's?
- Are gates and indexer picks usable as monitors?
- Probe recipes transfer across models; trained probes do not. How much of the recipe survives the
  change of scale?

**Decisions for the owner**
1. Stage 0 API spend ($100–400). Paid API, so your call.
2. How GLM enters the grant. My recommendation: API evals in scope; node work as a follow-on.
3. Node provider: Modal at $4.99 per GPU-hour (our existing setup) or the cheapest at $3.99.
4. Whether to run probe-evasion training on the small model, and share it privately.
5. Whether to ask NDIF if they plan to host GLM-5.4. If they do, most of section 3 becomes free.

## Other sources

- nocot-bench, NCRI 15.2 sealed 2026-09-09: https://github.com/neelnanda-io/nocot-bench
- AISI, Evidence & Trends in AI Monitorability (2026-12-02):
  https://www.aisi.gov.uk/research/evidence-trends-in-ai-monitorability (abstract and blog read,
  not the PDF)
- CoT-Control: https://arxiv.org/abs/2603.05706
- MonitorBench: https://arxiv.org/abs/2603.28590
- NDIF, which lists Llama 3.1 and DeepSeek-R1 models: https://ndif.us/get-started/
- TransformerLens 3.0:
  https://transformerlensorg.github.io/TransformerLens/content/news/release-3.0.html. Its bridge
  does not yet support multi-device loading, and I found no GLM-5 adapter: a poor fit here.
