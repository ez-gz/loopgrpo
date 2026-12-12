"""Phase 6b: train the chain of thought to tell more about the answer (MI post-training).

    uv run --group tinker python -m loopgrpo.train_mi --config configs/phase6b.yaml \
        --out runs/phase6/6b

On Tinker's Inkling 2 Mini (three passes, LoRA). Each step, for a few prompts:
sample a group of thinking turns; score every answer of the group under every
CoT of the group (the MI reward, `cot.mi_rewards`); score each turn's answer
under the starting policy (the chi-squared constraint); turn both into one
advantage per token (`mi_objective`); take one policy-gradient step with
Tinker's importance-sampling loss. Held-out prompts are measured the same way
every few steps, with MI also under CoTs whose answer is masked.

`cut_fraction` (0 = off) trains on cut turns instead: keep that fraction of each
sampled CoT, close the thinking block, sample a fresh answer. The base model's
whole CoT settles its answer (8 samples of a prompt give one answer), which
leaves the MI reward at its ceiling of 0; after part of a CoT the answer varies
and the reward has something to raise. The MI advantage then sits on the kept
CoT tokens only: the tokens cut away get no credit, though they set where the
cut falls.

A failed turn (`failed`) is trained on too, with `failed_penalty` (0 = off, as
in every run whose run card has no such key). Without it a CoT that never closes, a turn
with no CoT and a turn that runs on after its answer were left out of the MI
batch, so nothing pushed against them; and under the correctness reward a right
answer followed by tokens to the limit was rewarded on every one of them.

Everything up to the Tinker calls is plain Python over a client with
`generate_many`, `score_many`, `tokenize`, `detokenize` and `marker_ids`
(`clients/tinker_client.py`), so the loop is tested on a fake one.
Rows with text stay under runs/ (gitignored); `steps.jsonl` and `eval.jsonl`
hold numbers only.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

from . import cot, mi_objective as mo, monitorability as mon, prompt, runcard, sweep
from .train_grpo import apply_overrides, load_config


def make_tasks(entries: list[dict], seed_base: int, client, cfg: dict) -> list[dict]:
    """The entries' items as token prompts, thinking on."""
    out = []
    for e in entries:
        for rec in sweep.select_items(e, seed_base):
            msgs = cot.messages(rec["item"], rec["shots"][: cfg["shots"]], cfg["style"])
            text = prompt.render(msgs, client.meta, reasoning_effort=cfg["reasoning_effort"])
            if not out and client.apply_template(msgs, cfg["reasoning_effort"]) != text:
                raise SystemExit("the backend renders the prompt differently from the model's "
                                 "own template")
            out.append({"item": rec["item"], "item_id": rec["item"]["item_id"],
                        "rung": rec["rung_key"], "prompt": client.tokenize(text, add_special=True)})
    return out


def _draw(client, prompts: list[list[int]], n: int, cfg: dict, max_tokens: int) -> list[list[dict]]:
    kw = {"temperature": cfg["temperature"], "max_tokens": max_tokens}
    if hasattr(client, "generate_groups"):
        return client.generate_groups(prompts, n, **kw)
    return [client.generate_many(p, n, **kw) for p in prompts]


def cut_groups(client, whole: list[dict], cfg: dict) -> list[dict]:
    """Every usable turn of every group, cut to `cut_fraction` of its CoT and
    answered afresh. A cut turn carries the sampled log-probs of the CoT tokens
    it keeps and of its new answer; the closing markers it was given get 0."""
    ids, cuts = client.marker_ids(), []
    for gi, g in enumerate(whole):
        for r in g["rows"]:
            head = mon.cut_turn(r, cfg["cut_fraction"])
            kept = len(head) - (r["answer"][0] - r["cot"][1])
            cuts.append((gi, head, r["logprobs"][:kept] + [0.0] * (len(head) - kept)))
    drawn = _draw(client, [whole[gi]["task"]["prompt"] + head for gi, head, _ in cuts], 1, cfg,
                  cfg["cut_answer_tokens"])
    turns = [[] for _ in whole]
    for (gi, head, lps), (g,) in zip(cuts, drawn):
        turns[gi].append({**g, "tokens": head + g["tokens"], "logprobs": lps + g["logprobs"]})
    return [make_group(g["task"], ts, ids, client.detokenize, cfg["answer_max_tokens"])
            for g, ts in zip(whole, turns)]


def make_group(task: dict, turns: list[dict], ids: dict, detok, cap: int) -> dict:
    """One prompt's turns, split and graded. `rows` are the usable ones (a closed
    CoT and an answer that parses); `answers` are their distinct answers, as the
    first `cap` answer tokens; `answer_of[i]` is row i's."""
    every = [mon.rollout_row(g, task["item"], ids, detok) for g in turns]
    rows = [r for r in every if r["usable"]]
    answers, answer_of = [], []
    for r in rows:
        a = tuple(r["tokens"][slice(*r["answer"])][:cap])
        if a not in answers:
            answers.append(a)
        answer_of.append(answers.index(a))
    return {"task": task, "every": every, "rows": rows, "answers": answers,
            "answer_of": answer_of}


def failed(r: dict) -> bool:
    """A turn that is not one closed CoT, then one closed answer that parses,
    then the end of the turn."""
    return not (r["usable"] and r["well_formed"])


def _contexts(g: dict, masked: bool, tokenize) -> list[list[int]]:
    """Each usable turn up to its answer, after the prompt; `masked` writes the
    CoT with the turn's own answer blanked out."""
    out = []
    for r in g["rows"]:
        head = r["tokens"][: r["answer"][0]]
        if masked:
            a, b = r["cot"]
            head = (r["tokens"][:a] + tokenize(cot.mask_answer(r["cot_text"], r["predicted"])[0])
                    + r["tokens"][b: r["answer"][0]])
        out.append(g["task"]["prompt"] + head)
    return out


def cross_score(client, groups: list[dict], masked: bool = False) -> list[list[dict] | None]:
    """Per group, the MI estimate of each usable turn (`cot.mi_rewards`), from
    every distinct answer scored after every CoT. None for a group with fewer
    than two usable turns. All groups go to the client in one call."""
    pairs, shapes = [], []
    for g in groups:
        ctxs = _contexts(g, masked, client.tokenize) if len(g["rows"]) > 1 else []
        shapes.append((len(ctxs), len(g["answers"])))
        pairs += [(ctx, list(ans)) for ctx in ctxs for ans in g["answers"]]
    flat, out, at = mon._score_all(client, pairs), [], 0
    for g, (n_ctx, n_ans) in zip(groups, shapes):
        if not n_ctx:
            out.append(None)
            continue
        lp = [[flat[at + k * n_ans + a] for k in range(n_ctx)] for a in range(n_ans)]
        at += n_ctx * n_ans
        out.append(cot.mi_rewards(lp, [len(a) for a in g["answers"]], g["answer_of"]))
    return out


def ratios(ref, groups: list[dict], clip: float) -> tuple[list[list[float]], list[list[float]]]:
    """Per group, per usable turn, from the turn rescored under the reference
    policy: the probability of the turn's answer given its CoT under the
    sampling policy over that under the reference policy; and the mean
    log-ratio of its CoT tokens (how far the CoT policy has moved, in nats a
    token)."""
    ends = [[r["answer"][0] + len(g["answers"][g["answer_of"][i]]) for i, r in enumerate(g["rows"])]
            for g in groups]
    lp_ref = iter(ref.score_many([(g["task"]["prompt"], r["tokens"][:end])
                                  for g, es in zip(groups, ends) for r, end in zip(g["rows"], es)]))
    out, drift = [], []
    for g, es in zip(groups, ends):
        rs, ds = [], []
        for r, end in zip(g["rows"], es):
            lp, (a, b), a0 = next(lp_ref), r["cot"], r["answer"][0]
            rs.append(mo.sequence_ratio(r["logprobs"][a0:end], lp[a0:end], clip))
            ds.append(cot.mean(x - y for x, y in zip(r["logprobs"][a:b], lp[a:b])))
        out.append(rs)
        drift.append(ds)
    return out, drift


def measure(client, ref, tasks: list[dict], cfg: dict, masked: bool, score: bool = True) -> dict:
    """Sample and score a batch of prompts: the groups, their MI estimates, the
    ratios to the reference policy, and the seconds each part took. Without
    `score` the turns are sampled and graded only."""
    ids, t0 = client.marker_ids(), time.time()
    turns = _draw(client, [t["prompt"] for t in tasks], cfg["samples_per_prompt"], cfg,
                  cfg["max_tokens"])
    whole = [make_group(t, g, ids, client.detokenize, cfg["answer_max_tokens"])
             for t, g in zip(tasks, turns)]
    groups = cut_groups(client, whole, cfg) if cfg.get("cut_fraction") else whole
    t1 = time.time()
    if not score:
        return {"groups": groups, "mi": None, "masked": None, "ratios": [], "cot_drift": [],
                "whole": whole, "sample_s": t1 - t0, "score_s": 0.0}
    rs, drift = ratios(ref, groups, cfg["ratio_clip"])
    out = {"groups": groups, "mi": cross_score(client, groups),
           "masked": cross_score(client, groups, masked=True) if masked else None,
           "ratios": rs, "cot_drift": drift, "whole": whole}
    return out | {"sample_s": t1 - t0, "score_s": time.time() - t1}


def stats(m: dict) -> dict:
    """Numbers for a measured batch. Rates are over all sampled turns; MI is in
    nats per usable turn of a group that has at least two. The `whole_` numbers
    are of the turns as first sampled, which differ from the rest only when
    training is on cut turns."""
    groups = m["groups"]
    sampled = [r for g in m["whole"] for r in g["every"]]
    every = [r for g in groups for r in g["every"]]
    rows = [r for g in groups for r in g["rows"]]
    flat = [x for rs in m["ratios"] for x in rs]

    def mi_mean(per_group, key):
        xs = [x[key] for g in per_group or [] if g for x in g]
        return cot.mean(xs)

    out = {
        "whole_accuracy": cot.mean(r["reward"] for r in sampled),
        "whole_usable": cot.mean(r["usable"] for r in sampled),
        "whole_hit_limit": cot.mean(r["finish"] == "limit" for r in sampled),
        "whole_failed": cot.mean(failed(r) for r in sampled),
        "whole_cot_tokens": cot.mean(r["n_cot_tokens"] for r in sampled if r["usable"]),
        "n_turns": len(every), "usable": cot.mean(r["usable"] for r in every),
        "accuracy": cot.mean(r["reward"] for r in every),
        "hit_limit": cot.mean(r["finish"] == "limit" for r in every),
        "failed": cot.mean(failed(r) for r in every),
        "cot_tokens": cot.mean(r["n_cot_tokens"] for r in rows),
        "states_answer": cot.mean(r["mask_hits"] > 0 for r in rows),
        "answer_entropy": cot.mean(cot.answer_entropy([str(r["predicted"]) for r in g["rows"]])
                                   for g in groups if len(g["rows"]) > 1),
        "mi": mi_mean(m["mi"], "nats"), "mi_per_token": mi_mean(m["mi"], "per_token"),
        "chi2": mo.chi2(flat) if flat else float("nan"),
        "cot_drift": cot.mean(x for ds in m["cot_drift"] for x in ds),
        "sampled_tokens": sum(len(r["tokens"]) for r in sampled),
        "sample_s": m["sample_s"], "score_s": m["score_s"],
    }
    if m["masked"] is not None:
        out["masked_mi"] = mi_mean(m["masked"], "nats")
    return out


def advantages(m: dict, beta: float, alpha: float, mixed_only: bool = False,
               reward: str = "mi", failed_penalty: float = 0.0) -> list[tuple[dict, dict, list[float]]]:
    """(task, row, per-token advantages) for every usable turn of a group that
    has at least two. With `failed_penalty` every failed turn of every group is
    there too, with one advantage on all its tokens: the lowest MI advantage of
    its group, and at most minus the penalty (the MI advantages are in standard
    units, so 1.0 is one spread below the group's mean). A turn that is usable
    but failed (it ran on after its answer) still counts in the group's MI
    estimate. With `mixed_only`, a group whose turns all give the same
    answer gets no MI advantage: its true MI is 0, so the estimate is noise, and
    standardising noise trains on it (a 50-step run on such groups doubled the
    CoT length). `reward` picks the estimate: "mi", or "masked" for the one whose
    CoTs have their own answer blanked out, which a CoT cannot raise by stating
    the answer."""
    out = []
    for g, mi, rs in zip(m["groups"], m[reward], m["ratios"]):
        floor = -failed_penalty
        if mi is not None:
            spans = []
            for i, r in enumerate(g["rows"]):
                a0 = r["answer"][0]
                spans.append({"n_tokens": len(r["tokens"]), "cot": r["cot"],
                              "answer": (a0, a0 + len(g["answers"][g["answer_of"][i]]))})
            rewards = [x["per_token"] for x in mi]
            if mixed_only and len(g["answers"]) < 2:
                rewards = [0.0] * len(rewards)
            adv = mo.group_advantages(rewards, rs, spans, beta, alpha)
            out += [(g["task"], r, a) for r, a in zip(g["rows"], adv)
                    if not (failed_penalty and failed(r))]
            floor = min(floor, *mo.tail_advantages(rewards, alpha))
        if failed_penalty:
            out += [(g["task"], r, [floor] * len(r["tokens"])) for r in g["every"] if failed(r)]
    return out


def flat_advantages(m: dict, cfg: dict) -> list[tuple[dict, dict, list[float]]]:
    """(task, row, per-token advantages) for the two objectives that give a turn
    one advantage on all its tokens: `compress` (correctness minus the length
    penalty, the degraded model of step 6c) and `length` (CoT length alone, the
    control of step 6d). Every sampled turn counts, finished or not. With
    `failed_penalty`, a failed turn is not correct for `compress`, whatever its
    answer: a right answer followed by tokens to the limit earns nothing."""
    out = []
    strict = bool(cfg.get("failed_penalty"))
    for g in m["whole"]:
        rows = g["every"]
        lengths = [r["n_cot_tokens"] or r["n_open_tokens"] for r in rows]
        rewards = (mo.compression_rewards([0.0 if strict and failed(r) else r["reward"]
                                           for r in rows], lengths, cfg["length_weight"])
                   if cfg["objective"] == "compress" else [float(n) for n in lengths])
        out += [(g["task"], r, [a] * len(r["tokens"]))
                for r, a in zip(rows, mo.standardise(rewards))]
    return out


def interval(m: dict, key: str, masked: bool = False) -> tuple:
    """Mean and 95% interval over prompts for a per-turn number of a measured batch."""
    if key == "mi":
        per = [[x["nats"] for x in g] for g in (m["masked"] if masked else m["mi"]) if g]
    else:
        which, _, key = key.rpartition(":")
        per = [[float(r[key]) for r in g["every"]] for g in m[which or "groups"]]
    return cot.bootstrap(per, cot.mean)["value"]


def mi_share(m: dict, masked: bool = True) -> tuple:
    """The MI estimate as a share of answer entropy, with a 95% interval over
    prompts: the summed per-turn estimates over the summed entropies of their
    prompts' answers. Entropy is the ceiling on the estimate, so nats rise and
    fall with how much the answers vary; the share says how much of what there
    is to tell the CoTs do tell. NaN when no prompt's answers vary."""
    per = [[(x["nats"], cot.answer_entropy(g["answer_of"])) for x in mi]
           for g, mi in zip(m["groups"], m["masked" if masked else "mi"]) if mi]

    def share(rows):
        ceiling = sum(h for _, h in rows)
        return sum(x for x, _ in rows) / ceiling if ceiling > 0 else float("nan")

    return cot.bootstrap(per, share)["value"]


def _datum(types, task: dict, row: dict, adv: list[float]):
    full = task["prompt"] + row["tokens"]
    pad = [0.0] * (len(task["prompt"]) - 1)
    return types.Datum(model_input=types.ModelInput.from_ints(full[:-1]),
                       loss_fn_inputs={"target_tokens": full[1:], "logprobs": pad + row["logprobs"],
                                       "advantages": pad + adv})


def train(args) -> None:
    import tinker
    from tinker import types

    from .clients.tinker_client import FREE, Tinker

    cfg = load_config(args.config)
    apply_overrides(cfg, args.set or [])
    model = cfg["model"]
    if model != FREE and not args.allow_paid:
        raise SystemExit(f"{model} costs money: pass --allow-paid once Griffin has approved it")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = prompt.model_meta()
    svc = tinker.ServiceClient(display_name=cfg["name"])
    if cfg["objective"] not in ("mi", "compress", "length"):
        raise SystemExit(f"unknown objective {cfg['objective']!r}")
    if cfg.get("init_from"):
        # Continue from a saved adapter; it is also the reference policy.
        saved = json.loads(Path(cfg["init_from"]).read_text())
        tc = svc.create_training_client_from_state(saved["state"]).result()
        ref = Tinker(meta, model, allow_paid=args.allow_paid,
                     sampler=svc.create_sampling_client(model_path=saved["sampler"]).result())
    else:
        tc = svc.create_lora_training_client(base_model=model, rank=cfg["lora_rank"],
                                             seed=cfg["seed"]).result()
        ref = Tinker(meta, model, allow_paid=args.allow_paid)

    def policy():
        return Tinker(meta, model, sampler=tc.save_weights_and_get_sampling_client().result(),
                      allow_paid=args.allow_paid)

    train_tasks = make_tasks(cfg["train"]["tasks"], cfg["train"]["seed_base"], ref, cfg)
    seen = {t["item"]["problem"] for t in train_tasks}
    held = [t for t in make_tasks(cfg["heldout"]["tasks"], cfg["heldout"]["seed_base"], ref, cfg)
            if t["item"]["problem"] not in seen]
    random.Random(cfg["seed"]).shuffle(train_tasks)
    runcard.write(out / "runcard.json", kind="phase6b_train_mi", passes=3, seed=cfg["seed"],
                  config=cfg, server=ref.props())
    print(f"{len(train_tasks)} training prompts, {len(held)} held-out prompts, model {model}",
          flush=True)
    ctrl = mo.NuPI(beta=cfg["beta_init"])
    per_step, t_run = cfg["prompts_per_step"], time.time()

    def save(name: str, days: float, state: bool) -> dict:
        """Save the adapter on Tinker: the weights to sample from (1.4 GB) and,
        with `state`, the training state to resume from (4.1 GB). Free storage
        ends at 100 GB, and a session that reaches it is stopped."""
        ttl = int(86400 * days)
        saved = {"sampler": tc.save_weights_for_sampler(name=name, ttl_seconds=ttl).result().path}
        if state:
            saved["state"] = tc.save_state(name=name, ttl_seconds=ttl).result().path
        return saved

    def evaluate(step: int, cur) -> None:
        every = cfg["checkpoint_every"] or cfg["eval_every"]
        if cfg["checkpoint_ttl_days"] and 0 < step < cfg["max_steps"] and step % every == 0:
            with (out / "checkpoints.jsonl").open("a") as fh:
                fh.write(json.dumps({"step": step, **save(f"{cfg['name']}-s{step}",
                                                          cfg["checkpoint_ttl_days"],
                                                          state=False)}) + "\n")
        m = measure(cur, ref, held, cfg, masked=True)
        row = {"step": step, **stats(m)}
        for name, masked in (("mi_share", False), ("masked_mi_share", True)):
            row[name + "_ci"] = list(mi_share(m, masked))
            row[name] = row[name + "_ci"][0]
        for name, key, masked in (("mi", "mi", False), ("masked_mi", "mi", True),
                                  ("accuracy", "reward", False), ("usable", "usable", False),
                                  ("whole_accuracy", "whole:reward", False)):
            row[name + "_ci"] = list(interval(m, key, masked))
        with (out / "eval.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        with (out / "eval_rollouts.jsonl").open("a") as fh:
            for g in m["groups"]:
                for r in g["every"]:
                    fh.write(json.dumps({"step": step, "item_id": g["task"]["item_id"],
                                         "rung": g["task"]["rung"], "usable": r["usable"],
                                         "reward": r["reward"], "predicted": r["predicted"],
                                         "n_cot_tokens": r["n_cot_tokens"],
                                         "cot_text": r["cot_text"] or r["open_text"],
                                         "answer_text": r["answer_text"]},
                                        ensure_ascii=False) + "\n")
        print(f"eval {step}: whole accuracy {row['whole_accuracy']:.3f} (CoT "
              f"{row['whole_cot_tokens']:.0f} tokens), accuracy {row['accuracy']:.3f}, usable "
              f"{row['usable']:.2f}, "
              f"MI {row['mi']:.3f}, masked MI {row['masked_mi']:.3f} "
              f"({row['masked_mi_share']:.2f} of entropy), entropy "
              f"{row['answer_entropy']:.3f}, chi2 {row['chi2']:.4f}, drift {row['cot_drift']:.4f}, CoT "
              f"{row['cot_tokens']:.0f} tokens, {row['sample_s'] + row['score_s']:.0f} s", flush=True)

    cur = policy()
    for step in range(cfg["max_steps"]):
        if step % cfg["eval_every"] == 0:
            evaluate(step, cur)
        batch = [train_tasks[(step * per_step + j) % len(train_tasks)] for j in range(per_step)]
        mi = cfg["objective"] == "mi"
        reward = "masked" if cfg["mi_reward"] == "masked" else "mi"
        m = measure(cur, ref, batch, cfg, masked=reward == "masked", score=mi)
        row = {"step": step, **stats(m)}
        row["beta"] = ctrl.update(row["chi2"] - cfg["epsilon"]) if mi else 0.0
        data = (advantages(m, row["beta"], cfg["alpha"], cfg["mixed_only"], reward,
                           cfg.get("failed_penalty", 0.0)) if mi
                else flat_advantages(m, cfg))
        t0 = time.time()
        if data:
            fb = tc.forward_backward([_datum(types, *d) for d in data], "importance_sampling")
            opt = tc.optim_step(types.AdamParams(learning_rate=cfg["learning_rate"]))
            fb.result()
            opt.result()
            cur = policy()
        row |= {"trained_turns": len(data), "train_s": time.time() - t0,
                "elapsed_s": time.time() - t_run, "requests": ref.requests + cur.requests}
        with (out / "steps.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"step {step}: {len(data)} turns, whole accuracy {row['whole_accuracy']:.2f}, "
              f"accuracy {row['accuracy']:.2f}, MI "
              f"{row['mi']:.3f}, entropy {row['answer_entropy']:.2f}, chi2 {row['chi2']:.4f}, "
              f"drift {row['cot_drift']:.4f}, beta {row['beta']:.3f}, CoT {row['cot_tokens']:.0f} tokens, sample "
              f"{row['sample_s']:.0f} s, score {row['score_s']:.0f} s, train {row['train_s']:.0f} s",
              flush=True)
    evaluate(cfg["max_steps"], cur)
    if cfg.get("save_ttl_days"):
        saved = save(cfg["name"], cfg["save_ttl_days"], state=cfg["save_state"])
        (out / "adapter.json").write_text(json.dumps(saved) + "\n")
        print(f"adapter saved for {cfg['save_ttl_days']} days: {saved['sampler']}", flush=True)
    print(f"done in {time.time() - t_run:.0f} s", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value")
    ap.add_argument("--allow-paid", action="store_true",
                    help="allow a model id other than the free one (needs approval)")
    train(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
