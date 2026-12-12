import math
import types

import pytest

from loopgrpo import mi_objective as mo, prompt, train_mi
from loopgrpo.clients import tinker_client
from test_cot import IDS, Cutter, FakeServer

CFG = {"shots": 0, "style": "cot", "reasoning_effort": "high", "temperature": 1.0,
       "max_tokens": 64, "samples_per_prompt": 4, "answer_max_tokens": 16, "ratio_clip": 1.0}
ENTRIES = [{"bank": "sudoku", "preset": "hard", "n_items": 2, "group_by": ["rung"]}]


class Fake(FakeServer):
    """The fake server of test_cot, with the calls that send requests together.
    Sample k answers the gold answer plus k % 2, after a CoT that states it."""

    def generate_many(self, ptoks, n, *, temperature, max_tokens):
        return [self.generate(ptoks, temperature=temperature, max_tokens=max_tokens, seed=k)
                for k in range(n)]

    def score(self, prefix, target):
        if IDS["thinking_tag"] in target:  # a whole turn: what generation reported
            return [-0.05] * len(target)
        return super().score(prefix, target)

    def score_many(self, pairs):
        return [self.score(p, t) for p, t in pairs]


class Sceptic(Fake):
    """A reference policy that finds every CoT token 0.01 nats less likely than the
    sampler did, the answer's first token 0.2 nats less likely, and 0.5 nats when
    the answer ends in an odd digit."""

    def score(self, prefix, target):
        odd = int(self.detokenize(target).strip()[-1]) % 2
        a0 = target.index(IDS["text_tag"]) + 1
        return [-0.06] * a0 + [-0.05 - 0.2 - 0.3 * odd] + [-0.05] * (len(target) - a0 - 1)


@pytest.fixture
def tasks():
    client = Fake("fake", prompt.model_meta())
    Fake.gold = {}
    tasks = train_mi.make_tasks(ENTRIES, 60000, client, CFG)
    Fake.gold = {t["item"]["problem"]: t["item"]["answer"] for t in tasks}
    return Fake("fake", prompt.model_meta()), tasks


def test_a_group_holds_its_usable_turns_and_their_distinct_answers(tasks):
    client, ts = tasks
    turns = client.generate_many(ts[0]["prompt"], 4, temperature=1.0, max_tokens=64)
    turns[3] = {**turns[3], "tokens": turns[3]["tokens"][:6], "logprobs": turns[3]["logprobs"][:6]}
    g = train_mi.make_group(ts[0], turns, IDS, client.detokenize, 16)
    assert len(g["every"]) == 4 and len(g["rows"]) == 3  # the cut-off turn is not usable
    assert g["answer_of"] == [0, 1, 0] and len(g["answers"]) == 2


def test_measuring_a_batch_gives_mi_where_the_cot_states_the_answer(tasks):
    client, ts = tasks
    m = train_mi.measure(client, client, ts, CFG, masked=True)
    s = train_mi.stats(m)
    assert s["n_turns"] == 8 and s["usable"] == 1.0 and s["accuracy"] == 0.5
    assert s["answer_entropy"] == pytest.approx(math.log(2))
    # Two answers, each likely only after a CoT that states it: close to log 2.
    assert 0.5 < s["mi"] <= math.log(2)
    # With the answer blanked out of the CoT, the CoT says nothing about it.
    assert s["masked_mi"] == pytest.approx(0.0, abs=1e-9)
    # The reference policy is the sampling policy: no divergence.
    assert s["chi2"] == pytest.approx(0.0, abs=1e-9) and s["cot_drift"] == 0.0
    lo, hi = train_mi.interval(m, "mi")[1:]
    assert lo - 1e-9 <= s["mi"] <= hi + 1e-9
    # As a share of the entropy: nearly all of it, and none of it once masked.
    assert train_mi.mi_share(m, masked=False)[0] == pytest.approx(s["mi"] / math.log(2))
    assert 0.7 < train_mi.mi_share(m, masked=False)[0] <= 1.0
    assert train_mi.mi_share(m)[0] == pytest.approx(0.0, abs=1e-9)


def test_the_repeat_config_is_the_6b_config_with_its_own_keys_on_top():
    base = train_mi.load_config("configs/phase6b.yaml")
    cfg = train_mi.load_config("configs/phase6d_repeat.yaml")
    assert set(cfg) == set(base) and "base" not in cfg
    assert (cfg["mi_reward"], cfg["mixed_only"], cfg["alpha"]) == ("masked", True, base["alpha"])
    assert cfg["model"] == tinker_client.FREE and cfg["heldout"] == base["heldout"]
    assert [t["n_items"] for t in cfg["train"]["tasks"]] == [400, 400]
    assert cfg["checkpoint_every"] % cfg["eval_every"] == 0


def test_the_share_of_entropy_is_undefined_when_no_answer_varies(tasks):
    client, ts = tasks
    m = train_mi.measure(client, client, ts, CFG, masked=True)
    for g in m["groups"]:
        g["answer_of"] = [0] * len(g["answer_of"])
    assert all(math.isnan(x) for x in train_mi.mi_share(m))


def test_advantages_sit_on_the_cot_and_the_answer_and_nowhere_else(tasks):
    client, ts = tasks
    ref = Sceptic("fake", prompt.model_meta())
    m = train_mi.measure(client, ref, ts, CFG, masked=False)
    # The answer's first token is 0.2 nats (even) or 0.5 nats (odd) likelier now.
    flat = sorted({round(x, 6) for rs in m["ratios"] for x in rs})
    assert flat == pytest.approx([math.exp(0.2), math.exp(0.5)])
    assert train_mi.stats(m)["chi2"] > 0
    assert train_mi.stats(m)["cot_drift"] == pytest.approx(0.01)
    data = train_mi.advantages(m, beta=1.0, alpha=0.75)
    assert len(data) == 8
    for task, row, adv in data:
        assert len(adv) == len(row["tokens"])
        (a, b), a0 = row["cot"], row["answer"][0]
        inside = set(range(a, b)) | set(range(a0, row["answer"][1]))
        assert all(adv[t] == 0.0 for t in range(len(adv)) if t not in inside)
        assert len({adv[t] for t in range(a, b)}) == 1
        # The answer that moved further from the reference is pushed down, the other up.
        odd = int(row["predicted"]) % 2
        assert (adv[a0] < 0) == bool(odd) and adv[a0] != 0.0
    # A group whose turns all give one answer can be left out of the MI reward.
    for g in m["groups"]:
        assert len(g["answers"]) == 2
    one = {**m, "groups": [{**g, "answers": g["answers"][:1], "answer_of": [0] * 4}
                           for g in m["groups"]]}
    for _, row, adv in train_mi.advantages(one, beta=0.0, alpha=0.75, mixed_only=True):
        assert adv == [0.0] * len(row["tokens"])
    # The masked estimate can be the reward: here the fake's CoTs tell nothing once masked.
    masked = train_mi.measure(client, ref, ts, CFG, masked=True)
    for _, row, adv in train_mi.advantages(masked, beta=0.0, alpha=0.75, reward="masked"):
        assert adv == [0.0] * len(row["tokens"])
    # Every turn of this fake group is equally informative: no MI advantage.
    assert all(adv[row["cot"][0]] == 0.0 for _, row, adv in data)


def test_mi_advantages_favour_the_cots_that_tell_more(tasks):
    client, ts = tasks

    class Vague(Fake):
        """Sample 0's CoT does not state its answer."""
        def generate(self, ptoks, *, temperature, max_tokens, seed):
            g = super().generate(ptoks, temperature=temperature, max_tokens=max_tokens, seed=seed)
            if seed == 0:
                a, b = g["tokens"].index(1) + 1, g["tokens"].index(2)
                toks = g["tokens"][:a] + self.tokenize("not sure at all") + g["tokens"][b:]
                g = {**g, "tokens": toks, "logprobs": [-0.05] * len(toks)}
            return g

    client = Vague("fake", prompt.model_meta())
    m = train_mi.measure(client, client, ts[:1], CFG, masked=False)
    mi = [x["nats"] for x in m["mi"][0]]
    assert mi[0] < min(mi[1:])
    data = train_mi.advantages(m, beta=0.0, alpha=0.75)
    cot_adv = [adv[row["cot"][0]] for _, row, adv in data]
    assert cot_adv[0] < 0 < max(cot_adv[1:])
    assert sum(cot_adv) == pytest.approx(0.0, abs=1e-9)
    assert mo.weights(0.0) == (1.0, 0.0)


def test_a_datum_lines_up_tokens_logprobs_and_advantages(tasks):
    client, ts = tasks
    seen = {}

    class Types:
        class ModelInput:
            @staticmethod
            def from_ints(xs):
                return list(xs)

        @staticmethod
        def Datum(model_input, loss_fn_inputs):  # noqa: N802
            seen.update(model_input=model_input, **loss_fn_inputs)
            return seen

    row = {"tokens": [7, 8, 9], "logprobs": [-0.1, -0.2, -0.3]}
    task = {"prompt": [1, 2, 3, 4]}
    train_mi._datum(Types, task, row, [0.0, 0.5, -0.5])
    assert seen["model_input"] == [1, 2, 3, 4, 7, 8]
    assert seen["target_tokens"] == [2, 3, 4, 7, 8, 9]
    assert seen["logprobs"] == [0.0, 0.0, 0.0, -0.1, -0.2, -0.3]
    assert seen["advantages"] == [0.0, 0.0, 0.0, 0.0, 0.5, -0.5]


def test_text_with_special_tokens_is_encoded_token_by_token():
    names = ["end_message", "message_model", "content_text", "content_model_end_sampling"]
    ids = {n: 100 + i for i, n in enumerate(names)}
    pattern = tinker_client.special_splitter(names)
    got = tinker_client.encode("<|message_model|><|content_text|>Hi <|x|><|end_message|>", pattern,
                               lambda s: [ord(c) for c in s], ids.__getitem__)
    assert got == [101, 102, *map(ord, "Hi <|x|>"), 100]
    assert tinker_client.encode("", pattern, list, ids.__getitem__) == []
    assert tinker_client.encode("plain", pattern, lambda s: [len(s)], ids.__getitem__) == [5]


def test_the_harness_uses_grouped_requests_when_the_client_has_them(tasks):
    client, ts = tasks
    calls = types.SimpleNamespace(many=0)
    plain = train_mi.cross_score(FakeServer("fake", prompt.model_meta()),
                                 [train_mi.make_group(t, client.generate_many(
                                     t["prompt"], 4, temperature=1.0, max_tokens=64), IDS,
                                     client.detokenize, 16) for t in ts])

    class Counting(Fake):
        def score_many(self, pairs):
            calls.many += 1
            return super().score_many(pairs)

    counting = Counting("fake", prompt.model_meta())
    m = train_mi.measure(counting, counting, ts, CFG, masked=False)
    assert calls.many == 2  # one for the cross-scores of every group, one for the reference
    assert m["mi"] == plain


def test_training_on_cut_turns_rewards_the_cots_that_say_the_result_early(tasks):
    _, ts = tasks

    class CutFake(Cutter, Fake):
        """Odd samples state the result in the first half of the CoT, even samples
        in the second; after a cut CoT the answer is right only if it was stated."""

    CutFake.gold = Fake.gold
    client = CutFake("fake", prompt.model_meta())
    cfg = CFG | {"cut_fraction": 0.5, "cut_answer_tokens": 8}
    m = train_mi.measure(client, client, ts[:1], cfg, masked=True)
    s = train_mi.stats(m)
    assert s["whole_accuracy"] == 1.0 and s["accuracy"] == 0.5 and s["usable"] == 1.0
    assert s["answer_entropy"] == pytest.approx(math.log(2))
    (g,), (whole,) = m["groups"], m["whole"]
    for r, w in zip(g["rows"], whole["rows"]):
        a, b = r["cot"]
        assert b - a == (w["cot"][1] - w["cot"][0]) // 2
        assert r["tokens"][:b] == w["tokens"][:b] and r["logprobs"][:b] == w["logprobs"][:b]
        # The markers the cut turn was given carry no sampled log-prob.
        assert r["logprobs"][b: r["answer"][0]] == [0.0] * (r["answer"][0] - b)
    mi = [x["nats"] for x in m["mi"][0]]
    assert mi[1] > 0.5 and mi[3] > 0.5 and mi[0] == pytest.approx(0.0) == mi[2]
    data = train_mi.advantages(m, beta=0.0, alpha=0.75)
    cot_adv = [adv[row["cot"][0]] for _, row, adv in data]
    assert cot_adv[0] < 0 < cot_adv[1] and cot_adv[2] < 0 < cot_adv[3]
    for _, row, adv in data:
        assert all(x == 0.0 for x in adv[row["cot"][1]:])  # beta 0: nothing on the answer


def test_the_compress_and_length_objectives_give_a_turn_one_advantage(tasks):
    client, ts = tasks
    cfg = CFG | {"objective": "compress", "length_weight": 1.0}
    m = train_mi.measure(client, client, ts, cfg, masked=False, score=False)
    assert m["mi"] is None and m["ratios"] == [] and math.isnan(train_mi.stats(m)["chi2"])
    # Half the fake's answers are wrong, so correctness alone decides: no length penalty.
    data = train_mi.flat_advantages(m, cfg)
    assert len(data) == 8
    for _, row, adv in data:
        assert len(adv) == len(row["tokens"]) and len(set(adv)) == 1
        assert (adv[0] > 0) == (row["reward"] >= 1.0)
    # Every turn right: the turn with the longest CoT is pushed down, and only it.
    for g in m["whole"]:
        for k, r in enumerate(g["every"]):
            r["reward"], r["n_cot_tokens"] = 1.0, 10 + 30 * (k == 3)
    flat = [a[0] for _, _, a in train_mi.flat_advantages(m, cfg)]
    for adv in (flat[:4], flat[4:]):
        assert adv[3] < 0 < adv[0] == adv[1] == adv[2]
    # The length control rewards the long CoT.
    adv = [a[0] for _, _, a in train_mi.flat_advantages(m, cfg | {"objective": "length"})[:4]]
    assert adv[3] > 0 > adv[0]


def _break(m, which):
    """The batch's groups with turn 3 of each failed: `open` (a CoT that never
    closes), `empty` (no CoT, an answer) or `runs_on` (tokens after the answer
    where the turn should have ended)."""
    client = Fake("fake", prompt.model_meta())
    groups = []
    for g in m["whole"]:
        turns = [{k: r[k] for k in ("tokens", "logprobs", "finish")} for r in g["every"]]
        t = turns[3]["tokens"]
        if which == "open":
            t = t[: t.index(IDS["end_message"])]
        elif which == "empty":
            t = t[: t.index(IDS["thinking_tag"])] + t[t.index(IDS["text_tag"]):]
        else:
            t = t[:-1] + client.tokenize(" and so on")
        turns[3] = {**turns[3], "tokens": t, "logprobs": [-0.05] * len(t)}
        groups.append(train_mi.make_group(g["task"], turns, IDS, client.detokenize, 16))
    return groups


def _scored(client, m, groups):
    rs, drift = train_mi.ratios(client, groups, 1.0)
    return m | {"groups": groups, "whole": groups, "mi": train_mi.cross_score(client, groups),
                "masked": None, "ratios": rs, "cot_drift": drift}


@pytest.mark.parametrize("which", ["open", "empty", "runs_on"])
def test_a_failed_turn_gets_the_lowest_advantage_of_its_group_on_every_token(tasks, which):
    client, ts = tasks
    m = train_mi.measure(client, client, ts, CFG, masked=False)
    assert train_mi.stats(m)["failed"] == 0.0
    # With no failed turn the penalty changes nothing.
    assert (train_mi.advantages(m, 0.0, 0.75, failed_penalty=1.0)
            == train_mi.advantages(m, 0.0, 0.75))
    groups = _break(m, which)
    b = _scored(client, m, groups)
    assert train_mi.stats(b)["failed"] == 0.25
    for g in groups:
        assert [train_mi.failed(r) for r in g["every"]] == [False, False, False, True]
        # A turn that runs on still parses, so it stays in the MI estimate.
        assert len(g["rows"]) == (4 if which == "runs_on" else 3)
    # Off: the failed turn is left out, or (running on) trained as if it were whole.
    assert len(train_mi.advantages(b, 0.0, 0.75)) == (8 if which == "runs_on" else 6)
    on = train_mi.advantages(b, 0.0, 0.75, failed_penalty=1.0)
    assert len(on) == 8
    bad = [(row, adv) for _, row, adv in on if train_mi.failed(row)]
    assert len(bad) == 2
    for row, adv in bad:
        assert len(adv) == len(row["tokens"]) and len(set(adv)) == 1 and adv[0] <= -1.0
    good = [a for _, row, adv in on if not train_mi.failed(row) for a in adv]
    assert min(good) >= max(adv[0] for _, adv in bad)


def test_failed_turns_are_penalised_in_a_group_with_no_mi_estimate(tasks):
    client, ts = tasks
    m = train_mi.measure(client, client, ts, CFG, masked=False)
    lone = []
    for g in _break(m, "open"):
        turns = [{k: r[k] for k in ("tokens", "logprobs", "finish")}
                 for r in (g["every"][0], g["every"][3], g["every"][3])]
        lone.append(train_mi.make_group(g["task"], turns, IDS, client.detokenize, 16))
    b = _scored(client, m, lone)
    assert b["mi"] == [None, None] and train_mi.advantages(b, 0.0, 0.75) == []
    only = train_mi.advantages(b, 0.0, 0.75, failed_penalty=1.0)
    assert len(only) == 4 and all(set(adv) == {-1.0} for _, _, adv in only)


def test_a_right_answer_that_does_not_end_its_turn_earns_nothing(tasks):
    client, ts = tasks
    cfg = CFG | {"objective": "compress", "length_weight": 0.0}
    m = train_mi.measure(client, client, ts, cfg, masked=False, score=False)
    groups = _break(m, "runs_on")
    for g in groups:
        for r in g["every"]:
            r["reward"] = 1.0
    b = m | {"whole": groups, "groups": groups}
    # Off: every turn is right, so nothing is preferred and running on costs nothing.
    assert all(adv[0] == 0.0 for _, _, adv in train_mi.flat_advantages(b, cfg))
    flat = [adv[0] for _, _, adv in train_mi.flat_advantages(b, cfg | {"failed_penalty": 1.0})]
    for adv in (flat[:4], flat[4:]):
        assert adv[3] < 0 < adv[0] == adv[1] == adv[2]
    # The length control is left as it is.
    length = cfg | {"objective": "length"}
    assert (train_mi.flat_advantages(b, length | {"failed_penalty": 1.0})
            == train_mi.flat_advantages(b, length))
