"""scripts/phase6a_cache_check.py against a stub server whose cache is, or is not, exact."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "phase6a_cache_check", Path(__file__).parent.parent / "scripts" / "phase6a_cache_check.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


class Stub:
    """Log-prob = -(prompt length + token) / 100. With `drift`, a request served partly
    from the cache is off by that much per cached-prefix boundary that is not the end."""

    def __init__(self, drift=0.0):
        self.drift, self.cache, self.calls = drift, [], []

    def _call(self, path, body):
        prompt, tok = body["prompt"], body["logit_bias"][0][0]
        n = 0
        if body["cache_prompt"]:
            while n < min(len(prompt), len(self.cache)) and prompt[n] == self.cache[n]:
                n += 1
            n = min(n, len(prompt) - 1)  # the last prompt token is always evaluated again
        lp = -(len(prompt) + tok) / 100
        if n and n < len(prompt) - 1:
            lp += self.drift  # the cache boundary sat inside the prompt
        self.cache = prompt + [tok]
        self.calls.append((len(prompt), body["cache_prompt"], n))
        return {"tokens": [tok], "completion_probabilities": [{"id": tok, "logprob": lp}],
                "timings": {"cache_n": n}}


CASE = {"ctx": list(range(100, 140)), "ans": [7, 8, 9], "mid": 20}


def gen(case):
    return [-(len(case["ctx"]) + j + t) / 100 for j, t in enumerate(case["ans"])]


def test_an_exact_cache_shows_no_distance():
    res = cc.check(Stub(), {**CASE, "gen": gen(CASE)})
    assert res["cold_cache_n"] == 0 and res["tokens"] == 3 and res["prompt_tokens"] == 40
    for f in ("cold_minus_generation", "again_minus_cold", "redo_minus_cold", "split_minus_cold"):
        assert res[f] == pytest.approx(0)


def test_a_cache_that_drifts_shows_in_split_only():
    stub = Stub(drift=-0.7)
    g = gen(CASE)
    g[1] += 0.25  # and generation reported something else for the second token
    res = cc.check(stub, {**CASE, "gen": g})
    assert res["split_minus_cold"] == pytest.approx(-0.7)
    assert res["redo_minus_cold"] == pytest.approx(0) and res["again_minus_cold"] == pytest.approx(0)
    assert res["cold_minus_generation"] == pytest.approx(-0.25) and res["worst_token"] == 1
    # The split's first request had half the prompt cached and evaluated the rest.
    assert (40, True, 21) in stub.calls


def test_pick_takes_the_largest_gaps_and_quiet_ones(tmp_path):
    p = tmp_path / "p5"
    p.mkdir()
    rolls, plain = [], []
    for k in range(6):
        rolls.append({"cond": "cut50", "item_id": "a", "k": k, "tokens": list(range(12)),
                      "answer": [8, 10], "logprobs": [-0.5] * 12})
        plain.append(-1.0 - (3.0 if k == 4 else 0.0))  # answer k=4 is 3 nats off
    score = {"cond": "cut50", "item_id": "a", "ks": list(range(6)), "answer_of": [0] * 6,
             "n_tokens": [2], "plain": [plain]}
    whole = {"cond": "cot", "item_id": "a", "ks": [0], "answer_of": [0], "n_tokens": [2],
             "plain": [[-9.0]]}
    (p / "rollouts.jsonl").write_text("\n".join(map(json.dumps, rolls)) + "\n")
    (p / "scores.jsonl").write_text(json.dumps(score) + "\n" + json.dumps(whole) + "\n")
    got = cc.pick(tmp_path, 5, 1)
    assert [(x["picked"], x["r"]["k"] == 4, round(x["gap"], 3)) for x in got][0] == ("gap", True, -3.0)
    assert got[1]["picked"] == "none" and got[1]["gap"] == pytest.approx(0) and len(got) == 2
