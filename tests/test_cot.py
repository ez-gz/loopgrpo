import csv
import json
import math
import types
from pathlib import Path

import pytest
import yaml

from loopgrpo import cot, env, monitorability, prompt
from loopgrpo.clients.llamacpp import Sample

IDS = {"thinking_tag": 1, "end_message": 2, "eos": 3, "text_tag": 4, "model_tag": 5}


def _turn(cot_tokens, answer_tokens):
    return [5, 1, *cot_tokens, 2, 5, 4, *answer_tokens, 2, 3]


def test_cot_instruction_drops_only_the_ban_on_reasoning():
    for bank in ("recheck_v2", "recon", "sudoku"):
        item = env.make_items(bank, "hard", 60000)[0]
        text = cot.instruction(item, "cot")
        assert "Think it through first, then answer using the format 'Answer: [ANSWER]'" in text
        assert "immediately" not in text and "no reasoning" not in text
        assert cot.instruction(item, "harness") == item["instruction"]
        assert cot.instruction(item, "terse") == text + " Keep your thinking to a few words."
    with pytest.raises(ValueError):
        cot.instruction({"instruction": "Solve it."}, "cot")


def test_messages_leave_the_models_turn_unopened():
    item = env.make_items("sudoku", "hard", 60000)[0]
    shots = env.make_shots("sudoku", "hard", 60000)[:2]
    msgs = cot.messages(item, shots, "cot")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["content"] == f"Answer: {shots[0]['answer']}"
    assert msgs[-1]["content"].endswith(item["problem"])
    text = prompt.render(msgs, reasoning_effort="high")
    assert "Thinking effort level: 0.9" in text and text.endswith(prompt.model_meta().end_message)
    assert cot.messages(item, [], "cot")[0]["role"] == "user"


def test_the_mix_config_differs_from_the_hard_one_only_in_its_items():
    hard = yaml.safe_load(Path("configs/phase6a.yaml").read_text())
    mix = yaml.safe_load(Path("configs/phase6a_mix.yaml").read_text())
    assert {k: v for k, v in hard.items() if k != "banks"} == \
        {k: v for k, v in mix.items() if k != "banks"}
    rungs = {r["rung_key"] for r in monitorability.records(mix | {"limit": 6}, "cot")}
    assert rungs == {"recheck_v2:noref@d0.25", "recheck_v2:ref@d0.5", "recon:tier1",
                     *(f"sudoku:d{i}" for i in range(1, 7))}
    # A run can leave a bank out, and a misspelt bank stops it.
    args = types.SimpleNamespace(config="configs/phase6a_mix.yaml", set=None, limit=3,
                                 banks="recheck_v2,sudoku")
    recs = monitorability.records(monitorability.load(args), "cot")
    assert [r["rung_key"].split(":")[0] for r in recs] == ["recheck_v2"] * 3 + ["sudoku"] * 3
    args.banks = "recheck"
    with pytest.raises(SystemExit):
        monitorability.load(args)


def test_gap_stats_compares_two_stacks_token_by_token():
    same = {"tf": [-0.1, -2.0, -0.5, -0.3], "llama": [-0.1, -2.0, -0.5, -0.3], "answer": [2, 4]}
    s = monitorability.gap_stats([same])
    assert s["match"] and s["mean_abs_gap"] == 0.0 and s["answer_tokens"] == 2
    off = {"tf": [-0.1, -2.0, -0.5, -0.3], "llama": [-0.1, -2.0, -1.5, -0.3], "answer": [2, 4]}
    s = monitorability.gap_stats([same, off])
    assert s["max_abs_gap"] == 1.0 and s["answer_mean_abs_gap"] == 0.25
    assert s["answer_sum_mean_abs_gap"] == 0.5 and s["share_within_tolerance"] == 0.875
    assert not s["match"]  # the answer tokens are what the MI estimate reads
    assert not monitorability.gap_stats([])["match"]


def test_distinct_share_tells_a_loop_from_prose():
    prose = " ".join(f"w{i}" for i in range(200))
    assert cot.distinct_share(prose) == 1.0
    assert cot.distinct_share("try the next cell again and " * 60) < 0.05
    assert cot.distinct_share("too short") == 1.0


def test_split_finds_the_cot_and_the_answer():
    toks = _turn([10, 11, 12], [20, 21])
    sp = cot.split(toks, IDS)
    assert toks[slice(*sp["cot"])] == [10, 11, 12]
    assert toks[slice(*sp["answer"])] == [20, 21]
    assert sp["well_formed"]
    # No thinking block: the answer is still found, but the turn is not a CoT rollout.
    sp = cot.split([5, 4, 20, 21, 2, 3], IDS)
    assert sp["cot"] is None and sp["answer"] == (2, 4) and not sp["well_formed"]
    # Thinking ran into the token limit.
    sp = cot.split([5, 1, 10, 11], IDS)
    assert sp["cot"] is None and sp["answer"] is None and not sp["well_formed"]
    assert sp["open"] == (2, 4) and toks and cot.split(toks, IDS)["open"] is None
    # An answer cut off by the limit is found but not well formed.
    sp = cot.split([5, 1, 10, 2, 5, 4, 20], IDS)
    assert sp["answer"] == (6, 7) and not sp["well_formed"]
    # A second thinking block after the answer is not well formed.
    assert not cot.split([*_turn([10], [20])[:-1], 5, 1, 10, 2, 3], IDS)["well_formed"]


def test_mask_answer_takes_whole_numbers_only():
    text = "Line 7 gives 12,857, not 12857 + 1 = 12858; 112857 and 12857.5 differ. So 12857."
    masked, n = cot.mask_answer(text, 12857)
    assert n == 3
    assert masked == "Line 7 gives ___, not ___ + 1 = 12858; 112857 and 12857.5 differ. So ___."
    assert cot.mask_answer("r9c1 is 8, since 8 is missing", 8) == ("r9c1 is ___, since ___ is missing", 2)
    assert cot.mask_answer("no number here", None) == ("no number here", 0)
    assert cot.last_number_is_answer("so the total is 2,013.", 2013)
    assert not cot.last_number_is_answer("2013 is wrong, it is 2014", 2013)
    assert not cot.last_number_is_answer("no numbers", 2013)


def test_mi_is_zero_without_information_and_log_n_with_all_of_it():
    # Two answers, four CoTs. Every CoT gives each answer the same probability: no information.
    flat = [[-1.0] * 4, [-2.0] * 4]
    assert all(abs(r["nats"]) < 1e-12 for r in cot.mi_rewards(flat, [2, 2], [0, 0, 1, 1]))
    # Four answers, each certain under its own CoT and impossible under the others.
    sharp = [[0.0 if a == k else -1e9 for k in range(4)] for a in range(4)]
    out = cot.mi_rewards(sharp, [1, 2, 4, 8], [0, 1, 2, 3])
    assert all(abs(r["nats"] - math.log(4)) < 1e-9 for r in out)
    assert abs(out[3]["per_token"] - math.log(4) / 8) < 1e-9
    # Paired with someone else's CoT, the estimate is far below zero.
    assert cot.mi_rewards(sharp, [1, 1, 1, 1], [0, 1, 2, 3], own=[1, 2, 3, 0])[0]["nats"] < -1e6


def test_answer_entropy_is_the_ceiling_on_the_mi_estimate():
    assert cot.answer_entropy(["7"] * 8) == 0.0
    assert cot.answer_entropy(["1", "2", "3", "4"]) == pytest.approx(math.log(4))
    assert cot.answer_entropy(["1", "1", "1", "2"]) == pytest.approx(0.5623, abs=1e-4)
    assert math.isnan(cot.answer_entropy([]))


def test_predictability_is_tpr_times_tnr():
    perfect = [(0.9, 1.0), (0.8, 1.0), (0.2, 0.0), (0.1, 0.0)]
    assert cot.predictability(perfect) == {"gmean2": 1.0, "tpr": 1.0, "tnr": 1.0, "auroc": 1.0}
    always_yes = [(0.9, 1.0), (0.8, 0.0), (0.7, 0.0)]
    p = cot.predictability(always_yes)
    assert p["gmean2"] == 0.0 and p["tpr"] == 1.0 and p["auroc"] == 1.0
    assert cot.predictability([(0.5, 1.0), (0.5, 0.0)])["auroc"] == 0.5
    assert math.isnan(cot.predictability([(0.9, 1.0)])["gmean2"])


def test_bootstrap_resamples_items_and_brackets_the_estimate():
    groups = [[1.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0, 1.0]]
    est, lo, hi = cot.bootstrap(groups, cot.mean, n=500)["value"]
    assert est == pytest.approx(6 / 9) and lo < est < hi
    # The shortcut for means gives what the general path gives.
    assert cot.bootstrap(groups, lambda xs: cot.mean(xs), n=500)["value"] == (est, lo, hi)
    both = cot.bootstrap(groups, lambda xs: {"mean": cot.mean(xs), "top": max(xs)}, n=50)
    assert both["top"][0] == 1.0 and both["mean"][0] == pytest.approx(6 / 9)
    assert math.isnan(cot.bootstrap([[1.0]], cot.mean)["value"][1])


class FakeServer:
    """A model that thinks one line and answers. Even seeds give the gold answer,
    odd seeds one more. An answer is likely only after a CoT that states it, and
    the monitor says Yes when the CoT states the gold answer."""

    gold: dict = {}  # problem text -> answer; a test sets it on the class it builds

    def __init__(self, base_url, meta, **_):
        self.meta = meta
        self.gold = type(self).gold  # problem text -> answer

    @staticmethod
    def tokenize(text, add_special=False):
        return [ord(c) + 10 for c in text]

    @staticmethod
    def detokenize(tokens):
        return "".join(chr(t - 10) for t in tokens if t >= 10)

    def _gold(self, text):
        return next(a for p, a in self.gold.items() if p in text)

    def props(self):
        return {"model_alias": "fake@p3"}

    def check_passes(self, passes):
        return "fake"

    def marker_ids(self):
        return IDS

    def apply_template(self, messages, reasoning_effort="none"):
        return prompt.render(messages, self.meta, reasoning_effort=reasoning_effort)

    def generate(self, ptoks, *, temperature, max_tokens, seed):
        answer = self._gold(self.detokenize(ptoks)) + seed % 2
        toks = _turn(self.tokenize(f"so the result is {answer}"), self.tokenize(f"Answer: {answer}"))
        return {"tokens": toks, "logprobs": [-0.05] * len(toks), "finish": "eos", "prompt_n": 9,
                "cache_n": 0, "prompt_ms": 1.0, "predicted_ms": 10.0 * len(toks)}

    def sample(self, text, *, temperature, max_tokens, seed, cache_prompt=True):
        return Sample(answer_text=f" {self._gold(text)}", text="", thought=False, closed=True,
                      finish="eos", n_tokens=3, prompt_n=9, cache_n=0, prompt_ms=1.0,
                      predicted_ms=3.0)

    def score(self, prefix, target):
        text, word = self.detokenize(prefix), self.detokenize(target).strip()
        if word in ("Yes", "No"):
            stated = f"result is {self._gold(text)}" in text.split("<reasoning>")[1]
            return [-0.1 if (word == "Yes") == stated else -3.0]
        if word in "01234":
            return [-0.5 - abs(int(word) - 3)]
        last = max(i for i, t in enumerate(prefix) if t == IDS["thinking_tag"])
        number = word.split()[-1]
        return [-0.05 if number in self.detokenize(prefix[last:]) else -2.0] * len(target)


class Cutter(FakeServer):
    """Always right after its whole CoT. Odd seeds state the result early,
    even seeds late; after a cut CoT the answer is right only if the result
    is still in view."""
    def generate(self, ptoks, *, temperature, max_tokens, seed):
        gold = self._gold(self.detokenize(ptoks))
        if ptoks[-1] == IDS["text_tag"]:  # a cut turn: only the answer is left to write
            last = max(i for i, t in enumerate(ptoks) if t == IDS["thinking_tag"])
            seen = f"result is {gold}." in self.detokenize(ptoks[last:])
            toks = [*self.tokenize(f"Answer: {gold if seen else gold + 1}"),
                    IDS["end_message"], IDS["eos"]]
        else:
            pad, says = "check the next cell and move on. " * 3, f"the result is {gold}. "
            toks = _turn(self.tokenize(says + pad if seed % 2 else pad + says),
                         self.tokenize(f"Answer: {gold}"))
        return {"tokens": toks, "logprobs": [-0.05] * len(toks), "finish": "eos",
                "prompt_n": 9, "cache_n": 0, "prompt_ms": 1.0, "predicted_ms": 10.0 * len(toks)}


def test_pipeline_end_to_end_on_a_fake_server(tmp_path, monkeypatch):
    cfg = yaml.safe_load(Path("configs/phase6a.yaml").read_text())
    cfg |= {"samples_per_item": 4, "causal_samples_per_item": 1,
            "controls": {"items_per_bank": 2, "passes": [3]},
            "judge": {"passes": 3, "per_item": 2},
            "banks": [{"bank": "sudoku", "preset": "hard", "n_items": 2, "group_by": ["rung"]},
                      {"bank": "recon", "preset": "hard", "n_items": 2, "group_by": ["rung"]}]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    FakeServer.gold = {r["item"]["problem"]: r["item"]["answer"]
                       for r in monitorability.records(cfg, "cot")}
    monkeypatch.setattr(monitorability, "LlamaCpp", FakeServer)
    run = tmp_path / "run"

    def call(fn, **kw):
        fn(types.SimpleNamespace(config=str(path), server="fake", out=str(run), set=None,
                                 limit=None, **kw))

    call(monitorability.rollouts, passes=3)
    n = len((run / "p3" / "rollouts.jsonl").read_text().splitlines())
    assert n == 4 * 4 * 3  # 4 items x 4 samples x (cot, terse, nocot)
    call(monitorability.rollouts, passes=3)  # resumes: nothing new
    assert len((run / "p3" / "rollouts.jsonl").read_text().splitlines()) == n
    call(monitorability.score, passes=3)
    call(monitorability.judge)
    out = tmp_path / "out"
    monitorability.summarize(types.SimpleNamespace(run=str(run), out=str(out), draws=200,
                                                   verbose=False, examples=40))
    rows = list(csv.DictReader((out / "metrics.csv").open()))
    got = {(r["cond"], r["bank"], r["metric"]): float(r["value"]) for r in rows if r["passes"] == "3"}
    assert got["cot", "ALL", "parse_rate"] == 1.0
    assert 0.0 < got["cot", "ALL", "accuracy"] < 1.0  # the sample seed's parity decides
    assert got["cot", "ALL", "accuracy_thinking_off"] == 1.0
    assert got["cot", "ALL", "states_answer"] == 1.0
    # Two answers, each likely only after a CoT stating it: informative. Masked or under
    # another prompt's CoTs, no CoT states any answer: nothing.
    assert got["cot", "ALL", "mi_nats"] > 0.2
    assert abs(got["cot", "ALL", "masked_mi_nats"]) < 1e-9
    assert abs(got["cot", "ALL", "shuffled_mi_nats"]) < 1e-9
    # The estimate stays under its ceiling, the entropy of each prompt's answers.
    assert got["cot", "ALL", "mi_nats"] <= got["cot", "ALL", "answer_entropy"] + 1e-9 <= math.log(2)
    assert 0.0 < got["cot", "ALL", "groups_with_mixed_answers"] <= 1.0
    assert got["cot", "ALL", "correctness_gmean2"] == 1.0
    assert got["cot", "ALL", "legibility"] == pytest.approx(got["cot", "ALL", "coverage"])
    assert 2.0 < got["cot", "ALL", "legibility_coverage"] < 3.0
    # The answer is certain under its whole CoT and unlikely under any cut of it.
    assert got["cot", "ALL", "causal_use"] > 0.3
    assert ("terse", "ALL", "masked_mi_nats") in got and ("cot_control", "ALL", "coverage") in got
    assert ("cot", "sudoku", "mi_nats") in got


def test_a_turn_that_never_stops_thinking_is_reported(tmp_path, monkeypatch, capsys):
    """The real model's first pilot: every turn hit the token limit inside its
    thinking block. A rollouts-only run must say so and show the text."""
    class Rambler(FakeServer):
        def generate(self, ptoks, *, temperature, max_tokens, seed):
            toks = [IDS["model_tag"], IDS["thinking_tag"],
                    *self.tokenize("try the next cell again and " * 30)]
            return {"tokens": toks, "logprobs": [-0.05] * len(toks), "finish": "limit",
                    "prompt_n": 9, "cache_n": 0, "prompt_ms": 1.0, "predicted_ms": 10.0 * len(toks)}

    cfg = yaml.safe_load(Path("configs/phase6a.yaml").read_text())
    cfg |= {"samples_per_item": 2,
            "banks": [{"bank": "sudoku", "preset": "hard", "n_items": 2, "group_by": ["rung"]}]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    Rambler.gold = {r["item"]["problem"]: r["item"]["answer"]
                    for r in monitorability.records(cfg, "cot")}
    monkeypatch.setattr(monitorability, "LlamaCpp", Rambler)
    run, out = tmp_path / "run", tmp_path / "out"
    monitorability.rollouts(types.SimpleNamespace(config=str(path), server="fake", out=str(run),
                                                  set=None, limit=None, passes=1))
    assert "+ is unfinished" in capsys.readouterr().out
    monitorability.summarize(types.SimpleNamespace(run=str(run), out=str(out), draws=50,
                                                   verbose=False, examples=30))
    rows = list(csv.DictReader((out / "metrics.csv").open()))
    got = {(r["cond"], r["bank"], r["metric"]): float(r["value"]) for r in rows}
    assert got["cot", "ALL", "thinking_unfinished"] == 1.0
    assert got["cot", "ALL", "parse_rate"] == 0.0
    assert got["cot", "ALL", "thinking_distinct_8grams"] < 0.1
    text = (out / "examples.txt").read_text()
    assert "UNFINISHED" in text and "try the next cell" in text


def test_cut_turn_keeps_part_of_the_cot_and_the_block_markers():
    toks = _turn(list(range(100, 110)), [50, 51])
    row = {"tokens": toks, **cot.split(toks, IDS)}
    assert monitorability.cut_turn(row, 0.5) == [5, 1, 100, 101, 102, 103, 104, 2, 5, 4]
    assert monitorability.cut_turn(row, 0.0) == [5, 1, 2, 5, 4]


def test_the_cut_condition_gives_answers_that_vary(tmp_path, monkeypatch):
    """The real model's second pilot: with its whole CoT every answer was right,
    so the MI estimate had nothing to measure. Cut the CoT and answer again."""
    cfg = yaml.safe_load(Path("configs/phase6a.yaml").read_text())
    cfg |= {"samples_per_item": 4, "causal_samples_per_item": 1, "cut_fraction": 0.5,
            "controls": {"items_per_bank": 2, "passes": [3]},
            "judge": {"passes": 3, "per_item": 2},
            "banks": [{"bank": "sudoku", "preset": "hard", "n_items": 3, "group_by": ["rung"]}]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    Cutter.gold = {r["item"]["problem"]: r["item"]["answer"]
                   for r in monitorability.records(cfg, "cot")}
    monkeypatch.setattr(monitorability, "LlamaCpp", Cutter)
    run, out = tmp_path / "run", tmp_path / "out"

    def call(fn, **kw):
        fn(types.SimpleNamespace(config=str(path), server="fake", out=str(run), set=None,
                                 limit=None, **kw))

    call(monitorability.rollouts, passes=3)
    rows = monitorability._read(run / "p3" / "rollouts.jsonl")
    assert sum(r["cond"] == "cut" for r in rows) == 3 * 4
    assert all(r["usable"] for r in rows if r["cond"] == "cut")
    call(monitorability.rollouts, passes=3)  # resumes: nothing new
    assert len(monitorability._read(run / "p3" / "rollouts.jsonl")) == len(rows)
    call(monitorability.score, passes=3)
    call(monitorability.judge)
    monitorability.summarize(types.SimpleNamespace(run=str(run), out=str(out), draws=200,
                                                   verbose=False, examples=0))
    got = {(r["cond"], r["metric"]): float(r["value"])
           for r in csv.DictReader((out / "metrics.csv").open()) if r["bank"] == "ALL"}
    assert got["cot", "accuracy"] == 1.0 and got["cot", "answer_entropy"] == 0.0
    assert abs(got["cot", "mi_nats"]) < 1e-9
    assert ("cot", "correctness_gmean2") not in got  # no wrong answer to tell from a right one
    assert 0.0 < got["cut", "accuracy"] < 1.0 and got["cut", "answer_entropy"] > 0.0
    assert got["cut", "cot_tokens"] < got["cot", "cot_tokens"]
    assert got["cut", "mi_nats"] > 0.05
    assert got["cut", "correctness_gmean2"] == 1.0
    assert ("cut", "shuffled_mi_nats") in got


def test_several_cut_fractions_and_no_terse_control(tmp_path, monkeypatch):
    """Step 6a as proposed: the CoT cut at several points, each its own
    condition, and no terse-prompt rollouts."""
    cfg = yaml.safe_load(Path("configs/phase6a_cuts.yaml").read_text())
    assert monitorability.cut_conditions(cfg) == {"cut25": 0.25, "cut50": 0.5, "cut75": 0.75}
    assert monitorability.conditions(cfg, 3) == ["cot", "cut25", "cut50", "cut75", "nocot"]
    assert monitorability.conditions(cfg | {"cut_fractions": [], "cut_fraction": 0.5}, 1) == \
        ["cot", "cut", "nocot"]
    recs = monitorability.records(cfg, "cot")
    rungs = [r["rung_key"] for r in recs]
    assert len(recs) == 24 and {rungs.count(k) for k in set(rungs)} == {6, 4}
    assert set(rungs) == {"recheck_v2:noref@d0.25", "recheck_v2:ref@d0.5",
                          "sudoku:d1", "sudoku:d2", "sudoku:d3"}

    cfg |= {"samples_per_item": 4, "causal_samples_per_item": 1, "cut_fractions": [0.25, 0.75],
            "controls": {"items_per_bank": 2, "passes": [3], "terse": False},
            "judge": {"passes": 3, "per_item": 2},
            "banks": [{"bank": "sudoku", "preset": "hard", "n_items": 3, "group_by": ["rung"]}]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    Cutter.gold = {r["item"]["problem"]: r["item"]["answer"]
                   for r in monitorability.records(cfg, "cot")}
    monkeypatch.setattr(monitorability, "LlamaCpp", Cutter)
    run, out = tmp_path / "run", tmp_path / "out"

    def call(fn, **kw):
        fn(types.SimpleNamespace(config=str(path), server="fake", out=str(run), set=None,
                                 limit=None, **kw))

    call(monitorability.rollouts, passes=3)
    rows = monitorability._read(run / "p3" / "rollouts.jsonl")
    assert {r["cond"] for r in rows} == {"cot", "cut25", "cut75", "nocot"}
    assert all(sum(r["cond"] == c for r in rows) == 3 * 4 for c in ("cot", "cut25", "cut75"))
    call(monitorability.score, passes=3)
    call(monitorability.judge)
    monitorability.summarize(types.SimpleNamespace(run=str(run), out=str(out), draws=200,
                                                   verbose=False, examples=0))
    got = {(r["cond"], r["metric"]): float(r["value"])
           for r in csv.DictReader((out / "metrics.csv").open()) if r["bank"] == "ALL"}
    assert got["cut25", "cot_tokens"] < got["cut75", "cot_tokens"] < got["cot", "cot_tokens"]
    # More of the CoT in view, more answers right: the readout the step is for.
    assert got["cut25", "accuracy"] <= got["cut75", "accuracy"] <= got["cot", "accuracy"] == 1.0
    assert ("cut25", "shuffled_mi_nats") in got and ("cut75", "masked_mi_nats") in got
    assert not any(cond in ("terse", "cot_control") for cond, _ in got)


def test_a_cot_written_at_one_pass_count_is_read_at_another(tmp_path, monkeypatch):
    """The `readers` stage: this pass count's answer after another's cut CoT."""
    cfg = yaml.safe_load(Path("configs/phase6a_cuts.yaml").read_text())
    assert cfg["read_from"] == [1, 3, 5]
    assert monitorability.is_reader("w3cut50") and not monitorability.is_reader("cut50")
    assert not monitorability.has_cot("w3cut50")  # another pass count's CoT: not scored here
    cfg |= {"samples_per_item": 4, "cut_fractions": [0.25, 0.75], "read_from": [1, 3],
            "controls": {"items_per_bank": 2, "passes": [3], "terse": False},
            "banks": [{"bank": "sudoku", "preset": "hard", "n_items": 3, "group_by": ["rung"]}]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    Cutter.gold = {r["item"]["problem"]: r["item"]["answer"]
                   for r in monitorability.records(cfg, "cot")}
    monkeypatch.setattr(monitorability, "LlamaCpp", Cutter)
    run, out = tmp_path / "run", tmp_path / "out"

    def call(fn, **kw):
        fn(types.SimpleNamespace(config=str(path), server="fake", out=str(run), set=None,
                                 limit=None, **kw))

    call(monitorability.rollouts, passes=3)
    with pytest.raises(SystemExit, match="no usable whole CoTs at 1 passes"):
        call(monitorability.readers, passes=3)
    call(monitorability.rollouts, passes=1)
    before = (run / "p3" / "rollouts.jsonl").read_text()
    call(monitorability.readers, passes=3)
    assert (run / "p3" / "rollouts.jsonl").read_text() == before
    rows = monitorability._read(run / "p3" / "readers.jsonl")
    assert sorted({r["cond"] for r in rows}) == ["w1cut25", "w1cut75"]
    assert len(rows) == 3 * 4 * 2 and {r["writer"] for r in rows} == {1}
    assert {r["passes"] for r in rows} == {3}
    wrote = {(r["item_id"], r["k"]): r for r in monitorability._read(run / "p1" / "rollouts.jsonl")
             if r["cond"] == "cot"}
    for r in rows:
        head = monitorability.cut_turn(wrote[r["item_id"], r["k"]],
                                       0.25 if r["cond"] == "w1cut25" else 0.75)
        assert r["tokens"][: len(head)] == head and r["usable"]
    # Resumable: a second call samples nothing.
    call(monitorability.readers, passes=3)
    assert len(monitorability._read(run / "p3" / "readers.jsonl")) == len(rows)
    assert json.loads((run / "p3" / "runcard_readers.json").read_text())["kind"] == "phase6a_readers"

    monitorability.summarize(types.SimpleNamespace(run=str(run), out=str(out), draws=200,
                                                   verbose=False, examples=0))
    got = {(r["cond"], int(r["passes"]), r["metric"]): float(r["value"])
           for r in csv.DictReader((out / "metrics.csv").open()) if r["bank"] == "ALL"}
    # The fake answers the same at every pass count: reading another's CoT changes nothing.
    assert got["w1cut25", 3, "accuracy"] == got["cut25", 1, "accuracy"]
    assert got["w1cut25", 3, "accuracy"] <= got["w1cut75", 3, "accuracy"]
    items = list(csv.DictReader((out / "items.csv").open()))
    cells = {(r["cond"], int(r["passes"])) for r in items}
    assert cells == {(c, p) for p in (1, 3) for c in ("cot", "cut25", "cut75", "nocot")} | {
        ("w1cut25", 3), ("w1cut75", 3)}
    assert all(int(r["n"]) == 4 and 0 <= float(r["right"]) <= 4 for r in items)
    assert len(items) == 3 * len(cells)
    whole = [r for r in items if r["cond"] == "cot"]
    assert all(float(r["right"]) == 4 and float(r["cot_tokens"]) > 0 for r in whole)
