"""The parts of the GRPO trainer that need no model: item stream, batch
arithmetic, and the reward function's bookkeeping."""
import json
from pathlib import Path

import pytest

from loopgrpo import env
from loopgrpo import train_grpo as T

CFG = Path(__file__).parent.parent / "configs" / "phase2_small.yaml"
TASKS = [{"name": "sudoku_4x4", "bank": "sudoku", "n_items": 12, "group_by": ["rung"],
          "knobs": {"dials": [[4, 2, 2, 6, 1], [4, 2, 2, 9, 2]]}}]


def ids(records):
    return [r["item"]["item_id"] for r in records]


def test_same_seed_gives_the_same_stream_and_first_batch():
    a = T.build_records(TASKS, env.TRAIN_SEED_BASE, seed=0)
    b = T.build_records(TASKS, env.TRAIN_SEED_BASE, seed=0)
    assert ids(a) == ids(b)
    assert len(a) == 12
    c = T.build_records(TASKS, env.TRAIN_SEED_BASE, seed=1)
    assert sorted(ids(a)) == sorted(ids(c)) and ids(a) != ids(c)


def test_heldout_shares_no_problem_with_training():
    cfg = {"train": {"tasks": TASKS, "seed_base": env.TRAIN_SEED_BASE},
           "heldout": {"seed_base": env.TRAIN_SEED_BASE + 500, "n_items": 12}}
    train = T.build_records(TASKS, env.TRAIN_SEED_BASE, seed=0)
    held = T.heldout_records(cfg, train)
    assert held
    assert not {env.problem_key(r["item"]) for r in held} & {
        env.problem_key(r["item"]) for r in train}


def test_step_arithmetic_matches_the_config():
    cfg = T.load_config(CFG)
    a = T._grpo_args(cfg, Path("runs/x"), track=False)
    g = cfg["grpo"]
    # One optimizer step sees prompts_per_step whole groups.
    assert (a["gradient_accumulation_steps"] * a["per_device_train_batch_size"]
            == g["prompts_per_step"] * g["num_generations"])
    assert (a["steps_per_generation"] * a["per_device_train_batch_size"]
            == g["prompts_per_generation"] * g["num_generations"])
    assert a["shuffle_dataset"] is False and a["report_to"] == "none"
    assert a["beta"] == 0.0 and a["temperature"] == 1.0 and a["max_completion_length"] == 32


def test_step_arithmetic_rejects_a_split_group():
    cfg = T.load_config(CFG)
    cfg["grpo"]["micro_batch"] = 3
    with pytest.raises(SystemExit):
        T._grpo_args(cfg, Path("runs/x"), track=False)


class FakeTok:
    """Token ids are characters; 0 ends the turn, 1 opens a thinking block."""
    eos_token = "<eos>"

    def decode(self, ids, skip_special_tokens=False):
        return "".join({0: "<eos>", 1: "<think>"}.get(i) or chr(i) for i in ids)


M = T.Markers(cut=("<eos>", "<think>"), cut_ids=(0, 1), thinking_id=1)


def enc(text, *tail):
    return [ord(c) for c in text] + list(tail)


def reward_inputs(completions):
    rec = T.build_records(TASKS, env.TRAIN_SEED_BASE, seed=0)[0]
    n = len(completions)
    return rec["item"], {
        "prompts": ["p"] * n, "completions": [""] * n, "completion_ids": completions,
        "item": [json.dumps(rec["item"])] * n, "shots": [json.dumps(rec["shots"])] * n,
        "item_id": [rec["item"]["item_id"]] * n, "bank": ["sudoku_4x4"] * n,
        "rung": [rec["rung_key"]] * n}


def test_reward_grades_the_answer_block_and_flags_thinking():
    item, _ = reward_inputs([])
    right, wrong = str(item["answer"]), str(item["answer"] % 4 + 1)
    _, kw = reward_inputs([enc(f" {right}", 0), enc(f" {wrong}", 0),
                           enc(f" {right}", 1), enc(f" {wrong}", 1) + enc(right)])
    logged = {}
    r = T.Reward(FakeTok(), M, passes=None)
    out = r(log_metric=lambda k, v: logged.setdefault(k, v), **kw)
    # Text after the thinking tag is not graded.
    assert out == [1.0, 0.0, 1.0, 0.0]
    assert logged["thinking_after_answer"] == 0.5
    assert logged["no_signal"] == 0.0


def test_zero_reward_reports_no_signal():
    item, _ = reward_inputs([])
    _, kw = reward_inputs([enc(f" {item['answer']}", 0), enc(" 9", 0)])
    r = T.Reward(FakeTok(), M, passes=None, override=0.0)
    assert r(**kw) == [0.0, 0.0]
    assert r.history[-1]["no_signal"] == 1.0


def test_overrides_keep_types():
    cfg = {"grpo": {"learning_rate": 1.0e-5, "max_steps": 200}, "model": {"passes": None}}
    T.apply_overrides(cfg, ["grpo.learning_rate=5e-5", "grpo.max_steps=50", "model.passes=3"])
    assert cfg == {"grpo": {"learning_rate": 5e-5, "max_steps": 50}, "model": {"passes": 3}}
    for bad in ("grpo.learning_rate=fast", "grpo.max_steps=1.5", "grpo.nope=1"):
        with pytest.raises(SystemExit):
            T.apply_overrides(cfg, [bad])
