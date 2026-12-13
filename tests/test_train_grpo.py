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


class NamedTok:
    """A tokenizer that names its block tokens the way the looped model's does."""
    eos_token = "<|end_sampling|>"
    all_special_tokens = ("<|end_sampling|>", "<|end_message|>", "<|thinking|>", "<|model|>")

    def __init__(self, **where):
        self.init_kwargs = where.get("init_kwargs", {})
        self.special_tokens_map = where.get("special_tokens_map", {"eos_token": self.eos_token})
        self.extra_special_tokens = where.get("extra_special_tokens", [])

    def get_vocab(self):
        return {t: i for i, t in enumerate(self.all_special_tokens)}

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        return "".join(f"<|model|>{m['content']}<|end_message|>" for m in messages)


NAMES = {"end_message": "<|end_message|>", "content_thinking": "<|thinking|>"}


@pytest.mark.parametrize("where", [
    {"special_tokens_map": {"eos_token": "<|end_sampling|>", **NAMES}},  # Transformers 5.26
    {"init_kwargs": {"model_specific_special_tokens": NAMES}},
    {"init_kwargs": {"extra_special_tokens": NAMES}},
    {"extra_special_tokens": NAMES},
])
def test_block_markers_are_found_wherever_the_tokenizer_keeps_their_names(where):
    tok = NamedTok(**where)
    m = T.find_markers(tok)
    assert m.cut == ("<|end_sampling|>", "<|end_message|>", "<|thinking|>")
    assert m.cut_ids == (0, 1, 2) and m.thinking_id == 2
    T.check_markers(tok, m, {})


def test_a_missing_end_of_answer_marker_stops_the_run():
    tok = NamedTok()  # names nowhere: only the end-of-sequence token is found
    m = T.find_markers(tok)
    assert m.cut == ("<|end_sampling|>",)
    with pytest.raises(SystemExit, match="would not parse"):
        T.check_markers(tok, m, {})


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


def test_reward_keeps_the_sampled_rows_when_given_a_file(tmp_path):
    item, _ = reward_inputs([])
    _, kw = reward_inputs([enc(f" {item['answer']}", 0), enc(" 9", 0)])
    r = T.Reward(FakeTok(), M, passes=None, dump=tmp_path / "train_samples.jsonl")
    r(**kw)
    r(**kw)
    rows = [json.loads(line) for line in (tmp_path / "train_samples.jsonl").read_text().splitlines()]
    assert [row["call"] for row in rows] == [0, 0, 1, 1]
    assert rows[0]["gold"] == item["answer"] and rows[0]["reward"] == 1.0
    assert rows[1]["reward"] == 0.0 and rows[1]["answer_text"].strip() == "9"


def test_zero_reward_reports_no_signal():
    item, _ = reward_inputs([])
    _, kw = reward_inputs([enc(f" {item['answer']}", 0), enc(" 9", 0)])
    r = T.Reward(FakeTok(), M, passes=None, override=0.0)
    assert r(**kw) == [0.0, 0.0]
    assert r.history[-1]["no_signal"] == 1.0


def test_coin_reward_depends_only_on_the_tokens_and_gives_signal():
    _, kw = reward_inputs([enc(f" {n}", 0) for n in range(16)])
    r = T.Reward(FakeTok(), M, passes=None, override="coin")
    first = r(**kw)
    assert set(first) == {0.0, 1.0} and r(**kw) == first
    assert r.history[-1]["no_signal"] == 0.0


def test_overrides_keep_types():
    cfg = {"grpo": {"learning_rate": 1.0e-5, "max_steps": 200}, "model": {"passes": None}}
    T.apply_overrides(cfg, ["grpo.learning_rate=5e-5", "grpo.max_steps=50", "model.passes=3"])
    assert cfg == {"grpo": {"learning_rate": 5e-5, "max_steps": 50}, "model": {"passes": 3}}
    for bad in ("grpo.learning_rate=fast", "grpo.max_steps=1.5", "grpo.nope=1"):
        with pytest.raises(SystemExit):
            T.apply_overrides(cfg, [bad])


def test_pass_count_is_set_on_the_looped_config_and_refused_on_a_dense_one():
    transformers = pytest.importorskip("transformers")
    looped = transformers.Inkling2LoopConfig()
    assert looped.get_text_config().loop_num_passes == 3  # the checkpoint's default
    for n in (1, 5):
        T.set_passes(looped, n)
        assert looped.text_config.loop_num_passes == n
    T.set_passes(looped, None)  # nothing asked for: left alone
    assert looped.text_config.loop_num_passes == 5
    dense = transformers.Qwen3Config() if hasattr(transformers, "Qwen3Config") else transformers.GPT2Config()
    T.set_passes(dense, None)
    with pytest.raises(SystemExit):
        T.set_passes(dense, 3)


def test_model_class_for_looped_and_dense_configs():
    transformers = pytest.importorskip("transformers")
    looped = transformers.Inkling2LoopConfig(architectures=["Inkling2LoopForConditionalGeneration"])
    assert T.model_class(looped) is transformers.Inkling2LoopForConditionalGeneration
    assert T.model_class(transformers.GPT2Config()) is transformers.AutoModelForCausalLM


def test_lora_config_carries_expert_parameters():
    pytest.importorskip("peft")
    base = {"r": 16, "alpha": 32, "dropout": 0.0, "target_modules": "all-linear"}
    assert not T.lora_config(base).target_parameters
    cfg = T.load_config(CFG.parent / "phase4_draft.yaml")["lora"]
    lora = T.lora_config(cfg)
    assert lora.target_parameters == ["experts.gate_up_proj", "experts.down_proj"]
    import re
    pattern = lora.target_modules
    assert re.fullmatch(pattern, "model.language_model.layers.7.self_attn.q_proj.linear")
    assert re.fullmatch(pattern, "model.layers.7.self_attn.q_proj.linear")  # text-only class
    assert not re.fullmatch(pattern, "model.vision_tower.layers.7.self_attn.q_proj.linear")
    assert not re.fullmatch(pattern, "model.language_model.layers.7.self_attn.sink_proj")


def test_gold_first_lp_reads_greedys_own_step_where_it_wrote_the_reference_before_it():
    import torch

    class Chars:  # a token a character
        def __call__(self, text):
            return {"input_ids": [ord(c) for c in text]}

        def decode(self, ids):
            return "".join(map(chr, ids))

    row = {"prompt": "Q? Answer:", "item": json.dumps({"answer": 42})}
    steps = tuple(torch.zeros(2, 128) for _ in range(3))
    steps[1][1, ord("4")] = 2.0  # row 1, step 1: after the lone space
    expect = float(torch.log_softmax(steps[1][1], -1)[ord("4")])
    assert T.gold_first_lp(Chars(), row, [ord(c) for c in " 43"], steps, 1) == pytest.approx(expect)
    assert T.gold_first_lp(Chars(), row, [ord(c) for c in "x43"], steps, 1) is None  # another first token
    assert T.gold_first_lp(Chars(), row, [ord(" ")], steps[:1], 1) is None  # stopped before it
