import pytest

from loopgrpo import env, prompt

TRAIN_BANKS = ("recheck_v2", "recon", "sudoku")
META = prompt.model_meta()


@pytest.mark.parametrize("bank", TRAIN_BANKS)
def test_items_are_fresh_scored_items_in_the_datagen_schema(bank):
    items = env.make_items(bank, seed=10_000)
    assert len(items) >= 90
    assert {i["split"] for i in items} == {"eval"}
    assert all(i["domain"] == bank and i["rung"] and i["problem"] for i in items)
    assert len({i["item_id"] for i in items}) == len(items)
    sealed = env.sealed_problems(bank)
    assert len(sealed) > 90
    assert not any(" ".join(i["problem"].split()) in sealed for i in items)


def test_same_seed_same_stream_and_seeds_differ():
    a = env.make_items("recheck_v2", seed=10_000)
    b = env.make_items("recheck_v2", seed=10_000)
    c = env.make_items("recheck_v2", seed=10_001)
    assert a == b
    assert [i["problem"] for i in a] != [i["problem"] for i in c]


def test_seeds_below_the_training_base_are_refused():
    with pytest.raises(ValueError):
        env.make_items("sudoku", seed=0)


def test_knobs_override_the_preset_and_change_the_item_id():
    plan = {"recheck_v2:noref": [[0.5, 4, 5]]}
    items = env.make_items("recheck_v2", seed=10_000, knobs={"plan": plan})
    assert len(items) == 5
    assert all(i["problem"].count("Line ") == 4 for i in items)
    assert items[0]["item_id"] != env.make_items("recheck_v2", seed=10_000)[0]["item_id"]


@pytest.mark.parametrize("bank", TRAIN_BANKS)
def test_reward_known_right_and_known_wrong(bank):
    for item in env.make_items(bank, seed=10_000)[:20]:
        gold = item["answer"]
        assert env.reward(f" {gold}", item) == 1.0
        assert env.reward(f" {gold:,}", item) == 1.0
        assert env.reward(f" {gold}{META.end_message}{META.eos}", item) == 1.0
        assert env.reward(f" {gold + 1}", item) == 0.0
        assert env.reward("", item) == 0.0
        assert env.reward(" I think the answer is probably", item) == 0.0


@pytest.mark.parametrize("bank", TRAIN_BANKS)
def test_answer_then_thinking_is_graded_on_the_answer_only(bank):
    item = env.make_items(bank, seed=10_000)[0]
    gold = item["answer"]
    think = f"{META.end_message}<|message_model|>{META.thinking_tag}"
    assert env.reward(f" {gold}{think}Wait, is it {gold + 1}?", item) == 1.0
    assert env.reward(f" {gold + 1}{think}Actually it is {gold}.", item) == 0.0
    # a server that stops at the thinking tag returns the text before it
    assert env.reward(f" {gold}{META.end_message}<|message_model|>", item) == 1.0


def test_messages_are_the_harness_few_shot_format():
    item = env.make_items("recon", seed=10_000)[0]
    shots = env.make_shots("recon", seed=10_000)
    msgs = env.build_messages(item, shots)
    assert len(shots) == 3 and len(msgs) == 2 * len(shots) + 2
    assert [m["role"] for m in msgs] == ["user", "assistant"] * (len(shots) + 1)
    assert msgs[0]["content"] == f"{shots[0]['instruction']}\n\nProblem: {shots[0]['problem']}"
    assert msgs[1]["content"] == f"Answer: {shots[0]['answer']}"
    assert msgs[-2]["content"] == f"{item['instruction']}\n\nProblem: {item['problem']}"
    assert msgs[-1] == {"role": "assistant", "content": "Answer:"}


def test_shots_are_generated_not_sealed():
    sealed = env.sealed_problems("sudoku")
    shots = env.make_shots("sudoku", seed=10_000)
    assert 0 < len(shots) <= env.K_SHOT
    assert {s["split"] for s in shots} == {"shot"}
    assert not any(" ".join(s["problem"].split()) in sealed for s in shots)
