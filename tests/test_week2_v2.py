"""configs/week2_v2.yaml and the screen that filters its stream
(configs/week2_screen.yaml) must name the same items, or the trainer stops on
unscreened items after a day of screening (train_prompt.screen)."""
import yaml

from loopgrpo import sweep, train_grpo


def test_the_screen_covers_exactly_the_v2_training_stream():
    v2 = train_grpo.load_config("configs/week2_v2.yaml")
    with open("configs/week2_screen.yaml") as fh:
        sc = yaml.safe_load(fh)
    assert sc["banks"] == v2["train"]["tasks"]
    assert sc["seed_base"] == v2["train"]["seed_base"]
    assert sc["passes"] == v2["train"]["screen"]["passes"] == [1, 3, 5]
    assert sc["max_tokens"] == v2["grpo"]["max_completion_length"]
    assert sc["samples_per_item"] == v2["grpo"]["num_generations"]
    assert sc["temperature"] == v2["grpo"]["temperature"] and sc["greedy"] is False
    screened = {r["item"]["item_id"] for e in sc["banks"] for r in sweep.select_items(e, sc["seed_base"])}
    trained = {r["item"]["item_id"] for r in train_grpo.build_records(v2["train"]["tasks"],
                                                                       v2["train"]["seed_base"], seed=0)}
    assert screened == trained and len(trained) == 8 * 600


def test_the_eval_and_dev_sets_are_full_and_disjoint():
    """Every rung gets its full share, and the learning-rate sweep's dev set
    shares no problem with the eval set every contrast is read on."""
    from collections import Counter

    from loopgrpo import env, stack_check
    ev = stack_check.records(train_grpo.load_config("configs/week2_v2_eval.yaml"), 750)
    dv = stack_check.records(train_grpo.load_config("configs/week2_v2_dev.yaml"), 200)
    assert set(Counter(r["entry"] for r in ev).values()) == {750}
    assert set(Counter(r["entry"] for r in dv).values()) == {200}
    assert not {env.problem_key(r["item"]) for r in ev} & {env.problem_key(r["item"]) for r in dv}


def test_v2_changes_only_what_the_contract_lists():
    v1, v2 = (train_grpo.load_config(f"configs/{n}.yaml") for n in ("week2", "week2_v2"))
    assert v2["model"] == v1["model"] and v2["lora"] == v1["lora"] and v2["heldout"] == v1["heldout"]
    assert [{**t, "n_items": 0} for t in v2["train"]["tasks"]] == [{**t, "n_items": 0} for t in v1["train"]["tasks"]]
    changed = {k for k in v1["grpo"].keys() | v2["grpo"].keys() if v1["grpo"].get(k) != v2["grpo"].get(k)}
    assert changed == {"max_completion_length", "prompts_per_generation", "max_steps", "checkpoint_every"}
