from loopgrpo import env, metrics


def test_repetition_catches_loops_and_spares_numbers():
    assert metrics.is_repetition(" 257257257257")
    assert metrics.is_repetition("115115115")
    assert metrics.is_repetition(" 7 7 7 7 7 7 7 7 7 7")
    assert not metrics.is_repetition(" 1,000,000")
    assert not metrics.is_repetition(" 1000000")
    assert not metrics.is_repetition(" 121212")
    assert not metrics.is_repetition(" 4")


def test_score_flags_correct_echo_and_unparsed():
    item = env.make_items("recheck_v2", seed=10_000)[0]
    shots = env.make_shots("recheck_v2", seed=10_000)
    right = metrics.score(f" {item['answer']}", item, shots)
    assert right["reward"] == 1.0 and right["parsed"] and not right["shot_echo"]
    echo = metrics.score(f" {shots[0]['answer']}", item, shots)
    assert echo["reward"] == 0.0 and echo["parsed"] and echo["shot_echo"]
    junk = metrics.score(" the faulty line", item, shots)
    assert junk["reward"] == 0.0 and not junk["parsed"] and junk["predicted"] is None


def _row(item_id, reward, predicted, **kw):
    base = {"item_id": item_id, "reward": reward, "predicted": predicted, "parsed": True,
            "thought": False, "shot_echo": False, "repetition": False, "n_tokens": 3}
    return base | kw


def test_summarize_separates_reward_signal_from_answer_disagreement():
    rows = [
        _row("a", 1.0, 5), _row("a", 0.0, 6),  # mixed reward: GRPO signal
        _row("b", 0.0, 7), _row("b", 0.0, 8),  # answers differ, both wrong: no signal
        _row("c", 1.0, 9), _row("c", 1.0, 9),  # all right: no signal
        _row("d", 0.0, None, parsed=False, thought=True),
        _row("d", 0.0, 3, repetition=True, shot_echo=True),
    ]
    s = metrics.summarize(rows)
    assert s["n_items"] == 4 and s["n_samples"] == 8
    assert s["reward_mixed"] == 0.25
    assert s["answers_differ"] == 0.75
    assert s["accuracy"] == 3 / 8
    assert s["parsed"] == 7 / 8 and s["clean"] == 6 / 8
    assert s["thinking_after_answer"] == 1 / 8 and s["shot_echo"] == 1 / 8
