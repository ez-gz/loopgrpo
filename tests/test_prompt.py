from loopgrpo import env, prompt

META = prompt.model_meta()


def _messages():
    item = env.make_items("sudoku", seed=10_000)[0]
    shots = env.make_shots("sudoku", seed=10_000)[:3]
    return env.build_messages(item, shots), shots


def test_markers_come_from_the_tokenizer_config():
    assert META.thinking_tag and META.end_message and META.eos
    assert len({META.thinking_tag, META.end_message, META.eos}) == 3
    assert META.thinking_tag in META.chat_template


def test_prompt_ends_inside_the_open_assistant_turn_after_the_prefill():
    msgs, shots = _messages()
    out = prompt.render(msgs)
    assert out.endswith(prompt.PREFILL)
    tail = out[out.rindex(META.end_message) + len(META.end_message):]
    # the open turn: a model header, then the prefill, and nothing closing it
    assert tail != prompt.PREFILL and tail.endswith(prompt.PREFILL)
    assert META.eos not in tail and META.thinking_tag not in tail
    # every demonstration turn is closed; the final one is not
    assert out.count(META.eos) == len(shots)


def test_reasoning_effort_none_renders_as_zero_and_the_default_is_not_zero():
    msgs, _ = _messages()
    assert f"Thinking effort level: 0{META.end_message}" in prompt.render(msgs)
    assert f"Thinking effort level: 0.9{META.end_message}" in prompt.render(
        msgs, reasoning_effort=None)


def test_no_thinking_block_in_the_prompt():
    msgs, _ = _messages()
    assert META.thinking_tag not in prompt.render(msgs)
