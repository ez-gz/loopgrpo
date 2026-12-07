"""Gate 2 verdicts from made-up runs: the report must not round a result up."""
import yaml

from loopgrpo import phase2_report as R

P4 = {"name": "phase4_p3", "model": {"id": "big", "revision": "abc", "device": "cuda",
                                     "passes": 3, "dtype": "bfloat16"},
      "grpo": {"learning_rate": 1e-5, "prompts_per_step": 8, "max_steps": 300}}


def _run(cfg, held, *, steps, weight=1e-3, no_signal=0.5, batch="aa"):
    return {"summary": {"steps": steps, "max_weight_change": weight, "no_signal_mean": no_signal,
                        "train_reward_first10": 0.1, "train_reward_last10": 0.5,
                        "first_batch": batch, "peak_gpu_gb": 6.0},
            "card": {"git_sha": "x", "config": cfg},
            "heldout": [{"step": i, "reward": r, "n": 200, "kl": 0.0, "shot_echo": 0.5,
                         "reward/a": r} for i, r in enumerate(held)],
            "groups": []}


def _runs(final=0.30, parity_dtype="bfloat16", seed_b="aa"):
    p2 = {"name": "phase2_small", "model": {"id": "small", "revision": None, "device": "cuda",
                                            "passes": None, "dtype": "float32"},
          "grpo": {"learning_rate": 1e-5, "prompts_per_step": 4, "max_steps": 200}}
    parity = {**P4, "name": "p4_parity", "model": {**P4["model"], "id": "small", "revision": None,
                                                   "passes": None, "dtype": parity_dtype},
              "grpo": {**P4["grpo"], "max_steps": 3}, "versions": {}, "model_commit": "c"}
    return {"phase2_small": _run(p2, [0.13, 0.2, final], steps=200),
            "phase2_small_zero_reward": _run({**p2, "zero_reward": True}, [0.1, 0.1], steps=10,
                                             weight=0.0, no_signal=1.0),
            "p2_seed_a": _run(p2, [0.0, 0.0], steps=1),
            "p2_seed_b": _run(p2, [0.0, 0.0], steps=1, batch=seed_b),
            "p4_parity": _run(parity, [0.1, 0.1], steps=3)}


def _verdict(tmp_path, runs, weave):
    p4 = tmp_path / "p4.yaml"
    p4.write_text(yaml.safe_dump(P4))
    md, ok = R.build(runs, weave, p4)
    return md.splitlines()[2], ok


WEAVE = {"run": "phase2_small", "found": 6400, "expected": 6400, "missing": {}}


def test_all_checks_pass(tmp_path):
    line, ok = _verdict(tmp_path, _runs(), WEAVE)
    assert ok and line == "**Gate 2: PASS**"


def test_extra_config_change_is_not_a_pass(tmp_path):
    line, ok = _verdict(tmp_path, _runs(parity_dtype="float16"), WEAVE)
    assert not ok and "needs a decision" in line


def test_failures_are_named(tmp_path):
    for runs, weave in ((_runs(final=0.22), WEAVE),            # +9 points
                        (_runs(seed_b="bb"), WEAVE),           # first batches differ
                        (_runs(), {**WEAVE, "found": 6399}),   # a rollout missing
                        (_runs(), None)):                      # Weave never checked
        line, ok = _verdict(tmp_path, runs, weave)
        assert not ok and line == "**Gate 2: NOT PASSED**"


def test_a_better_arm_does_not_carry_the_gate(tmp_path):
    runs = _runs(final=0.22)  # the plan's own run rises 9 points
    arm = dict(runs["phase2_small"])
    arm["heldout"] = [{**h, "reward": r} for h, r in zip(arm["heldout"], [0.13, 0.5, 0.7])]
    runs["phase2_small_beta0.04"] = arm
    line, ok = _verdict(tmp_path, runs, WEAVE)
    assert not ok and line == "**Gate 2: NOT PASSED**"
