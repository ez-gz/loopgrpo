import argparse
import csv
import json

import pytest

from loopgrpo import stack_check


def rows(answers: dict, passes: int, sha: str = "p") -> str:
    return "".join(json.dumps({"item_id": i, "bank": i.split("/")[0], "answer_text": a,
                               "reward": float(a.strip() == "7"), "passes": passes,
                               "prompt_sha": sha}) + "\n" for i, a in answers.items())


def test_compare_reports_accuracy_agreement_and_tolerance(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    run.mkdir()
    ids = [f"recon/{k}" for k in range(10)] + [f"sudoku/{k}" for k in range(10)]
    tf = dict.fromkeys(ids, "7")
    llama = {**tf, "recon/0": " 7", "sudoku/0": "3", "sudoku/1": "4"}  # a space is not a disagreement
    for name, answers in (("tf_p3", tf), ("llama_p3", llama), ("tf_p1", tf)):  # p1 has no llama.cpp half
        (run / f"{name}.jsonl").write_text(rows(answers, int(name[-1])))
        (run / f"{name}.meta.json").write_text(json.dumps({"stack": name}))
    stack_check.compare(argparse.Namespace(run=str(run), out=str(out)))
    table = {r["task"]: r for r in csv.DictReader((out / "stack_check.csv").open())}
    assert set(table) == {"all", "recon", "sudoku"} and all(r["passes"] == "3" for r in table.values())
    assert table["recon"]["same_answer"] == "1.0" and table["recon"]["within_tolerance"] == "True"
    assert table["sudoku"]["llama_acc"] == "0.8" and table["sudoku"]["within_tolerance"] == "False"
    assert table["all"]["diff"] == "0.1" and table["all"]["same_prompt"] == "1.0"
    assert len(json.loads((out / "stack_check.json").read_text())) == 3


def test_agreement_counts_identical_answers_by_item():
    like = {"a": {"answer_text": " 12"}, "b": {"answer_text": "7"}, "c": {"answer_text": "5"}}
    scored = [{"item_id": "b", "answer_text": " 7 "}, {"item_id": "a", "answer_text": "13"}]
    assert stack_check.agreement(scored, like) == {"n": 2, "same_answer": 1}


def test_sampled_summary_reports_rates_per_rung(tmp_path):
    def row(item, rung, reward, predicted):
        return {"item_id": item, "bank": "recon", "rung": rung, "reward": reward,
                "predicted": predicted, "parsed": True, "thought": False, "shot_echo": False,
                "repetition": False, "n_tokens": 3, "passes": 3}

    run = tmp_path / "run"
    run.mkdir()
    sampled = [row("a", "r1", 1.0, 5), row("a", "r1", 0.0, 6), row("b", "r1", 0.0, 7),
               row("b", "r1", 0.0, 7), row("c", "r2", 1.0, 1), row("c", "r2", 1.0, 1)]
    (run / "sampled_p3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sampled))
    stack_check.sampled_summary(argparse.Namespace(run=str(run), out=str(tmp_path / "out")))
    table = {r["rung"]: r for r in csv.DictReader((tmp_path / "out" / "sampled.csv").open())}
    # One of r1's two items has samples that disagree on reward: that is the GRPO signal.
    assert float(table["r1"]["accuracy"]) == 0.25 and float(table["r1"]["reward_mixed"]) == 0.5
    assert float(table["r2"]["accuracy"]) == 1.0 and float(table["r2"]["reward_mixed"]) == 0.0
    assert table["ALL"]["n_items"] == "3" and table["ALL"]["passes"] == "3"


def test_compare_refuses_different_item_sets(tmp_path):
    for name, answers in (("tf_p1", {"recon/0": "7"}), ("llama_p1", {"recon/1": "7"})):
        (tmp_path / f"{name}.jsonl").write_text(rows(answers, 1))
        (tmp_path / f"{name}.meta.json").write_text("{}")
    with pytest.raises(SystemExit, match="different items"):
        stack_check.compare(argparse.Namespace(run=str(tmp_path), out=str(tmp_path / "out")))
