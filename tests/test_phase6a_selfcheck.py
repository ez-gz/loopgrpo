"""scripts/phase6a_selfcheck.py on a two-answer run: the gap per answer and the group row."""
import csv
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "phase6a_selfcheck", Path(__file__).parent.parent / "scripts" / "phase6a_selfcheck.py")
selfcheck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selfcheck)


def test_gap_is_scoring_minus_generation(tmp_path, capsys):
    p1 = tmp_path / "run" / "p1"
    p1.mkdir(parents=True)
    rolls = [{"cond": "cut25", "item_id": "a", "k": k, "bank": "sudoku", "usable": True,
              "predicted": "3" if k == 0 else None, "tokens": list(range(20)),
              "answer": [10, 10 + n], "logprobs": [-0.1] * 20} for k, n in ((0, 3), (1, 12))]
    (p1 / "rollouts.jsonl").write_text("\n".join(map(json.dumps, rolls)) + "\n")
    # Answer 1 ran to 12 tokens and was scored on its first 9 (the answer token limit).
    score = {"cond": "cut25", "item_id": "a", "bank": "sudoku", "passes": 1, "ks": [0, 1],
             "answer_of": [0, 1], "n_tokens": [3, 9], "plain": [[-0.31, -5.0], [-4.0, -2.8]]}
    (p1 / "scores.jsonl").write_text(json.dumps(score) + "\n")

    selfcheck.main(tmp_path / "run", tmp_path / "out")

    rows = list(csv.DictReader((tmp_path / "out" / "self_check.csv").open()))
    assert len(rows) == 1
    # k=0: -0.31 - (-0.3) = -0.01; k=1: -2.8 - (-0.9) = -1.9
    assert rows[0]["max_abs_gap"] == "1.9000"
    assert rows[0]["mean_gap"] == "-0.9550"
    assert rows[0]["max_tokens_scored"] == "9" and rows[0]["parsed"] == "1"
    text = capsys.readouterr().out
    assert "gap -1.900" in text and "9 tokens scored of 12" in text
