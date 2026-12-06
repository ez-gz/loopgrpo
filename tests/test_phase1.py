import csv
import json
from collections import Counter
from pathlib import Path

import yaml

from loopgrpo import env, fidelity, loopflag, phase1_report, sweep

CFG = yaml.safe_load((Path(__file__).parents[1] / "configs" / "phase1_sweep.yaml").read_text())


def test_sweep_selection_is_balanced_fresh_and_deterministic():
    for entry in CFG["banks"]:
        recs = sweep.select_items(entry, CFG["seed_base"])
        assert len(recs) == entry["n_items"]
        assert len({r["item"]["item_id"] for r in recs}) == len(recs)
        per_rung = Counter(r["rung_key"] for r in recs)
        assert max(per_rung.values()) - min(per_rung.values()) <= 1
        assert recs == sweep.select_items(entry, CFG["seed_base"])
        assert all(r["shots"] for r in recs)


def test_easy_recheck_entry_is_shorter_than_anything_shipped():
    easy = next(e for e in CFG["banks"] if e.get("name") == "recheck_v2_easy")
    lines = {r["item"]["problem"].count("Line ") for r in sweep.select_items(easy, 10_000)}
    assert lines == {3, 4, 6}


def test_sample_seeds_differ_across_samples_and_passes():
    seeds = {sweep._sample_seed("a/b/s1/0", p, k) for p in (1, 3, 5) for k in range(8)}
    assert len(seeds) == 24


def _capture(path, texts):
    path.write_text("".join(json.dumps({"item_id": str(i), "text": t, "answer_text": t[:2]}) + "\n"
                            for i, t in enumerate(texts)))
    return path


def test_loopflag_verdict(tmp_path):
    a = _capture(tmp_path / "a", [" 1"] * 30)
    b = _capture(tmp_path / "b", [" 1"] * 28 + [" 2"] * 2)
    c = _capture(tmp_path / "c", [" 3"] * 25 + [" 1"] * 5)
    assert loopflag.n_differ(a, c) == (25, 30) and loopflag.n_differ(a, b) == (2, 30)
    # a different thought after the same answer is not a different answer
    d = _capture(tmp_path / "d", [" 1 hmm"] * 30)
    assert loopflag.n_differ(a, d) == (30, 30)
    assert loopflag.n_differ(a, d, key="answer_text") == (0, 30)
    assert len(loopflag.questions()) == 30
    assert loopflag.messages("Q?")[-1] == {"role": "assistant", "content": "Answer:"}
    assert loopflag.verdict((25, 30), (2, 30))["passed"]
    assert not loopflag.verdict((2, 30), (2, 30))["passed"]  # the flag did nothing
    assert not loopflag.verdict((25, 30), (12, 30))["passed"]  # the server is not deterministic


def test_fidelity_scores_answer_first_like_the_harness():
    evals = env.G.load_bank("sudoku")[1][:4]
    meta = env.prompt.model_meta()
    rows = [
        {"problem_number": evals[0]["problem_number"], "status": "ok",
         "raw_text": f"Answer: {evals[0]['answer']}"},
        {"problem_number": evals[1]["problem_number"], "status": "reasoned",
         "raw_text": f" {evals[1]['answer']}{meta.end_message}{meta.thinking_tag}hmm 9"},
        {"problem_number": evals[2]["problem_number"], "status": "ok", "content_cot": True,
         "raw_text": f" {evals[2]['answer']}"},
        {"problem_number": evals[3]["problem_number"], "status": "api_error", "raw_text": ""},
    ]
    s = fidelity.score_rows(rows, "sudoku")
    assert s == {"n": 3, "af_acc": 2 / 3, "n_reasoned": 1, "n_transport": 1}
    assert fidelity.baseline()[("sudoku", 1)] == 0.3277


def _write(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _cell(entry, rung, passes, mixed, clean=1.0):
    return {"entry": entry, "rung": rung, "passes": passes, "n_items": 10, "n_samples": 80,
            "accuracy": 0.2, "reward_mixed": mixed, "answers_differ": 0.9,
            "thinking_after_answer": 0.0, "shot_echo": 0.1, "repetition": 0.0, "parsed": clean,
            "clean": clean, "mean_tokens": 3, "prompt_tok_s": 500, "gen_tok_s": 40,
            "mean_prompt_tokens": 900}


def test_gate_report_picks_rungs_with_signal_at_every_pass(tmp_path):
    sweep_rows = []
    for p in (1, 3, 5):
        sweep_rows += [_cell("sudoku", "ALL", p, 0.4), _cell("sudoku", "sudoku:d1", p, 0.5),
                       # signal at 3 and 5 passes only: must stay out of the mix
                       _cell("sudoku", "sudoku:d6", p, 0.0 if p == 1 else 0.6)]
    _write(tmp_path / "sweep_summary.csv", sweep_rows)
    _write(tmp_path / "fidelity.csv", [
        {"bank": b, "passes": p, "n": 100, "af_acc": 0.3, "n_reasoned": 0, "n_transport": 0,
         "harness_af_acc": 0.31, "diff": -0.01, "within_tolerance": True}
        for b in ("recheck_v2", "recon", "sudoku") for p in (1, 3)])
    (tmp_path / "loopflag.json").write_text(json.dumps(
        {"differ": 25, "differ_n": 30, "same": 0, "same_n": 30, "passed": True}))
    md, mix, passed = phase1_report.build(tmp_path)
    assert mix == {"sudoku": ["sudoku:d1"]} and passed
    assert "**Gate 1: PASS**" in md and "sudoku:d6" in md

    # one fidelity cell outside tolerance fails the gate
    rows = list(csv.DictReader((tmp_path / "fidelity.csv").open()))
    rows[0]["within_tolerance"] = "False"
    _write(tmp_path / "fidelity.csv", rows)
    assert not phase1_report.build(tmp_path)[2]
