"""loopgrpo.interp_probe: a padded batch of sheets on the tiny looped model reads
what single runs read, and the probes find a planted signal but not noise."""
import math
import random

import torch
import yaml
from test_interp_pilot import ROOT, CharTok
from test_prompt_step import looped

from loopgrpo import interp_pilot as P
from loopgrpo import interp_probe as Q
from loopgrpo import prompt, sweep


def records(n: int) -> list[dict]:
    """n 3-line depth-map sheets, without shots to keep the prompts short."""
    cfg = yaml.safe_load((ROOT / "configs/depth_map.yaml").read_text())
    recs = [r for r in sweep.select_items(cfg["banks"][0], cfg["seed_base"]) if r["rung_key"].endswith("@d0.25")]
    return [{**r, "shots": []} for r in recs[:n]]


def test_a_batch_of_sheets_reads_what_single_runs_read():
    model, meta, tok = looped(Q.RUNS[0]), prompt.model_meta(), CharTok()
    recs = records(3)
    lays = [Q.prepare(tok, r, meta) for r in recs]
    assert len({len(x["ids"]) for x in lays}) > 1  # the batch needs padding
    batch, gap = Q.collect_batch(model, lays, "cpu", pad=0)
    assert gap == 0.0 and model.config.loop_num_passes == Q.RUNS[0]
    for rec, lay, res in zip(recs, lays, batch, strict=True):
        assert sorted(res["answer"]) == [1, 3, 5] and sorted(res["post"]) == [1, 3]
        assert set(res["post"][1]) == {(layer, 1) for layer in range(18, 24)}
        assert {c for (layer, c) in res["resid"] if layer == 10} == {1, 2, 3, 4, 5}
        assert res["resid"][(10, 4)].shape == (1 + len(lay["lines"]), model.config.hidden_size)
        (one,), _ = Q.collect_batch(model, [lay], "cpu", pad=0)
        for key in ((2, 1), (12, 5), (23, 1)):
            assert torch.allclose(res["resid"][key].float(), one["resid"][key].float(), atol=2e-3), key
        ref = P.collect_one(model, tok, rec, meta, "cpu")
        for p in Q.RUNS:
            assert math.isclose(res["answer"][p]["lp"], ref["answer"][p]["lp"], abs_tol=1e-4)
        digit = ref["meta"]["positions"][0]  # the pilot reads the same digit position
        assert lay["read"][0] == digit
        assert torch.allclose(res["resid"][(17, 5)][0].float(), ref["resid"][(17, 5)][0], atol=2e-3)


def test_auc_spearman_and_folds():
    assert Q.auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert Q.auc([1.0] * 4, [0, 1, 0, 1]) == 0.5
    assert Q.spearman([1, 2, 3, 4], [10, 20, 30, 45]) == 1.0
    assert Q.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    groups = [g for g in "abcdefg" for _ in range(3)]
    f = Q.folds(groups, 3)
    assert all(len({f[i] for i, g in enumerate(groups) if g == h}) == 1 for h in set(groups))
    assert set(f) == {0, 1, 2}


def fake_results(n: int = 40, lines: int = 6, hidden: int = 24, seed: int = 0) -> list[dict]:
    """Sheets on a model of 4 layers (layer 0 before the loop, 1-2 the loop, 3
    after): from loop layer 2, pass 3 on, the faulty line's end carries a fixed
    direction, and so does the answer position, one direction per line."""
    g = torch.Generator().manual_seed(seed)
    direction, per_line = torch.randn(hidden, generator=g), torch.randn(lines, hidden, generator=g)
    rng, out = random.Random(seed), []
    for i in range(n):
        f = rng.randrange(lines)

        def h(signal: bool, f=f):
            x = torch.randn(1 + lines, hidden, generator=g)
            if signal:
                x[1 + f] += 3 * direction
                x[0] += 3 * per_line[f]
            return x.half()
        resid = {(0, 1): h(False), (3, 1): h(True)}
        resid |= {(layer, c): h(layer == 2 and c >= 3) for layer in (1, 2) for c in range(1, 6)}
        out.append({"meta": {"item_id": f"s{i}", "fault_line": f + 1, "fault_op": "+", "lines": [(0, 1)] * lines},
                    "resid": resid, "post": {3: {(3, 1): h(True)}, 1: {(3, 1): h(False)}},
                    "answer": {p: {"greedy": rng.random() < 0.5, "lp": -1.0, "first_lp": -1.0,
                                   "first_wrong_lp": -2.0} for p in Q.RUNS}})
    return out


def test_probes_find_a_planted_line_and_not_noise():
    results, loop = fake_results(), range(1, 3)
    t = Q.probe_tables(results, loop)
    rows = {(r["layer"], r["pass"]): r for r in t["rows"]}
    assert set(rows) == {(0, 0), *((layer, p) for layer in (1, 2) for p in range(1, 6)), (3, 1), (3, 3), (3, 5)}
    for key in ((2, 3), (2, 5), (3, 3), (3, 5)):
        assert rows[key]["line_which"] > 0.9 and rows[key]["line_auc"] > 0.95, key
        assert rows[key]["digit_which"] > 0.6, key
        assert rows[key]["shuffled_which"] < 0.4, key
    for key in ((0, 0), (1, 5), (2, 2), (3, 1)):
        assert rows[key]["line_which"] < 0.4 and rows[key]["digit_which"] < 0.4, key
    assert 0 < t["prior"] < 1 and 0 < t["prior_auc"] < 1 and t["chance"] == 1 / 6
    b = Q.behaviour_rows(results, t["scores"], loop)
    assert {(r["layer"], r["pass"]) for r in b} == {(layer, p) for layer in (1, 2, 3) for p in Q.RUNS}
    assert all(r["n_right"] + r["n_wrong"] == len(results) for r in b)


def test_report_writes_its_tables_from_saved_sheets(tmp_path):
    import argparse
    import csv
    import json
    results, run = fake_results(n=30), tmp_path / "run"
    run.mkdir()
    for r in results:
        torch.save(r, P._file(run, r["meta"]["item_id"]))
    ids = [r["meta"]["item_id"] for r in results] + ["never_collected"]
    (run / "runcard.json").write_text(json.dumps({"config": {"items": ids}}))
    Q.report(argparse.Namespace(run=str(run), out=str(tmp_path / "out")))
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["sheets"] == 30 and summary["of"] == 31 and summary["passes"] == 5
    assert summary["best"]["line_which"]["line_which"] > 0.9
    with open(tmp_path / "out" / "probes.csv") as f:
        assert len(list(csv.DictReader(f))) == 14
