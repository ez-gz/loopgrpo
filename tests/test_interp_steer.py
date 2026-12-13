"""loopgrpo.interp_steer: a mean leaves out the sheet it steers, the saved 1-pass
state is the 1-pass model's, a vector lands at one layer and position of its
own row only, and the report counts rescues per condition and group."""
import math

import torch
from test_interp_pilot import CharTok
from test_interp_probe import records
from test_prompt_step import looped

from loopgrpo import interp, prompt
from loopgrpo import interp_probe as Q
from loopgrpo import interp_steer as S


def test_a_mean_leaves_out_the_sheet_it_steers():
    d = {f"s{k}": {5: torch.full((3,), float(k))} for k in range(6)}
    fault = {"s0": 3, "s1": 3, "s2": 3, "s3": 6, "s4": 6, "s5": 4}
    away = {"s0": 6, "s1": 6, "s2": 6, "s3": 3, "s4": 3, "s5": 3}
    v = S.vectors(d, fault, away)
    assert torch.equal(v["s0"][("line", 5)], torch.full((3,), 1.5))  # s1, s2
    assert torch.equal(v["s0"][("away", 5)], torch.full((3,), 3.5))  # s3, s4
    assert torch.equal(v["s3"][("line", 5)], torch.full((3,), 4.0))  # s4 alone
    assert torch.equal(v["s0"][("own", 5)], d["s0"][5])
    assert ("line", 5) not in v["s5"]  # no other sheet has its line
    names = [r["name"] for r in S.conditions(v["s5"], layers=(5,))]
    assert names == ["none", "away@5", "own@5"]


def test_the_saved_1_pass_state_is_the_1_pass_models():
    model, meta, tok = looped(Q.RUNS[0]), prompt.model_meta(), CharTok()
    lay = Q.prepare(tok, records(1)[0], meta)
    (res,), _ = Q.collect_batch(model, [lay], "cpu", pad=0)
    lm = interp.text_model(model)
    lm.config.loop_num_passes = 1
    pos = lay["positions"][0]
    with torch.no_grad(), interp.Recorder(model, [pos]) as rec:
        model(input_ids=torch.tensor([lay["ids"]]), use_cache=False)
    for L in range(lm.config.num_hidden_layers):
        want = rec.resid[(L, 1)][0]
        got = S.state1(res, L, lm.config.loop_layer_index_end)
        assert torch.allclose(got, want, atol=2e-3), L  # saved in half precision


def test_a_vector_lands_at_its_layer_and_position_in_its_own_row():
    model, meta, tok = looped(1), prompt.model_meta(), CharTok()
    lay = Q.prepare(tok, records(1)[0], meta)
    lm = interp.text_model(model)
    L, hidden, pos = lm.config.loop_layer_index_start, lm.config.hidden_size, lay["positions"][0]
    v = torch.randn(hidden, generator=torch.Generator().manual_seed(3))
    rows = [{"name": "none", "kind": None, "layer": None, "vector": None},
            {"name": "zero", "kind": "own", "layer": L, "vector": torch.zeros(hidden)},
            {"name": "v", "kind": "own", "layer": L, "vector": v}]
    stats = S.steer_forward(model, lay, rows, "cpu")
    _, (plain,) = Q.forward(model, [lay], 1, "cpu", pad=0)
    assert math.isclose(stats[0]["lp"], plain["lp"], abs_tol=1e-4)
    assert math.isclose(stats[1]["lp"], plain["lp"], abs_tol=1e-4)
    assert abs(stats[2]["lp"] - plain["lp"]) > 1e-3
    (alone,) = S.steer_forward(model, lay, rows[2:], "cpu")
    assert math.isclose(alone["lp"], stats[2]["lp"], abs_tol=1e-4)  # rows do not mix
    ids = torch.tensor([lay["ids"]] * 2)
    add = {("resid", L, 1): lambda h: S._add(h, pos, torch.stack([torch.zeros(hidden), v]))}
    with torch.no_grad(), interp.Recorder(model, list(range(len(lay["ids"]))), replace=add, rows=True) as rec:
        model(input_ids=ids, use_cache=False)
    gap = rec.resid[(L, 1)][1] - rec.resid[(L, 1)][0]
    assert torch.allclose(gap[pos], v, atol=1e-5)
    assert float(gap[:pos].abs().max()) == 0.0  # causal: nothing before it moves


def fake_results() -> list[dict]:
    tokens = {"corrected": 10, "lines": {1: 11, 2: 12, 3: 13, 4: 14, 5: 15, 6: 16}}

    def row(name, kind, layer, top, lp, greedy):
        return {"name": name, "kind": kind, "layer": layer, "norm": None if kind is None else 2.0,
                "top": [(top, -0.1)], "lp": lp, "first_lp": lp / 2, "greedy": greedy}

    out = []
    for k in range(4):
        never = k < 2
        out.append({
            "meta": {"item_id": f"s{k}", "fault_line": 4, "g": 6, "tokens": tokens,
                     "answer_ids": [1, 10], "first_digit": 1},
            "saved": {"none": {5: {"greedy": not never}, 3: {"greedy": False}, 1: {"greedy": False, "lp": -5.0}},
                      "true": {1: {"greedy": True}}},
            "rows": [row("none", None, None, 14, -5.0, False),
                     row("line@9", "line", 9, 10, -1.0, k != 0),
                     row("away@9", "away", 9, 16, -6.0, False)]})
    return out


def test_the_report_counts_rescues_per_condition_and_group():
    rows = {(r["group"], r["cond"]): r for r in S.table(fake_results())}
    assert rows[("all", "line@9")]["right"] == 3 and rows[("all", "line@9")]["first_right"] == 4
    assert rows[("never", "line@9")]["right"] == 1 and rows[("looped", "line@9")]["right"] == 2
    assert rows[("all", "line@9")]["d_lp_mean"] == 4.0
    assert rows[("all", "away@9")]["top_line_g"] == 4 and rows[("all", "none")]["top_copy_fault"] == 4
    c = S.checks(fake_results())
    assert c["none_agrees_with_saved"] == 4 and c["none_lp_gap_max"] == 0.0
    assert c["true_hint_right_at_1"] == 4 and c["groups"] == {"never": 2, "looped": 2}
