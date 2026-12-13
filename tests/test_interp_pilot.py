"""loopgrpo.interp_pilot: items picked by greedy pattern, the sheet's lines found
in the prompt's tokens, and one item end to end on the tiny looped model."""
import csv
import math
from pathlib import Path

import pytest
import torch
import yaml
from test_prompt_step import looped

from loopgrpo import env, interp, prompt, sweep
from loopgrpo import interp_pilot as P

ROOT = Path(__file__).resolve().parents[1]


class CharTok:
    """A token a character: ids are code points, offsets exact."""

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
        out = {"input_ids": [ord(ch) for ch in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, ids):
        return "".join(map(chr, ids))


def sheet_record():
    """A 3-line depth-map sheet, without shots to keep the prompt short."""
    cfg = yaml.safe_load((ROOT / "configs/depth_map.yaml").read_text())
    rec = next(r for r in sweep.select_items(cfg["banks"][0], cfg["seed_base"])
               if r["rung_key"].endswith("@d0.25"))
    return {**rec, "shots": []}


def test_pick_takes_each_pattern_in_file_order(tmp_path):
    path = tmp_path / "items.csv"
    greedy = {"a": "011", "b": "000", "c": "011", "d": "010", "e": "011", "f": "001"}
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["entry", "rung", "item_id", "passes", "greedy_correct"])
        w.writeheader()
        for item, pattern in greedy.items():
            for p, g in zip((1, 3, 5), pattern, strict=True):
                w.writerow({"entry": "e", "rung": "r", "item_id": item, "passes": p, "greedy_correct": g})
        w.writerow({"entry": "e", "rung": "other", "item_id": "z", "passes": 1, "greedy_correct": 0})
    got = P.pick(path, "e", "r", {"gain3": 2, "gain5": 1, "never": 5})
    assert [(c["item_id"], c["group"]) for c in got] == [("a", "gain3"), ("b", "never"), ("c", "gain3"),
                                                          ("f", "gain5")]
    assert got[0]["llama_greedy"] == {1: 0, 3: 1, 5: 1}


def test_layout_marks_each_line_and_the_digit_position():
    rec, tok = sheet_record(), CharTok()
    item = rec["item"]
    text = prompt.render(env.build_messages(item, []))
    lay = P.layout(tok, text, item["problem"], str(item["answer"]))
    n = lay["n_prompt"]
    shown = [tok.decode(lay["ids"][a:b]) for a, b in lay["lines"]]
    assert shown == [ln for ln in item["problem"].splitlines() if ln.startswith("Line ")]
    assert tok.decode(lay["answer_ids"]) == f" {item['answer']}"
    assert lay["first_digit"] == 1 and lay["positions"][:2] == [n, n - 1]  # " " then digits
    assert lay["names"][:3] == ["digit", "prompt_end", "line1_end"]
    assert [lay["ids"][p] for p in lay["positions"][2:]] == [ord(s[-1]) for s in shown]
    assert lay["spans"][0] == (0, lay["lines"][0][0]) and lay["spans"][-1] == (lay["lines"][-1][1], n + 1)


def test_one_item_end_to_end_on_the_tiny_model():
    model, rec = looped(P.MAX_PASSES), sheet_record()
    res = P.collect_one(model, CharTok(), rec, prompt.model_meta(), "cpu")
    assert model.config.loop_num_passes == P.MAX_PASSES
    assert sorted(res["answer"]) == [1, 2, 3, 4, 5]
    assert all(v == 0.0 for v in res["exact"].values())  # a smaller run is the 5-pass run's start
    assert all(a["lp"] <= 0 and math.isfinite(a["lp"]) for a in res["answer"].values())
    assert sorted(res["post"]) == [1, 2, 3, 4, 5]
    assert {key for key in res["post"][3]} == {(layer, 1) for layer in range(18, 24)}

    loop = range(6, 18)
    rows = P.per_pass(res, loop)
    assert [r["pass"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[-1]["to_last"] == 0.0 and "step" not in rows[0]
    assert all(0 <= r["fault_share"] <= 1 and 0 < r["fault_chance"] < 1 for r in rows)
    assert all(0 <= r["experts_kept"] <= 1 for r in rows[1:])
    heads = P.head_shares([res])
    assert len(heads) == sum(x.shape[1] for x in res["attn"].values())
    depth = P.depth_table([res])
    assert len(depth) == len(loop) * (P.MAX_PASSES - 1) * len(P.MESSAGES)
    assert all(abs(sum(v for k, v in d.items() if k.startswith("s")) - 1) < 1e-3 for d in depth)
    row = P.item_row(res, "gain3", rec["item"]["item_id"])
    assert {f"lp_p{p}" for p in range(1, 6)} <= set(row)


def test_answer_kinds_name_what_the_first_digits_copy():
    problem = "Line 1: 10 + 20 = 30\nLine 2: 40 + 50 = 70"  # line 2 is wrong: 90
    res = {"meta": {"corrected": 90, "fault_line": 2},
           "answer": {p: {"top": [(ord(d), -0.1)]} for p, d in zip((1, 2, 3, 4), "7395", strict=True)}}
    assert P.answer_kinds(CharTok(), res, problem) == {1: "copy_fault", 2: "copy_other_line",
                                                        3: "corrected", 4: "other"}


def test_move_fault_moves_the_error_to_the_far_end():
    problem = ("Sheet.\n\nLine 1: 503 + 753 = 1,256\nLine 2: 40 + 50 = 70\nLine 3: 1 + 2 = 3\n\n"
               "Which line?")
    moved = P.move_fault(problem)  # line 2 is 20 short; the far end from line 2 of 3 is line 1
    assert moved == {"problem": problem.replace("= 1,256", "= 1,236").replace("= 70", "= 90"),
                     "line": 1, "corrected": 1256, "printed": 1236}
    assert P.move_fault(problem.replace("Line 3: 1 + 2", "Line 3: the result of line 1 + 2")) is None


def test_reslip_keeps_the_fault_and_flips_its_slip():
    problem = ("Sheet.\n\nLine 1: 503 + 753 = 1,276\nLine 2: 40 + 50 = 90\nLine 3: 1 + 2 = 3\n\n"
               "Which line?")
    assert P.reslip(problem) == {"problem": problem.replace("= 1,276", "= 1,236"),
                                 "line": 1, "corrected": 1256, "printed": 1236}
    assert P.reslip(problem.replace("= 1,276", "= 1,956")) is None  # 2,512 - 1,956 = 556: a digit fewer
    assert P.reslip(problem.replace("Line 3: 1 + 2", "Line 3: the result of line 1 + 2")) is None


def test_patch_one_on_the_tiny_model():
    cfg = yaml.safe_load((ROOT / "configs/depth_map.yaml").read_text())
    tok = CharTok()
    rec = next({**r, "shots": []} for r in sweep.select_items(cfg["banks"][0], cfg["seed_base"])
               if r["rung_key"].endswith("@d0.25") and (m := P.move_fault(r["item"]["problem"]))
               and P.reslip(r["item"]["problem"])
               and P.digit_token(tok, m["corrected"]) != P.digit_token(tok, r["item"]["answer"]))
    model = looped(P.MAX_PASSES)
    res = P.patch_one(model, tok, rec, prompt.model_meta(), "cpu")
    null = P.patch_one(model, tok, rec, prompt.model_meta(), "cpu", twin="null")
    assert null["meta"]["moved_to"] == null["meta"]["fault_line"] == res["meta"]["fault_line"]
    for own, k in [(o, k) for o in ("own2", "own3") for k in ("lp_f", "lp_answer", "share_f")]:
        assert null[own][k] == res[own][k]  # same sheet, same unpatched runs; g is f in the control
    assert set(res) == {"meta", "twin3", *P.PATCHES}
    assert [res[k]["passes"] for k in P.PATCHES] == [2, 3, 2, 3]
    assert res["p2"]["lp_f"] != res["own2"]["lp_f"]  # the twin's messages reach the answer
    assert res["meta"]["moved_to"] != res["meta"]["fault_line"]
    rows = P.patch_rows({"a": res}, {"a": "gain3"})
    assert [(r["condition"], r["group"]) for r in rows][:5] == [("twin3", "all"), ("own2", "all"),
                                                                 ("own3", "all"), ("p2", "all"), ("p3", "all")]
    assert "d_lp_f" in rows[3] and "d_lp_f" not in rows[1]
    items = P.patch_items({"a": res}, {"a": "gain3"})
    assert [r["condition"] for r in items] == ["twin3", *P.PATCHES]
    assert items[3]["lp_f"] == round(res["p2"]["lp_f"], 4) and items[3]["top"] == res["p2"]["top"]


def test_splice_regions_partition_the_tokens_and_a_batch_matches_the_patch_test():
    cfg = yaml.safe_load((ROOT / "configs/depth_map.yaml").read_text())
    tok = CharTok()
    rec = next({**r, "shots": []} for r in sweep.select_items(cfg["banks"][0], cfg["seed_base"])
               if r["rung_key"].endswith("@d0.25") and (m := P.move_fault(r["item"]["problem"]))
               and P.digit_token(tok, m["corrected"]) != P.digit_token(tok, r["item"]["answer"]))
    ctx = P._twin(tok, rec, prompt.model_meta(), "move")
    masks = [P.splice_mask(r, ctx, 12)[0][:, 0] for r in P.REGIONS]
    assert torch.equal(torch.stack(masks).sum(0), torch.ones(len(ctx["own"]["ids"]), dtype=torch.long))
    rest, not_rest = P.splice_mask("rest", ctx, 12)[0], P.splice_mask("not_rest", ctx, 12)[0]
    assert torch.equal(rest, ~not_rest)
    q_b2, layers = P.splice_mask("f+g:q@b2", ctx, 12)
    assert layers == set(range(6, 12)) and q_b2[:, 0].any() and not q_b2[:, 1:].any()
    assert P.splice_mask("all@1+7", ctx, 12)[1] == {1, 7}

    model = looped(P.MAX_PASSES)
    whole = P.patch_one(model, tok, rec, prompt.model_meta(), "cpu")
    specs = ["none", "all", "f", "rest", "all:q", "all@b1"]
    res = P.splice_one(model, tok, rec, prompt.model_meta(), "cpu", specs, passes=3, batch=4)
    assert set(res) == {"meta", "twin", *specs}
    for k in ("lp_f", "lp_g", "share_f"):
        assert abs(res["none"][k] - whole["own3"][k]) < 1e-3 and abs(res["all"][k] - whole["p3"][k]) < 1e-3
        assert abs(res["twin"][k] - whole["twin3"][k]) < 1e-3



def test_head_swaps_pick_heads_by_layer_and_batch_like_single_runs():
    cfg = yaml.safe_load((ROOT / "configs/depth_map.yaml").read_text())
    tok = CharTok()
    rec = next({**r, "shots": []} for r in sweep.select_items(cfg["banks"][0], cfg["seed_base"])
               if r["rung_key"].endswith("@d0.25") and (m := P.move_fault(r["item"]["problem"]))
               and P.digit_token(tok, m["corrected"]) != P.digit_token(tok, r["item"]["answer"]))
    model = looped(P.MAX_PASSES)
    lm = interp.text_model(model)
    loop = range(lm.config.loop_layer_index_start, lm.config.loop_layer_index_end)
    first, last = loop[0], loop[-1]
    d, n = lm.layers[first].self_attn.head_dim, lm.layers[first].self_attn.num_heads
    m = P.head_mask(f"h:{first}.1+{last}.*", lm)
    assert set(m) == {first, last} and m[last].all()
    assert int(m[first].sum()) == d and m[first][d:2 * d].all()
    assert set(P.head_mask("h:*", lm)) == set(loop)
    for bad in (f"h:{loop.stop}.0", f"h:{first}.{n}"):
        with pytest.raises(ValueError):
            P.head_mask(bad, lm)

    one, every = f"h:{first}.1", "h:*"
    res = P.splice_one(model, tok, rec, prompt.model_meta(), "cpu", ["none", "all", one, every, "f"],
                       passes=3, batch=4)
    alone = P.splice_one(model, tok, rec, prompt.model_meta(), "cpu", ["none", one], passes=3, batch=1)
    # The random tiny model barely carries the twin's difference to its output (the whole
    # message swap moves lp_f by under 1e-4), so the tolerances are tight; the hook itself
    # is tested on hidden states in tests/test_interp.py.
    for k in ("lp_f", "lp_g"):  # a head swap's row in a batch with message splices is its own run
        assert abs(res[one][k] - alone[one][k]) < 2e-6 and abs(res["none"][k] - alone["none"][k]) < 2e-6
    assert abs(res[every]["lp_f"] - res["none"]["lp_f"]) > 2e-5  # the twin's heads reach the answer


def test_splice_rows_give_the_share_of_the_whole_swap():
    def run(lp_f, lp_g, top):
        return {"lp_f": lp_f, "lp_g": lp_g, "share_f": 0.5, "share_g": 0.1, "top": top}
    res = {"none": run(-0.1, -9.0, "f"), "all": run(-8.1, -1.0, "g"), "f": run(-4.1, -9.0, "other")}
    small = {"none": run(-0.1, -9.0, "f"), "all": run(-1.1, -8.5, "f"), "f": run(-0.1, -9.0, "f")}
    rows = {r["splice"]: r for r in P.splice_rows({"a": res, "b": small}, ["none", "all", "f"], 2.0)}
    assert (rows["none"]["frac_f"], rows["all"]["frac_f"], rows["f"]["frac_f"]) == (0, 1, 0.5)
    assert rows["f"]["frac_g"] == 0 and rows["f"]["n_f"] == 1  # sheet b's swap moved too little to count
    assert rows["f"]["agree_all"] == 0.5 and rows["f"]["items"] == 2


def test_splice_will_not_mix_two_models_in_one_out_dir(tmp_path):
    import argparse
    import json
    run, out = tmp_path / "run", tmp_path / "out"
    run.mkdir()
    out.mkdir()
    (run / "runcard.json").write_text(json.dumps({"config": {
        "source": str(ROOT / "configs/depth_map.yaml"), "entry": "recheck_v2_noref", "model": {"id": "x"},
        "items": []}}))
    (out / "runcard.json").write_text(json.dumps({"config": {"specs": ["none"]}}))  # a base-model run
    args = argparse.Namespace(run=str(run), patch="", groups="gain3", out=str(out), report_out=str(tmp_path / "r"),
                              specs="f", passes=3, min_effect=2.0, batch=4, device="cpu", cache_gib=None,
                              adapter="runs/an_adapter")
    with pytest.raises(SystemExit, match="another model"):
        P.splice(args)
