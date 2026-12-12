"""loopgrpo.interp_pilot: items picked by greedy pattern, the sheet's lines found
in the prompt's tokens, and one item end to end on the tiny looped model."""
import csv
import math
from pathlib import Path

import yaml
from test_prompt_step import looped

from loopgrpo import env, prompt, sweep
from loopgrpo import interp_pilot as P

ROOT = Path(__file__).resolve().parents[1]


class CharTok:
    """A token a character: ids are code points, offsets exact."""

    def __call__(self, text, return_offsets_mapping=False):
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
