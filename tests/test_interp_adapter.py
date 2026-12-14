"""loopgrpo.interp_adapter: conditions on the tiny looped model, and the report's shares."""
import math

import peft
import pytest
from test_interp_pilot import CharTok
from test_interp_probe import records
from test_packed_lora import ATTN, EXPERTS
from test_prompt_step import looped, wake

from loopgrpo import interp_adapter as A
from loopgrpo import interp_probe as Q
from loopgrpo import prompt


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    model = peft.get_peft_model(looped(3), peft.LoraConfig(r=4, lora_alpha=8, target_modules=ATTN,
                                                           target_parameters=EXPERTS))
    wake(model)
    path = str(tmp_path_factory.mktemp("adapter"))
    model.save_pretrained(path)
    return path


def test_each_condition_runs_the_adapter_part_it_names(adapter):
    model, tok = looped(3).eval(), CharTok()
    lays = [Q.prepare(tok, r, prompt.model_meta()) for r in records(3)]
    conds = A.conditions(model.config, ["base", "whole", "pre", "loop", "post", "attn", "experts", "layers:6+7",
                                        "layers:6+7/attn", "layers:6+7/experts"])
    assert conds["loop"][0] == set(range(6, 18)) and conds["layers:6+7"][0] == {6, 7}
    assert conds["layers:6+7/attn"] == ({6, 7}, ("attn",)) and conds["layers:6+7/experts"] == ({6, 7}, ("experts",))
    got = {name: A.run_condition(model, lays, adapter, cond, 3, "cpu", 0, batch=2) for name, cond in conds.items()}
    _, plain = Q.forward(model, lays, 3, "cpu", 0)  # nothing left on: the base model
    for s, p in zip(got["base"], plain, strict=True):
        assert math.isclose(s["lp"], p["lp"], abs_tol=1e-6)
    for name in conds:
        assert len(got[name]) == len(lays)
        if name != "base":
            assert max(abs(s["lp"] - b["lp"]) for s, b in zip(got[name], got["base"], strict=True)) > 1e-4, name


def test_sheets_of_different_lengths_batch_apart_and_keep_their_order(adapter):
    """The Phase-3 recheck set mixes sheets of 3 to 14 lines; a batch must not."""
    import yaml
    from test_interp_probe import ROOT

    from loopgrpo import sweep
    model, tok = looped(3).eval(), CharTok()
    cfg = yaml.safe_load((ROOT / "configs/depth_map.yaml").read_text())
    four = [{**r, "shots": []} for r in sweep.select_items(cfg["banks"][0], cfg["seed_base"])
            if r["rung_key"].endswith("@d0.5")][:1]
    recs = records(2)[:1] + four + records(2)[1:]
    lays = [Q.prepare(tok, r, prompt.model_meta()) for r in recs]
    assert len({len(x["read"]) for x in lays}) == 2
    cond = A.conditions(model.config, ["whole"])["whole"]
    together = A.run_condition(model, lays, adapter, cond, 3, "cpu", 0, batch=3)
    alone = [A.run_condition(model, [x], adapter, cond, 3, "cpu", 0, batch=1)[0] for x in lays]
    for t, a in zip(together, alone, strict=True):
        assert math.isclose(t["lp"], a["lp"], abs_tol=1e-4)


def test_report_rows_give_each_part_its_share_of_the_whole_adapter():
    def st(lp, greedy):
        return {"lp": lp, "greedy": greedy, "first_lp": lp}
    res = {"sheets": [{"item_id": "a", "gpu": {"base": 0, "a1": 1}}, {"item_id": "b", "gpu": {"base": 1, "a1": 1}},
                      {"item_id": "c", "gpu": {"base": 0, "a1": 0}}],
           "conditions": {"base": [st(-4.0, False), st(-0.1, True), st(-3.0, False)],
                          "whole": [st(-0.2, True), st(-0.1, True), st(-1.0, False)],
                          "half": [st(-2.1, False), st(-0.1, True), st(-2.0, False)]},
           "arm": "a1"}
    rows = {r["condition"]: r for r in A.report_rows(res, min_effect=1.0)}
    assert rows["whole"]["share"] == 1.0 and rows["base"]["share"] == 0.0
    assert rows["half"]["share"] == 0.5 and rows["half"]["n_share"] == 2  # sheet b: the adapter moves it < 1 nat
    assert rows["whole"]["fixed"] == 1 and rows["whole"]["broken"] == 0
    agree = {r["condition"]: r for r in A.agreement(res)}
    assert agree["base"]["agree"] == 3 and agree["whole"] == {"condition": "whole", "gpu_arm": "a1", "sheets": 3,
                                                              "agree": 3, "mac_right": 2, "gpu_right": 2}


def test_head_swaps_feed_the_adapters_term_and_do_not_bypass_it(adapter):
    """With an adapter on (packed_lora), swapping in a donor's heads at (layer,
    pass) gives that layer's output projection exactly the donor's output there,
    low-rank term included; and the term is there to feed (it moves that output)."""
    import torch
    from test_interp import ids, record

    from loopgrpo import interp, packed_lora

    model = looped(3).eval()
    o = interp.text_model(model).layers[10].self_attn.o_proj.linear
    key = ("heads", 10, 2)

    def outputs(x, **kw):
        got = []
        h = o.register_forward_hook(lambda m, a, out: got.append(out.detach().clone()))
        rec, _ = record(model, x, **kw)
        h.remove()
        return rec, got  # one per pass

    _, base = outputs(ids(5))
    detach = packed_lora.attach(model, adapter)
    donor, donor_out = outputs(ids(5), capture={key})
    _, swapped = outputs(ids(6), replace={key: donor.messages[key]})
    assert torch.allclose(swapped[1], donor_out[1], atol=1e-6)
    assert not torch.allclose(base[1], donor_out[1], atol=1e-4)
    detach()
    _, again = outputs(ids(5))
    assert torch.equal(again[1], base[1])
