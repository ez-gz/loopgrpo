"""scripts/week2_summary.py: the contract's contrasts on hand-counted items."""
import importlib.util
import json
import random
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "week2_summary", Path(__file__).parent.parent / "scripts" / "week2_summary.py")
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)

POOL = [f"a{i}" for i in range(10)]   # the primary rung
OTHER = [f"b{i}" for i in range(10)]  # a rung outside the pool: every model right on all of it
GROUP = {i: "rung_a" for i in POOL} | {i: "rung_b" for i in OTHER}


def first(n: int) -> dict[str, float]:
    """The first n pool items right, the rest wrong; the other rung all right."""
    return {i: float(k < n) for k, i in enumerate(POOL)} | {i: 1.0 for i in OTHER}


SEEDS = {("base", 1): [first(2)], ("base", 3): [first(6)],
         ("rl1", 1): [first(4), first(6)], ("rl3", 3): [first(7)], ("sup3", 3): [first(9)]}


@pytest.fixture(scope="module")
def contrasts():
    _, rows = ws.summarize(SEEDS, GROUP, ["rung_a"], random.Random(0))
    return {(r["contrast"], r.get("objective")): r for r in rows}


@pytest.mark.parametrize("name,objective,value", [
    ("H1 gain at 3", "rl", 0.1),
    ("H1 gain at 3", "sup", 0.3),
    ("H2a closure", "rl", 0.75),           # (0.5 - 0.2) / (0.6 - 0.2), rl1 averaged over seeds
    ("H2a gap after training", "rl", 0.2),
    ("H2 g3 - g1", "rl", -0.2),            # (0.7 - 0.6) - (0.5 - 0.2)
    ("gain rl1@1", "rl", 0.3),
    ("spread rl1@1", None, 0.1414),        # SD of 0.2 and 0.4
])
def test_contrast_values(contrasts, name, objective, value):
    assert contrasts[(name, objective)]["value"] == pytest.approx(value, abs=1e-4)
    assert contrasts[(name, objective)]["n"] == len(POOL)


def test_contrasts_without_their_cells_are_left_out(contrasts):
    names = {n for n, _ in contrasts}
    assert "H2b unlock g5 - g3" not in names and "H3 transfer" not in names
    assert ("H2a closure", "sup") not in contrasts  # no sup1 arm


def test_interval_brackets_the_value(contrasts):
    r = contrasts[("H2a closure", "rl")]
    assert r["lo"] <= r["value"] <= r["hi"]


def test_load_refuses_rows_for_other_items(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "tf_p3.jsonl").write_text(json.dumps({"item_id": "zz", "reward": 1}) + "\n")
    with pytest.raises(SystemExit):
        ws.load(tmp_path, {"rl3": ["run"]}, set(GROUP))


def test_load_keeps_only_pass_counts_every_seed_has(tmp_path):
    for d, ks in (("s0", (1, 3)), ("s1", (1,))):
        (tmp_path / d).mkdir()
        for k in ks:
            (tmp_path / d / f"tf_p{k}.jsonl").write_text(
                "".join(json.dumps({"item_id": i, "reward": 1}) + "\n" for i in GROUP))
    seeds = ws.load(tmp_path, {"rl1": ["s0", "s1"]}, set(GROUP))
    assert set(seeds) == {("rl1", 1)} and len(seeds[("rl1", 1)]) == 2


def test_a_log_probability_metric_keeps_items_every_cell_has(tmp_path):
    for d, k, missing in (("base", 3, "a0"), ("rl3", 3, "a1")):
        (tmp_path / d).mkdir()
        rows = [{"item_id": i, "reward": 1, "gold_first_lp": None if i == missing else -1.0 + (d == "rl3")}
                for i in GROUP]
        (tmp_path / d / f"tf_p{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    seeds = ws.load(tmp_path, {"base": ["base"], "rl3": ["rl3"]}, set(GROUP), "gold_first_lp")
    assert len(seeds[("base", 3)][0]) == len(GROUP) - 1
    _, rows = ws.summarize(seeds, GROUP, ["rung_a"], random.Random(0))
    gain = next(r for r in rows if r["contrast"] == "gain rl3@3")
    assert gain["n"] == len(POOL) - 2 and gain["value"] == pytest.approx(1.0)
