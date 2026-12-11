import pytest

from loopgrpo import env, sheet

PLAN = {"plan": {"recheck_v2:noref": [[0.25, 3, 6], [0.5, 4, 6], [1, 8, 6], [2, 14, 6], [3, 22, 6]],
                 "recheck_v2:ref": [[0.5, 4, 6], [0.75, 6, 6], [1, 8, 6], [2, 14, 6]]}}


def test_every_generated_sheet_has_one_fault_and_its_correction_is_the_answer():
    seen = set()
    for seed in (50_000, 50_001, 50_002):
        for item in env.make_items("recheck_v2", "shipped", seed, PLAN):
            f = sheet.fault(item["problem"])
            assert f["corrected"] == item["answer"], item["item_id"]
            assert f["n_lines"] == item["problem"].count("\nLine ")
            # the generator draws the faulty line from line 3 (or a quarter of the way down) on
            assert max(3, f["n_lines"] // 4) <= f["fault_line"] <= f["n_lines"]
            assert (f["fault_refs"] > 0) == (item["rung"] == "recheck_v2:ref")
            seen.add((item["rung"], f["n_lines"]))
    assert len(seen) == 9


def test_three_line_sheets_always_fault_the_last_line():
    items = env.make_items("recheck_v2", "shipped", 50_003, {"plan": {"recheck_v2:noref": [[0.25, 3, 12]]}})
    assert {sheet.fault(i["problem"])["fault_line"] for i in items} == {3}


def test_a_sheet_with_no_fault_or_two_is_refused():
    clean = "Sheet\n\nLine 1: 2 × 3 = 6\nLine 2: the result of line 1 + 4 = 10\n"
    with pytest.raises(ValueError):
        sheet.fault(clean)
    with pytest.raises(ValueError):
        sheet.fault(clean.replace("= 6", "= 7").replace("= 10", "= 12"))
    one = sheet.fault(clean.replace("= 10", "= 11"))
    assert one == {"n_lines": 2, "fault_line": 2, "fault_op": "+", "fault_refs": 1,
                   "fault_digits": "1x1", "corrected": 10}
