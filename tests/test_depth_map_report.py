"""scripts/depth_map_report.contract_picks: docs/contract_week2.md's rung rules."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "depth_map_report", Path(__file__).parent.parent / "scripts" / "depth_map_report.py")
dm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dm)

NOREF, REF = "recheck_v2_noref", "recheck_v2_ref"


def cells(entry, rung, greedy, mixed, majority=0.0):
    """Summary rows at passes 1, 3, 5 from per-pass greedy accuracy and mixed rate."""
    return [{"entry": entry, "rung": rung, "passes": str(p), "greedy_accuracy": str(g),
             "reward_mixed": str(m), "majority_rate": str(majority)}
            for p, g, m in zip((1, 3, 5), greedy, mixed)]


def sheet(entry, n, greedy, mixed):
    return {"rows": cells(entry, f"{entry}@{n}", greedy, mixed), "lines": {(entry, f"{entry}@{n}"): n}}


def build(*parts):
    rows, lines = [], {}
    for p in parts:
        rows += p["rows"]
        lines |= p.get("lines", {})
    return rows, lines


CASES = [
    # name, parts, train, primary, chain, max_draws
    ("3-line sheets never train, 4-line ones do but are never primary",
     [sheet(NOREF, 3, (.2, .6, .6), (.6, .6, .6)), sheet(NOREF, 4, (.1, .6, .6), (.5, .5, .5))],
     [(NOREF, f"{NOREF}@4")], [], [], 16),
    ("a rung with no signal at any depth stays out",
     [sheet(NOREF, 22, (0, 0, .02), (0, .05, .15)), sheet(NOREF, 6, (0, .4, .5), (.25, .6, .6))],
     [(NOREF, f"{NOREF}@6")], [(NOREF, f"{NOREF}@6")], [], 32),
    ("primary is the top three 6+ line gains, fewer lines first on ties",
     [sheet(NOREF, 6, (0, .44, .56), (.4, .5, .5)), sheet(NOREF, 8, (.1, .45, .52), (.4, .5, .5)),
      sheet(REF, 6, (.1, .45, .35), (.4, .5, .5)), sheet(NOREF, 14, (0, .23, .33), (.4, .5, .5)),
      sheet(REF, 8, (.02, .1, .19), (.4, .5, .5))],
     [(NOREF, f"{NOREF}@6"), (NOREF, f"{NOREF}@8"), (REF, f"{REF}@6"), (NOREF, f"{NOREF}@14"),
      (REF, f"{REF}@8")],
     [(NOREF, f"{NOREF}@6"), (REF, f"{REF}@6"), (NOREF, f"{NOREF}@8")], [], 24),
    ("chain step counts join the stream only past the majority margin",
     [sheet(NOREF, 6, (0, .4, .5), (.5, .5, .5)),
      {"rows": cells("chain", "h2", (.5, .7, .7), (.5, .5, .5), majority=.5)},
      {"rows": cells("chain", "h6", (.3, .4, .44), (.5, .5, .5), majority=.3)}],
     [(NOREF, f"{NOREF}@6")], [(NOREF, f"{NOREF}@6")], [("chain", "h2")], 16),
    ("one chain step is not serial, however far past the margin",
     [sheet(NOREF, 6, (0, .4, .5), (.5, .5, .5)),
      {"rows": cells("chain", "chain:h1", (.65, .54, .65), (.67, .56, .57), majority=.17)}],
     [(NOREF, f"{NOREF}@6")], [(NOREF, f"{NOREF}@6")], [], 16),
    ("pass counts week 2 does not use never pick a rung",
     [sheet(NOREF, 6, (0, .4, .5), (.5, .5, .5)),
      {"rows": sheet(REF, 14, (0, .06, .11), (.03, .03, .16))["rows"]
       + [{"entry": REF, "rung": f"{REF}@14", "passes": "6", "greedy_accuracy": ".2",
           "reward_mixed": ".4", "majority_rate": "0"}],
       "lines": {(REF, f"{REF}@14"): 14}}],
     [(NOREF, f"{NOREF}@6")], [(NOREF, f"{NOREF}@6")], [], 16),
    ("no stream at all means the cap", [sheet(NOREF, 3, (.2, .6, .6), (.6, .6, .6))], [], [], [], 32),
]


@pytest.mark.parametrize("name,parts,train,primary,chain,draws", CASES, ids=[c[0] for c in CASES])
def test_contract_picks(name, parts, train, primary, chain, draws):
    got = dm.contract_picks(*build(*parts))
    assert got["train"] == train
    assert got["primary"] == primary
    assert got["chain"] == chain
    assert got["max_draws"] == draws
