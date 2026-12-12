"""The prompt-once trainer's loop: how a step draws prompts, the stream it
draws them from, the screen that filters that stream, and checkpoints."""
import csv

import pytest
import torch

from loopgrpo.train_prompt import Stream, fill_step, load_checkpoint, save_checkpoint, screen


@pytest.mark.parametrize("per_step, limit, counts, drawn, counted", [
    # fixed slice (limit == per_step): exactly per_step drawn, whatever counts
    (4, 4, [1, 1, 1, 1], 4, 4),
    (4, 4, [0, 1, 0, 1], 4, 2),
    (4, 4, [0, 0, 0, 0], 4, 0),
    # dynamic: draw until per_step count, skipping prompts without signal
    (4, 16, [1, 0, 1, 0, 1, 0, 1, 1, 1], 7, 4),
    (2, 16, [0, 0, 0, 1, 1, 1], 5, 2),
    # dynamic, cap hit first
    (4, 6, [0, 1, 0, 0, 1, 0, 1, 1], 6, 2),
    (4, 8, [0] * 10, 8, 0),
])
def test_fill_step_draws_until_per_step_count_or_the_cap(per_step, limit, counts, drawn, counted):
    offered = []

    def use(i):
        offered.append(i)
        return counts[i]

    assert fill_step(0, per_step, limit, use) == (drawn, counted)
    assert offered == list(range(drawn))  # in stream order, none skipped, none repeated


def test_fill_step_resumes_where_the_last_step_stopped():
    counts = [0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1]
    offered, start = [], 0
    for _ in range(3):
        drawn, _ = fill_step(start, 2, 4, lambda i: (offered.append(i), counts[i])[1])
        start += drawn
    assert offered == list(range(start))
    assert start == 3 + 3 + 2


def test_the_stream_runs_in_order_then_reshuffles_each_lap():
    rows = list("abcdefghij")
    s = Stream(rows, seed=7)
    laps = [[s[lap * 10 + j] for j in range(10)] for lap in range(3)]
    assert laps[0] == rows  # the first lap is the stream as before streams cycled
    assert all(sorted(lap) == rows for lap in laps)  # each lap is every row once
    assert laps[1] != rows and laps[2] != laps[1]
    again = Stream(rows, seed=7)  # read out of order, on a fresh object: the same rows
    assert [again[i] for i in (25, 3, 14)] == [laps[2][5], laps[0][3], laps[1][4]]
    assert [Stream(rows, seed=8)[10 + j] for j in range(10)] != laps[1]


def write_screen(path, counts: dict):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["entry", "item_id", "passes", "n_samples", "n_correct"])
        w.writeheader()
        for (item, passes), c in counts.items():
            w.writerow({"entry": "e", "item_id": item, "passes": passes, "n_samples": 8, "n_correct": c})


def test_the_screen_keeps_items_mixed_at_any_screened_depth(tmp_path):
    counts = {}
    for i in range(2000):
        for p in (1, 3, 5, 6):
            counts[(f"x{i}", p)] = 0  # all wrong at every depth
    counts[("x0", 3)] = 4  # mixed at one screened depth
    counts[("x1", 1)] = 8  # all right at one depth, wrong elsewhere: no group is mixed
    counts[("x2", 6)] = 4  # mixed only at an unscreened depth
    path = tmp_path / "items.csv"
    write_screen(path, counts)
    recs = [{"item": {"item_id": f"x{i}"}} for i in range(2000)]
    spec = {"items": str(path), "passes": [1, 3, 5], "keep_no_signal": 0.15}
    kept = screen(recs, spec)
    assert kept["x0"] == "mixed"
    assert set(kept.values()) == {"mixed", "no_signal"} and list(kept.values()).count("mixed") == 1
    assert 0.12 < len(kept) / 2000 < 0.18  # the hashed share of the rest
    assert screen(recs, spec) == kept  # the same share every time
    assert set(screen(recs, {**spec, "keep_no_signal": 0.0})) == {"x0"}


def test_the_screen_refuses_items_it_has_not_screened(tmp_path):
    path = tmp_path / "items.csv"
    write_screen(path, {("a", 1): 3, ("a", 3): 3, ("a", 5): 3, ("b", 1): 3, ("b", 3): 3})
    recs = [{"item": {"item_id": i}} for i in ("a", "b")]
    with pytest.raises(SystemExit, match="1 of 2 items lack a screen"):
        screen(recs, {"items": str(path), "passes": [1, 3, 5], "keep_no_signal": 0.15})


def test_a_resumed_run_matches_one_that_never_stopped(tmp_path):
    """Two steps, a checkpoint, and two more on freshly built objects give the
    weights four uninterrupted steps give: dropout draws from torch's global
    generator and the data from the sampler, so both must be restored."""
    def build():
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Dropout(0.5), torch.nn.Linear(16, 1))
        model[0].bias.requires_grad_(False)  # a frozen weight is not saved and not touched
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        return model, opt, torch.Generator().manual_seed(0)

    def step(model, opt, sampler):
        x = torch.randn(8, 4, generator=sampler)
        model(x).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()

    straight = build()
    for _ in range(4):
        step(*straight)

    first = build()
    for _ in range(2):
        step(*first)
    save_checkpoint(tmp_path / "checkpoint.pt", *first, {"step": 2, "history": [1, 2]})
    resumed = build()
    torch.randn(5)  # the process that resumes has drawn other random numbers since
    assert load_checkpoint(tmp_path / "checkpoint.pt", *resumed) == {"step": 2, "history": [1, 2]}
    for _ in range(2):
        step(*resumed)
    for a, b in zip(straight[0].parameters(), resumed[0].parameters(), strict=True):
        assert torch.equal(a, b)
    assert not (tmp_path / "checkpoint.tmp").exists()
