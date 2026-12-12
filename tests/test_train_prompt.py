"""How train_prompt takes prompts off its stream: a fixed slice, or dynamic
sampling up to a cap. A wrong count here would bias every arm comparison."""
import pytest

from loopgrpo.train_prompt import fill_step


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
    rows = list(range(len(counts)))
    offered = []

    def use(row):
        offered.append(row)
        return counts[row]

    assert fill_step(rows, 0, per_step, limit, use) == (drawn, counted)
    assert offered == rows[:drawn]  # in stream order, none skipped, none repeated


def test_fill_step_resumes_where_the_last_step_stopped():
    rows = list(range(12))
    counts = [0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1]
    offered, start = [], 0
    for _ in range(3):
        drawn, _ = fill_step(rows, start, 2, 4, lambda r: (offered.append(r), counts[r])[1])
        start += drawn
    assert offered == list(range(start))
    assert start == 3 + 3 + 2
