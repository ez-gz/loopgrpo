import math
import random

import pytest

from loopgrpo import mi_objective as M


def test_tail_advantages_ignore_differences_among_the_informative():
    adv = M.tail_advantages([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 5.0, 50.0])
    assert abs(sum(adv)) < 1e-9
    assert sum(a * a for a in adv) / len(adv) == pytest.approx(1.0)
    assert adv[-1] == adv[-2]            # both above the 0.75 quantile: the same advantage
    assert adv[0] == min(adv) < 0 < adv[-1]
    assert adv == sorted(adv)
    assert M.tail_advantages([0.3] * 8) == [0.0] * 8
    assert M.tail_advantages([]) == []
    # With no tail focus the largest reward stands out again.
    plain = M.tail_advantages([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 5.0, 50.0], alpha=1.0)
    assert plain[-1] > plain[-2]


def test_sequence_ratio_clips_each_token():
    assert M.sequence_ratio([-1.0, -2.0], [-1.0, -2.0]) == 1.0
    assert M.sequence_ratio([-0.5, -2.0], [-1.0, -2.2]) == pytest.approx(math.exp(0.7))
    assert M.sequence_ratio([0.0, 0.0], [-9.0, -0.5], clip=1.0) == pytest.approx(math.exp(1.5))
    assert M.sequence_ratio([-9.0], [0.0], clip=1.0) == pytest.approx(math.exp(-1.0))
    with pytest.raises(ValueError):
        M.sequence_ratio([0.0], [0.0, 0.0])


def _softmax(logits):
    m = max(logits)
    z = [math.exp(x - m) for x in logits]
    return [x / sum(z) for x in z]


def _chi2_exact(logits, ref):
    return sum(p * p / q for p, q in zip(_softmax(logits), ref)) - 1.0


def test_chi2_is_the_mean_ratio_minus_one():
    logits, ref = [0.3, -0.2, 1.1, 0.0], _softmax([0.0, 0.5, 0.2, -0.4])
    p = _softmax(logits)
    assert M.chi2([1.0, 1.0, 1.0]) == 0.0
    # Sampling answers from the current policy: the estimate converges on the exact value.
    rng = random.Random(0)
    draws = rng.choices(range(4), weights=p, k=200_000)
    est = M.chi2([p[o] / ref[o] for o in draws])
    assert est == pytest.approx(_chi2_exact(logits, ref), abs=0.01)
    assert math.isnan(M.chi2([]))


def test_constraint_advantages_give_the_gradient_of_minus_chi2():
    """Exact expectation over a 4-answer policy: E[advantage * grad log pi(o)]
    equals minus the gradient of chi-squared, found by finite differences."""
    logits, ref = [0.3, -0.2, 1.1, 0.0], _softmax([0.0, 0.5, 0.2, -0.4])
    p = _softmax(logits)
    ratio = [p[o] / ref[o] for o in range(4)]
    mean = sum(p[o] * ratio[o] for o in range(4))            # the baseline, in expectation
    adv = [-2.0 * (ratio[o] - mean) for o in range(4)]
    for j in range(4):
        # d log pi(o) / d logit_j = 1[o == j] - p_j
        pg = sum(p[o] * adv[o] * ((o == j) - p[j]) for o in range(4))
        h = 1e-6
        up = [x + h * (i == j) for i, x in enumerate(logits)]
        dn = [x - h * (i == j) for i, x in enumerate(logits)]
        grad = (_chi2_exact(up, ref) - _chi2_exact(dn, ref)) / (2 * h)
        assert pg == pytest.approx(-grad, abs=1e-6)
    # In a sampled group the baseline is the group's own mean.
    assert M.constraint_advantages([1.0, 1.0]) == [0.0, 0.0]
    assert M.constraint_advantages([2.0, 1.0, 0.0]) == [-2.0, 0.0, 2.0]
    assert M.constraint_advantages([]) == []


def test_nupi_matches_the_closed_form_of_its_paper():
    rng = random.Random(1)
    errors = [rng.uniform(-1, 1) for _ in range(40)]
    c = M.NuPI(beta=5.0, k_i=0.01, k_p=0.5, nu=0.9, low=-1e9, high=1e9)
    xi = 0.0
    for t, e in enumerate(errors):
        got = c.update(e)
        if t >= 1:
            xi = 0.9 * xi + 0.1 * e
        # theta_{t+1} = theta_0 + k_p * xi_t + k_i * sum of the errors so far
        assert got == pytest.approx(5.0 + 0.5 * xi + 0.01 * sum(errors[: t + 1]))


def test_nupi_raises_beta_while_over_budget_and_stays_in_range():
    c = M.NuPI()
    start = c.beta
    for _ in range(50):
        c.update(2.0)                    # the divergence is 2 over its budget
    assert c.beta > start
    high = c.beta
    for _ in range(400):
        c.update(-1.0)                   # back under budget
    assert c.beta < high and c.beta == c.low
    for _ in range(100_000):
        c.update(100.0)
    assert c.beta == c.high
    assert c.update(float("nan")) == c.high  # nothing measured: unchanged


def test_token_advantages_keep_the_two_terms_on_their_own_tokens():
    # A turn of 10 tokens: markers at 0, 1 and 5, 6, 7; CoT 2..5; answer 8..10.
    adv = M.token_advantages(10, (2, 5), (8, 10), mi_advantage=1.5, constraint_advantage=-0.4,
                             beta=1.0)
    assert adv == [0, 0, 0.75, 0.75, 0.75, 0, 0, 0, -0.2, -0.2]
    w_mi, w_chi = M.weights(0.05)
    assert w_mi + w_chi == pytest.approx(1.0) and w_chi == pytest.approx(0.05 / 1.05)


def test_group_advantages_put_it_together():
    spans = [{"n_tokens": 6, "cot": [1, 3], "answer": [4, 6]}] * 4
    out = M.group_advantages([0.0, 0.2, 0.4, 0.6], [1.0, 1.0, 1.0, 1.0], spans, beta=0.05)
    assert all(row[0] == row[3] == 0.0 and row[4] == row[5] == 0.0 for row in out)
    assert out[0][1] < 0 < out[3][1] and out[0][1] == out[0][2]
    # An answer the trained policy now prefers over the reference is pushed back.
    out = M.group_advantages([0.1] * 4, [3.0, 1.0, 1.0, 1.0], spans, beta=1.0)
    assert out[0][4] < 0 < out[1][4] and all(row[1] == 0.0 for row in out)


def test_compression_penalises_only_the_long_cots_of_an_all_correct_group():
    assert M.compression_rewards([1.0] * 4, [100, 200, 300, 400]) == pytest.approx([1.0, 1.0, 0.8, 0.4])
    assert M.compression_rewards([1.0] * 4, [100, 200, 300, 400], weight=0.5)[3] == pytest.approx(0.7)
    # One wrong turn: correctness alone, however long the CoTs are.
    assert M.compression_rewards([1.0, 0.0, 1.0, 1.0], [100, 200, 300, 400]) == [1.0, 0.0, 1.0, 1.0]
    assert M.compression_rewards([], []) == []
    assert M.standardise([2.0, 2.0]) == [0.0, 0.0]
    assert M.standardise([1.0, 3.0]) == pytest.approx([-1.0, 1.0])
