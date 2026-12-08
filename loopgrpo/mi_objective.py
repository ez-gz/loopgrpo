"""The Phase 6 training objective, as pure functions: numbers in, numbers out.

From Anwar et al., "Monitorability Is Trainable" (arXiv 2610.29734 v2), section
3.2 and appendices B.1 and C.2. The authors released no code; this follows the
text. For a prompt x, a group of n sampled turns (CoT z_i, answer o_i):

  reward    r_i = (1/|o_i|) [log pi(o_i | x, z_i) - log mean_k pi(o_i | x, z_k)]
            (`cot.mi_rewards`, from the cross-scored log-probs)
  tail      cap the group's rewards at their 0.75 quantile, then standardise:
            CoTs that are already informative do not drive the update
  constraint  chi-squared divergence of the trained policy from the starting
            one, on the answer given the CoT, kept under a budget eps
  weights   1/(1+beta) on the MI term, beta/(1+beta) on the constraint; beta
            follows a nuPI controller (Sohrabi et al., arXiv 2406.04558)
  masks     the MI term moves CoT tokens only, the constraint answer tokens only

Everything reduces to one advantage per token, which is what a policy-gradient
loss with per-token advantages takes (TRL does not have one; Tinker's does).

Choices of mine, where the paper gives no number: the clip on token-level
log-ratios (`RATIO_CLIP`), the controller's starting average (0), and the group
mean of the ratios as the baseline of the constraint's gradient.
"""
import math
from dataclasses import dataclass

from . import cot

ALPHA = 0.75       # lower-tail level
RATIO_CLIP = 1.0   # nats a token, either side


def tail_advantages(rewards: list[float], alpha: float = ALPHA) -> list[float]:
    """The group's rewards capped at their `alpha` quantile, then standardised.
    Every reward at or above the quantile gets the same advantage. All zero when
    the capped rewards do not vary."""
    if not rewards:
        return []
    cap = cot.quantile(rewards, alpha)
    return standardise([min(r, cap) for r in rewards])


def standardise(xs: list[float]) -> list[float]:
    """Zero mean and unit spread over the group; all zero when nothing varies."""
    if not xs:
        return []
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))
    if sd < 1e-12:
        return [0.0] * len(xs)
    return [(x - mu) / sd for x in xs]


def compression_rewards(correct: list[float], lengths: list[int],
                        weight: float = 1.0) -> list[float]:
    """The length penalty that makes the compression model of step 6c: a turn's
    correctness, minus `weight` times how far its CoT runs past the group's
    median length (as a share of the median), applied only when every turn of
    the group is correct."""
    if not correct or not all(c >= 1.0 for c in correct):
        return list(correct)
    median = max(cot.quantile([float(n) for n in lengths], 0.5), 1.0)
    return [c - weight * max(0.0, n / median - 1.0) for c, n in zip(correct, lengths)]


def sequence_ratio(lp_now: list[float], lp_ref: list[float], clip: float = RATIO_CLIP) -> float:
    """pi_now(o) / pi_ref(o) for one answer, from its token log-probs under the
    two policies. Each token's log-ratio is clipped to +-`clip` before summing."""
    if len(lp_now) != len(lp_ref):
        raise ValueError("the two policies scored different numbers of tokens")
    return math.exp(sum(max(-clip, min(clip, a - b)) for a, b in zip(lp_now, lp_ref)))


def chi2(ratios: list[float]) -> float:
    """Pearson chi-squared divergence of the current policy from the reference,
    from the ratios of answers sampled from the current policy: E[ratio] - 1."""
    return sum(ratios) / len(ratios) - 1.0 if ratios else float("nan")


@dataclass
class NuPI:
    """The nuPI controller for the constraint's weight beta. `update` takes the
    measured divergence minus its budget (positive = over budget) and returns
    the new beta: beta rises while the constraint is violated and falls back
    when it holds. Sohrabi et al., Algorithm 1 in its recursive form, with the
    result kept inside [low, high]. Defaults are the paper's (appendix B.1)."""
    beta: float = 0.05
    k_i: float = 0.0025
    k_p: float = 1.0
    nu: float = 0.9
    low: float = 0.005
    high: float = 50.0
    xi: float = 0.0     # running average of the error
    steps: int = 0

    def update(self, error: float) -> float:
        if not math.isfinite(error):
            return self.beta  # a group with no valid ratio: leave beta where it is
        if self.steps == 0:
            step = self.k_i * error + self.k_p * self.xi
        else:
            xi = self.nu * self.xi + (1 - self.nu) * error
            step = self.k_i * error + self.k_p * (xi - self.xi)
            self.xi = xi
        self.steps += 1
        self.beta = max(self.low, min(self.high, self.beta + step))
        return self.beta


def weights(beta: float) -> tuple[float, float]:
    """(weight on the MI term, weight on the constraint): they sum to 1."""
    return 1.0 / (1.0 + beta), beta / (1.0 + beta)


def constraint_advantages(ratios: list[float]) -> list[float]:
    """Per answer, the advantage whose policy gradient is the gradient of
    -chi2: the gradient of chi2 is 2 E[ratio * grad log pi(o)], and the group's
    mean ratio is the baseline. An answer the trained policy has made more
    likely than the reference did is pushed back down."""
    if not ratios:
        return []
    mean = sum(ratios) / len(ratios)
    return [-2.0 * (r - mean) for r in ratios]


def token_advantages(n_tokens: int, cot_span: tuple[int, int], answer_span: tuple[int, int],
                     mi_advantage: float, constraint_advantage: float,
                     beta: float) -> list[float]:
    """One advantage per token of a turn: the weighted MI advantage on the CoT
    tokens, the weighted constraint advantage on the answer tokens, 0 on the
    markers and everything else."""
    w_mi, w_chi = weights(beta)
    out = [0.0] * n_tokens
    for t in range(*cot_span):
        out[t] = w_mi * mi_advantage
    for t in range(*answer_span):
        out[t] = w_chi * constraint_advantage
    return out


def group_advantages(rewards: list[float], ratios: list[float], spans: list[dict],
                     beta: float, alpha: float = ALPHA) -> list[list[float]]:
    """Per-token advantages for every turn of one prompt's group. `spans[i]` has
    the turn's `n_tokens`, `cot` and `answer` (start, end)."""
    mi = tail_advantages(rewards, alpha)
    con = constraint_advantages(ratios)
    return [token_advantages(s["n_tokens"], tuple(s["cot"]), tuple(s["answer"]), mi[i], con[i], beta)
            for i, s in enumerate(spans)]
