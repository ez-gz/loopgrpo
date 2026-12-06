"""Weave tracing: every rollout is one traced call with its reward inside it.

Weave is a training-only dependency. Without it, or before `init`, the ops are
plain functions, so tests and the zero-reward sanity run need no account.
"""
from . import env

try:
    import weave
except ImportError:  # the core install has no weave
    weave = None


def _op(fn):
    return weave.op(fn) if weave else fn


def init(project: str) -> None:
    if weave is None:
        raise RuntimeError("weave is not installed: uv sync --group train")
    weave.init(project)


@_op
def reward(answer_text: str, item: dict) -> dict:
    """The harness's verdict on an answer block."""
    g = env.G.grade(answer_text, item)
    return {"predicted": g["predicted"], "reward": 1.0 if g["is_correct"] else 0.0}


@_op
def rollout(run: str, item_id: str, bank: str, rung: str, passes: int, prompt: str,
            completion: str, answer_text: str, item: dict) -> dict:
    """One sampled completion. `completion` keeps its special tokens;
    `answer_text` is the part that is graded."""
    return reward(answer_text, item)
