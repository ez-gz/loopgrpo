"""Behaviour metrics for rollouts, shared by the Phase 1 sweep and RL logging.

A gain only counts if these rates did not move with it: a policy that wins by
echoing a few-shot answer or by changing format has not learned to reason.
"""
import re
from collections import defaultdict

from . import env

# A unit of 1-8 characters repeated at least 3 times over at least 9 characters:
# the harness's `257257257...` loops, not an ordinary number such as 1,000,000.
_REPEAT = re.compile(r"(\S{1,8}?)\1{2,}")


def is_repetition(answer_text: str) -> bool:
    t = "".join(answer_text.split())
    return any(len(m.group(0)) >= 9 for m in _REPEAT.finditer(t))


def score(answer_text: str, item: dict, shots: list[dict]) -> dict:
    """Per-sample verdicts for an answer block (already cut at the block boundary).

    `shot_echo` follows the harness: the answer is one of the shown shots'
    answers, judged by its grader. Banks with a tiny answer space (sudoku
    digits) echo by chance, so read that rate against the base model's.
    """
    g = env.G.grade(answer_text, item)
    return {
        "predicted": g["predicted"],
        "reward": 1.0 if g["is_correct"] else 0.0,
        "parsed": g["predicted"] is not None,
        "shot_echo": any(env.G.grade(answer_text, s)["is_correct"] for s in shots),
        "repetition": is_repetition(answer_text),
    }


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(rows: list[dict]) -> dict:
    """Rates over sample rows (each: item_id, reward, predicted, parsed, thought,
    shot_echo, repetition, n_tokens). All rates are fractions in [0, 1].

    `reward_mixed` is the GRPO signal: the share of items whose samples do not
    all earn the same reward. `answers_differ` counts items with more than one
    distinct answer, which is necessary for signal but not sufficient.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[r["item_id"]].append(r)
    return {
        "n_items": len(groups),
        "n_samples": len(rows),
        "accuracy": _mean(r["reward"] for r in rows),
        "reward_mixed": _mean(len({r["reward"] for r in g}) > 1 for g in groups.values()),
        "answers_differ": _mean(len({str(r["predicted"]) for r in g}) > 1
                                for g in groups.values()),
        "thinking_after_answer": _mean(r["thought"] for r in rows),
        "shot_echo": _mean(r["shot_echo"] for r in rows),
        "repetition": _mean(r["repetition"] for r in rows),
        "parsed": _mean(r["parsed"] for r in rows),
        "clean": _mean(r["parsed"] and not r["repetition"] for r in rows),
        "mean_tokens": _mean(r["n_tokens"] for r in rows),
    }
