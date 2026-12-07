"""The environment: generator item -> prompt, completion -> reward.

Everything here delegates to nocot-bench so training and its eval cannot drift:
items come from its generators, the conversation from `nocot.run.build_messages`,
the verdict from `nocot.grade.grade`.
"""
import dataclasses
import hashlib
import importlib
import json
from functools import lru_cache

from . import _nocot, prompt

_nocot.ensure()
from nocot import grade as G
from nocot import run as R

# Training and sweep seeds start here so they never collide with a shipped bank.
TRAIN_SEED_BASE = 10_000
K_SHOT = R.DEFAULT_K_SHOT


def _norm(s: str) -> str:
    return " ".join(s.split())


def problem_key(item: dict) -> str:
    """An item's problem text, normalised: equal keys are the same problem."""
    return _norm(item["problem"])


@lru_cache
def sealed_problems(bank: str) -> frozenset[str]:
    """Every problem text in the sealed bank (shots and evals), normalised."""
    try:
        shots, evals = G.load_bank(bank)
    except FileNotFoundError as e:
        raise RuntimeError("sealed banks are not unpacked: run scripts/setup.sh") from e
    return frozenset(_norm(r["problem"]) for r in shots + evals if r.get("problem"))


@lru_cache
def _generate(bank: str, preset: str, seed: int, knobs_json: str) -> tuple[tuple, tuple]:
    mod = importlib.import_module(f"datagen.banks.{bank}")
    cfg = getattr(mod, preset.upper())
    knobs = json.loads(knobs_json)
    if knobs:
        cfg = dataclasses.replace(cfg, **knobs)
    tag = f"{bank}/{preset}"
    if knobs:
        tag += "+" + hashlib.sha1(knobs_json.encode()).hexdigest()[:8]
    sealed = sealed_problems(bank)
    shots, evals = [], []
    for it in mod.generate(config=cfg, seed=seed):
        d = it.to_dict()
        d["item_id"] = f"{tag}/s{seed}/{d['problem_number']}"
        if _norm(d["problem"]) in sealed:
            continue  # tiny grids can repeat a sealed item by chance
        (shots if d["split"] == "shot" else evals).append(d)
    return tuple(shots), tuple(evals)


def _gen(bank, preset, seed, knobs):
    if seed < TRAIN_SEED_BASE:
        raise ValueError(f"seed {seed} < {TRAIN_SEED_BASE}: reserved for shipped banks")
    return _generate(bank, preset, seed, json.dumps(knobs or {}, sort_keys=True))


def make_items(bank: str, preset: str = "shipped", seed: int = TRAIN_SEED_BASE,
               knobs: dict | None = None) -> list[dict]:
    """Fresh scored items in the datagen schema, plus a stable `item_id`.

    `knobs` overrides fields of the bank's preset `Config`. Items whose text
    equals a sealed item's are dropped.
    """
    return [dict(d) for d in _gen(bank, preset, seed, knobs)[1]]


def make_shots(bank: str, preset: str = "shipped", seed: int = TRAIN_SEED_BASE,
               knobs: dict | None = None) -> list[dict]:
    """The generator's own few-shot demonstrations for that seed.

    Training prompts use these, not the sealed bank's shots: same format, and no
    sealed benchmark text ever enters a training prompt.
    """
    return [dict(d) for d in _gen(bank, preset, seed, knobs)[0]][:K_SHOT]


def build_messages(item: dict, shots: list[dict]) -> list[dict]:
    """The harness's own conversation: K-shot turns, then the `Answer:` prefill."""
    return R.build_messages(item, shots, True)


def answer_segment(completion: str, markers: tuple[str, ...] | None = None) -> str:
    """The answer block: the completion up to the first block boundary.

    A reply that answers and then opens a thinking block is graded on the
    answer alone. Markers come from the tokenizer config, never hardcoded.
    """
    if markers is None:
        markers = prompt.model_meta().cut_markers
    cut = len(completion)
    for m in markers:
        i = completion.find(m)
        if i != -1:
            cut = min(cut, i)
    return completion[:cut]


def grade(completion: str, item: dict) -> dict:
    """`nocot.grade.grade` on the answer block: {"predicted", "is_correct", "scorer"}."""
    return G.grade(answer_segment(completion), item)


def reward(completion: str, item: dict) -> float:
    """1.0 if the answer block is correct, else 0.0. No format bonus in v1."""
    return 1.0 if grade(completion, item)["is_correct"] else 0.0
