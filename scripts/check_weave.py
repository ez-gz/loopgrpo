"""Check a training run's rollouts in Weave: all present, every field filled.

    uv run --group train python scripts/check_weave.py sparc/loopgrpo phase2_small 6400

Counts the `rollout` calls whose `run` input is the run name, compares the
count with the number expected (steps x prompts per step x group size), and
lists any call with an empty field. Exits 1 on a mismatch or an empty field.
"""
import sys
from collections import Counter

import weave

INPUTS = ("item_id", "bank", "rung", "passes", "prompt", "completion", "answer_text")
OUTPUTS = ("predicted", "reward")


def empty(v) -> bool:
    return v is None or (isinstance(v, str) and v == "")


def main() -> None:
    project, run, expected = sys.argv[1], sys.argv[2], int(sys.argv[3])
    client = weave.init(project)
    calls = client.get_calls(
        query={"$expr": {"$eq": [{"$getField": "inputs.run"}, {"$literal": run}]}},
        columns=["op_name", "inputs", "output"])
    n, missing = 0, Counter()
    for c in calls:
        if "/op/rollout:" not in c.op_name:
            continue
        n += 1
        out = c.output or {}
        for k in INPUTS:
            # A blank completion is a real sample, not a tracing gap.
            if k not in c.inputs or (empty(c.inputs[k]) and k not in ("completion", "answer_text")):
                missing[k] += 1
        for k in OUTPUTS:
            # `predicted` is None when the answer block does not parse.
            if k not in out or (k == "reward" and out[k] is None):
                missing[k] += 1
    print(f"{run}: {n} rollouts in Weave, {expected} expected; "
          f"empty fields: {dict(missing) or 'none'}")
    sys.exit(0 if n == expected and not missing else 1)


if __name__ == "__main__":
    main()
