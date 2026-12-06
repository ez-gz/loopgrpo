"""Check a training run's rollouts in Weave: all present, every field filled.

    uv run --group train python scripts/check_weave.py sparc/loopgrpo phase2_small 6400 \
        --out results/phase2/weave_check.json

Counts the `rollout` calls whose `run` input is the run name, compares the
count with the number expected (steps x prompts per step x group size), and
lists any call with an empty field. Exits 1 on a mismatch or an empty field.
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import weave

INPUTS = ("item_id", "bank", "rung", "passes", "prompt", "completion", "answer_text")
OUTPUTS = ("predicted", "reward")


def empty(v) -> bool:
    return v is None or (isinstance(v, str) and v == "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("project")
    p.add_argument("run")
    p.add_argument("expected", type=int)
    p.add_argument("--out", help="write the result as JSON, for the gate report")
    p.add_argument("--since", type=datetime.fromisoformat,
                   help="count only calls started at or after this time (ISO 8601 with "
                        "offset), to leave out an earlier attempt under the same run name")
    args = p.parse_args()
    project, run, expected = args.project, args.run, args.expected
    client = weave.init(project)
    calls = client.get_calls(
        query={"$expr": {"$eq": [{"$getField": "inputs.run"}, {"$literal": run}]}},
        columns=["op_name", "inputs", "output", "started_at"])
    n, earlier, missing = 0, 0, Counter()
    for c in calls:
        if "/op/rollout:" not in c.op_name:
            continue
        if args.since and c.started_at < args.since:
            earlier += 1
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
          f"empty fields: {dict(missing) or 'none'}; {earlier} from before --since left out")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"project": project, "run": run, "found": n, "expected": expected,
             "missing": dict(missing), "earlier_attempt": earlier}, indent=2) + "\n")
    sys.exit(0 if n == expected and not missing else 1)


if __name__ == "__main__":
    main()
