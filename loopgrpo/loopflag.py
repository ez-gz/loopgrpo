"""Loop-flag test: did the pass-count setting actually take effect?

The harness's own check (varloop/g1_gate.py), prompt for prompt: the first 30
GSM8K test questions, zero-shot with the answer prefill, greedy. Answers at 1
and 3 passes must differ on most of them, and 1 pass against itself on almost
none. The harness saw 25 of 30 against 2 of 30.

    python -m loopgrpo.loopflag capture --server URL --passes 1 --out a.jsonl
    python -m loopgrpo.loopflag compare --differ a.jsonl c.jsonl --same a.jsonl b.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

from . import pins, prompt
from .clients.llamacpp import LlamaCpp

N_PROMPTS = 30
MAX_TOKENS = 100
DIFFER_MIN = 0.5  # "most": more than half of the prompts
SAME_MAX = 0.1  # "almost none": at most a tenth


def questions(n: int = N_PROMPTS) -> list[str]:
    path = pins.cache_dir() / "gsm8k" / pins.pins()["GSM8K_SHA"] / "test.jsonl"
    if not path.exists():
        raise SystemExit(f"no GSM8K at {path}: run scripts/setup.sh")
    return [json.loads(line)["question"] for line in path.read_text().splitlines()[:n]]


def messages(question: str) -> list[dict]:
    return [{"role": "user", "content": question + "\nGive only the final number."},
            {"role": "assistant", "content": prompt.PREFILL}]


def capture(args) -> None:
    client = LlamaCpp(args.server, prompt.model_meta())
    client.check_passes(args.passes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    qs = questions(args.n)
    with out.open("w") as fh:
        for i, q in enumerate(qs):
            # No prompt cache: each capture is an independent evaluation.
            s = client.sample(client.apply_template(messages(q)), temperature=0.0,
                              max_tokens=MAX_TOKENS, seed=0, cache_prompt=False)
            fh.write(json.dumps({"item_id": f"gsm8k/test/{i}", "passes": args.passes,
                                 "text": s.text, "answer_text": s.answer_text}) + "\n")
    print(f"captured {len(qs)} greedy outputs at p{args.passes} -> {out}", file=sys.stderr)


def n_differ(a: Path, b: Path, key: str = "text") -> tuple[int, int]:
    ra = {r["item_id"]: r[key] for r in map(json.loads, a.read_text().splitlines())}
    rb = {r["item_id"]: r[key] for r in map(json.loads, b.read_text().splitlines())}
    if ra.keys() != rb.keys():
        raise SystemExit(f"{a} and {b} cover different prompts")
    return sum(ra[k] != rb[k] for k in ra), len(ra)


def verdict(differ: tuple[int, int], same: tuple[int, int]) -> dict:
    return {
        "differ": differ[0], "differ_n": differ[1],
        "same": same[0], "same_n": same[1],
        "passed": differ[0] / differ[1] > DIFFER_MIN and same[0] / same[1] <= SAME_MAX,
    }


def compare(args) -> None:
    # Both sides read the strict way. Across pass counts only the answer counts, as in
    # the harness; a run against itself must match on everything it generated.
    v = verdict(n_differ(*map(Path, args.differ), key="answer_text"),
                n_differ(*map(Path, args.same)))
    v["differ_files"], v["same_files"] = args.differ, args.same
    print(json.dumps(v))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(v, indent=2) + "\n")
    sys.exit(0 if v["passed"] else 1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--server", required=True)
    c.add_argument("--passes", type=int, required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--n", type=int, default=N_PROMPTS,
                   help="prompts; fewer than 30 is a smoke test, not the gate")
    c.set_defaults(fn=capture)
    m = sub.add_parser("compare")
    m.add_argument("--differ", nargs=2, required=True, metavar="FILE",
                   help="two captures at different pass counts")
    m.add_argument("--same", nargs=2, required=True, metavar="FILE",
                   help="two captures at the same pass count")
    m.add_argument("--out")
    m.set_defaults(fn=compare)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
