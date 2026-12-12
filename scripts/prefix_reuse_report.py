"""How much of each prompt llama.cpp took from its cache, per sample.

    python scripts/prefix_reuse_report.py runs/prefix_reuse_default/Q8_0 results/prefix_reuse/default.json

An item's first sample can reuse only what an earlier item left in the slot
(the shared shots); its later samples should reuse the whole prompt. Counts
and times only: no prompt or answer text.
"""
import json
import statistics
import sys
from pathlib import Path


def stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    total = [r["prompt_n"] + r["cache_n"] for r in rows]
    return {"n": len(rows),
            "prompt_tokens_median": statistics.median(total),
            "processed_median": statistics.median(r["prompt_n"] for r in rows),
            "cached_median": statistics.median(r["cache_n"] for r in rows),
            "share_mostly_cached": sum(r["cache_n"] > 0.5 * t for r, t in zip(rows, total, strict=True))
            / len(rows),
            "prompt_ms_median": statistics.median(r["prompt_ms"] for r in rows)}


def main(run: str, out: str) -> None:
    rows = [json.loads(line) for f in sorted(Path(run).glob("p*/samples.jsonl"))
            for line in f.read_text().splitlines()]
    seen, first, later = set(), [], []
    for r in rows:
        key = (r["passes"], r["item_id"])
        (later if key in seen else first).append(r)
        seen.add(key)
    report = {"run": run, "first_sample_of_item": stats(first), "later_samples": stats(later)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main(*sys.argv[1:3])
