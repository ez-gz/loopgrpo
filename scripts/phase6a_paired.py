"""Paired tests over prompts for step 6a, from the items.csv that summarize writes.

    python scripts/phase6a_paired.py results/phase6/6a/items.csv [more items.csv ...]

Every pass count answered the same prompts, so a difference between pass counts
is taken prompt by prompt and its 95% interval comes from resampling prompts.
Several files are pooled (a second prompt set is more prompts, not a new arm).

Prints four tables (the fourth holds the text fixed and varies who reads it:
what more passes add when the visible reasoning is the same):
  1. accuracy difference between pass counts at each share of the CoT shown;
  2. the share of the CoT's gain over thinking-off that each cut keeps, per pass
     count, and the difference in that share between pass counts;
  3. a reader's accuracy on another pass count's CoT minus its accuracy on its
     own, at the same share shown;
  4. one pass count's CoTs read at a deeper pass count minus a shallower one.
"""
from __future__ import annotations

import csv
import random
import sys
from collections import defaultdict

CUTS = ("cut75", "cut50", "cut25")
DRAWS = 10000


def load(paths):
    acc = defaultdict(dict)  # (cond, passes) -> item -> accuracy
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                n = int(r["n"])
                if n:
                    acc[(r["cond"], int(r["passes"]))][r["item_id"]] = float(r["right"]) / n
    return acc


def mean(xs):
    return sum(xs) / len(xs)


def boot(items, stat, rng):
    """Point value and 95% interval of stat(list of items), resampling items."""
    draws = []
    for _ in range(DRAWS):
        v = stat([rng.choice(items) for _ in items])
        if v is not None:
            draws.append(v)
    draws.sort()
    return stat(items), draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]


def fmt(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def main(paths):
    acc = load(paths)
    rng = random.Random(0)
    passes = sorted({p for (c, p) in acc if c == "cot"})
    pairs = [(a, b) for i, a in enumerate(passes) for b in passes[i + 1:]]

    def common(*keys):
        sets = [set(acc[k]) for k in keys if k in acc]
        if len(sets) < len(keys):
            return []
        return sorted(set.intersection(*sets))

    print("1. accuracy at the deeper pass count minus the shallower, same prompts")
    for cond in ("cot",) + CUTS + ("nocot",):
        for a, b in pairs:
            items = common((cond, a), (cond, b))
            if not items:
                continue
            d = boot(items, lambda s: mean([acc[(cond, b)][i] - acc[(cond, a)][i] for i in s]), rng)
            print(f"  {cond:6s} {b} - {a} passes  {fmt(d)}  prompts={len(items)}")

    def kept(cond, p):
        def stat(s):
            off = mean([acc[("nocot", p)][i] for i in s])
            whole = mean([acc[("cot", p)][i] for i in s])
            if whole - off <= 0:
                return None
            return (mean([acc[(cond, p)][i] for i in s]) - off) / (whole - off)
        return stat

    print("2. share of the CoT's gain over thinking-off that a cut keeps")
    for cond in CUTS:
        for p in passes:
            items = common((cond, p), ("cot", p), ("nocot", p))
            if items:
                k = boot(items, kept(cond, p), rng)
                print(f"  {cond:6s} {p} passes      {k[0]:.3f} [{k[1]:.3f}, {k[2]:.3f}]  prompts={len(items)}")
        for a, b in pairs:
            items = common(*[(c, p) for c in (cond, "cot", "nocot") for p in (a, b)])
            if not items:
                continue

            def diff(s, a=a, b=b, cond=cond):
                x, y = kept(cond, b)(s), kept(cond, a)(s)
                return None if x is None or y is None else x - y
            print(f"  {cond:6s} {b} - {a} passes  {fmt(boot(items, diff, rng))}  prompts={len(items)}")

    print("3. reader on another pass count's CoT minus the reader on its own")
    for (cond, p) in sorted(acc):
        if not cond.startswith("w"):
            continue
        writer, cut = cond[1:].split("cut")
        own = ("cut" + cut, p)
        items = common((cond, p), own)
        if not items:
            continue
        d = boot(items, lambda s: mean([acc[(cond, p)][i] - acc[own][i] for i in s]), rng)
        print(f"  reader {p}, writer {writer}, {cut}% shown  {fmt(d)}  prompts={len(items)}")

    def read(writer, reader, cut):
        return (cut, reader) if writer == reader else (f"w{writer}{cut}", reader)

    print("4. the same CoTs read at the deeper pass count minus the shallower")
    for cut in CUTS:
        for writer in passes:
            for a, b in pairs:
                ka, kb = read(writer, a, cut), read(writer, b, cut)
                items = common(ka, kb)
                if not items:
                    continue
                d = boot(items, lambda s: mean([acc[kb][i] - acc[ka][i] for i in s]), rng)
                print(f"  writer {writer}, {cut[3:]}% shown, reader {b} - {a}  {fmt(d)}  prompts={len(items)}")


def against(base, other):
    """The same conditions in two runs (say, sampled through the prompt cache and with
    it off): accuracy in each and the paired difference, per condition and pass count."""
    a, b, rng = load([base]), load([other]), random.Random(0)
    print(f"accuracy in {other} minus accuracy in {base}, same prompts")
    for key in sorted(set(a) & set(b), key=lambda k: (k[1], k[0])):
        items = sorted(set(a[key]) & set(b[key]))
        if not items or not key[0].startswith("cut"):
            continue
        d = boot(items, lambda s: mean([b[key][i] - a[key][i] for i in s]), rng)
        changed = sum(a[key][i] != b[key][i] for i in items)
        print(f"  p{key[1]} {key[0]}: {mean([a[key][i] for i in items]):.3f} -> "
              f"{mean([b[key][i] for i in items]):.3f}  {fmt(d)}  prompts={len(items)}, "
              f"{changed} with a different count right")


if __name__ == "__main__":
    if sys.argv[1] == "--against":  # --against <other items.csv> <base items.csv>
        against(sys.argv[3], sys.argv[2])
    else:
        main(sys.argv[1:])
