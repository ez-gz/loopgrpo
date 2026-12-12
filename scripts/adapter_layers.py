"""Where in the model did a saved LoRA adapter change the weights?

Only layers 6 to 17 of the research checkpoint repeat with the pass count, so
an adapter that learned mostly outside them says little about the loop. For
each layer this prints the size of the weight change the adapter makes (the
Frobenius norm of scaling x B A): attention and routed experts apart, and how
many of the layer's 128 experts moved at all.

    uv run python scripts/adapter_layers.py runs/p3_smoke/adapter runs/p3_smoke_p1/adapter \
        --out results/p1_twin/adapter_layers.csv

Reads the adapter file tensor by tensor (about 150 MB at a time); never loads
the model.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from safetensors import safe_open

LOOP = range(6, 18)  # loop_config.core_start 6, core_end 18 in the checkpoint's config
_KEY = re.compile(r"layers\.(\d+)\.(self_attn\.\w+|mlp\.experts(?:\.base_layer)?)\.(?:linear\.)?lora_([AB])")


def layer_norms(adapter: Path) -> list[dict]:
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    rank, scaling = cfg["r"], cfg["lora_alpha"] / cfg["r"]
    f = safe_open(adapter / "adapter_model.safetensors", "np")
    pairs = {}
    for key in f.keys():  # noqa: SIM118 (a safetensors file, not a dict)
        m = _KEY.search(key)
        if not m:
            raise SystemExit(f"unexpected tensor {key}")
        pairs.setdefault((int(m[1]), m[2]), {})[m[3]] = key
    rows = {}
    for (layer, module), ab in sorted(pairs.items()):
        a, b = f.get_tensor(ab["A"]).astype(np.float64), f.get_tensor(ab["B"]).astype(np.float64)
        row = rows.setdefault(layer, {"layer": layer, "looped": int(layer in LOOP), "attention_sq": 0.0,
                                      "experts_sq": 0.0, "experts_moved": 0})
        if module.startswith("self_attn"):
            # |BA|^2 = sum((B'B) * (AA')), from two rank x rank matrices
            row["attention_sq"] += scaling**2 * float(((b.T @ b) * (a @ a.T)).sum())
            continue
        # One block of `rank` rows of A and columns of B per expert, laid out as
        # loopgrpo/expert_lora.py reads them: A by expert then rank, B by rank then expert.
        experts = a.shape[0] // rank
        a = a.reshape(experts, rank, -1)
        b = b.reshape(b.shape[0], rank, experts).transpose(2, 0, 1)
        sq = scaling**2 * np.einsum("eij,eij->e", np.einsum("eoi,eoj->eij", b, b),
                                    np.einsum("eik,ejk->eij", a, a))
        row["experts_sq"] += float(sq.sum())
        row["experts_moved"] = max(row["experts_moved"], int((sq > 0).sum()))
    return [rows[k] for k in sorted(rows)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("adapters", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "layer", "looped", "attention_norm", "experts_norm", "experts_moved",
                    "share_of_update"])
        for adapter in args.adapters:
            rows = layer_norms(adapter)
            total = sum(r["attention_sq"] + r["experts_sq"] for r in rows)
            for r in rows:
                w.writerow([adapter.parent.name, r["layer"], r["looped"],
                            f"{r['attention_sq'] ** 0.5:.5f}", f"{r['experts_sq'] ** 0.5:.5f}",
                            r["experts_moved"],
                            f"{(r['attention_sq'] + r['experts_sq']) / total:.4f}"])
            loop = [r for r in rows if r["looped"]]
            for name, part in (("attention", "attention_sq"), ("experts", "experts_sq")):
                inside = sum(r[part] for r in loop)
                print(f"{adapter.parent.name}: {name}: {inside / sum(r[part] for r in rows):.1%} of the "
                      f"squared update is in layers {LOOP.start} to {LOOP.stop - 1} "
                      f"({sum(r[part] for r in rows) / total:.1%} of the whole update)")
            print(f"{adapter.parent.name}: all: "
                  f"{sum(r['attention_sq'] + r['experts_sq'] for r in loop) / total:.1%} in the looped "
                  f"layers; an even spread over 24 layers would be 50.0%")


if __name__ == "__main__":
    main()
