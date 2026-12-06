"""Run cards: every run records what produced it."""
import json
import platform
import subprocess
import time
from pathlib import Path

from ._nocot import NOCOT_ROOT, REPO
from .pins import pins


def _git(args: list[str], cwd: Path) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def write(path: Path, *, kind: str, passes: int, seed: int, config: dict,
          server: dict | None = None) -> dict:
    """git SHA, model revision, pass count, seed, full config, plus the server's
    own account of itself (alias, build, model file) when there is one."""
    card = {
        "kind": kind,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_sha": _git(["rev-parse", "HEAD"], REPO),
        "git_dirty": bool(_git(["status", "--porcelain", "--ignore-submodules"], REPO)),
        "nocot_bench_sha": _git(["rev-parse", "HEAD"], NOCOT_ROOT),
        "pins": pins(),
        "passes": passes,
        "seed": seed,
        "config": config,
        "host": {"platform": platform.platform(), "machine": platform.machine()},
    }
    if server:
        card["server"] = {k: server.get(k) for k in
                          ("model_alias", "model_ftype", "model_path", "build_info")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(card, indent=2) + "\n")
    return card
