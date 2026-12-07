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


STAMP = REPO / ".source.json"


def source() -> dict:
    """The git state of this tree. A copy synced without `.git` (the GPU box)
    reads it from `.source.json`, which `python -m loopgrpo.runcard` writes
    before the sync."""
    sha = _git(["rev-parse", "HEAD"], REPO)
    if sha != "unknown":
        return {"git_sha": sha,
                "git_dirty": bool(_git(["status", "--porcelain", "--ignore-submodules"], REPO)),
                "nocot_bench_sha": _git(["rev-parse", "HEAD"], NOCOT_ROOT)}
    if STAMP.exists():
        return json.loads(STAMP.read_text())
    return {"git_sha": "unknown", "git_dirty": None, "nocot_bench_sha": "unknown"}


def write(path: Path, *, kind: str, passes: int, seed: int, config: dict,
          server: dict | None = None) -> dict:
    """git SHA, model revision, pass count, seed, full config, plus the server's
    own account of itself (alias, build, model file) when there is one."""
    card = {
        "kind": kind,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **source(),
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


def stamp() -> dict:
    """Write `.source.json` from git, for a copy that will run without `.git`
    (the GPU box, a Modal image)."""
    src = source()
    STAMP.write_text(json.dumps(src, indent=2) + "\n")
    return src


if __name__ == "__main__":
    stamp()
    print(STAMP.read_text(), end="")
