"""configs/pins.env as a dict, plus the shared cache directory."""
import os
from functools import lru_cache
from pathlib import Path

from ._nocot import REPO


@lru_cache
def pins() -> dict[str, str]:
    out = {}
    for line in (REPO / "configs" / "pins.env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            k, _, v = line.partition("=")
            out[k] = v
    return out


def cache_dir() -> Path:
    """Tools and model metadata live outside the checkout so worktrees share them."""
    return Path(os.environ.get("LOOPGRPO_CACHE", Path.home() / ".cache" / "loopgrpo"))
