"""Import bridge to the pinned nocot-bench submodule. We wrap it, never edit it."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOCOT_ROOT = REPO / "third_party" / "nocot-bench"


def ensure() -> Path:
    """Put the submodule on sys.path so `nocot` and `datagen` import."""
    if not (NOCOT_ROOT / "nocot" / "grade.py").exists():
        raise RuntimeError("nocot-bench submodule is missing: run scripts/setup.sh")
    p = str(NOCOT_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)
    return NOCOT_ROOT
