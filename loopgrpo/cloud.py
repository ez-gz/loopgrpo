"""The parts of the Modal app (scripts/modal_app.py) that need neither Modal nor
a GPU: which files go into the image, how a job is run and recorded, which
files come back, and what a job can cost. Standard library only, so the app
file can import it from a bare `uvx modal` environment."""
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

# Modal list prices in dollars per second, read from modal.com/pricing on
# 2026-12-06. CPU is per physical core, memory per GiB. Re-read before trusting
# an estimate months later.
PRICES_AS_OF = "2026-12-06"
GPU_PER_S = {
    "RTX-PRO-6000": 0.000942,  # 96 GB Blackwell: the card the plan names
    "A100-80GB": 0.000747,
    "A100-40GB": 0.000608,
    "L40S": 0.000553,
    "H100": 0.001192,
    "T4": 0.000150,
}
CPU_CORE_PER_S = 0.0000131
MEM_GIB_PER_S = 0.00000222

# Small files worth bringing back from a run directory. Everything else under
# runs/ is raw rollout rows, adapters or caches and stays on the volume.
RESULT_FILES = {"summary.json", "runcard.json", "heldout.jsonl", "train_groups.jsonl"}
JOB_LOG = "modal_jobs.jsonl"


def tracked_files(repo: Path) -> set[str]:
    """Every file git tracks, the pinned submodule's included, as repo-relative
    paths. The image is built from exactly these, so nothing untracked (keys,
    weights, raw rows) can ride along."""
    out = subprocess.run(["git", "ls-files", "-z", "--recurse-submodules"], cwd=repo,
                         capture_output=True, text=True, check=True).stdout
    return {p for p in out.split("\0") if p}


def image_ignore(repo: Path, extra: tuple[str, ...] = (".source.json",)):
    """An `ignore` predicate for `Image.add_local_dir`: True for anything that is
    not a tracked file (or a directory holding one). `.source.json`, the run
    card's record of the git state, is the one untracked file let through."""
    keep = tracked_files(repo) | set(extra)
    dirs = {str(parent) for f in keep for parent in Path(f).parents}

    def ignore(path: Path) -> bool:
        p = Path(path)
        rel = str(p.relative_to(repo) if p.is_absolute() else p)
        return rel not in keep and rel not in dirs

    return ignore


def argv_for(cmd: str) -> list[str]:
    """`loopgrpo.train_grpo --config x` -> python -m; a `.py` or `.sh` path runs
    as a script. Always from the repo root."""
    parts = shlex.split(cmd)
    if not parts:
        raise SystemExit("empty command")
    head = parts[0]
    if head.endswith(".sh"):
        return ["bash", *parts]
    if head.endswith(".py"):
        return ["python", *parts]
    return ["python", "-m", *parts]


def needs_tracking_key(argv: list[str]) -> bool:
    """The trainer logs to W&B and Weave unless told not to."""
    return "loopgrpo.train_grpo" in argv and "--no-track" not in argv


def cost(gpu: str | None, seconds: float, cpu: float, mem_gib: float) -> float:
    """Dollars for one container of this shape running for `seconds`."""
    rate = cpu * CPU_CORE_PER_S + mem_gib * MEM_GIB_PER_S
    if gpu:
        kind, _, count = gpu.partition(":")
        if kind not in GPU_PER_S:
            raise SystemExit(f"no price recorded for GPU {kind!r}: add it to loopgrpo/cloud.py")
        rate += GPU_PER_S[kind] * int(count or 1)
    return rate * seconds


def run_job(argv: list[str], *, cwd: Path, runs_dir: Path, shape: dict,
            online: bool = False) -> dict:
    """Run one command and append what it was and how long it took to
    runs/modal_jobs.jsonl. `shape` is {"gpu", "cpu", "mem_gib"}: the container
    the job ran in, which is what the bill is computed from."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # Prompts run from 750 to 2,660 tokens and the attention's position bias is
    # quadratic in length, so allocation sizes vary widely: a probe died with
    # 10 GiB reserved but unusable. PyTorch's own remedy for that fragmentation.
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not online:
        # weights are fetched to the volume by a CPU job; a GPU job that would
        # download them instead should fail in seconds, not bill for it
        env["HF_HUB_OFFLINE"] = "1"
        # Transformers swaps in compiled kernels from the hub when a model enters training
        # mode on CUDA, and offline that is an error (kernels-community/mamba-ssm, first
        # Modal training job). Off: the reference PyTorch code, which is also what every
        # earlier measurement used (the Mac, and inference on CUDA, which fell back to it).
        env["USE_HUB_KERNELS"] = "NO"
    record = {"argv": argv, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **shape}
    t0 = time.monotonic()
    rc = None
    try:
        rc = subprocess.run(argv, cwd=cwd, env=env, check=False).returncode
    finally:  # also on a timeout or an interrupt, where rc stays None
        seconds = time.monotonic() - t0
        record |= {"exit": rc, "seconds": round(seconds, 1),
                   "cost_usd": round(cost(shape.get("gpu"), seconds, shape["cpu"],
                                          shape["mem_gib"]), 4)}
        runs_dir.mkdir(parents=True, exist_ok=True)
        with (runs_dir / JOB_LOG).open("a") as f:
            f.write(json.dumps(record) + "\n")
    return record


def wanted(path: str) -> bool:
    """Is this volume path one of the small result files?"""
    p = Path(path.lstrip("/"))
    return p.name in RESULT_FILES or str(p) == JOB_LOG


def adapter_file(path: str, run: str) -> bool:
    """Is this volume path one of the run's adapters: the final one (adapter/)
    or one kept at an eval step (checkpoints/stepN/)?"""
    parts = Path(path.lstrip("/")).parts
    return len(parts) >= 3 and parts[0] == run and parts[1] in ("adapter", "checkpoints")


def spent(lines: list[str]) -> dict:
    """Totals over modal_jobs.jsonl, for the cost model and the hour cap."""
    jobs = [json.loads(line) for line in lines if line.strip()]
    gpu = [j for j in jobs if j.get("gpu")]
    return {"jobs": len(jobs), "failed": sum(j.get("exit") != 0 for j in jobs),
            "gpu_hours": round(sum(j["seconds"] for j in gpu) / 3600, 3),
            "cost_usd": round(sum(j["cost_usd"] for j in jobs), 2)}
