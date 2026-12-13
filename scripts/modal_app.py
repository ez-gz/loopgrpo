"""Phase 3 and 4 GPU jobs on Modal (modal.com) instead of a rented pod.

This file takes the place of the plan's scripts/pod_setup.sh. Nothing here
runs until someone with a Modal token launches it, and every launch spends
credits: do not launch without Griffin's go.

One-time setup (the account needs a payment method on file before Modal will
attach a GPU, even when free credits cover the bill):

    uvx modal setup                      # browser login, writes ~/.modal.toml

Then, from the repo root, with M="uvx --from modal==1.7.0 modal":

    uvx --from modal==1.7.0 python scripts/modal_app.py plan   # free: what would be sent, what it can cost
    $M run scripts/modal_app.py::fetch   # CPU only: weights to a volume (about 20 GB, cents)
    $M run scripts/modal_app.py::check   # GPU, about a minute: card, BF16, weights visible
    $M run --detach scripts/modal_app.py::job --cmd "loopgrpo.train_grpo \\
        --config configs/phase4_draft.yaml --max-steps 30 --name p3_smoke"
    uvx --from modal==1.7.0 python scripts/modal_app.py pull   # small result files into runs/, and the spend so far
    uvx --from modal==1.7.0 python scripts/modal_app.py adapters p3_smoke   # one run's adapters (GBs), for interp

`--detach` keeps a job running if this machine sleeps or drops off the network;
follow it with `$M app logs loopgrpo`.

Knobs, read from the environment when the app is launched:

    LOOPGRPO_GPU          RTX-PRO-6000   any name on modal.com/docs/guide/gpu
    LOOPGRPO_TIMEOUT_MIN  60             a job is killed at this age: the spend cap for one job
    LOOPGRPO_CPU          4              physical cores
    LOOPGRPO_MEM_GIB      80             the checkpoint is unpacked to BF16 in RAM at load (about 50 GiB)

Safety rails: the image holds only files git tracks; a job refuses to start
from uncommitted code (its run card would name the wrong commit) unless
--allow-dirty; GPU jobs run with the Hugging Face hub offline, so a missing
download fails in seconds instead of billing for it; one container at a time,
no retries. WANDB_API_KEY, when set here, is sent to Modal as a secret for the
life of the job.
"""
import os
import sys
from pathlib import Path

# The workspace's default image builder (2023.12) is refused by this client; read at import.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402

LOCAL = modal.is_local()
REPO = Path(__file__).resolve().parents[1] if LOCAL else Path("/repo")
sys.path.insert(0, str(REPO))

from loopgrpo import cloud, runcard
from loopgrpo.pins import pins

GPU = os.environ.get("LOOPGRPO_GPU", "RTX-PRO-6000")
TIMEOUT_MIN = int(os.environ.get("LOOPGRPO_TIMEOUT_MIN", "60"))
CPU = float(os.environ.get("LOOPGRPO_CPU", "4"))
MEM_GIB = int(os.environ.get("LOOPGRPO_MEM_GIB", "80"))
SHAPE = {"gpu": GPU, "cpu": CPU, "mem_gib": MEM_GIB}
TRACK = bool(os.environ.get("WANDB_API_KEY"))

HF_DIR, RUNS_DIR = "/vol/hf", "/vol/runs"
HF_VOLUME, RUNS_VOLUME = "loopgrpo-hf", "loopgrpo-runs"

# The image is a snapshot of the committed tree, so the stamp is written first:
# inside the image there is no .git for the run card to read.
SOURCE = runcard.stamp() if LOCAL else runcard.source()

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "unzip", "gcc")  # unpack_bench.sh; gcc: Triton builds its launcher (torch.compile)
    .uv_sync(str(REPO), groups=["train", "dev"])  # uv.lock, frozen; dev: pytest for GPU-only tests
    .add_local_dir(str(REPO), "/repo", copy=True,
                   ignore=cloud.image_ignore(REPO) if LOCAL else [])
    # the sealed banks are unpacked inside the image, as scripts/setup.sh does locally
    .run_commands("bash /repo/scripts/unpack_bench.sh", f"ln -s {RUNS_DIR} /repo/runs")
    .workdir("/repo")
    # UV_NO_SYNC: a `uv run` in a job script would otherwise re-sync to the default groups
    # and uninstall the train group (torch, peft) before the job starts.
    .env({"PYTHONPATH": "/repo", "HF_HOME": HF_DIR, "HF_HUB_DISABLE_TELEMETRY": "1",
          "UV_NO_SYNC": "1"})
)
app = modal.App("loopgrpo", image=image)
hf_vol = modal.Volume.from_name(HF_VOLUME, create_if_missing=True)
runs_vol = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True)
secrets = [modal.Secret.from_local_environ(["WANDB_API_KEY"])] if LOCAL and TRACK else []


@app.function(cpu=4, memory=8 * 1024, timeout=60 * 60, volumes={HF_DIR: hf_vol})
def fetch_weights(repo: str, revision: str | None) -> dict:
    """Download one model revision into the volume. No GPU attached."""
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=repo, revision=revision))
    hf_vol.commit()
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return {"repo": repo, "revision": path.name, "gb": round(size / 1e9, 2)}


@app.function(gpu=GPU, cpu=2, memory=8 * 1024, timeout=10 * 60, volumes={HF_DIR: hf_vol},
              max_containers=1)
def gpu_check(repo: str, revision: str) -> dict:
    """Which card we got, whether this torch build can use it for BF16 (the
    RTX 2080 could not), and whether the fetched weights are visible."""
    import torch
    from huggingface_hub import snapshot_download

    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    out = {"gpu": torch.cuda.get_device_name(0),
           "capability": list(torch.cuda.get_device_capability(0)),
           "memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
           # str(): TorchVersion pickles as a torch class, which the launcher cannot read back.
           "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
           "bf16_matmul_finite": bool(torch.isfinite((x @ x).float()).all())}
    try:
        snapshot_download(repo_id=repo, revision=revision, local_files_only=True)
        out["weights"] = "present"
    except Exception as e:  # noqa: BLE001  (reported, not raised: the check is the report)
        out["weights"] = f"missing: run ::fetch first ({type(e).__name__})"
    return out


@app.function(gpu=GPU, cpu=CPU, memory=MEM_GIB * 1024, timeout=TIMEOUT_MIN * 60,
              volumes={HF_DIR: hf_vol, RUNS_DIR: runs_vol}, secrets=secrets,
              max_containers=1, retries=0)
def gpu_job(argv: list[str], shape: dict, online: bool = False) -> dict:
    """Run one repo command on the GPU. Its run directory lands on the runs
    volume (runs/ in the image is a link to it)."""
    try:
        return cloud.run_job(argv, cwd=REPO, runs_dir=Path(RUNS_DIR), shape=shape, online=online)
    finally:
        runs_vol.commit()


@app.local_entrypoint()
def fetch(repo: str = "", revision: str = ""):
    """The pinned model by default; `--repo Qwen/Qwen3-0.6B` for the small one."""
    pinned = not repo
    repo = repo or pins()["MODEL_REPO"]
    print(fetch_weights.remote(repo, revision or (pins()["MODEL_REV"] if pinned else None)))


@app.local_entrypoint()
def check():
    print(gpu_check.remote(pins()["MODEL_REPO"], pins()["MODEL_REV"]))


@app.local_entrypoint()
def job(cmd: str, online: bool = False, allow_dirty: bool = False):
    argv = cloud.argv_for(cmd)
    if SOURCE["git_dirty"] and not allow_dirty:
        raise SystemExit("uncommitted changes: commit first, or pass --allow-dirty "
                         "(the run card will say git_dirty)")
    if cloud.needs_tracking_key(argv) and not TRACK:
        raise SystemExit("WANDB_API_KEY is not set here: export it, or add --no-track to the command")
    ceiling = cloud.cost(GPU, TIMEOUT_MIN * 60, CPU, MEM_GIB)
    print(f"{GPU}, killed at {TIMEOUT_MIN} min: at most ${ceiling:.2f} "
          f"(prices of {cloud.PRICES_AS_OF}); commit {SOURCE['git_sha'][:7]}")
    record = gpu_job.remote(argv, SHAPE, online)
    print(record)
    if record["exit"] != 0:
        raise SystemExit(record["exit"] or 1)


def plan() -> None:
    """Everything that can be said without a Modal account."""
    files = [REPO / f for f in cloud.tracked_files(REPO) if (REPO / f).is_file()]
    hour = cloud.cost(GPU, 3600, CPU, MEM_GIB)
    print(f"commit        {SOURCE['git_sha'][:7]}{' (uncommitted changes)' if SOURCE['git_dirty'] else ''}"
          f", nocot-bench {SOURCE['nocot_bench_sha'][:7]}")
    print(f"image         {len(files)} tracked files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB,"
          " plus the train group from uv.lock")
    print(f"weights       {pins()['MODEL_REPO']} @ {pins()['MODEL_REV'][:7]} -> volume {HF_VOLUME}")
    print(f"gpu job       {GPU}, {CPU:g} cores, {MEM_GIB} GiB: ${hour:.2f} an hour"
          f" (prices of {cloud.PRICES_AS_OF})")
    print(f"one job       killed at {TIMEOUT_MIN} min: at most "
          f"${cloud.cost(GPU, TIMEOUT_MIN * 60, CPU, MEM_GIB):.2f}")
    print(f"phase 3 cap   4 GPU-hours: ${4 * hour:.2f}")
    print(f"tracking      {'W&B key found: sent to Modal with each job' if TRACK else 'no WANDB_API_KEY: jobs need --no-track'}")


def pull(dest: str = "runs") -> None:
    """Copy the small result files off the runs volume and total the spend."""
    from modal.volume import FileEntryType

    vol = modal.Volume.from_name(RUNS_VOLUME)
    n = 0
    for entry in vol.iterdir("/", recursive=True):
        if entry.type == FileEntryType.FILE and cloud.wanted(entry.path):
            out = Path(dest) / entry.path.lstrip("/")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"".join(vol.read_file(entry.path)))
            n += 1
    print(f"{n} files -> {dest}/")
    log = Path(dest) / cloud.JOB_LOG
    if log.exists():
        print(cloud.spent(log.read_text().splitlines()))


def adapters(run: str, dest: str = "runs") -> None:
    """Copy one run's adapters off the runs volume: the final one and those kept
    at eval steps. Large (about 1.6 GB each), so never part of `pull`."""
    from modal.volume import FileEntryType

    vol = modal.Volume.from_name(RUNS_VOLUME)
    n = size = 0
    for entry in vol.iterdir(f"/{run}", recursive=True):
        if entry.type == FileEntryType.FILE and cloud.adapter_file(entry.path, run):
            out = Path(dest) / entry.path.lstrip("/")
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("wb") as f:
                for chunk in vol.read_file(entry.path):
                    f.write(chunk)
            n += 1
            size += out.stat().st_size
    print(f"{n} files, {size / 2**30:.2f} GiB -> {dest}/{run}/")


if __name__ == "__main__":
    commands = {"plan": (plan, 0), "pull": (pull, 1), "adapters": (adapters, 2)}
    if len(sys.argv) < 2 or sys.argv[1] not in commands or (sys.argv[1] == "adapters" and len(sys.argv) < 3):
        raise SystemExit("usage: python scripts/modal_app.py plan | pull [DEST] | adapters RUN [DEST]\n"
                         "GPU work goes through `modal run`: see the top of this file")
    fn, most = commands[sys.argv[1]]
    fn(*sys.argv[2:2 + most])
