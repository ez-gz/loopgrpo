"""The Modal app's helpers: what goes into the image, what a job costs, what
is recorded and what comes back. No Modal, no GPU."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from loopgrpo import cloud


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo,
                   check=True, capture_output=True)


def test_image_holds_tracked_files_only(tmp_path):
    for name in ("loopgrpo/a.py", "configs/c.yaml", "runs/x/rollouts.jsonl", ".env",
                 "weights/m.safetensors", ".source.json", "loopgrpo/scratch.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "loopgrpo/a.py", "configs/c.yaml")
    git(tmp_path, "commit", "-qm", "c")
    ignore = cloud.image_ignore(tmp_path)
    kept = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")
                  if p.is_file() and ".git/" not in str(p) and not ignore(p.relative_to(tmp_path)))
    # the untracked scratch file, the key file, the weights and the raw rows stay home
    assert kept == [".source.json", "configs/c.yaml", "loopgrpo/a.py"]
    assert not ignore(tmp_path / "loopgrpo" / "a.py")  # absolute paths work too
    assert ignore(Path(".env")) and ignore(Path("runs"))
    assert not ignore(Path("loopgrpo"))  # a directory holding a tracked file


def test_commands():
    assert cloud.argv_for("loopgrpo.train_grpo --config c.yaml --set a.b='x y'") == [
        "python", "-m", "loopgrpo.train_grpo", "--config", "c.yaml", "--set", "a.b=x y"]
    assert cloud.argv_for("scripts/check_weave.py p r 10") == [
        "python", "scripts/check_weave.py", "p", "r", "10"]
    assert cloud.argv_for("scripts/run_sweep.sh c n")[0] == "bash"
    with pytest.raises(SystemExit):
        cloud.argv_for("  ")
    assert cloud.needs_tracking_key(cloud.argv_for("loopgrpo.train_grpo --config c"))
    assert not cloud.needs_tracking_key(cloud.argv_for("loopgrpo.train_grpo --config c --no-track"))
    assert not cloud.needs_tracking_key(cloud.argv_for("loopgrpo.fidelity"))


def test_cost():
    # one hour of the plan's card with 4 cores and 64 GiB, at the 2026-12-06 list prices
    hour = cloud.cost("RTX-PRO-6000", 3600, 4, 64)
    assert hour == pytest.approx(3600 * (0.000942 + 4 * 0.0000131 + 64 * 0.00000222))
    assert 4.0 < hour < 4.2
    assert cloud.cost("A100-80GB:2", 10, 0, 0) == pytest.approx(2 * 10 * 0.000747)
    assert cloud.cost(None, 3600, 4, 8) < 0.30  # the weight download is cents
    with pytest.raises(SystemExit):
        cloud.cost("RTX-9090", 1, 1, 1)


def test_job_is_run_offline_and_recorded(tmp_path):
    shape = {"gpu": "RTX-PRO-6000", "cpu": 4, "mem_gib": 64}
    probe = ("import os, sys; sys.exit(0 if os.environ.get('HF_HUB_OFFLINE') == '1' "
             "and os.environ.get('USE_HUB_KERNELS') == 'NO' else 3)")
    ok = cloud.run_job([sys.executable, "-c", probe], cwd=tmp_path, runs_dir=tmp_path / "runs",
                       shape=shape)
    assert ok["exit"] == 0 and ok["cost_usd"] >= 0
    bad = cloud.run_job([sys.executable, "-c", "raise SystemExit(7)"], cwd=tmp_path,
                        runs_dir=tmp_path / "runs", shape=shape, online=True)
    assert bad["exit"] == 7
    lines = (tmp_path / "runs" / cloud.JOB_LOG).read_text().splitlines()
    assert [json.loads(line)["exit"] for line in lines] == [0, 7]
    total = cloud.spent(lines)
    assert total["jobs"] == 2 and total["failed"] == 1 and total["gpu_hours"] >= 0


def test_a_job_that_cannot_start_is_still_recorded(tmp_path):
    with pytest.raises(FileNotFoundError):
        cloud.run_job(["no-such-binary-xyz"], cwd=tmp_path, runs_dir=tmp_path / "runs",
                      shape={"gpu": None, "cpu": 1, "mem_gib": 1})
    record = json.loads((tmp_path / "runs" / cloud.JOB_LOG).read_text())
    assert record["exit"] is None
    assert cloud.spent([json.dumps(record)])["failed"] == 1


def test_only_small_result_files_come_back():
    assert cloud.wanted("p3_smoke/summary.json") and cloud.wanted("p3_smoke/runcard.json")
    assert cloud.wanted("modal_jobs.jsonl") and cloud.wanted("/modal_jobs.jsonl")
    assert cloud.wanted("a/b/heldout.jsonl")
    assert not cloud.wanted("p3_smoke/heldout_samples/step50.jsonl")
    assert not cloud.wanted("p3_smoke/checkpoint-30/adapter_model.safetensors")
    assert not cloud.wanted("p3_smoke/modal_jobs.jsonl")


def test_a_runs_adapters_come_back_only_when_asked_for():
    assert cloud.adapter_file("/p4/adapter/adapter_model.safetensors", "p4")
    assert cloud.adapter_file("p4/checkpoints/step50/adapter_config.json", "p4")
    assert not cloud.adapter_file("p4_b/adapter/adapter_model.safetensors", "p4")  # another run
    assert not cloud.adapter_file("p4/heldout.jsonl", "p4")
    assert not cloud.adapter_file("p4/adapter", "p4")
    assert not cloud.wanted("p4/checkpoints/step50/adapter_model.safetensors")  # never part of pull
