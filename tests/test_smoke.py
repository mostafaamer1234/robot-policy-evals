"""End-to-end smoke test with real LeRobot: train ACT for 20 steps, evaluate 2 short episodes.

Skipped (with the reason shown in the pytest summary) when LeRobot is not installed or the PushT
dataset is not available locally -- e.g. in CI. It never downloads anything.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _dataset_root() -> Path | None:
    if os.environ.get("RPE_DATASET_ROOT"):
        return Path(os.environ["RPE_DATASET_ROOT"])
    hub = Path.home() / ".cache/huggingface/lerobot/hub/datasets--lerobot--pusht/snapshots"
    snapshots = sorted(hub.glob("*/meta/info.json")) if hub.exists() else []
    return snapshots[-1].parent.parent if snapshots else None


pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def smoke_env(tmp_path_factory):
    pytest.importorskip("lerobot", reason="LeRobot not installed: pip install -e '.[lerobot]'")
    pytest.importorskip("gym_pusht", reason="gym-pusht not installed")
    root = _dataset_root()
    if root is None:
        pytest.skip("PushT dataset not cached locally (set RPE_DATASET_ROOT); tests never download it")
    tmp = tmp_path_factory.mktemp("smoke")
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_CACHE": str(tmp / "hf_datasets"),
        "MPLCONFIGDIR": str(tmp / "mpl"),
    }
    return tmp, root, env


def _run(tmp: Path, root: Path, env: dict[str, str]) -> None:
    cmd = [
        sys.executable,
        "-m",
        "rpe",
        "run",
        str(ROOT / "configs/smoke.yaml"),
        "--device",
        "cpu",
        "--num-workers",
        "0",
        "--dataset-root",
        str(root),
        "--runs",
        str(tmp / "runs"),
    ]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-6000:]


def test_train_eval_resume_end_to_end(smoke_env):
    tmp, root, env = smoke_env
    _run(tmp, root, env)
    cell = tmp / "runs" / "act_demos10_seed0"
    eps = pd.read_parquet(cell / "eval" / "episodes.parquet")
    assert len(eps) == 2 and set(eps["metric_source"]) == {"rpe_eval"}
    assert eps["env_seed"].tolist() == [100000, 100001]
    assert ((eps["max_coverage"] >= 0) & (eps["max_coverage"] <= 1)).all()
    assert not eps["coverage_censored"].any() and (eps["episode_steps"] <= 50).all()
    assert (cell / "train" / "checkpoints" / "000010").exists()  # intermediate checkpoint for resume
    assert (cell / "manifest.json").exists() and (cell / "result.json").exists()

    # Simulate a crash after the step-10 checkpoint, then resume: the run must complete from there.
    for p in ("train.done", "result.json"):
        (cell / p).unlink()
    subprocess.run(["rm", "-rf", str(cell / "eval"), str(cell / "train/checkpoints/000020")], check=True)
    last = cell / "train/checkpoints/last"
    last.unlink()
    last.symlink_to("000010")
    _run(tmp, root, env)
    resumed = pd.read_parquet(cell / "eval" / "episodes.parquet")
    assert '"resumed": true' in (cell / "train.done").read_text()
    # On CPU with deterministic kernels, resumed training reproduces the uninterrupted model.
    pd.testing.assert_series_equal(resumed["max_coverage"], eps["max_coverage"], rtol=1e-5)
