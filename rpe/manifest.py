"""Run manifests: enough provenance to say later exactly what produced a number."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rpe import __version__

TRACKED_PACKAGES = (
    "lerobot",
    "torch",
    "numpy",
    "gymnasium",
    "gym-pusht",
    "diffusers",
    "pandas",
    "pydantic",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_info(repo: Path | None = None) -> dict[str, Any]:
    """Commit SHA and whether the working tree had uncommitted changes."""
    cwd = repo or Path(__file__).resolve().parent.parent

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "sha": sha,
        "dirty": None if status is None else bool(status),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
    }


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version(), "rpe": __version__}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def device_info(requested: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "requested": requested,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
    }
    try:
        import torch
    except ImportError:
        info["torch"] = None
        return info
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    mps = getattr(torch.backends, "mps", None)
    info["mps_available"] = bool(mps is not None and mps.is_available())
    return info


def base_manifest(device: str) -> dict[str, Any]:
    return {
        "created_at": utc_now(),
        "git": git_info(),
        "packages": package_versions(),
        "device": device_info(device),
        "argv": sys.argv,
        "python_executable": sys.executable,
    }
