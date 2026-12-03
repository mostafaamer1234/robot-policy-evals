"""One place that seeds every source of randomness the harness touches.

Sources and how each is controlled:

* Python ``random`` and NumPy's legacy global RNG: seeded here.
* PyTorch CPU/CUDA/MPS generators: seeded here (``torch.manual_seed`` covers all devices).
* Python hash randomisation: only settable *before* the interpreter starts, so subprocesses get
  ``PYTHONHASHSEED`` through :func:`subprocess_env`.
* cuBLAS workspace (needed for deterministic CUDA matmuls): ``CUBLAS_WORKSPACE_CONFIG`` env var.
* Simulator resets: every evaluation episode ``i`` calls ``env.reset(seed=eval.seed + i)``
  (see :func:`env_seeds`), so all models face the same start states.
* Which demonstrations are used: :func:`rpe.data.demo_subset` uses its own private RNG.

Bit-exact reproducibility is still not guaranteed on GPUs/MPS: some kernels have no deterministic
implementation. ``deterministic=True`` asks for determinism where it exists and warns otherwise.
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

CUBLAS_WORKSPACE = ":4096:8"


@dataclass
class SeedReport:
    seed: int
    deterministic: bool
    python: bool = False
    numpy: bool = False
    torch: bool = False
    torch_deterministic_algorithms: bool = False
    cudnn_deterministic: bool | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def seed_everything(seed: int, deterministic: bool = True) -> SeedReport:
    """Seed python, numpy and torch (if installed); optionally request deterministic kernels."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    report = SeedReport(seed=seed, deterministic=deterministic)
    random.seed(seed)
    report.python = True
    np.random.seed(seed % 2**32)
    report.numpy = True
    try:
        import torch
    except ImportError:
        report.notes.append("torch not installed; torch RNG not seeded")
        return report
    torch.manual_seed(seed)  # seeds CPU, CUDA and MPS generators
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    report.torch = True
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
        # warn_only: ops without a deterministic implementation warn instead of crashing a long run.
        torch.use_deterministic_algorithms(True, warn_only=True)
        report.torch_deterministic_algorithms = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        report.cudnn_deterministic = True
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            report.notes.append("MPS: some kernels are nondeterministic; results may differ in the last bits")
    return report


def env_seeds(start: int, n: int) -> list[int]:
    """Environment reset seeds for ``n`` evaluation episodes (episode i -> start + i)."""
    if n < 0 or start < 0:
        raise ValueError("start and n must be non-negative")
    return list(range(start, start + n))


def subprocess_env(seed: int, deterministic: bool, base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment variables for a child process that must be seeded from interpreter start."""
    env = dict(os.environ if base is None else base)
    env["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        env["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE
    return env
