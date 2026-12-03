from __future__ import annotations

import os
import random

import numpy as np
import pytest

from rpe.data import demo_subset
from rpe.seeding import env_seeds, seed_everything, subprocess_env


def _draw() -> tuple[float, float]:
    return random.random(), float(np.random.rand())


def test_python_and_numpy_are_reproducible():
    seed_everything(7, deterministic=False)
    a = _draw()
    seed_everything(7, deterministic=False)
    assert _draw() == a
    seed_everything(8, deterministic=False)
    assert _draw() != a


def test_torch_is_reproducible_and_deterministic_flags_set():
    torch = pytest.importorskip("torch")
    report = seed_everything(3, deterministic=True)
    a = torch.randn(5)
    seed_everything(3, deterministic=True)
    assert torch.equal(torch.randn(5), a)
    assert report.torch and report.torch_deterministic_algorithms
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    torch.use_deterministic_algorithms(False)


def test_seed_validation():
    with pytest.raises(ValueError):
        seed_everything(-1)


def test_env_seeds_are_consecutive_and_shared():
    assert env_seeds(100000, 3) == [100000, 100001, 100002]
    with pytest.raises(ValueError):
        env_seeds(-1, 3)


def test_subprocess_env_sets_hash_seed_and_cublas():
    env = subprocess_env(5, deterministic=True, base={"PATH": "/bin"})
    assert (
        env["PYTHONHASHSEED"] == "5" and env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and env["PATH"] == "/bin"
    )
    assert "CUBLAS_WORKSPACE_CONFIG" not in subprocess_env(5, deterministic=False, base={})
    assert subprocess_env(1, False)["PATH"] == os.environ["PATH"]


def test_demo_subsets_are_nested_deterministic_and_seeded():
    small, large = demo_subset(25), demo_subset(100)
    assert set(small) <= set(large) and len(set(large)) == 100 and max(large) < 206
    assert demo_subset(25) == small
    assert demo_subset(25, seed=1) != small
    assert set(demo_subset(25, seed=1)) <= set(demo_subset(50, seed=1))
    assert demo_subset(206) == list(range(206))


def test_demo_subset_matches_the_measured_run():
    # Episode indices LeRobot recorded in runs/diffusion_demos25_seed0/.../train_config.json.
    assert demo_subset(25)[:5] == [17, 26, 29, 32, 43]


def test_demo_subset_validation():
    for bad in (0, 207):
        with pytest.raises(ValueError):
            demo_subset(bad)
