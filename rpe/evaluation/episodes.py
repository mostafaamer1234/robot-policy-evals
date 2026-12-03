"""Per-episode tidy records (one row per rollout) and per-run summaries.

Two sources produce the same columns (:data:`rpe.metrics.EPISODE_COLUMNS`):

* ``rpe_eval`` -- this harness's evaluator; raw coverage is measured directly.
* ``lerobot_eval_cli`` -- legacy ``eval_info.json`` from LeRobot's CLI; raw max coverage is
  recovered from the clipped reward (exact for failures, censored at 0.95 for successes).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from rpe.metrics import EPISODE_COLUMNS, SUCCESS_THRESHOLD, coverage_from_scaled_reward
from rpe.stats import wilson_interval

SOURCE_RPE = "rpe_eval"
SOURCE_LEGACY = "lerobot_eval_cli"


class MetricConsistencyError(ValueError):
    pass


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(EPISODE_COLUMNS))
    return df.astype(
        {
            "demos": "int64",
            "train_seed": "int64",
            "episode_index": "int64",
            "env_seed": "int64",
            "success": "bool",
            "coverage_censored": "bool",
            "max_coverage": "float64",
            "max_scaled_reward": "float64",
            "sum_reward": "float64",
            "episode_steps": "float64",
        }
    )


def episodes_from_rpe(
    per_episode: Sequence[dict[str, Any]], *, study: str, policy: str, demos: int, train_seed: int
) -> pd.DataFrame:
    """Rows from :mod:`rpe.evaluation.rollout` output. Checks success == (max_coverage > 0.95)."""
    rows = []
    for ep in per_episode:
        m = ep.get("metrics") or {}
        if "max_coverage" not in m:
            raise MetricConsistencyError(
                "episode has no max_coverage metric; was the coverage wrapper installed?"
            )
        max_cov = float(m["max_coverage"])
        success = bool(ep["success"])
        if success != (max_cov > SUCCESS_THRESHOLD):
            raise MetricConsistencyError(
                f"episode {ep['episode_ix']}: success={success} but max_coverage={max_cov:.4f}"
            )
        rows.append(
            {
                "study": study,
                "policy": policy,
                "demos": demos,
                "train_seed": train_seed,
                "episode_index": int(ep["episode_ix"]),
                "env_seed": int(ep["seed"]),
                "success": success,
                "max_coverage": max_cov,
                "coverage_censored": False,
                "max_scaled_reward": float(ep["max_reward"]),
                "sum_reward": float(ep["sum_reward"]),
                "episode_steps": float(m.get("episode_steps", math.nan)),
                "metric_source": SOURCE_RPE,
            }
        )
    return _frame(rows)


def episodes_from_legacy_eval_info(
    eval_info: dict[str, Any], *, env_seed_start: int, study: str, policy: str, demos: int, train_seed: int
) -> pd.DataFrame:
    """Rows from a LeRobot 0.7.0 ``eval_info.json``.

    LeRobot seeds episode i with ``start_seed + i`` (``lerobot_eval.eval_policy``), so the env seed is
    reconstructed from the plan's ``eval_seed``. Episode length was not recorded (NaN).
    """
    tasks = eval_info["per_task"]
    if len(tasks) != 1:
        raise ValueError(f"expected one PushT task in eval_info, got {len(tasks)}")
    m = tasks[0]["metrics"]
    successes, max_rewards, sum_rewards = m["successes"], m["max_rewards"], m["sum_rewards"]
    if not len(successes) == len(max_rewards) == len(sum_rewards):
        raise ValueError("per-episode lists in eval_info have different lengths")
    rows = []
    for i, (succ, max_r, sum_r) in enumerate(zip(successes, max_rewards, sum_rewards, strict=True)):
        max_r = min(1.0, max(0.0, float(max_r)))
        cov, censored = coverage_from_scaled_reward(max_r)
        if bool(succ) != censored:
            raise MetricConsistencyError(f"episode {i}: success={succ} but max scaled reward={max_r}")
        rows.append(
            {
                "study": study,
                "policy": policy,
                "demos": demos,
                "train_seed": train_seed,
                "episode_index": i,
                "env_seed": env_seed_start + i,
                "success": bool(succ),
                "max_coverage": cov,
                "coverage_censored": censored,
                "max_scaled_reward": max_r,
                "sum_reward": float(sum_r),
                "episode_steps": math.nan,
                "metric_source": SOURCE_LEGACY,
            }
        )
    return _frame(rows)


def summarize_episodes(df: pd.DataFrame) -> dict[str, Any]:
    """Per-run (one trained model) summary with clearly separated metrics."""
    n = len(df)
    if n == 0:
        raise ValueError("no episodes")
    s = int(df["success"].sum())
    lo, hi = wilson_interval(s, n)
    censored = df["coverage_censored"].to_numpy(dtype=bool)
    cov = df["max_coverage"].to_numpy(dtype=float)
    upper = np.where(censored, 1.0, cov)
    sources = sorted(df["metric_source"].unique())
    return {
        "n_episodes": n,
        "n_success": s,
        "success_rate": s / n,
        "success_wilson95": [lo, hi],
        "mean_max_coverage": float(cov.mean()),
        # Censored successes are counted at 0.95 above; at 1.0 here. Equal when nothing is censored.
        "mean_max_coverage_upper_bound": float(upper.mean()),
        "n_coverage_censored": int(censored.sum()),
        "mean_max_scaled_reward": float(df["max_scaled_reward"].mean()),
        "mean_episode_steps": None if df["episode_steps"].isna().all() else float(df["episode_steps"].mean()),
        "metric_source": sources[0] if len(sources) == 1 else sources,
    }
