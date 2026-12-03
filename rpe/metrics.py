"""PushT metric definitions, kept in one place and regression-tested against gym-pusht.

gym-pusht computes, after every step,

    coverage = area(block ∩ goal) / area(goal)          in [0, 1]
    reward   = clip(coverage / 0.95, 0, 1)                 ("scaled reward")
    success  = coverage > 0.95                             (the episode terminates on success)

So the reward is *not* coverage: a reward of 1.0 means "at least 95% covered", and a reward of 0.86
means coverage 0.817. Reports therefore carry three separately named per-episode quantities:

* ``success``            -- did coverage exceed 0.95 at any step (binary; the headline metric)
* ``max_coverage``       -- the best raw coverage reached in the episode (partial credit, true units)
* ``max_scaled_reward``  -- the best reward reached, i.e. clip(max_coverage / 0.95, 0, 1)

Older runs evaluated with LeRobot's CLI recorded only ``max_scaled_reward`` and ``success``. Raw max
coverage can be recovered exactly for failed episodes (no clipping below 0.95). For successful
episodes it is only known to lie in (0.95, 1.0]; those values are flagged ``coverage_censored``.
"""

from __future__ import annotations

import math

SUCCESS_THRESHOLD = 0.95  # gym_pusht.envs.pusht.PushTEnv.success_threshold


def scaled_reward(coverage: float, threshold: float = SUCCESS_THRESHOLD) -> float:
    """gym-pusht's per-step reward for a given raw coverage."""
    _check_unit(coverage, "coverage")
    return min(1.0, max(0.0, coverage / threshold))


def is_success(coverage: float, threshold: float = SUCCESS_THRESHOLD) -> bool:
    """gym-pusht's success rule: strictly more than 95% of the goal covered."""
    _check_unit(coverage, "coverage")
    return coverage > threshold


def coverage_from_scaled_reward(reward: float, threshold: float = SUCCESS_THRESHOLD) -> tuple[float, bool]:
    """Invert the reward. Returns (coverage, censored).

    Below the threshold the mapping is linear and exact. A reward of 1.0 only says coverage >= the
    threshold, so the threshold is returned as a lower bound with ``censored=True``.
    """
    _check_unit(reward, "reward")
    if reward >= 1.0:
        return threshold, True
    return reward * threshold, False


def _check_unit(x: float, name: str) -> None:
    if math.isnan(x) or not -1e-9 <= x <= 1 + 1e-9:
        raise ValueError(f"{name} must be in [0, 1], got {x}")


# Column names used in every table. Kept here so tests can pin them.
EPISODE_COLUMNS = (
    "study",
    "policy",
    "demos",
    "train_seed",
    "episode_index",
    "env_seed",
    "success",
    "max_coverage",
    "coverage_censored",
    "max_scaled_reward",
    "sum_reward",
    "episode_steps",
    "metric_source",
)
