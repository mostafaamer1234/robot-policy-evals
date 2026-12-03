"""Gymnasium wrapper that exposes raw coverage to LeRobot's evaluation loop.

gym-pusht reports ``info["coverage"]`` every step, but LeRobot's rollout only keeps the reward, the
success flag and whatever the env puts in ``info["metrics"]``. This wrapper adds per-episode running
statistics under ``info["metrics"]``; LeRobot reads them at the step the episode ends, which gives the
true best coverage of each episode (not the clipped reward).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym

PUSHT_ID = "gym_pusht/PushT-v0"


class CoverageMetrics(gym.Wrapper):
    """Adds ``coverage``, ``max_coverage`` and ``episode_steps`` to ``info["metrics"]`` on every step."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._max_coverage = 0.0
        self._steps = 0

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        self._max_coverage = 0.0
        self._steps = 0
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> tuple[Any, Any, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        coverage = float(info["coverage"])
        self._steps += 1
        self._max_coverage = max(self._max_coverage, coverage)
        info = dict(info)
        info["metrics"] = {
            **(info.get("metrics") or {}),
            "coverage": coverage,
            "max_coverage": self._max_coverage,
            "episode_steps": float(self._steps),
        }
        return obs, reward, terminated, truncated, info


def make_instrumented_pusht(**kwargs: Any) -> gym.Env:
    from gym_pusht.envs import PushTEnv

    return CoverageMetrics(PushTEnv(**kwargs))


def install_coverage_instrumentation() -> None:
    """Re-register ``gym_pusht/PushT-v0`` so that ``gym.make`` returns the instrumented env.

    Must run in the evaluation process before LeRobot builds its environments, and only works with
    synchronous vector envs (async workers are fresh interpreters with the original registration).
    """
    import gym_pusht  # noqa: F401  (registers the original id; later imports are cached no-ops)

    spec = gym.spec(PUSHT_ID)
    gym.registry.pop(PUSHT_ID)
    gym.register(
        id=PUSHT_ID,
        entry_point=make_instrumented_pusht,
        max_episode_steps=spec.max_episode_steps,
        kwargs=dict(spec.kwargs),
    )
