"""Metric definitions: success, raw max coverage and scaled reward must stay distinct and correct."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rpe.evaluation.episodes import (
    MetricConsistencyError,
    episodes_from_legacy_eval_info,
    episodes_from_rpe,
    summarize_episodes,
)
from rpe.metrics import (
    EPISODE_COLUMNS,
    SUCCESS_THRESHOLD,
    coverage_from_scaled_reward,
    is_success,
    scaled_reward,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_scaled_reward_definition():
    assert scaled_reward(0.0) == 0.0
    assert scaled_reward(0.475) == pytest.approx(0.5)
    assert scaled_reward(0.95) == pytest.approx(1.0)
    assert scaled_reward(0.99) == 1.0  # clipped
    # The bug this guards against: a scaled reward of 0.86 is NOT 86% coverage.
    assert coverage_from_scaled_reward(0.86)[0] == pytest.approx(0.817)


def test_success_is_strictly_above_threshold():
    assert SUCCESS_THRESHOLD == 0.95
    assert not is_success(0.95)
    assert is_success(0.9500001)
    assert not is_success(0.5)


def test_coverage_inversion_is_exact_below_threshold_and_censored_above():
    for cov in np.linspace(0, 0.949, 50):
        back, censored = coverage_from_scaled_reward(scaled_reward(cov))
        assert back == pytest.approx(cov) and not censored
    assert coverage_from_scaled_reward(1.0) == (0.95, True)


def test_metric_inputs_validated():
    with pytest.raises(ValueError):
        scaled_reward(1.5)
    with pytest.raises(ValueError):
        is_success(float("nan"))


def test_definitions_match_gym_pusht():
    """Regression test against the simulator itself (runs where gym-pusht is installed)."""
    pytest.importorskip("gym_pusht")
    from gym_pusht.envs import PushTEnv

    env = PushTEnv(obs_type="state")
    assert env.success_threshold == SUCCESS_THRESHOLD
    env.reset(seed=100000)
    rng = np.random.default_rng(0)
    for _ in range(40):
        _, reward, terminated, _, info = env.step(rng.uniform(50, 450, size=2))
        assert reward == pytest.approx(scaled_reward(info["coverage"]))
        assert info["is_success"] == is_success(info["coverage"]) == terminated
    env.close()


def _rpe_episode(i, success, max_cov, max_r):
    return {
        "episode_ix": i,
        "seed": 100000 + i,
        "success": success,
        "max_reward": max_r,
        "sum_reward": 1.0,
        "metrics": {"max_coverage": max_cov, "episode_steps": 300.0, "coverage": 0.1},
    }


def test_rpe_episodes_keep_three_metrics_separate():
    df = episodes_from_rpe(
        [_rpe_episode(0, False, 0.80, scaled_reward(0.80)), _rpe_episode(1, True, 0.97, 1.0)],
        study="s",
        policy="diffusion",
        demos=25,
        train_seed=0,
    )
    assert tuple(df.columns) == EPISODE_COLUMNS
    assert df["max_coverage"].tolist() == [0.80, 0.97]
    assert df["max_scaled_reward"].tolist() == pytest.approx([0.80 / 0.95, 1.0])
    assert df["env_seed"].tolist() == [100000, 100001]
    s = summarize_episodes(df)
    assert s["success_rate"] == 0.5
    assert s["mean_max_coverage"] == pytest.approx(0.885)
    assert s["mean_max_scaled_reward"] == pytest.approx((0.80 / 0.95 + 1.0) / 2)
    assert s["mean_max_coverage"] != pytest.approx(s["mean_max_scaled_reward"])


def test_rpe_episodes_reject_inconsistent_success():
    with pytest.raises(MetricConsistencyError):
        episodes_from_rpe([_rpe_episode(0, True, 0.5, 0.53)], study="s", policy="act", demos=1, train_seed=0)
    with pytest.raises(MetricConsistencyError):
        episodes_from_rpe(
            [{"episode_ix": 0, "seed": 1, "success": False, "max_reward": 0.1, "sum_reward": 0}],
            study="s",
            policy="act",
            demos=1,
            train_seed=0,
        )


def test_legacy_conversion_censors_successes():
    info = json.loads((FIXTURES / "legacy_eval_info.json").read_text())
    df = episodes_from_legacy_eval_info(
        info, env_seed_start=100000, study="s", policy="act", demos=25, train_seed=0
    )
    assert df["env_seed"].tolist() == list(range(100000, 100006))
    assert df["coverage_censored"].tolist() == df["success"].tolist()
    assert df.loc[~df["success"], "max_coverage"].tolist() == pytest.approx([0.475, 0.19, 0.0, 0.855])
    assert (df.loc[df["success"], "max_coverage"] == 0.95).all()
    s = summarize_episodes(df)
    assert s["n_success"] == 2 and s["n_coverage_censored"] == 2
    assert s["mean_max_coverage_upper_bound"] - s["mean_max_coverage"] == pytest.approx(2 * 0.05 / 6)
    assert s["metric_source"] == "lerobot_eval_cli"


def test_legacy_conversion_rejects_impossible_records():
    info = json.loads((FIXTURES / "legacy_eval_info.json").read_text())
    info["per_task"][0]["metrics"]["successes"][0] = True  # success with reward 0.5 is impossible
    with pytest.raises(MetricConsistencyError):
        episodes_from_legacy_eval_info(info, env_seed_start=0, study="s", policy="act", demos=1, train_seed=0)
