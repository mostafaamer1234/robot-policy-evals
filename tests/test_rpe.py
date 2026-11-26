from __future__ import annotations

import json
from pathlib import Path

import pytest

from rpe.analysis import aggregate, load_results, to_markdown, wilson_interval
from rpe.experiment import demo_subset, load_plan, train_cmd

ROOT = Path(__file__).resolve().parent.parent


def test_demo_subsets_are_nested_and_deterministic():
    small, large = demo_subset(25), demo_subset(100)
    assert set(small) <= set(large)
    assert demo_subset(25) == small and len(set(large)) == 100
    assert max(large) < 206


def test_wilson_interval_matches_known_values():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 50)[0] == 0.0 and wilson_interval(0, 50)[1] > 0  # never a zero-width interval at 0%


def test_aggregate_pools_seeds_and_reports_ci(tmp_path):
    for seed, succ in [(0, 30), (1, 40)]:
        d = tmp_path / f"act_demos50_seed{seed}"
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"policy": "act", "demos": 50, "seed": seed, "steps": 10,
                                                   "n_episodes": 100, "n_success": succ, "pc_success": succ, "avg_max_reward": 0.8}))
    rows = aggregate(load_results(tmp_path))
    assert len(rows) == 1 and rows[0]["episodes"] == 200 and rows[0]["success"] == pytest.approx(0.35)
    assert rows[0]["ci_low"] < 0.35 < rows[0]["ci_high"]
    assert "ACT | 50 | 2 | 200 | 35%" in to_markdown(rows)


@pytest.mark.parametrize("plan_file", ["data_scaling.yaml", "data_scaling_local.yaml"])
def test_plans_are_valid(plan_file):
    cells, plan = load_plan(ROOT / "configs" / plan_file)
    assert {c.policy for c in cells} == {"act", "diffusion"} and plan["eval_episodes"] >= 100


def test_plan_expands_to_full_grid_and_cli_uses_subset():
    cells, plan = load_plan(ROOT / "configs" / "data_scaling.yaml")
    assert len(cells) == 2 * 4 * len(plan["seeds"])
    cmd = train_cmd(cells[0], Path("out"), "cuda", plan["dataset"])
    assert f"--dataset.episodes={demo_subset(cells[0].demos)}" in cmd
    assert "--policy.push_to_hub=false" in cmd
