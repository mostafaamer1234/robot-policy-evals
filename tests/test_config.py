from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from rpe.config import EVALUATOR_VERSION, StudyConfig, load_config

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))

BASE = {
    "name": "t",
    "demos": [50, 25],
    "training_seeds": [0, 1, 2],
    "policies": [
        {"type": "act", "steps": 100, "batch_size": 8},
        {"type": "diffusion", "steps": 100, "batch_size": 8},
    ],
    "eval": {"episodes": 100, "seed": 100000},
}


def make(**changes) -> StudyConfig:
    return StudyConfig.model_validate({**BASE, **changes})


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_repo_configs_validate(path):
    cfg = load_config(path)
    assert cfg.cells()


def test_study_configs_match_what_the_readme_says():
    measured = load_config(ROOT / "configs/data_scaling_local.yaml")
    assert measured.training_seeds == [0]  # the run that was actually performed: one seed
    for name in ("data_scaling.yaml", "data_scaling_local_3seed.yaml"):
        cfg = load_config(ROOT / "configs" / name)
        assert len(cfg.training_seeds) == 3, name  # README promises three seeds for these
        assert cfg.eval.episodes >= 100 and {p.type for p in cfg.policies} == {"act", "diffusion"}
        assert len(cfg.cells()) == 2 * 4 * 3


def test_three_seed_study_reuses_measured_seed0_models():
    measured = {c.name: c for c in load_config(ROOT / "configs/data_scaling_local.yaml").cells()}
    for c in load_config(ROOT / "configs/data_scaling_local_3seed.yaml").cells():
        if c.seed == 0:
            assert c.train_hash == measured[c.name].train_hash
            assert c.eval_hash == measured[c.name].eval_hash


def test_grid_expansion_and_names():
    cells = make().cells()
    assert len(cells) == 2 * 2 * 3
    assert cells[0].name == "act_demos25_seed0"  # demos sorted
    assert len({c.name for c in cells}) == len(cells)


@pytest.mark.parametrize(
    "changes",
    [
        {"demos": [25, 25]},
        {"demos": [300]},
        {"demos": []},
        {"training_seeds": [0, 0]},
        {"training_seeds": [-1]},
        {"training_seeds": []},
        {"eval": {"episodes": 0, "seed": 1}},
        {"eval": {"episodes": 10, "seed": -5}},
        {"policies": [{"type": "transformer", "steps": 1, "batch_size": 1}]},
        {"policies": [{"type": "act", "steps": 1, "batch_size": 1}] * 2},
        {"policies": [{"type": "act", "steps": 10, "batch_size": 1, "save_freq": 20}]},
        {"policies": [{"type": "act", "steps": 0, "batch_size": 1}]},
        {"unknown_key": 1},
        {"name": "has spaces"},
        {"primary_comparison": ["act", 25, 25]},
        {"primary_comparison": ["act", 25, 999]},
    ],
)
def test_invalid_configs_are_rejected(changes):
    with pytest.raises(ValidationError):
        make(**changes)


def test_legacy_yaml_keys_are_rejected_with_a_clear_error(tmp_path):
    p = tmp_path / "old.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "dataset": "lerobot/pusht",
                "demos": [25],
                "seeds": [0],
                "eval_episodes": 100,
                "eval_seed": 1,
                "policies": [{"type": "act", "steps": 1, "batch_size": 1}],
            }
        )
    )
    with pytest.raises(ValidationError, match="seeds"):
        load_config(p)


def test_hashes_change_with_what_matters_and_only_that():
    base = make().cells()[0]
    assert make().cells()[0].train_hash == base.train_hash  # stable
    assert make(description="x").cells()[0].train_hash == base.train_hash
    saved = make(policies=[{"type": "act", "steps": 100, "batch_size": 8, "save_freq": 50}]).cells()[0]
    assert saved.train_hash == base.train_hash  # checkpoint frequency does not change the model
    more_steps = make(policies=[{"type": "act", "steps": 200, "batch_size": 8}]).cells()[0]
    assert more_steps.train_hash != base.train_hash
    override = make(
        policies=[{"type": "act", "steps": 100, "batch_size": 8, "overrides": {"n_action_steps": 20}}]
    )
    assert override.cells()[0].train_hash != base.train_hash
    other_eval = make(eval={"episodes": 200, "seed": 100000}).cells()[0]
    assert other_eval.train_hash == base.train_hash and other_eval.eval_hash != base.eval_hash
    assert base.eval_identity()["evaluator"] == EVALUATOR_VERSION


def test_subset_policy_across_seeds():
    same = make().cells()
    assert same[0].episode_indices == same[1].episode_indices  # seeds 0 and 1 train on the same demos
    varied = make(vary_subset_with_seed=True).cells()
    assert varied[0].episode_indices != varied[1].episode_indices
    assert varied[0].train_hash != varied[1].train_hash
