"""Training/eval orchestration, resume, manifests, legacy import and reporting, without LeRobot.

Training and evaluation are replaced by fakes that write the same files LeRobot would, so the
orchestration logic is tested quickly and deterministically.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rpe.analysis import cells_table, collect_episodes, comparison_family, comparisons_table, runs_table
from rpe.cli import main as cli_main
from rpe.config import Cell, Runtime, StudyConfig
from rpe.evaluation.episodes import episodes_from_rpe
from rpe.evaluation.evaluate import EPISODES_STEM, eval_command, evaluate_cell
from rpe.legacy import LegacyMismatch, import_legacy
from rpe.metrics import scaled_reward
from rpe.reporting import plot_results, write_results
from rpe.runner import cell_status, run_study
from rpe.storage import read_json, write_table
from rpe.training import (
    StaleRunError,
    TrainAction,
    decide_train_action,
    final_checkpoint,
    lerobot_train_args,
    train_cell,
    train_command,
)

FIXTURES = Path(__file__).parent / "fixtures"
RT = Runtime(device="cpu")


def study(**changes) -> StudyConfig:
    base = {
        "name": "unit",
        "demos": [25, 50],
        "training_seeds": [0, 1],
        "policies": [
            {"type": "act", "steps": 20, "batch_size": 4, "save_freq": 10},
            {"type": "diffusion", "steps": 20, "batch_size": 4},
        ],
        "eval": {"episodes": 40, "seed": 100000, "batch_size": 10},
        "primary_comparison": ["diffusion", 25, 50],
    }
    return StudyConfig.model_validate({**base, **changes})


# --------------------------------------------------------------------------- fakes


def fake_lerobot_train(cmd: list[str], env: dict[str, str]) -> None:
    """Writes checkpoints the way LeRobot does: checkpoints/<step>/pretrained_model and a `last` link."""
    args = cmd[cmd.index("--") + 1 :]
    out = Path(next(a.split("=", 1)[1] for a in args if a.startswith("--output_dir=")))
    steps = next((int(a.split("=")[1]) for a in args if a.startswith("--steps=")), 20)
    ckpt = out / "checkpoints" / f"{steps:06d}" / "pretrained_model"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "train_config.json").write_text("{}")
    last = out / "checkpoints" / "last"
    if last.is_symlink() or last.exists():
        last.unlink()
    last.symlink_to(f"{steps:06d}")
    assert env["PYTHONHASHSEED"]


def fake_train_fn(cell: Cell, cell_dir: Path, runtime: Runtime) -> Path:
    return train_cell(cell, cell_dir, runtime, runner=fake_lerobot_train)


def _rate(cell: Cell) -> float:
    base = {"act": 0.05, "diffusion": 0.2}[cell.policy.type] + 0.002 * cell.demos
    return base + 0.03 * cell.seed


def fake_eval_fn(cell: Cell, cell_dir: Path, checkpoint: Path, runtime: Runtime) -> pd.DataFrame:
    def fake_rollout(cmd: list[str], env: dict[str, str]) -> None:
        out = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--out=")))
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(cell.seed * 1000 + cell.demos)
        eps = []
        for i in range(cell.study.eval.episodes):
            success = bool(rng.random() < _rate(cell))
            cov = float(rng.uniform(0.951, 1.0) if success else rng.uniform(0, 0.94))
            eps.append(
                {
                    "episode_ix": i,
                    "seed": cell.study.eval.seed + i,
                    "success": success,
                    "max_reward": scaled_reward(cov),
                    "sum_reward": 10 * cov,
                    "metrics": {"max_coverage": cov, "episode_steps": 100.0, "coverage": cov},
                }
            )
        (out / "raw_episodes.json").write_text(json.dumps({"per_episode": eps}))

    return evaluate_cell(cell, cell_dir, checkpoint, runtime, runner=fake_rollout)


# --------------------------------------------------------------------------- training


def test_train_args_carry_subset_seed_and_safety_flags():
    act = {
        "type": "act",
        "steps": 20,
        "batch_size": 4,
        "overrides": {"n_action_steps": 20, "temporal_ensemble_coeff": False},
    }
    cell = study(policies=[act], primary_comparison=None).cells()[3]
    args = lerobot_train_args(
        cell, Path("out"), Runtime(device="mps", num_workers=0, dataset_root=Path("/d"))
    )
    assert f"--dataset.episodes={cell.episode_indices}" in args
    assert f"--seed={cell.seed}" in args and "--policy.device=mps" in args
    assert "--policy.push_to_hub=false" in args and "--trackio.enable=false" in args
    assert "--cudnn_deterministic=true" in args and "--save_freq=20" in args
    assert "--num_workers=0" in args and "--dataset.root=/d" in args
    assert "--policy.n_action_steps=20" in args and "--policy.temporal_ensemble_coeff=false" in args


def test_train_command_uses_seeding_entry_point_and_resume_flags(tmp_path):
    cell = study().cells()[0]
    fresh = train_command(cell, tmp_path, RT, resume=False)
    assert fresh[1:4] == ["-m", "rpe.lerobot_entry", "train"] and "--rpe-seed=0" in fresh
    resume = train_command(cell, tmp_path, RT, resume=True)
    assert "--resume=true" in resume
    assert f"--config_path={tmp_path}/checkpoints/last/pretrained_model/train_config.json" in resume


def test_resume_decisions(tmp_path):
    cell = study().cells()[0]
    d = tmp_path / cell.name
    assert decide_train_action(cell, d) is TrainAction.FRESH
    (d / "train").mkdir(parents=True)
    assert decide_train_action(cell, d) is TrainAction.RESTART
    partial = d / "train" / "checkpoints" / "000010" / "pretrained_model"
    partial.mkdir(parents=True)
    (partial / "train_config.json").write_text("{}")
    (d / "train" / "checkpoints" / "last").symlink_to("000010")
    assert decide_train_action(cell, d) is TrainAction.RESUME
    ckpt = train_cell(cell, d, RT, runner=fake_lerobot_train)
    assert ckpt == final_checkpoint(d / "train", 20) and ckpt.exists()
    assert read_json(d / "train.done")["resumed"] is True
    assert decide_train_action(cell, d) is TrainAction.SKIP


def test_restart_moves_incomplete_directory_aside(tmp_path):
    cell = study().cells()[0]
    d = tmp_path / cell.name
    (d / "train").mkdir(parents=True)
    (d / "train" / "junk.txt").write_text("partial")
    train_cell(cell, d, RT, runner=fake_lerobot_train)
    assert list(d.glob("train.incomplete-*/junk.txt"))


def test_changed_config_is_never_silently_reused(tmp_path):
    cfg = study()
    run_study(cfg, tmp_path, RT, only=["act_demos25_seed0"], train_fn=fake_train_fn, eval_fn=fake_eval_fn)
    changed = study(
        policies=[{"type": "act", "steps": 40, "batch_size": 4}], primary_comparison=None
    ).cells()[0]
    (tmp_path / changed.name / "result.json").unlink()
    assert cell_status(changed, tmp_path) == "trained (needs eval)"
    with pytest.raises(StaleRunError):
        decide_train_action(changed, tmp_path / changed.name)


# --------------------------------------------------------------------------- full pipeline with fakes


@pytest.fixture
def finished_runs(tmp_path) -> tuple[StudyConfig, Path]:
    cfg = study()
    run_study(cfg, tmp_path, RT, train_fn=fake_train_fn, eval_fn=fake_eval_fn)
    return cfg, tmp_path


def test_run_writes_manifest_result_and_episodes(finished_runs):
    cfg, runs = finished_runs
    cell = cfg.cells()[0]
    d = runs / cell.name
    result = read_json(d / "result.json")
    assert result["train_hash"] == cell.train_hash and result["eval_hash"] == cell.eval_hash
    assert {"success_rate", "mean_max_coverage", "mean_max_scaled_reward"} <= result.keys()
    m = read_json(d / "manifest.json")
    assert m["config_hash"] == cfg.config_hash()
    session = m["sessions"][-1]
    assert session["status"] == "complete" and session["runtime"]["device"] == "cpu"
    assert {"sha", "dirty"} <= session["git"].keys()
    assert session["packages"]["python"] and "torch" in session["packages"]
    assert m["seeds"] == {
        "training_seed": 0,
        "demo_subset_seed": 0,
        "eval_rng_seed": 100000,
        "eval_env_seeds": [100000, 100039],
        "pythonhashseed_train": 0,
        "deterministic": True,
    }
    eps = pd.read_parquet(d / "eval" / f"{EPISODES_STEM}.parquet")
    assert len(eps) == 40 and eps["env_seed"].is_monotonic_increasing
    assert pd.read_csv(d / "eval" / f"{EPISODES_STEM}.csv").shape == eps.shape


def test_rerun_skips_completed_cells(finished_runs):
    cfg, runs = finished_runs

    def boom(*a, **k):
        raise AssertionError("should not run")

    results = run_study(cfg, runs, RT, train_fn=boom, eval_fn=boom)
    assert len(results) == len(cfg.cells())
    assert all(cell_status(c, runs) == "complete" for c in cfg.cells())


def test_failed_cell_is_recorded_in_manifest(tmp_path):
    cfg = study()

    def failing_eval(*a, **k):
        raise RuntimeError("simulated crash")

    with pytest.raises(RuntimeError):
        run_study(cfg, tmp_path, RT, only=["act_demos25_seed0"], train_fn=fake_train_fn, eval_fn=failing_eval)
    m = read_json(tmp_path / "act_demos25_seed0" / "manifest.json")
    assert m["sessions"][-1]["status"] == "failed"
    assert cell_status(cfg.cells()[0], tmp_path) == "trained (needs eval)"


def test_unknown_only_cell_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="unknown cell"):
        run_study(study(), tmp_path, RT, only=["nope"], train_fn=fake_train_fn, eval_fn=fake_eval_fn)


def test_analysis_tables(finished_runs):
    cfg, runs = finished_runs
    eps = collect_episodes(runs, cfg)
    assert len(eps) == 8 * 40 and set(eps["study"]) == {"unit"}
    runs_t = runs_table(eps)
    assert len(runs_t) == 8
    cells = cells_table(eps, n_boot=500)
    assert len(cells) == 4 and (cells["training_seeds"] == 2).all()
    row = cells.iloc[0]
    rates = runs_t[(runs_t.policy == row.policy) & (runs_t.demos == row.demos)]["success_rate"]
    assert row["success_rate_mean"] == pytest.approx(rates.mean())
    assert row["success_rate_sd_between_seeds"] == pytest.approx(rates.std(ddof=1))
    assert row["success_bootstrap95_low"] <= row["success_rate_mean"] <= row["success_bootstrap95_high"]
    comps = comparisons_table(eps, primary=cfg.primary_comparison, n_boot=500)
    assert len(comps) == len(comparison_family(cells)) == 2 + 2
    assert comps["primary"].sum() == 1
    assert (comps["p_holm"] >= comps["p_value"]).all()
    assert (comps["test"] == "fisher_exact_pooled").all() and comps["p_ignores_seed_clustering"].all()
    assert (comps["ci_method"] == "bootstrap_over_seeds").all()


def test_single_seed_comparisons_use_paired_mcnemar(tmp_path):
    cfg = study(training_seeds=[0])
    run_study(cfg, tmp_path, RT, train_fn=fake_train_fn, eval_fn=fake_eval_fn)
    eps = collect_episodes(tmp_path, cfg)
    comps = comparisons_table(eps, n_boot=200)
    assert (comps["test"] == "mcnemar_exact").all() and comps["paired_env_seeds"].all()
    assert (comps["ci_method"] == "newcombe").all()
    r = comps.iloc[0]
    a = (
        eps[(eps.policy == r.policy_a) & (eps.demos == r.demos_a)]
        .sort_values("env_seed")["success"]
        .to_numpy()
    )
    b = (
        eps[(eps.policy == r.policy_b) & (eps.demos == r.demos_b)]
        .sort_values("env_seed")["success"]
        .to_numpy()
    )
    assert r["only_a_succeeded"] == int((a & ~b).sum()) and r["only_b_succeeded"] == int((~a & b).sum())


def test_reports_and_plots(finished_runs, tmp_path):
    cfg, runs = finished_runs
    out = tmp_path / "results"
    write_results(
        collect_episodes(runs, cfg), out, study=cfg.name, primary=cfg.primary_comparison, n_boot=300
    )
    for name in ("episodes", "runs", "cells", "comparisons"):
        assert (out / f"{name}.csv").exists() and (out / f"{name}.parquet").exists()
    md = (out / "summary.md").read_text()
    assert "Mean max coverage" in md and "Mean max scaled reward" in md and "Avg. max coverage" not in md
    assert "Holm" in md and "(primary)" in md and "One training seed" not in md
    paths = plot_results(out)
    assert all(p.exists() and p.stat().st_size > 10_000 for p in paths)


# --------------------------------------------------------------------------- legacy import


def make_legacy_cell(runs: Path, cell: Cell, n_success: int = 2) -> None:
    d = runs / cell.name
    ckpt = final_checkpoint(d / "train", cell.policy.steps)
    ckpt.mkdir(parents=True)
    (ckpt / "train_config.json").write_text(
        json.dumps(
            {
                "dataset": {"repo_id": cell.study.dataset, "episodes": cell.episode_indices},
                "policy": {"type": cell.policy.type, "device": "mps"},
                "steps": cell.policy.steps,
                "batch_size": cell.policy.batch_size,
                "seed": cell.seed,
                "cudnn_deterministic": False,
            }
        )
    )
    (d / "eval").mkdir()
    shutil.copy(FIXTURES / "legacy_eval_info.json", d / "eval" / "eval_info.json")
    (d / "result.json").write_text(
        json.dumps(
            {
                "policy": cell.policy.type,
                "demos": cell.demos,
                "seed": cell.seed,
                "steps": cell.policy.steps,
                "n_episodes": 6,
                "n_success": n_success,
                "pc_success": 33.3,
                "avg_max_reward": 0.6,
            }
        )
    )


def test_legacy_import_verifies_converts_and_then_requires_reevaluation(tmp_path):
    cfg = study(
        training_seeds=[0],
        policies=[{"type": "act", "steps": 20, "batch_size": 4}],
        eval={"episodes": 6, "seed": 100000},
        demos=[25],
        primary_comparison=None,
    )
    cell = cfg.cells()[0]
    make_legacy_cell(tmp_path, cell)
    imported = import_legacy(cfg, tmp_path)
    assert len(imported) == 1 and imported[0]["n_success"] == 2 and imported[0]["n_coverage_censored"] == 2
    d = tmp_path / cell.name
    assert (d / "result.legacy.json").exists() and read_json(d / "train.done")[
        "provenance"
    ] == "legacy-import"
    assert read_json(d / "manifest.json")["provenance"]["verified"]["seed"] == 0
    assert import_legacy(cfg, tmp_path) == []  # idempotent
    # The trained model is reused, but the evaluation is redone with the current evaluator.
    assert cell_status(cell, tmp_path) == "trained (needs eval)"
    assert decide_train_action(cell, d) is TrainAction.SKIP
    eps = collect_episodes(tmp_path, cfg)
    assert set(eps["metric_source"]) == {"lerobot_eval_cli"}


def test_legacy_import_refuses_mismatched_training(tmp_path):
    cfg = study(
        training_seeds=[0],
        policies=[{"type": "act", "steps": 20, "batch_size": 4}],
        eval={"episodes": 6, "seed": 100000},
        demos=[25],
        primary_comparison=None,
    )
    cell = cfg.cells()[0]
    make_legacy_cell(tmp_path, cell)
    path = final_checkpoint(tmp_path / cell.name / "train", 20) / "train_config.json"
    tc = json.loads(path.read_text())
    tc["dataset"]["episodes"] = list(range(25))  # not the configured nested subset
    path.write_text(json.dumps(tc))
    with pytest.raises(LegacyMismatch):
        import_legacy(cfg, tmp_path)


def test_legacy_import_refuses_inconsistent_counts(tmp_path):
    cfg = study(
        training_seeds=[0],
        policies=[{"type": "act", "steps": 20, "batch_size": 4}],
        eval={"episodes": 6, "seed": 100000},
        demos=[25],
        primary_comparison=None,
    )
    make_legacy_cell(tmp_path, cfg.cells()[0], n_success=3)
    with pytest.raises(LegacyMismatch):
        import_legacy(cfg, tmp_path)


# --------------------------------------------------------------------------- evaluator plumbing


def test_eval_command_and_superseded_eval_kept(tmp_path):
    cell = study().cells()[0]
    cmd = eval_command(cell, Path("ckpt"), Path("out"), RT)
    assert "--env-seed=100000" in cmd and "--episodes=40" in cmd and "--batch-size=10" in cmd
    stale = tmp_path / cell.name / "eval"
    stale.mkdir(parents=True)
    (stale / "eval_info.json").write_text("{}")
    fake_eval_fn(cell, tmp_path / cell.name, Path("ckpt"), RT)
    assert list((tmp_path / cell.name).glob("eval.superseded-*/eval_info.json"))


def test_coverage_wrapper_reports_running_max():
    gym = pytest.importorskip("gymnasium")
    from rpe.evaluation.wrappers import CoverageMetrics

    class FakePushT(gym.Env):
        observation_space = gym.spaces.Box(0, 1, (1,))
        action_space = gym.spaces.Box(0, 1, (1,))

        def __init__(self):
            self.t = 0
            self.covs = [0.2, 0.6, 0.4, 0.97]

        def reset(self, *, seed=None, options=None):
            self.t = 0
            return np.zeros(1, dtype=np.float32), {"is_success": False}

        def step(self, action):
            c = self.covs[self.t]
            self.t += 1
            return (
                np.zeros(1, dtype=np.float32),
                scaled_reward(c),
                c > 0.95,
                False,
                {"coverage": c, "is_success": c > 0.95},
            )

    env = CoverageMetrics(FakePushT())
    env.reset(seed=0)
    maxes = [env.step(np.zeros(1))[4]["metrics"]["max_coverage"] for _ in range(4)]
    assert maxes == [0.2, 0.6, 0.6, 0.97]
    env.reset(seed=1)
    info = env.step(np.zeros(1))[4]
    assert info["metrics"] == {"coverage": 0.2, "max_coverage": 0.2, "episode_steps": 1.0}
    assert info["is_success"] is False


def test_rpe_episode_rows_round_trip(tmp_path):
    df = episodes_from_rpe(
        [
            {
                "episode_ix": 0,
                "seed": 5,
                "success": False,
                "max_reward": 0.5,
                "sum_reward": 1.0,
                "metrics": {"max_coverage": 0.475, "episode_steps": 300.0},
            }
        ],
        study="s",
        policy="act",
        demos=25,
        train_seed=0,
    )
    write_table(df, tmp_path / "e")
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "e.parquet"), df)


# --------------------------------------------------------------------------- CLI


def test_cli_validate_plan_and_dry_run(capsys, tmp_path):
    root = Path(__file__).resolve().parent.parent
    assert cli_main(["validate", "-v", str(root / "configs/data_scaling_local_3seed.yaml")]) == 0
    out = capsys.readouterr().out
    assert "cells=24" in out and "diffusion_demos206_seed2" in out
    assert cli_main(["plan", str(root / "configs/smoke.yaml"), "--runs", str(tmp_path)]) == 0
    assert "pending" in capsys.readouterr().out
    assert (
        cli_main(
            ["run", str(root / "configs/smoke.yaml"), "--runs", str(tmp_path), "--device", "cpu", "--dry-run"]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "rpe.lerobot_entry train" in out and "rpe.evaluation.rollout" in out
    assert not any(tmp_path.iterdir())  # dry run writes nothing
