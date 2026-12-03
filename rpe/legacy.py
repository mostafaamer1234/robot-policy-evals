"""Import runs made by the pre-0.2 harness (LeRobot eval CLI, no manifests) into the current layout.

Nothing is assumed: for every legacy cell the import *verifies* the training config LeRobot saved
with the checkpoint (dataset, exact episode indices, policy type, steps, batch size, seed) and the
evaluation counts against the study config, then writes:

* ``train.done``   so the 3-seed study reuses the seed-0 model instead of retraining it,
* ``eval/episodes.*`` from ``eval/eval_info.json`` (``metric_source = lerobot_eval_cli``),
* ``result.json``  in the current schema (the old file is kept as ``result.legacy.json``),
* ``manifest.json`` with ``provenance: legacy-import`` and what was verified.

The legacy evaluation gets its own ``eval_hash`` (evaluator ``lerobot-eval-cli``), so ``rpe run`` will
re-evaluate these models with the current evaluator rather than silently mixing the two.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from rpe.config import Cell, StudyConfig, stable_hash
from rpe.evaluation.episodes import SOURCE_LEGACY, episodes_from_legacy_eval_info, summarize_episodes
from rpe.evaluation.evaluate import EPISODES_STEM, SUMMARY_FILE
from rpe.logging_utils import fields, get_logger
from rpe.manifest import base_manifest, utc_now
from rpe.runner import RESULT_SCHEMA, seeds_record
from rpe.storage import atomic_write_json, read_json, write_table
from rpe.training import TRAIN_DONE, final_checkpoint

log = get_logger(__name__)

LEGACY_EVALUATOR = "lerobot-eval-cli-0.7.0"


class LegacyMismatch(ValueError):
    pass


def legacy_eval_hash(cell: Cell) -> str:
    identity = {**cell.eval_identity(), "evaluator": LEGACY_EVALUATOR}
    return stable_hash(identity)


def verify_train_config(cell: Cell, train_config: dict[str, Any]) -> dict[str, Any]:
    expected = {
        "dataset.repo_id": cell.study.dataset,
        "dataset.episodes": cell.episode_indices,
        "policy.type": cell.policy.type,
        "steps": cell.policy.steps,
        "batch_size": cell.policy.batch_size,
        "seed": cell.seed,
    }
    actual = {
        "dataset.repo_id": train_config["dataset"]["repo_id"],
        "dataset.episodes": sorted(train_config["dataset"]["episodes"] or []),
        "policy.type": train_config["policy"]["type"],
        "steps": train_config["steps"],
        "batch_size": train_config["batch_size"],
        "seed": train_config["seed"],
    }
    bad = {k: (expected[k], actual[k]) for k in expected if expected[k] != actual[k]}
    if bad:
        raise LegacyMismatch(f"{cell.name}: train_config.json disagrees with the study config: {bad}")
    if cell.policy.overrides:
        raise LegacyMismatch(f"{cell.name}: legacy runs used LeRobot defaults; config has overrides")
    return {
        **{k: v for k, v in actual.items() if k != "dataset.episodes"},
        "n_episodes_trained": len(actual["dataset.episodes"]),
        "cudnn_deterministic": train_config.get("cudnn_deterministic"),
        "device": train_config["policy"].get("device"),
    }


def import_cell(cell: Cell, runs_dir: Path) -> dict[str, Any] | None:
    d = runs_dir / cell.name
    eval_info_path = d / "eval" / "eval_info.json"
    old_result_path = d / "result.json"
    if not eval_info_path.exists() or not old_result_path.exists():
        return None
    old = read_json(old_result_path)
    if old.get("schema") == RESULT_SCHEMA:
        log.info("legacy.already_imported", extra=fields(cell=cell.name))
        return None
    checkpoint = final_checkpoint(d / "train", cell.policy.steps)
    verified = verify_train_config(cell, read_json(checkpoint / "train_config.json"))

    eval_info = read_json(eval_info_path)
    e = cell.study.eval
    df = episodes_from_legacy_eval_info(
        eval_info,
        env_seed_start=e.seed,
        study=cell.study.name,
        policy=cell.policy.type,
        demos=cell.demos,
        train_seed=cell.seed,
    )
    summary = summarize_episodes(df)
    if len(df) != e.episodes:
        raise LegacyMismatch(f"{cell.name}: {len(df)} episodes in eval_info, config says {e.episodes}")
    if summary["n_success"] != old["n_success"] or eval_info["overall"]["n_success"] != old["n_success"]:
        raise LegacyMismatch(f"{cell.name}: success counts disagree between result.json and eval_info.json")

    now = utc_now()
    atomic_write_json(
        d / TRAIN_DONE,
        {
            "train_hash": cell.train_hash,
            "train_identity": cell.train_identity(),
            "checkpoint": str(checkpoint),
            "provenance": "legacy-import",
            "verified": verified,
            "imported_at": now,
        },
    )
    write_table(df, d / "eval" / EPISODES_STEM)
    eval_hash = legacy_eval_hash(cell)
    atomic_write_json(
        d / "eval" / SUMMARY_FILE,
        {
            "eval_hash": eval_hash,
            "evaluator": LEGACY_EVALUATOR,
            **summary,
            "lerobot_eval_s": eval_info["overall"].get("eval_s"),
            "imported_at": now,
        },
    )
    shutil.copy2(old_result_path, d / "result.legacy.json")
    result = {
        "schema": RESULT_SCHEMA,
        "cell": cell.name,
        "study": cell.study.name,
        "policy": cell.policy.type,
        "demos": cell.demos,
        "train_seed": cell.seed,
        "steps": cell.policy.steps,
        "batch_size": cell.policy.batch_size,
        "train_hash": cell.train_hash,
        "eval_hash": eval_hash,
        "eval_episodes": e.episodes,
        "eval_env_seed_start": e.seed,
        **summary,
        "finished_at": now,
    }
    atomic_write_json(old_result_path, result)
    atomic_write_json(
        d / "manifest.json",
        {
            "schema": "rpe.manifest/v1",
            "cell": cell.name,
            "study": cell.study.name,
            "provenance": {
                "type": "legacy-import",
                "note": "Trained and evaluated by the pre-0.2 harness via LeRobot 0.7.0 CLIs; no manifest was "
                "recorded at run time. Fields under 'verified' were checked against train_config.json.",
                "verified": verified,
                "metric_source": SOURCE_LEGACY,
            },
            "config_hash": cell.study.config_hash(),
            "train_hash": cell.train_hash,
            "eval_hash": eval_hash,
            "train_identity": cell.train_identity(),
            "seeds": seeds_record(cell),
            "sessions": [{**base_manifest("unknown"), "status": "imported"}],
        },
    )
    log.info("legacy.imported", extra=fields(cell=cell.name, n_success=summary["n_success"]))
    return result


def import_legacy(config: StudyConfig, runs_dir: Path) -> list[dict[str, Any]]:
    out = []
    for cell in config.cells():
        r = import_cell(cell, runs_dir)
        if r is not None:
            out.append(r)
    return out
