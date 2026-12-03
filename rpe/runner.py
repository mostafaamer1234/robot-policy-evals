"""Run a study: for every cell, train (resumably), evaluate, and write a result + manifest.

Directory layout per cell (``runs/<policy>_demos<N>_seed<S>/``)::

    manifest.json        provenance: git SHA, config + cell hashes, package versions, device, seeds, sessions
    train/               LeRobot training output (checkpoints/<step>/pretrained_model, checkpoints/last)
    train.done           written atomically after training; holds train_hash
    eval/episodes.*      one row per rollout (CSV + Parquet)
    eval/summary.json    per-run summary; holds eval_hash
    result.json          written last; a cell is complete when this matches both hashes
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from rpe.config import Cell, Runtime, StudyConfig
from rpe.evaluation.episodes import summarize_episodes
from rpe.evaluation.evaluate import evaluate_cell
from rpe.logging_utils import fields, get_logger
from rpe.manifest import base_manifest, utc_now
from rpe.storage import atomic_write_json, read_json
from rpe.training import train_cell

log = get_logger(__name__)

RESULT_SCHEMA = "rpe.run_result/v1"
TrainFn = Callable[[Cell, Path, Runtime], Path]
EvalFn = Callable[[Cell, Path, Path, Runtime], pd.DataFrame]


def cell_status(cell: Cell, runs_dir: Path) -> str:
    """complete | trained | partial | pending (for ``rpe plan``)."""
    d = runs_dir / cell.name
    result = d / "result.json"
    if result.exists():
        r = read_json(result)
        if r.get("train_hash") == cell.train_hash and r.get("eval_hash") == cell.eval_hash:
            return "complete"
        if r.get("train_hash") == cell.train_hash:
            return "trained (needs eval)"
        return "STALE (different config)"
    if (d / "train.done").exists():
        return "trained (needs eval)"
    if d.exists():
        return "partial (will resume)"
    return "pending"


def seeds_record(cell: Cell) -> dict[str, Any]:
    e = cell.study.eval
    return {
        "training_seed": cell.seed,
        "demo_subset_seed": cell.subset_seed,
        "eval_rng_seed": e.seed,
        "eval_env_seeds": [e.seed, e.seed + e.episodes - 1],
        "pythonhashseed_train": cell.seed,
        "deterministic": cell.study.deterministic,
    }


def _update_manifest(cell: Cell, cell_dir: Path, runtime: Runtime, session: dict[str, Any]) -> None:
    path = cell_dir / "manifest.json"
    manifest = read_json(path) if path.exists() else {}
    manifest.update(
        {
            "schema": "rpe.manifest/v1",
            "cell": cell.name,
            "study": cell.study.name,
            "config_hash": cell.study.config_hash(),
            "train_hash": cell.train_hash,
            "eval_hash": cell.eval_hash,
            "train_identity": cell.train_identity(),
            "eval_identity": cell.eval_identity(),
            "seeds": seeds_record(cell),
        }
    )
    manifest.setdefault("sessions", []).append(
        {**base_manifest(runtime.device), "runtime": runtime.to_dict(), **session}
    )
    atomic_write_json(path, manifest)


def run_cell(
    cell: Cell,
    runs_dir: Path,
    runtime: Runtime,
    train_fn: TrainFn = train_cell,
    eval_fn: EvalFn = evaluate_cell,
) -> dict[str, Any]:
    cell_dir = runs_dir / cell.name
    result_path = cell_dir / "result.json"
    if cell_status(cell, runs_dir) == "complete":
        log.info("cell.skip", extra=fields(cell=cell.name))
        return dict(read_json(result_path))
    cell_dir.mkdir(parents=True, exist_ok=True)
    started, t0 = utc_now(), time.monotonic()
    status = "failed"
    try:
        checkpoint = train_fn(cell, cell_dir, runtime)
        episodes = eval_fn(cell, cell_dir, checkpoint, runtime)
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
            "eval_hash": cell.eval_hash,
            "eval_episodes": cell.study.eval.episodes,
            "eval_env_seed_start": cell.study.eval.seed,
            **summarize_episodes(episodes),
            "finished_at": utc_now(),
        }
        atomic_write_json(result_path, result)
        status = "complete"
        return result
    finally:
        _update_manifest(
            cell,
            cell_dir,
            runtime,
            {
                "started_at": started,
                "finished_at": utc_now(),
                "seconds": round(time.monotonic() - t0, 1),
                "status": status,
            },
        )


def select_cells(config: StudyConfig, only: Sequence[str] | None = None) -> list[Cell]:
    cells = config.cells()
    if only:
        names = {c.name for c in cells}
        unknown = sorted(set(only) - names)
        if unknown:
            raise ValueError(f"unknown cell(s) {unknown}; valid names: {sorted(names)}")
        cells = [c for c in cells if c.name in set(only)]
    return cells


def run_study(
    config: StudyConfig,
    runs_dir: Path,
    runtime: Runtime,
    only: Sequence[str] | None = None,
    train_fn: TrainFn = train_cell,
    eval_fn: EvalFn = evaluate_cell,
) -> list[dict[str, Any]]:
    cells = select_cells(config, only)
    log.info(
        "study.start", extra=fields(study=config.name, cells=len(cells), config_hash=config.config_hash())
    )
    results = []
    for i, cell in enumerate(cells, 1):
        log.info("cell.start", extra=fields(cell=cell.name, index=f"{i}/{len(cells)}"))
        r = run_cell(cell, runs_dir, runtime, train_fn, eval_fn)
        log.info("cell.result", extra=fields(cell=cell.name, n_success=r["n_success"], n=r["n_episodes"]))
        results.append(r)
    return results
