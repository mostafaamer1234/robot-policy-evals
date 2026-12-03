"""Parent-side evaluation of one cell: run the evaluator child, store tidy per-episode records."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from rpe.config import Cell, Runtime
from rpe.evaluation.episodes import episodes_from_rpe, summarize_episodes
from rpe.evaluation.rollout import RAW_FILE
from rpe.logging_utils import fields, get_logger
from rpe.manifest import utc_now
from rpe.seeding import subprocess_env
from rpe.storage import atomic_write_json, read_json, read_table, write_table

log = get_logger(__name__)

SUMMARY_FILE = "summary.json"
EPISODES_STEM = "episodes"

Runner = Callable[[list[str], dict[str, str]], None]


def _subprocess_runner(cmd: list[str], env: dict[str, str]) -> None:
    subprocess.run(cmd, check=True, env=env)


def eval_command(cell: Cell, checkpoint: Path, out_dir: Path, runtime: Runtime) -> list[str]:
    e = cell.study.eval
    return [
        sys.executable,
        "-m",
        "rpe.evaluation.rollout",
        f"--checkpoint={checkpoint}",
        f"--out={out_dir}",
        f"--device={runtime.device}",
        f"--episodes={e.episodes}",
        f"--env-seed={e.seed}",
        f"--batch-size={e.batch_size}",
        f"--max-steps={e.max_steps}",
        f"--videos={e.videos}",
        f"--deterministic={int(cell.study.deterministic)}",
    ]


def is_evaluated(cell: Cell, eval_dir: Path) -> bool:
    summary = eval_dir / SUMMARY_FILE
    return (
        summary.exists()
        and read_json(summary).get("eval_hash") == cell.eval_hash
        and (eval_dir / f"{EPISODES_STEM}.parquet").exists()
    )


def evaluate_cell(
    cell: Cell, cell_dir: Path, checkpoint: Path, runtime: Runtime, runner: Runner = _subprocess_runner
) -> pd.DataFrame:
    """Evaluate (or reuse a matching evaluation of) one trained model. Returns per-episode rows."""
    eval_dir = cell_dir / "eval"
    if is_evaluated(cell, eval_dir):
        log.info("eval.skip", extra=fields(cell=cell.name, eval_hash=cell.eval_hash))
        return read_table(eval_dir / EPISODES_STEM)
    if eval_dir.exists():
        # Partial output, or produced by another evaluator/config: keep it, but out of the way.
        aside = cell_dir / f"eval.superseded-{int(time.time())}"
        shutil.move(str(eval_dir), aside)
        log.warning("eval.superseded", extra=fields(cell=cell.name, moved_to=str(aside)))
    started, t0 = utc_now(), time.monotonic()
    cmd = eval_command(cell, checkpoint, eval_dir, runtime)
    runner(cmd, subprocess_env(cell.study.eval.seed, cell.study.deterministic))
    raw = read_json(eval_dir / RAW_FILE)
    df = episodes_from_rpe(
        raw["per_episode"],
        study=cell.study.name,
        policy=cell.policy.type,
        demos=cell.demos,
        train_seed=cell.seed,
    )
    if len(df) != cell.study.eval.episodes:
        raise RuntimeError(f"{cell.name}: expected {cell.study.eval.episodes} episodes, got {len(df)}")
    write_table(df, eval_dir / EPISODES_STEM)
    summary = {
        "eval_hash": cell.eval_hash,
        "eval_identity": cell.eval_identity(),
        **summarize_episodes(df),
        "started_at": started,
        "finished_at": utc_now(),
        "seconds": round(time.monotonic() - t0, 1),
        "runtime": runtime.to_dict(),
        "command": cmd,
    }
    atomic_write_json(eval_dir / SUMMARY_FILE, summary)
    log.info(
        "eval.done", extra=fields(cell=cell.name, n_success=summary["n_success"], n=summary["n_episodes"])
    )
    return df
