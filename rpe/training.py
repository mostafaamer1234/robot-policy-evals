"""Training: drive LeRobot's training CLI for one cell, resumably.

The model code is LeRobot's; this module owns the command line, seeding, checkpoint/resume logic and
the ``train.done`` completion marker. Training runs in a child process (``rpe.lerobot_entry``) so GPU
memory is released between cells and a crash in one cell cannot corrupt the parent.

Resume rules for ``runs/<cell>/train``:

1. ``train.done`` exists with the same ``train_hash``      -> nothing to do.
2. ``train.done`` exists with a *different* ``train_hash`` -> error (the config changed; never reuse).
3. ``checkpoints/last`` exists                             -> ``--resume=true`` from that checkpoint.
4. the directory exists but holds no checkpoint            -> move it aside and start fresh.
5. otherwise                                               -> fresh run.
"""

from __future__ import annotations

import enum
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from rpe.config import Cell, Runtime
from rpe.logging_utils import fields, get_logger
from rpe.manifest import utc_now
from rpe.seeding import subprocess_env
from rpe.storage import atomic_write_json, read_json

log = get_logger(__name__)

TRAIN_DONE = "train.done"


class StaleRunError(RuntimeError):
    """Outputs on disk were produced by a different configuration than the one requested."""


class TrainAction(enum.Enum):
    SKIP = "skip"
    RESUME = "resume"
    FRESH = "fresh"
    RESTART = "restart"  # directory without a checkpoint: moved aside, then fresh


def final_checkpoint(train_dir: Path, steps: int) -> Path:
    return train_dir / "checkpoints" / f"{steps:06d}" / "pretrained_model"


def last_checkpoint(train_dir: Path) -> Path:
    return train_dir / "checkpoints" / "last" / "pretrained_model"


def decide_train_action(cell: Cell, cell_dir: Path) -> TrainAction:
    done = cell_dir / TRAIN_DONE
    train_dir = cell_dir / "train"
    if done.exists():
        recorded = read_json(done).get("train_hash")
        if recorded != cell.train_hash:
            raise StaleRunError(
                f"{cell.name}: {done} was written for train_hash={recorded}, but the config now gives "
                f"{cell.train_hash}. Use a fresh --runs directory or delete the cell."
            )
        if not final_checkpoint(train_dir, cell.policy.steps).exists():
            raise StaleRunError(f"{cell.name}: {done} exists but the final checkpoint is missing")
        return TrainAction.SKIP
    if (last_checkpoint(train_dir) / "train_config.json").exists():
        return TrainAction.RESUME
    if train_dir.exists():
        return TrainAction.RESTART
    return TrainAction.FRESH


def lerobot_train_args(cell: Cell, train_dir: Path, runtime: Runtime) -> list[str]:
    """Arguments for ``lerobot.scripts.lerobot_train`` (LeRobot 0.7.0 flag names)."""
    p = cell.policy
    args = [
        f"--policy.type={p.type}",
        f"--policy.device={runtime.device}",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id={cell.study.dataset}",
        f"--dataset.episodes={cell.episode_indices}",
        f"--steps={p.steps}",
        f"--batch_size={p.batch_size}",
        f"--save_freq={p.checkpoint_every}",
        "--log_freq=500",
        f"--seed={cell.seed}",
        f"--output_dir={train_dir}",
        "--trackio.enable=false",
        f"--cudnn_deterministic={'true' if cell.study.deterministic else 'false'}",
    ]
    if runtime.num_workers is not None:
        args.append(f"--num_workers={runtime.num_workers}")
    if runtime.dataset_root is not None:
        args.append(f"--dataset.root={runtime.dataset_root}")
    args += [f"--policy.{k}={_cli_value(v)}" for k, v in sorted(p.overrides.items())]
    return args


def lerobot_resume_args(train_dir: Path) -> list[str]:
    return [
        "--resume=true",
        f"--config_path={last_checkpoint(train_dir) / 'train_config.json'}",
        f"--output_dir={train_dir}",
    ]


def _cli_value(v: object) -> str:
    return str(v).lower() if isinstance(v, bool) else str(v)


def train_command(cell: Cell, train_dir: Path, runtime: Runtime, resume: bool) -> list[str]:
    lerobot_args = lerobot_resume_args(train_dir) if resume else lerobot_train_args(cell, train_dir, runtime)
    return [
        sys.executable,
        "-m",
        "rpe.lerobot_entry",
        "train",
        f"--rpe-seed={cell.seed}",
        f"--rpe-deterministic={int(cell.study.deterministic)}",
        "--",
        *lerobot_args,
    ]


Runner = Callable[[list[str], dict[str, str]], None]


def _subprocess_runner(cmd: list[str], env: dict[str, str]) -> None:
    subprocess.run(cmd, check=True, env=env)


def train_cell(cell: Cell, cell_dir: Path, runtime: Runtime, runner: Runner = _subprocess_runner) -> Path:
    """Train (or resume, or skip) one cell. Returns the final checkpoint directory."""
    train_dir = cell_dir / "train"
    action = decide_train_action(cell, cell_dir)
    log.info("train.decision", extra=fields(cell=cell.name, action=action.value, train_hash=cell.train_hash))
    if action is TrainAction.SKIP:
        return final_checkpoint(train_dir, cell.policy.steps)
    if action is TrainAction.RESTART:
        aside = cell_dir / f"train.incomplete-{int(time.time())}"
        shutil.move(str(train_dir), aside)
        log.warning("train.restart", extra=fields(cell=cell.name, moved_to=str(aside)))
    started, t0 = utc_now(), time.monotonic()
    cmd = train_command(cell, train_dir, runtime, resume=action is TrainAction.RESUME)
    runner(cmd, subprocess_env(cell.seed, cell.study.deterministic))
    checkpoint = final_checkpoint(train_dir, cell.policy.steps)
    if not checkpoint.exists():
        raise RuntimeError(f"{cell.name}: training finished but {checkpoint} does not exist")
    seconds = time.monotonic() - t0
    atomic_write_json(
        cell_dir / TRAIN_DONE,
        {
            "train_hash": cell.train_hash,
            "train_identity": cell.train_identity(),
            "checkpoint": str(checkpoint),
            "started_at": started,
            "finished_at": utc_now(),
            "seconds_this_session": round(seconds, 1),
            "resumed": action is TrainAction.RESUME,
            "runtime": runtime.to_dict(),
            "command": cmd,
        },
    )
    log.info("train.done", extra=fields(cell=cell.name, seconds=round(seconds, 1)))
    return checkpoint
