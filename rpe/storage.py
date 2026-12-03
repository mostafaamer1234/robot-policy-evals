"""Atomic file writes and tidy-table I/O.

Every output that marks progress (``train.done``, ``episodes.parquet``, ``result.json``) is written to a
temporary file and renamed into place, so a crash can never leave a half-written file that a later
resume would mistake for a finished one.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=False, default=str) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_table(df: pd.DataFrame, stem: Path) -> tuple[Path, Path]:
    """Write ``stem.csv`` and ``stem.parquet`` atomically. Returns both paths."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path, pq_path = stem.with_suffix(".csv"), stem.with_suffix(".parquet")
    atomic_write_text(csv_path, df.to_csv(index=False))
    fd, tmp = tempfile.mkstemp(dir=stem.parent, prefix=f".{pq_path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, pq_path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return csv_path, pq_path


def read_table(stem: Path) -> pd.DataFrame:
    pq_path = stem.with_suffix(".parquet")
    if pq_path.exists():
        return pd.read_parquet(pq_path)
    return pd.read_csv(stem.with_suffix(".csv"))
