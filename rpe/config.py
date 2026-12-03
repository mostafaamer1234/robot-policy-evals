"""Typed, validated study configuration (YAML -> pydantic) and its expansion into cells.

A *study* is a grid: policies x demonstration counts x training seeds. Each grid point is a
*cell*: one training run followed by one evaluation of its final checkpoint.

Two hashes identify a cell's work so that resuming never silently reuses stale outputs:

* ``train_hash`` covers everything that determines the trained weights (dataset, exact episode
  indices, policy type and overrides, steps, batch size, training seed).
* ``eval_hash`` covers everything that determines the evaluation (train_hash, evaluator version,
  number of rollouts, environment seeds, max steps).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from rpe.data import demo_subset

# Bump when the evaluation code changes in a way that can change per-episode numbers.
EVALUATOR_VERSION = "rpe-eval-1"
SUPPORTED_POLICIES = ("act", "diffusion")
OverrideValue = str | int | float | bool


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PolicySpec(_Strict):
    """One policy arm of the study."""

    type: Literal["act", "diffusion"]
    steps: PositiveInt = Field(description="Optimizer steps (equal budget across policies by design).")
    batch_size: PositiveInt
    save_freq: PositiveInt | None = Field(
        default=None,
        description="Checkpoint every N steps so an interrupted run resumes; defaults to the final step only.",
    )
    overrides: dict[str, OverrideValue] = Field(
        default_factory=dict,
        description="Extra LeRobot policy flags, e.g. {n_action_steps: 20} -> --policy.n_action_steps=20.",
    )

    @property
    def checkpoint_every(self) -> int:
        return self.save_freq or self.steps

    @model_validator(mode="after")
    def _save_freq_not_above_steps(self) -> PolicySpec:
        if self.save_freq is not None and self.save_freq > self.steps:
            raise ValueError(f"save_freq ({self.save_freq}) must be <= steps ({self.steps})")
        return self


class EvalSpec(_Strict):
    """Simulated evaluation: the same fixed environment seeds for every trained model (a paired design)."""

    episodes: PositiveInt = Field(description="Rollouts per trained model.")
    seed: int = Field(ge=0, description="Episode i starts from environment seed `seed + i`.")
    batch_size: PositiveInt = Field(default=25, description="Parallel simulated environments.")
    max_steps: PositiveInt = Field(default=300, description="Episode step limit (LeRobot's PushT default).")
    videos: int = Field(default=10, ge=0, description="Episodes rendered to mp4 for inspection.")

    @property
    def env_seeds(self) -> list[int]:
        return list(range(self.seed, self.seed + self.episodes))


class StudyConfig(_Strict):
    """A whole study: what to train, on how much data, with which seeds, and how to evaluate it."""

    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    description: str = ""
    dataset: str = "lerobot/pusht"
    total_episodes: PositiveInt = Field(default=206, description="Demonstrations available in the dataset.")
    demos: list[PositiveInt] = Field(min_length=1, description="Nested demonstration counts.")
    training_seeds: list[int] = Field(min_length=1, description="One trained model per seed per cell.")
    subset_seed: int = Field(default=0, ge=0, description="Seed of the shuffle that defines nested subsets.")
    vary_subset_with_seed: bool = Field(
        default=False,
        description=(
            "False: every training seed trains on the same demos, so seed spread measures training noise only. "
            "True: training seed k uses subset_seed + k, so spread also includes which demos were drawn."
        ),
    )
    deterministic: bool = Field(
        default=True,
        description="Request deterministic kernels (cuDNN deterministic, torch deterministic algorithms).",
    )
    policies: list[PolicySpec] = Field(min_length=1)
    eval: EvalSpec
    primary_comparison: tuple[str, int, int] | None = Field(
        default=None,
        description="Pre-registered headline comparison: (policy, demos_a, demos_b).",
    )

    @field_validator("demos")
    @classmethod
    def _demos_sorted_unique(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v):
            raise ValueError(f"demos must be unique, got {v}")
        return sorted(v)

    @field_validator("training_seeds")
    @classmethod
    def _seeds_unique(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v):
            raise ValueError(f"training_seeds must be unique, got {v}")
        if any(s < 0 for s in v):
            raise ValueError("training_seeds must be non-negative")
        return v

    @model_validator(mode="after")
    def _cross_field_checks(self) -> StudyConfig:
        too_many = [d for d in self.demos if d > self.total_episodes]
        if too_many:
            raise ValueError(f"demos {too_many} exceed total_episodes={self.total_episodes}")
        types = [p.type for p in self.policies]
        if len(set(types)) != len(types):
            raise ValueError(f"each policy type may appear once, got {types}")
        if self.primary_comparison is not None:
            policy, a, b = self.primary_comparison
            if policy not in types or a not in self.demos or b not in self.demos or a == b:
                raise ValueError(
                    f"primary_comparison {self.primary_comparison} is not a pair of cells in this study"
                )
        return self

    def cells(self) -> list[Cell]:
        return [
            Cell(study=self, policy=p, demos=n, seed=s)
            for p in self.policies
            for n in self.demos
            for s in self.training_seeds
        ]

    def config_hash(self) -> str:
        return stable_hash(self.model_dump(mode="json"))


class Cell(BaseModel):
    """One (policy, demonstrations, training seed) grid point."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    study: StudyConfig
    policy: PolicySpec
    demos: int
    seed: int

    @property
    def name(self) -> str:
        return f"{self.policy.type}_demos{self.demos}_seed{self.seed}"

    @property
    def subset_seed(self) -> int:
        return self.study.subset_seed + (self.seed if self.study.vary_subset_with_seed else 0)

    @cached_property
    def episode_indices(self) -> list[int]:
        return demo_subset(self.demos, seed=self.subset_seed, total=self.study.total_episodes)

    def train_identity(self) -> dict[str, Any]:
        """Everything that determines the trained weights (and nothing that doesn't)."""
        return {
            "dataset": self.study.dataset,
            "episodes": self.episode_indices,
            "policy": self.policy.type,
            "overrides": dict(sorted(self.policy.overrides.items())),
            "steps": self.policy.steps,
            "batch_size": self.policy.batch_size,
            "seed": self.seed,
        }

    def eval_identity(self) -> dict[str, Any]:
        e = self.study.eval
        return {
            "train_hash": self.train_hash,
            "evaluator": EVALUATOR_VERSION,
            "env": "gym_pusht/PushT-v0",
            "episodes": e.episodes,
            "env_seed_start": e.seed,
            "max_steps": e.max_steps,
        }

    @property
    def train_hash(self) -> str:
        return stable_hash(self.train_identity())

    @property
    def eval_hash(self) -> str:
        return stable_hash(self.eval_identity())


@dataclass(frozen=True)
class Runtime:
    """Where and how to run; never part of a cell's identity (it should not change the result)."""

    device: str = "cuda"
    num_workers: int | None = None  # LeRobot dataloader workers; 0 avoids shared-memory workers
    dataset_root: Path | None = None  # local copy of the dataset (offline machines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "num_workers": self.num_workers,
            "dataset_root": None if self.dataset_root is None else str(self.dataset_root),
        }


def stable_hash(obj: Any, length: int = 16) -> str:
    """SHA-256 of canonical JSON (sorted keys, no whitespace), truncated."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:length]


def load_config(path: str | Path) -> StudyConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return StudyConfig.model_validate(raw)
