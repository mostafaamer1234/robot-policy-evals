"""Aggregate per-episode records into per-run, per-cell and comparison tables.

Levels of aggregation (all tidy, one row per unit):

* ``episodes``    -- one row per rollout (the raw evidence).
* ``runs``        -- one row per trained model (policy, demos, training seed). Wilson interval on that
                     model's rollouts: covers evaluation noise only.
* ``cells``       -- one row per (policy, demos). Mean of per-seed success rates, between-seed SD and
                     range, a t-interval across seeds, and a hierarchical bootstrap interval (seeds, then
                     start states). A pooled Wilson interval is included for reference and labelled: with
                     more than one seed it ignores that episodes from one model are correlated.
* ``comparisons`` -- a pre-specified family of pairwise differences with a bootstrap CI, Newcombe CI,
                     Fisher exact p, exact McNemar p when the design is paired, and Holm adjustment.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpe.config import StudyConfig
from rpe.evaluation.evaluate import EPISODES_STEM
from rpe.logging_utils import fields, get_logger
from rpe.metrics import EPISODE_COLUMNS
from rpe.stats import (
    fisher_exact,
    hierarchical_bootstrap_diff,
    hierarchical_bootstrap_rate,
    holm_adjust,
    mcnemar_exact,
    newcombe_diff_interval,
    seed_summary,
    wilson_interval,
)
from rpe.storage import read_json, read_table

log = get_logger(__name__)


# --------------------------------------------------------------------------- loading


def collect_episodes(runs_dir: Path, config: StudyConfig | None = None) -> pd.DataFrame:
    """All per-episode rows under ``runs_dir``; with a config, only cells of that study whose training
    matches (train_hash) and whose evaluation protocol matches (episodes and env seeds)."""
    wanted = {c.name: c for c in config.cells()} if config else None
    frames = []
    for result_path in sorted(runs_dir.glob("*/result.json")):
        result = read_json(result_path)
        if "schema" not in result:
            log.warning(
                "analysis.legacy_result_skipped",
                extra=fields(path=str(result_path), hint="rpe import-legacy"),
            )
            continue
        name = result_path.parent.name
        if wanted is not None:
            cell = wanted.get(name)
            if cell is None or result["train_hash"] != cell.train_hash:
                continue
            e = cell.study.eval
            if result["eval_episodes"] != e.episodes or result["eval_env_seed_start"] != e.seed:
                continue
        df = read_table(result_path.parent / "eval" / EPISODES_STEM)
        if config is not None:
            df = df.assign(study=config.name)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no completed runs found under {runs_dir}")
    return pd.concat(frames, ignore_index=True)[list(EPISODE_COLUMNS)]


def outcome_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    """(training seeds x environment seeds) success matrix for one cell; columns sorted by env seed."""
    wide = df.pivot(index="train_seed", columns="env_seed", values="success").sort_index(axis=1)
    if wide.isna().any().any():
        raise ValueError("training seeds of one cell were evaluated on different environment seeds")
    return wide.to_numpy(dtype=bool), [int(c) for c in wide.columns]


# --------------------------------------------------------------------------- tables


def _key(keys: Any) -> tuple[Any, ...]:
    """A pandas groupby key as a tuple (pandas types keys as Hashable)."""
    return tuple(keys) if isinstance(keys, tuple) else (keys,)


def runs_table(episodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in episodes.groupby(["policy", "demos", "train_seed"], sort=True):
        k = _key(keys)
        policy, demos, seed = str(k[0]), int(k[1]), int(k[2])
        n, s = len(g), int(g["success"].sum())
        lo, hi = wilson_interval(s, n)
        cens = g["coverage_censored"].to_numpy(dtype=bool)
        rows.append(
            {
                "policy": policy,
                "demos": demos,
                "train_seed": seed,
                "episodes": n,
                "successes": s,
                "success_rate": s / n,
                "success_wilson95_low": lo,
                "success_wilson95_high": hi,
                "mean_max_coverage": g["max_coverage"].mean(),
                "mean_max_coverage_upper": np.where(cens, 1.0, g["max_coverage"]).mean(),
                "coverage_censored_episodes": int(cens.sum()),
                "mean_max_scaled_reward": g["max_scaled_reward"].mean(),
                "metric_source": ",".join(sorted(g["metric_source"].unique())),
            }
        )
    return pd.DataFrame(rows)


def cells_table(episodes: pd.DataFrame, n_boot: int = 10_000, rng_seed: int = 0) -> pd.DataFrame:
    runs = runs_table(episodes)
    rows = []
    for keys, g in episodes.groupby(["policy", "demos"], sort=True):
        k = _key(keys)
        policy, demos = str(k[0]), int(k[1])
        r = runs[(runs.policy == policy) & (runs.demos == demos)]
        rates = r["success_rate"].tolist()
        ss = seed_summary(rates)
        matrix, _ = outcome_matrix(g)
        _, b_lo, b_hi = hierarchical_bootstrap_rate(matrix, n_boot=n_boot, rng=rng_seed)
        n, s = len(g), int(g["success"].sum())
        p_lo, p_hi = wilson_interval(s, n)
        cov_seed = r["mean_max_coverage"]
        rows.append(
            {
                "policy": policy,
                "demos": demos,
                "training_seeds": ss.n_seeds,
                "episodes_per_seed": int(matrix.shape[1]),
                "total_episodes": n,
                "success_rate_mean": ss.mean,
                "success_rate_sd_between_seeds": ss.sd,
                "success_rate_min_seed": ss.min,
                "success_rate_max_seed": ss.max,
                "success_t95_low": ss.t_low,
                "success_t95_high": ss.t_high,
                "success_bootstrap95_low": b_lo,
                "success_bootstrap95_high": b_hi,
                "pooled_successes": s,
                "pooled_wilson95_low": p_lo,
                "pooled_wilson95_high": p_hi,
                "mean_max_coverage": cov_seed.mean(),
                "mean_max_coverage_sd_between_seeds": cov_seed.std(ddof=1) if len(cov_seed) > 1 else None,
                "mean_max_coverage_upper": r["mean_max_coverage_upper"].mean(),
                "coverage_censored_episodes": int(r["coverage_censored_episodes"].sum()),
                "mean_max_scaled_reward": r["mean_max_scaled_reward"].mean(),
                "metric_source": ",".join(sorted(g["metric_source"].unique())),
            }
        )
    return pd.DataFrame(rows)


def comparison_family(cells: pd.DataFrame) -> list[tuple[str, tuple[str, int], tuple[str, int]]]:
    """Pre-specified comparisons, each as (kind, A, B) for the difference A - B.

    * data scaling, per policy: each demo count vs the next smaller one, plus largest vs smallest;
    * architecture, per demo count: every pair of policies (alphabetical: later minus earlier).
    """
    family: list[tuple[str, tuple[str, int], tuple[str, int]]] = []
    for policy, g in cells.groupby("policy", sort=True):
        counts = sorted(int(d) for d in g["demos"])
        for lo, hi in itertools.pairwise(counts):
            family.append(("data_scaling", (str(policy), hi), (str(policy), lo)))
        if len(counts) > 2:
            family.append(("data_scaling", (str(policy), counts[-1]), (str(policy), counts[0])))
    for n_demos, g in cells.groupby("demos", sort=True):
        for pa, pb in itertools.combinations(sorted(g["policy"]), 2):
            d = int(_key(n_demos)[0])
            family.append(("architecture", (str(pb), d), (str(pa), d)))
    return family


def comparisons_table(
    episodes: pd.DataFrame,
    primary: tuple[str, int, int] | None = None,
    n_boot: int = 10_000,
    rng_seed: int = 0,
) -> pd.DataFrame:
    cells = episodes[["policy", "demos"]].drop_duplicates()
    rows: list[dict[str, Any]] = []
    for kind, (pa, da), (pb, db) in comparison_family(cells):
        ga = episodes[(episodes.policy == pa) & (episodes.demos == da)]
        gb = episodes[(episodes.policy == pb) & (episodes.demos == db)]
        ma, seeds_a = outcome_matrix(ga)
        mb, seeds_b = outcome_matrix(gb)
        paired = seeds_a == seeds_b
        diff, lo, hi = hierarchical_bootstrap_diff(
            ma, mb, paired_episodes=paired, n_boot=n_boot, rng=rng_seed
        )
        sa, na, sb, nb = int(ma.sum()), ma.size, int(mb.sum()), mb.size
        _, n_lo, n_hi = newcombe_diff_interval(sa, na, sb, nb)
        p_fisher = fisher_exact(sa, na, sb, nb)
        single_seed = ma.shape[0] == 1 and mb.shape[0] == 1
        a_only = b_only = None
        p_mcnemar = None
        if paired and single_seed:
            a_only = int((ma[0] & ~mb[0]).sum())
            b_only = int((~ma[0] & mb[0]).sum())
            p_mcnemar = mcnemar_exact(a_only, b_only)
        is_primary = (
            primary is not None
            and kind == "data_scaling"
            and pa == pb == primary[0]
            and {da, db} == {primary[1], primary[2]}
        )
        rows.append(
            {
                "comparison": f"{pa}@{da} - {pb}@{db}",
                "kind": kind,
                "primary": is_primary,
                "policy_a": pa,
                "demos_a": da,
                "policy_b": pb,
                "demos_b": db,
                "seeds_a": ma.shape[0],
                "seeds_b": mb.shape[0],
                "rate_a": ma.mean(),
                "rate_b": mb.mean(),
                "diff": diff,
                "diff_bootstrap95_low": lo,
                "diff_bootstrap95_high": hi,
                "diff_newcombe95_low": n_lo,
                "diff_newcombe95_high": n_hi,
                "paired_env_seeds": paired,
                "only_a_succeeded": a_only,
                "only_b_succeeded": b_only,
                "p_mcnemar_exact": p_mcnemar,
                "p_fisher_exact": p_fisher,
                "test": "mcnemar_exact" if p_mcnemar is not None else "fisher_exact_pooled",
                "p_value": p_mcnemar if p_mcnemar is not None else p_fisher,
                "p_ignores_seed_clustering": not single_seed,
                # Headline interval: Newcombe (score-based, sound at 0 successes) when each arm is one model;
                # the seed-level bootstrap when there are several training seeds.
                "ci_method": "newcombe" if single_seed else "bootstrap_over_seeds",
                "diff_ci95_low": n_lo if single_seed else lo,
                "diff_ci95_high": n_hi if single_seed else hi,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = holm_adjust(df["p_value"].tolist())
        df["significant_holm_0.05"] = df["p_holm"] < 0.05
        df["bootstrap_ci_excludes_zero"] = (df["diff_bootstrap95_low"] > 0) | (
            df["diff_bootstrap95_high"] < 0
        )
    return df
