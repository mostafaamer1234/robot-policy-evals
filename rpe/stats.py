"""Statistics for success-rate evaluations. Pure Python + NumPy, no SciPy.

Every function here is unit-tested against SciPy/statsmodels reference values (see
``tests/test_stats.py``). Plain-English explanations live in ``UPGRADE.md``.

Two sources of noise matter in this study and they need different tools:

* **Evaluation noise** -- which start states a trained model happened to face. One model,
  ``n`` rollouts, ``s`` successes: a binomial proportion. Use :func:`wilson_interval`.
* **Training noise** -- a different training seed gives a different model. Episodes from the same
  model are correlated, so pooling episodes across seeds and treating them as independent makes
  intervals too narrow. Use per-seed rates (:func:`seed_summary`) and the hierarchical bootstrap
  (:func:`hierarchical_bootstrap_diff`), which resamples seeds first and episodes second.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
import numpy.typing as npt

_NORMAL = NormalDist()


def z_value(confidence: float = 0.95) -> float:
    """Two-sided standard-normal critical value (1.95996... for 95%)."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    return _NORMAL.inv_cdf(1 - (1 - confidence) / 2)


def _check_counts(successes: int, n: int) -> None:
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"need 0 <= successes <= n, got successes={successes}, n={n}")


# --------------------------------------------------------------------------- single proportion


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Solves |p_hat - p| <= z * sqrt(p (1 - p) / n) for p. Using the *candidate* p in the variance (not
    p_hat) keeps the interval inside [0, 1] and stops it collapsing to zero width at 0 or n successes.

        centre    = (p_hat + z^2 / 2n) / (1 + z^2 / n)
        halfwidth = z / (1 + z^2 / n) * sqrt(p_hat (1 - p_hat) / n + z^2 / 4n^2)

    With no data (n = 0) every rate is consistent with the evidence, so (0, 1) is returned.
    """
    _check_counts(successes, n)
    if n == 0:
        return 0.0, 1.0
    z = z_value(confidence)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def wald_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Textbook normal-approximation interval, *unclipped*. Kept only to show why Wilson is used:
    at 0/n it has zero width and at 1/100 its lower bound is negative."""
    _check_counts(successes, n)
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    half = z_value(confidence) * math.sqrt(p * (1 - p) / n)
    return p - half, p + half


def episodes_for_halfwidth(halfwidth: float, p: float = 0.5, confidence: float = 0.95) -> int:
    """Rollouts needed so a normal-approx 95% interval has the given half-width (worst case p=0.5)."""
    if not 0 < halfwidth < 1:
        raise ValueError("halfwidth must be in (0, 1)")
    return math.ceil(z_value(confidence) ** 2 * p * (1 - p) / halfwidth**2)


def episodes_per_arm_for_power(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Rollouts per arm to detect p1 vs p2 with a two-sided two-proportion z-test."""
    if p1 == p2:
        raise ValueError("p1 and p2 must differ")
    za, zb = z_value(1 - alpha), _NORMAL.inv_cdf(power)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)


# --------------------------------------------------------------------------- two proportions


def newcombe_diff_interval(
    s1: int, n1: int, s2: int, n2: int, confidence: float = 0.95
) -> tuple[float, float, float]:
    """Difference p1 - p2 with Newcombe's hybrid score interval (method 10, built from two Wilsons).

    Returns (difference, low, high). Well-behaved at 0% and 100%, unlike the Wald difference interval.
    """
    _check_counts(s1, n1)
    _check_counts(s2, n2)
    if n1 == 0 or n2 == 0:
        raise ValueError("both groups need at least one episode")
    p1, p2 = s1 / n1, s2 / n2
    l1, u1 = wilson_interval(s1, n1, confidence)
    l2, u2 = wilson_interval(s2, n2, confidence)
    d = p1 - p2
    low = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, low, high


def two_proportion_ztest(s1: int, n1: int, s2: int, n2: int) -> tuple[float, float]:
    """Pooled two-proportion z-test. Returns (z, two-sided p). Large-sample; prefer Fisher for small counts."""
    _check_counts(s1, n1)
    _check_counts(s2, n2)
    pooled = (s1 + s2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (s1 / n1 - s2 / n2) / se
    return z, 2 * (1 - _NORMAL.cdf(abs(z)))


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact(s1: int, n1: int, s2: int, n2: int) -> float:
    """Two-sided Fisher exact test for independent proportions.

    Conditions on the total number of successes; the p-value sums the hypergeometric probabilities of
    every table at least as unlikely as the observed one (SciPy's convention).
    """
    _check_counts(s1, n1)
    _check_counts(s2, n2)
    total_s, total_n = s1 + s2, n1 + n2
    lo, hi = max(0, total_s - n2), min(total_s, n1)
    denom = _log_comb(total_n, total_s)

    def logp(k: int) -> float:
        return _log_comb(n1, k) + _log_comb(n2, total_s - k) - denom

    observed = logp(s1)
    p = sum(math.exp(logp(k)) for k in range(lo, hi + 1) if logp(k) <= observed + 1e-7)
    return min(1.0, p)


def binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.exp(_log_comb(n, i) + i * math.log(p) + (n - i) * math.log1p(-p)) for i in range(k + 1))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact McNemar test for paired binary outcomes (same start states, two models).

    ``b``: episodes only model A solved; ``c``: episodes only model B solved. Concordant episodes carry
    no information about the difference. Two-sided p = 2 * P(X <= min(b, c)), X ~ Binomial(b + c, 1/2).
    """
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    if b + c == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(b, c), b + c, 0.5))


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment (controls the family-wise error rate, any dependence)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


# --------------------------------------------------------------------------- across training seeds

# Two-sided 95% Student-t critical values; beyond the table the normal value is used.
_T95 = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    12: 2.1788,
    15: 2.1314,
    20: 2.0860,
    30: 2.0423,
    60: 2.0003,
    120: 1.9799,
}


def t_critical_95(df: int) -> float:
    """Two-sided 95% t critical value (conservative: uses the nearest tabulated df at or below)."""
    if df < 1:
        raise ValueError("df must be >= 1")
    usable = [d for d in _T95 if d <= df]
    return _T95[max(usable)] if df <= 120 else z_value(0.95)


@dataclass(frozen=True)
class SeedSummary:
    """Between-seed spread of per-seed success rates (one rate per trained model)."""

    n_seeds: int
    mean: float
    sd: float | None  # sample SD across seeds; None with one seed
    min: float
    max: float
    t_low: float | None  # mean ± t * sd / sqrt(k); None with one seed
    t_high: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def seed_summary(rates: Sequence[float]) -> SeedSummary:
    if not rates:
        raise ValueError("need at least one seed")
    k = len(rates)
    mean = float(np.mean(rates))
    if k == 1:
        return SeedSummary(1, mean, None, mean, mean, None, None)
    sd = float(np.std(rates, ddof=1))
    half = t_critical_95(k - 1) * sd / math.sqrt(k)
    return SeedSummary(
        k, mean, sd, float(min(rates)), float(max(rates)), max(0.0, mean - half), min(1.0, mean + half)
    )


BoolMatrix = npt.NDArray[np.bool_]


def _as_matrix(outcomes_by_seed: Sequence[Sequence[bool]] | BoolMatrix) -> BoolMatrix:
    m = np.asarray(outcomes_by_seed, dtype=bool)
    if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] < 1:
        raise ValueError("expected a (seeds, episodes) matrix of outcomes")
    return m


def hierarchical_bootstrap_rate(
    outcomes_by_seed: Sequence[Sequence[bool]] | BoolMatrix,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    rng: np.random.Generator | int | None = 0,
) -> tuple[float, float, float]:
    """Mean success rate with a two-level percentile bootstrap: resample seeds, then start states.

    Every model in a cell faces the same environment seeds, so one draw of start-state columns is
    shared by all resampled training seeds (seeds and start states are crossed, not nested). With one
    seed this reduces to the ordinary episode bootstrap. Returns (estimate, low, high).
    """
    m = _as_matrix(outcomes_by_seed)
    g = np.random.default_rng(rng)
    s, e = m.shape
    seeds = g.integers(0, s, size=(n_boot, s))
    eps = g.integers(0, e, size=(n_boot, 1, e))
    draws = m[seeds[:, :, None], eps].mean(axis=(1, 2))
    a = (1 - confidence) / 2
    return float(m.mean()), float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a))


def hierarchical_bootstrap_diff(
    a_by_seed: Sequence[Sequence[bool]] | BoolMatrix,
    b_by_seed: Sequence[Sequence[bool]] | BoolMatrix,
    paired_episodes: bool,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    rng: np.random.Generator | int | None = 0,
) -> tuple[float, float, float]:
    """Difference in mean success rate (A - B) with a two-level bootstrap.

    Training seeds are resampled independently for A and B (different seeds are different models).
    If ``paired_episodes`` -- both evaluated on the same environment seeds, columns aligned -- the same
    episode columns are drawn for both, which keeps the pairing and narrows the interval honestly.
    Returns (estimate, low, high).
    """
    a, b = _as_matrix(a_by_seed), _as_matrix(b_by_seed)
    if paired_episodes and a.shape[1] != b.shape[1]:
        raise ValueError("paired bootstrap needs the same number of episodes (same env seeds) in A and B")
    g = np.random.default_rng(rng)
    sa, ea = a.shape
    sb, eb = b.shape
    seeds_a = g.integers(0, sa, size=(n_boot, sa))
    seeds_b = g.integers(0, sb, size=(n_boot, sb))
    eps_a = g.integers(0, ea, size=(n_boot, 1, ea))
    eps_b = eps_a if paired_episodes else g.integers(0, eb, size=(n_boot, 1, eb))
    rate_a = a[seeds_a[:, :, None], eps_a].mean(axis=(1, 2))
    rate_b = b[seeds_b[:, :, None], eps_b].mean(axis=(1, 2))
    diffs = rate_a - rate_b
    q = (1 - confidence) / 2
    return float(a.mean() - b.mean()), float(np.quantile(diffs, q)), float(np.quantile(diffs, 1 - q))
