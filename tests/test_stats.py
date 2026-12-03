"""Statistics are checked against reference values computed with SciPy 1.x / statsmodels
(``proportion_confint(method="wilson")``, ``confint_proportions_2indep(method="newcomb")``,
``fisher_exact``, ``binomtest``, ``proportions_ztest``, ``multipletests(method="holm")``)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rpe import stats

WILSON_REF = {  # (successes, n) -> statsmodels wilson 95%
    (0, 100): (0.0, 0.03699349820698569),
    (1, 100): (0.001767432064140647, 0.05448619617870533),
    (5, 100): (0.021543679154367966, 0.11175046923191914),
    (24, 100): (0.16691325556948777, 0.3323233634981448),
    (28, 100): (0.20139685211186215, 0.3748802870992117),
    (50, 100): (0.4038315303659956, 0.5961684696340044),
}


@pytest.mark.parametrize(("counts", "expected"), WILSON_REF.items())
def test_wilson_matches_statsmodels(counts, expected):
    lo, hi = stats.wilson_interval(*counts)
    assert lo == pytest.approx(expected[0], abs=1e-9)
    assert hi == pytest.approx(expected[1], abs=1e-9)


def test_wilson_matches_lerobot_logged_interval():
    # study.log: "Success rate 28.0% (28/100 episodes, 95% Wilson interval 20.1% to 37.5%)"
    lo, hi = stats.wilson_interval(28, 100)
    assert (round(100 * lo, 1), round(100 * hi, 1)) == (20.1, 37.5)


def test_wilson_edge_cases():
    assert stats.wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = stats.wilson_interval(100, 100)
    assert hi == 1.0 and 0.96 < lo < 0.97
    assert stats.wilson_interval(0, 50)[1] > 0  # never zero width at 0%
    with pytest.raises(ValueError):
        stats.wilson_interval(5, 4)
    with pytest.raises(ValueError):
        stats.wilson_interval(-1, 4)


def test_wald_shows_the_failure_wilson_avoids():
    assert stats.wald_interval(0, 100) == (0.0, 0.0)  # zero width: claims certainty
    assert stats.wald_interval(1, 100)[0] < 0  # negative probability


def test_wilson_narrower_with_more_episodes():
    w100 = np.subtract(*stats.wilson_interval(28, 100)[::-1])
    w400 = np.subtract(*stats.wilson_interval(112, 400)[::-1])
    assert w400 == pytest.approx(w100 / 2, rel=0.05)  # width ~ 1/sqrt(n)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((56, 70, 48, 80), (0.05243147240236498, 0.33387265403690614)),  # Newcombe (1998) example
        ((28, 100, 5, 100), (0.13004213233423464, 0.32905569683818486)),
        ((28, 100, 24, 100), (-0.08125204454166965, 0.15976619344155446)),
        ((0, 100, 0, 100), (-0.03699349820698569, 0.03699349820698569)),
    ],
)
def test_newcombe_matches_statsmodels(args, expected):
    d, lo, hi = stats.newcombe_diff_interval(*args)
    assert d == pytest.approx(args[0] / args[1] - args[2] / args[3])
    assert (lo, hi) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (5, 28, 1.424098596328119e-05),
        (24, 28, 0.6289102631102844),
        (10, 24, 0.013550631819221753),
        (1, 28, 1.4255289444912755e-08),
        (0, 0, 1.0),
        (0, 1, 1.0),
    ],
)
def test_fisher_matches_scipy(a, b, expected):
    assert stats.fisher_exact(a, 100, b, 100) == pytest.approx(expected, rel=1e-6)


def test_fisher_unequal_groups():
    assert stats.fisher_exact(3, 15, 9, 12) == pytest.approx(0.007135699436143643, rel=1e-6)


@pytest.mark.parametrize(
    ("b", "c", "expected"),
    [
        (4, 27, 3.39532271027565e-05),
        (17, 21, 0.6271025701571489),
        (1, 28, 1.1175870895385742e-07),
        (0, 0, 1.0),
        (5, 5, 1.0),
        (0, 6, 0.03125),
    ],
)
def test_mcnemar_matches_exact_binomial(b, c, expected):
    assert stats.mcnemar_exact(b, c) == pytest.approx(expected, rel=1e-6)
    assert stats.mcnemar_exact(c, b) == pytest.approx(expected, rel=1e-6)  # symmetric


@pytest.mark.parametrize(
    ("s1", "s2", "z", "p"),
    [
        (28, 5, 4.3815485505653955, 1.1783877788745294e-05),
        (28, 24, 0.6448258802191617, 0.5190400285157362),
        (30, 40, -1.4824986333222028, 0.13820766697402564),
    ],
)
def test_two_proportion_ztest_matches_statsmodels(s1, s2, z, p):
    got_z, got_p = stats.two_proportion_ztest(s1, 100, s2, 100)
    assert got_z == pytest.approx(z, rel=1e-9)
    assert got_p == pytest.approx(p, rel=1e-6)


def test_ztest_degenerate():
    assert stats.two_proportion_ztest(0, 100, 0, 100) == (0.0, 1.0)


def test_holm_matches_statsmodels():
    assert stats.holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert stats.holm_adjust([0.2, 0.001, 0.6]) == pytest.approx([0.4, 0.003, 0.6])
    assert stats.holm_adjust([]) == []


def test_sample_size_formulas():
    assert stats.episodes_for_halfwidth(0.05) == 385  # ±5 points at p = 0.5
    assert stats.episodes_for_halfwidth(0.10) == 97
    n = stats.episodes_per_arm_for_power(0.24, 0.28)
    assert 1800 < n < 2000  # "roughly 1,900 episodes per arm" to detect 24% vs 28%


def test_t_critical_values():
    assert stats.t_critical_95(2) == pytest.approx(4.3027)
    assert stats.t_critical_95(11) == pytest.approx(2.2281)  # conservative: df 10
    assert stats.t_critical_95(1000) == pytest.approx(1.959964, abs=1e-6)


def test_seed_summary():
    one = stats.seed_summary([0.28])
    assert one.sd is None and one.t_low is None and one.mean == 0.28
    three = stats.seed_summary([0.20, 0.28, 0.30])
    assert three.mean == pytest.approx(0.26)
    assert three.sd == pytest.approx(float(np.std([0.20, 0.28, 0.30], ddof=1)))
    half = 4.3027 * three.sd / math.sqrt(3)
    assert three.t_low == pytest.approx(max(0.0, 0.26 - half))
    assert (three.min, three.max) == (0.20, 0.30)


def test_bootstrap_rate_is_reproducible_and_sensible():
    rng = np.random.default_rng(1)
    m = rng.random((1, 100)) < 0.3
    est, lo, hi = stats.hierarchical_bootstrap_rate(m, n_boot=4000, rng=0)
    assert stats.hierarchical_bootstrap_rate(m, n_boot=4000, rng=0) == (est, lo, hi)
    wl, wh = stats.wilson_interval(int(m.sum()), m.size)
    assert lo < est < hi
    assert lo == pytest.approx(wl, abs=0.03) and hi == pytest.approx(wh, abs=0.03)


def test_bootstrap_widens_with_between_seed_variance():
    rng = np.random.default_rng(2)
    same = rng.random((3, 100)) < 0.3
    spread = np.vstack([rng.random(100) < p for p in (0.1, 0.3, 0.5)])
    _, lo1, hi1 = stats.hierarchical_bootstrap_rate(same, n_boot=4000, rng=0)
    _, lo2, hi2 = stats.hierarchical_bootstrap_rate(spread, n_boot=4000, rng=0)
    assert (hi2 - lo2) > 1.5 * (hi1 - lo1)


def test_paired_bootstrap_diff_is_narrower_for_correlated_outcomes():
    rng = np.random.default_rng(3)
    easy = rng.random(200) < 0.4
    a = (easy | (rng.random(200) < 0.1))[None, :]
    b = (easy & (rng.random(200) < 0.9))[None, :]
    d, lo_p, hi_p = stats.hierarchical_bootstrap_diff(a, b, paired_episodes=True, n_boot=4000, rng=0)
    _, lo_u, hi_u = stats.hierarchical_bootstrap_diff(a, b, paired_episodes=False, n_boot=4000, rng=0)
    assert d == pytest.approx(a.mean() - b.mean())
    assert (hi_p - lo_p) < (hi_u - lo_u)
    with pytest.raises(ValueError):
        stats.hierarchical_bootstrap_diff(a, b[:, :100], paired_episodes=True)
