"""Tests of experiment 5 (fractional F law): moment formula and domain, sampling paths, density, classical limit."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from scipy.special import gammaln

from exp import exp5
from src import config, fchi, gsas
from src.stable import sample_log_tilted_stable

N = 60_000


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(config.SEED + 505)


def test_moment_formula_matches_classical_F() -> None:
    d, k = 5, 10.0
    f = stats.f(d, k)
    for q in (1, 2):
        assert np.exp(exp5.log_moment_F(1.0, d, k, float(q))) == pytest.approx(f.moment(q), rel=1e-10)
    q = 0.7
    closed = (k / d) ** q * np.exp(gammaln(d / 2 + q) + gammaln(k / 2 - q) - gammaln(d / 2) - gammaln(k / 2))
    assert np.exp(exp5.log_moment_F(1.0, d, k, q)) == pytest.approx(closed, rel=1e-10)


def test_moment_domain_boundaries() -> None:
    alpha, d, k = 1.5, 2, 3.0  # ordinary: q < (z + alpha)/2 = 1.75 and q > -d/2 = -1
    assert np.isfinite(exp5.log_moment_F(alpha, d, k, 1.7))
    assert np.isnan(exp5.log_moment_F(alpha, d, k, 1.75))
    assert np.isnan(exp5.log_moment_F(alpha, d, k, -1.0))
    assert exp5.q_bounds(alpha, d, k) == (-1.0, 1.75)
    lo, hi = exp5.q_bounds(0.5, 10, -2.0)  # characteristic: lower q > -(z+alpha)/2 = -1.25, no upper bound
    assert lo == -1.25 and hi == np.inf
    assert np.isfinite(exp5.log_moment_F(0.5, 10, -2.0, 30.0))
    assert np.isnan(exp5.log_moment_F(0.5, 10, -2.0, -1.3))


def test_means_of_F_agree_with_squares_of_gsas() -> None:
    for alpha, k in ((0.5, 5.0), (1.5, -2.0)):
        ex2 = float(gsas.abs_moment(alpha, k, 2.0))
        assert float(np.exp(exp5.log_moment_F(alpha, 1, k, 1.0))) == pytest.approx(ex2, rel=1e-12)  # E F_{alpha,1,k} = m(-2)
        assert ex2 == pytest.approx(float(fchi.moment(alpha, k, -2.0)), rel=1e-12)


@pytest.mark.parametrize("alpha,k,d", [(0.5, 10.0, 2), (1.5, 5.0, 5), (1.0, -2.0, 1), (1.5, -5.0, 10)])
def test_paths_A_and_B_have_the_same_law(alpha: float, k: float, d: int, rng: np.random.Generator) -> None:
    zeta, z = fchi.branch(k, alpha)
    v = np.exp(fchi.sample_log_V(alpha, k, N, rng))
    log_t = sample_log_tilted_stable(alpha / 2, z / 2, N, rng)
    fa, fb = exp5.sample_F_A(alpha, k, d, v, rng), exp5.sample_F_B(alpha, k, d, log_t, rng)
    assert np.all(fa > 0) and np.all(fb > 0)
    assert stats.ks_2samp(fa, fb).statistic * np.sqrt(N / 2) < config.EXP5_KS_TOL
    zmax, nq = exp5.moment_ztests(alpha, d, k, fb)
    assert nq > 0 and zmax < config.EXP5_Z_TOL


def test_density_integrates_to_one_and_matches_classical_F() -> None:
    alpha, d, k = 1.0, 5, 10.0
    grid = gsas.mixing_grid(alpha, k)
    x, f, cdf = exp5.density_cdf(d, grid)
    assert cdf[-1] == pytest.approx(1.0, abs=config.EXP5_NORM_TOL)
    xg = np.linspace(0.05, 8.0, 60)
    np.testing.assert_allclose(exp5.density_F(xg, d, grid), stats.f(d, k).pdf(xg), atol=config.EXP5_CLASSICAL_DENSITY_TOL)
    np.testing.assert_allclose(np.interp(xg, x, cdf), stats.f(d, k).cdf(xg), atol=config.EXP5_CDF_QUAD_TOL * 2)


def test_density_integral_matches_monte_carlo_cdf(rng: np.random.Generator) -> None:
    alpha, d, k = 0.5, 2, -2.0
    grid = gsas.mixing_grid(alpha, k)
    x, f, cdf = exp5.density_cdf(d, grid)
    fa = exp5.sample_F_A(alpha, k, d, np.exp(fchi.sample_log_V(alpha, k, N, rng)), rng)
    for p in (0.1, 0.5, 0.9):
        assert np.interp(np.quantile(fa, p), x, cdf) == pytest.approx(p, abs=config.EXP5_KS_TOL / np.sqrt(N) + config.EXP5_CDF_QUAD_TOL)


def test_gsas_square_is_F_with_one_degree_of_freedom(rng: np.random.Generator) -> None:
    alpha, k = 1.0, 5.0
    x2 = gsas.sample_X(alpha, k, N, rng) ** 2
    ref = stats.f(1, k)  # alpha = 1: X ~ t_k, X^2 ~ F(1, k)
    assert stats.kstest(x2, ref.cdf).statistic * np.sqrt(N) < config.EXP5_KS_TOL


def test_divergence_beyond_upper_boundary(rng: np.random.Generator) -> None:
    alpha, d, k = 1.5, 2, 3.0
    _, hi = exp5.q_bounds(alpha, d, k)
    f = exp5.sample_F_A(alpha, k, d, np.exp(fchi.sample_log_V(alpha, k, N, rng)), rng)
    t = 1.5 * hi * np.log(f)
    share = float(1.0 / np.sum(np.exp(t - t.max())))
    assert share > config.EXP5_DIVERGENCE_SHARE
