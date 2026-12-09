"""Tests of experiment 4 (GSaS law): identities, special cases, duality and moment domains on real code paths."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from exp import exp4
from src import config, fchi, gsas

SQ2PI = np.sqrt(2.0 * np.pi)


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(config.SEED + 404)


@pytest.mark.parametrize("alpha,k", [(0.5, 3.0), (1.5, 2.0), (1.0, -2.0), (1.5, -3.0)])
def test_density_is_normalised_and_symmetric(alpha: float, k: float) -> None:
    grid = gsas.mixing_grid(alpha, k)
    assert exp4.normalisation(alpha, k, grid) == pytest.approx(1.0, abs=config.EXP4_NORM_TOL)
    x = np.linspace(0.1, 6.0, 15)
    np.testing.assert_allclose(gsas.density(x, alpha, k, grid), gsas.density(-x, alpha, k, grid), rtol=1e-13)


def test_sas_char_function_and_scipy_convention() -> None:
    assert stats.levy_stable(1.0, 0.0).pdf(0.0) == pytest.approx(1 / np.pi, rel=1e-6)  # cf exp(-|t|)
    t = np.linspace(0.0, 4.0, 9)
    for alpha in (0.5, 1.5):
        np.testing.assert_allclose(gsas.char_function(t, alpha, 1.0), np.exp(-t**alpha), atol=config.EXP4_SPECIAL_TOL)
    xs = np.array([0.0, 1.0, 3.0])
    np.testing.assert_allclose(gsas.density(xs, 1.5, 1.0), stats.levy_stable(1.5, 0.0).pdf(xs), atol=config.EXP4_SPECIAL_TOL)


def test_student_and_gennorm_special_cases() -> None:
    x = np.linspace(0.0, 8.0, 33)
    for k in (2.0, 5.0):
        np.testing.assert_allclose(gsas.density(x, 1.0, k), stats.t(df=k).pdf(x), atol=config.EXP4_SPECIAL_TOL)
    gn = stats.gennorm(1.5)  # scipy's gennorm(beta) has pdf beta/(2 Gamma(1/beta)) exp(-|x|^beta): same scale as GSaS k=-1
    np.testing.assert_allclose(gsas.density(x, 1.5, -1.0), gn.pdf(x), atol=config.EXP4_SPECIAL_TOL)
    assert gsas.shape_stats(1.5, -1.0)["var"] == pytest.approx(gn.var(), rel=1e-9)


def test_absolute_moment_formula_and_threshold(rng: np.random.Generator) -> None:
    alpha, k = 1.5, 5.0  # tail index k + alpha - 1 = 5.5
    for q in (1.0, 2.0, 4.0):
        assert np.isfinite(gsas.abs_moment(alpha, k, q))
    assert np.isnan(gsas.abs_moment(alpha, k, 5.5))
    assert np.isnan(gsas.abs_moment(alpha, 2.0, 3.0))  # variance needs k > 3 - alpha only for q = 2; q = 3 > 2.5
    assert np.isfinite(gsas.abs_moment(alpha, -1.0, 8.0))  # characteristic branch: all moments exist
    x = gsas.sample_X(alpha, k, 200_000, rng)
    assert np.mean(np.abs(x)) == pytest.approx(float(gsas.abs_moment(alpha, k, 1.0)), rel=0.02)
    m1 = float(fchi.moment(alpha, k, -1.0))
    assert float(gsas.abs_moment(alpha, k, 1.0)) == pytest.approx(np.sqrt(2 / np.pi) * m1, rel=1e-12)


def test_shape_statistics_formulas() -> None:
    alpha, k = 1.0, 10.0
    s = gsas.shape_stats(alpha, k)
    m = lambda q: float(fchi.moment(alpha, k, q))  # noqa: E731
    assert s["var"] == pytest.approx(m(-2.0))
    assert s["exkurt"] == pytest.approx(3 * m(-4.0) / m(-2.0) ** 2 - 3)
    assert s["spd"] == pytest.approx(m(1.0) * np.sqrt(m(-2.0)) / SQ2PI)
    assert s["exkurt"] == pytest.approx(stats.t(df=k).stats("k"), rel=1e-9)  # Student t_10: 6/(k-4)
    assert s["spd"] == pytest.approx(stats.t(df=k).pdf(0.0) * stats.t(df=k).std(), rel=1e-9)


def test_spd_is_affine_invariant(rng: np.random.Generator) -> None:
    x = gsas.sample_X(1.5, 3.0, 100_000, rng)
    a, b = config.EXP4_SHAPE_SCALE, config.EXP4_SHAPE_SHIFT
    s0, s1 = gsas.sample_shape(x), gsas.sample_shape(a * x + b)
    assert s1["spd"] == pytest.approx(s0["spd"], rel=1e-9)
    assert s1["exkurt"] == pytest.approx(s0["exkurt"], abs=1e-9)


@pytest.mark.parametrize("alpha,r", [(0.5, 3.0), (1.0, 2.0), (1.5, 6.0)])
def test_duality_proposition_5_2(alpha: float, r: float) -> None:
    x = np.linspace(-6.0, 6.0, 41)
    direct = gsas.density(x, alpha, -r)
    lhat = gsas.char_function(x, alpha, r)
    m1 = float(fchi.moment(alpha, r, 1.0))
    l0 = float(gsas.density(0.0, alpha, r)[0])
    assert np.max(np.abs(lhat / (SQ2PI * m1) - direct)) / direct.max() < config.EXP4_DUALITY_TOL
    assert SQ2PI * m1 == pytest.approx(2 * np.pi * l0, rel=config.EXP4_NORM_TOL)


def test_tail_slope_is_k_plus_alpha() -> None:
    for alpha, k in ((1.0, 2.0), (0.5, 3.0), (1.0, 1.0)):
        it = exp4.tail_slopes(alpha, k)
        assert it["resolved"]
        assert it["slope"] == pytest.approx(k + alpha, rel=config.EXP4_TAIL_SLOPE_TOL)


def test_gaussian_limits(rng: np.random.Generator) -> None:
    n = 60_000
    for alpha, k, expo in ((0.5, 100.0, 1.0), (1.5, -100.0, -1.0)):
        x = gsas.sample_X(alpha, k, n, rng)
        lim = alpha ** (expo / alpha)
        assert x.std() == pytest.approx(lim, rel=config.EXP4_LIMIT_SD_TOL)
        assert stats.kstest(x, stats.norm(scale=lim).cdf).statistic < config.EXP4_LIMIT_KS_TOL


def test_alpha_near_two_is_gaussian_with_branch_scale(rng: np.random.Generator) -> None:
    assert gsas.shape_stats(2.0, 5.0)["var"] == pytest.approx(2.0)
    assert gsas.shape_stats(2.0, -5.0)["var"] == pytest.approx(0.5)
    for k, sd in ((5.0, np.sqrt(2.0)), (-5.0, 1 / np.sqrt(2.0))):
        x = gsas.sample_X(1.999, k, 50_000, rng)
        assert x.std() == pytest.approx(sd, rel=0.03)
        assert abs(stats.kurtosis(x)) < 0.3
