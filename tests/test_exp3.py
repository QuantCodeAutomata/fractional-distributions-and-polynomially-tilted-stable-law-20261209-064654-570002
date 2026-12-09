"""Tests of experiment 3 (fractional chi): identities, signs and domain behaviour on real code paths."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from exp import exp3
from src import config, fchi, logchi

N = 40_000


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(config.SEED + 303)


@pytest.mark.parametrize("alpha", [0.3, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("k", [1.5, 5.0, -1.0, -5.0])
def test_moment_forms_and_normalisation(alpha: float, k: float) -> None:
    q = np.array([-0.5, 0.5, 1.0, 2.0])
    zeta, z = fchi.branch(k, alpha)
    q = q[z + zeta * q > 0]
    assert fchi.moment(alpha, k, 0.0) == pytest.approx(1.0, abs=1e-13)
    np.testing.assert_allclose(fchi.moment(alpha, k, q), fchi.moment_gamma_ratio(alpha, k, q), rtol=1e-10)


def test_moment_domain_is_nan_outside() -> None:
    assert np.isnan(fchi.moment(0.5, 1.5, -1.0))  # z + q = -0.5 <= -alpha
    assert np.isfinite(fchi.moment(0.5, 1.5, -0.7))
    assert np.isnan(fchi.moment(1.5, -2.0, 4.0))  # z - q = -2 <= -alpha
    assert np.isfinite(fchi.moment(1.5, -2.0, 3.0))


def test_alpha2_point_mass(rng: np.random.Generator) -> None:
    for k in (3.0, -3.0):
        zeta, _ = fchi.branch(k, 2.0)
        v = fchi.sample_V(2.0, k, 50, rng)
        np.testing.assert_allclose(v, fchi.sigma_scale(2.0, abs(k)) ** zeta, rtol=1e-12)


@pytest.mark.parametrize("alpha,k", [(0.5, 3.0), (1.5, 2.0), (1.5, -2.0), (0.5, -5.0)])
def test_mc_moments_match_formula(alpha: float, k: float, rng: np.random.Generator) -> None:
    agg = exp3.mc_moment_rows(alpha, k, np.array([-1.0, -0.5, 0.5, 1.0, 2.0]), N, rng)
    assert agg["n_q_tested"] > 0
    assert agg["max_abs_z"] < config.EXP3_Z_TOL


def test_divergence_outside_domain(rng: np.random.Generator) -> None:
    agg = exp3.mc_moment_rows(0.3, 1.5, np.array([-2.0, -1.0, 1.0]), N * 5, rng)
    assert agg["n_divergent"] == 2
    assert agg["n_divergent_flagged"] == 2


def test_alpha1_is_classical_chi(rng: np.random.Generator) -> None:
    for k in (1.0, 3.0, 10.0):
        v = fchi.sample_V(1.0, k, N, rng)
        assert stats.kstest(v, stats.chi(k, scale=1 / np.sqrt(k)).cdf).pvalue > 1e-3
        assert fchi.moment(1.0, k, 2.0) == pytest.approx(1.0, rel=1e-12)
    for r in (1.0, 5.0):
        v = fchi.sample_V(1.0, -r, N, rng)
        assert stats.kstest(v, lambda x: stats.chi2.sf(r / x**2, r + 1)).pvalue > 1e-3


def test_closed_form_half_stable_matches_kanter(rng: np.random.Generator) -> None:
    for b in (0.0, 0.5, 2.0):
        closed = np.log(1.0 / (4.0 * rng.gamma(b + 0.5, size=N)))
        general = np.log(exp3.sample_tilted_stable(0.5, b, N, rng))
        assert stats.ks_2samp(closed, general).pvalue > 1e-3


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_reflection_moment_identity(alpha: float) -> None:
    q = np.array([-2.0, -0.5, 0.5, 1.0, 2.0, 3.0])
    for r in (1.0, 2.0, 5.0):
        lhs = fchi.moment(alpha, -r, q)
        rhs = fchi.moment(alpha, r, 1.0 - q) / fchi.moment(alpha, r, 1.0)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-10)


@pytest.mark.parametrize("alpha", [0.5, 1.5])
def test_reflection_density_identity(alpha: float) -> None:
    for r in (1.0, 2.0, 5.0):
        v = np.exp(np.linspace(-1, 1, 9) * np.sqrt(logchi.log_cumulant(alpha, -r, 2)) + logchi.log_mean(alpha, -r))
        lhs = fchi.density(v, alpha, -r)
        rhs = v**-3 * fchi.density(1 / v, alpha, r) / fchi.moment(alpha, r, 1.0)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-5)


def test_reflection_in_law(rng: np.random.Generator) -> None:
    for alpha, r in ((0.5, 2.0), (1.5, 1.0)):
        direct, refl = exp3.reflection_samples(alpha, r, N, rng)
        assert stats.ks_2samp(direct, refl).pvalue > 1e-3


def test_reflection_checks_pass(rng: np.random.Generator) -> None:
    rows: list[dict] = []
    exp3.check_reflection(rows, 100_000, rng, alphas=(0.5, 1.5), rs=(1.0, 3.0))
    failed = [r for r in rows if not r["passed"]]
    assert not failed, failed


def test_size_biasing_raises_tilt(rng: np.random.Generator) -> None:
    alpha, r = 0.5, 3.0
    logv = fchi.sample_log_V(alpha, r, 200_000, rng)
    w = np.exp(logv)
    ratio = np.sum(w * np.exp(0.5 * logv)) / np.sum(w)
    assert ratio == pytest.approx(float(fchi.moment(alpha, r, 1.5) / fchi.moment(alpha, r, 1.0)), rel=2e-2)


def test_gaussian_limits_mean_and_spread(rng: np.random.Generator) -> None:
    for alpha in (0.5, 1.5):
        sds = []
        for r in (30.0, 300.0):
            v = fchi.sample_V(alpha, r, N, rng)
            w = fchi.sample_V(alpha, -r, N, rng)
            sds.append(v.std())
            assert v.mean() == pytest.approx(alpha ** (-1 / alpha), rel=0.05)
            assert w.mean() == pytest.approx(alpha ** (1 / alpha), rel=0.05)
        assert sds[1] < 0.5 * sds[0]


def test_fourth_moment_threshold_and_characteristic_branch() -> None:
    for alpha in (0.5, 1.5):
        assert np.isnan(fchi.moment(alpha, 5.0 - alpha - 0.01, -4.0))
        assert np.isfinite(fchi.moment(alpha, 5.0 - alpha + 0.01, -4.0))
        assert np.isnan(fchi.moment(alpha, 5.0 - alpha, -4.0))  # boundary diverges
        for r in (1.0, 5.0):
            assert np.all(np.isfinite(fchi.moment(alpha, -r, -np.array([1.0, 4.0, 20.0]))))


def test_geometric_centring(rng: np.random.Generator) -> None:
    for alpha, k in ((0.5, 3.0), (1.5, -2.0)):
        lv = fchi.sample_log_V(alpha, k, N, rng) - logchi.log_mean(alpha, k)
        assert abs(lv.mean() / (lv.std() / np.sqrt(N))) < config.EXP3_Z_TOL
        h = 1e-5
        d = (fchi.log_moment(alpha, k, h) - fchi.log_moment(alpha, k, -h)) / (2 * h)
        assert d == pytest.approx(logchi.log_mean(alpha, k), abs=1e-6)
