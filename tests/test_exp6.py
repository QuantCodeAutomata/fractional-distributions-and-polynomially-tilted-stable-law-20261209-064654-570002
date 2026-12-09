"""Tests of experiment 6: centered log of the fractional chi, Levy representation, bounds and the LNN limit."""
from __future__ import annotations

import mpmath as mp
import numpy as np
import pytest

from exp import exp6
from src import config, fchi, lnn, logchi

N = 120_000


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(config.SEED + 606)


def test_centered_cgf_and_cumulants_by_differences() -> None:
    mp.mp.dps = 40
    for a, k in ((0.8, 3.0), (1.2, -6.0)):
        c = exp6.mp_centered_cgf(a, k)
        assert abs(float(c(mp.mpf(0)))) < 1e-12
        assert abs(float(mp.diff(c, 0, 1))) < 1e-9
        for n in (2, 3, 4, 5, 6):
            assert float(mp.diff(c, 0, n)) == pytest.approx(logchi.log_cumulant(a, k, n), rel=1e-8)


def test_levy_representation_needs_kernel_exp_minus_zr() -> None:
    a, k, s = 0.8, 6.0, 0.5  # z = 5
    exact = float(logchi.centered_cgf(a, k, s))
    assert logchi.levy_centered_cgf(a, k, s, "z") == pytest.approx(exact, rel=1e-8)
    assert abs(logchi.levy_centered_cgf(a, k, s, "one") - exact) > 1e-3
    a, k, s = 0.8, 2.0, 0.4  # z = 1: both kernels coincide
    assert logchi.levy_centered_cgf(a, k, s, "one") == pytest.approx(float(logchi.centered_cgf(a, k, s)), rel=1e-8)


@pytest.mark.parametrize("a,k", [(0.4, 12.0), (1.6, -3.0)])
def test_levy_cumulants_match_polygamma(a: float, k: float) -> None:
    for n in (2, 3, 4, 5, 6):
        assert logchi.levy_cumulant(a, k, n) == pytest.approx(logchi.log_cumulant(a, k, n), rel=1e-8)


def test_kernel_and_variance_bounds() -> None:
    rows: list[dict] = []
    exp6.check_bounds(rows)
    assert rows and all(r["passed"] for r in rows)


def test_monte_carlo_cumulants_of_u(rng: np.random.Generator) -> None:
    for a, k in ((0.8, 3.0), (1.2, -6.0)):
        u = exp6.sample_u(a, k, N, rng)
        est = exp6.block_cumulants(u, (2, 3, 4), 20)
        for n, (val, se) in est.items():
            assert abs(val - logchi.levy_cumulant(a, k, n)) < 5.0 * se


@pytest.mark.parametrize("zeta", [1, -1])
def test_lnn_limit_along_exact_path(zeta: int, rng: np.random.Generator) -> None:
    tau2 = 0.25
    small, _ = exp6.limit_cell(tau2, 10.0, zeta, N, rng)
    large, dev = exp6.limit_cell(tau2, 300.0, zeta, N, rng)
    assert large["var_mc"] == pytest.approx(tau2, rel=0.02)
    assert abs(large["skew_exact"]) < abs(small["skew_exact"]) / 20.0
    assert abs(large["skew_exact"]) * 300.0 * np.sqrt(tau2) == pytest.approx(1.0, abs=0.02)
    assert large["exkurt_exact"] < small["exkurt_exact"] / 100.0
    for q in (1, 2, 3):
        assert large[f"mom{q}_exact"] == pytest.approx(large[f"mom{q}_limit"], rel=0.01)
    assert large["qq_maxdev"] < small["qq_maxdev"] and large["qq_maxdev"] < 0.06
    assert large["x_gap"] < 0.03
    assert large["x_exkurt_exact"] == pytest.approx(lnn.lnn_moments(np.sqrt(tau2))["exkurt"], rel=0.1)
    assert large["alpha_abs_k"] == pytest.approx(1.0 / tau2, rel=0.01)


def test_exact_path_relations() -> None:
    a, k = logchi.exact_path(0.25, 100.0, 1)
    assert (1.0 / a - 0.5) == pytest.approx(0.25 * 100.0) and k == 101.0
    assert fchi.branch(k, a) == (1, 100.0)
    a, k = logchi.exact_path(0.25, 100.0, -1)
    assert fchi.branch(k, a) == (-1, 100.0)
