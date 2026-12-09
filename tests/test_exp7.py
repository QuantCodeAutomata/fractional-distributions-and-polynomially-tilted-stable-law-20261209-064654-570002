"""Tests of experiment 7: CTS1 approximation of the centered log chi, samplers and the NTSR1 ratio."""
from __future__ import annotations

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

from exp import exp7
from src import config, cts, fchi, lnn, logchi

N = 100_000


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(config.SEED + 707)


def test_tempered_cgf_differentiates_to_cumulants() -> None:
    mp.mp.dps = 40
    for tau2, z, zeta in ((0.25, 10.0, 1), (0.15, 50.0, -1)):
        c = exp7.mp_tempered_cgf(tau2, z, zeta)
        for n in (2, 3, 4, 5, 6):
            ref = logchi.tempered_cumulant(tau2, z, zeta, n)
            assert float(mp.diff(c, 0, n)) == pytest.approx(ref, rel=1e-8)
            assert (-zeta) ** n * cts.cts_cumulant(tau2, z, n) == pytest.approx(ref, rel=1e-12)
        s = np.array([-1.0, 0.7, 1.3])
        np.testing.assert_allclose(logchi.tempered_cgf(tau2, z, zeta, s), cts.cts_cgf(tau2, z, -zeta * s), atol=1e-12)


def test_remainder_bounds_and_decay_rates() -> None:
    rows = [exp7.structure_row(0.25, z, zeta) for z in (20.0, 50.0, 100.0, 300.0) for zeta in (1, -1)]
    for r in rows:
        for n in (2, 3, 4, 5, 6):
            assert 0.0 <= r[f"R{n}"] <= r[f"R{n}_bound"] <= r[f"R{n}_bound_tau"]
    pos = [r for r in rows if r["zeta"] == 1]
    z = np.array([r["z"] for r in pos])
    assert exp7.loglog_slope(z, np.array([r["cgf_sup_diff"] for r in pos])) == pytest.approx(-3.0, abs=0.15)
    assert exp7.loglog_slope(z, np.array([r["R2"] for r in pos])) == pytest.approx(-3.0, abs=0.3)
    assert pos[-1]["cgf_sup_diff_z3"] == pytest.approx(config.EXP7_S_MAX**2 / 6.0, rel=0.05)


def test_parameter_map_round_trip() -> None:
    for tau2, z, zeta in ((0.15, 5.0, 1), (0.5, 300.0, -1)):
        alpha, k = logchi.exact_path(tau2, z, zeta)
        zeta_back, lam = fchi.branch(k, alpha)
        assert zeta_back == zeta and lam == pytest.approx(z)
        assert (1.0 / alpha - 0.5) / lam == pytest.approx(tau2, rel=1e-12)


def test_poisson_sampler_matches_its_truncated_cumulants(rng: np.random.Generator) -> None:
    tau2, z, eps_j = 0.25, 5.0, 0.2  # lam * eps_J = 1: a visible truncation bias of kappa_3
    tg = exp7.sampler_targets(tau2, z, eps_j)
    assert 1.0 - tg[3][1] / tg[3][0] == pytest.approx(1.0 - 2.0 / np.e, rel=1e-12)
    s = cts.sample_cts_poisson(tau2, z, 400_000, rng, eps_j)
    est = exp7.block_cumulants(s, (2, 3, 4), 20)
    assert abs(s.mean()) < 5.0 * s.std() / np.sqrt(len(s))
    assert abs(est[2][0] - tau2) < 5.0 * est[2][1]
    for n in (3, 4):
        assert abs(est[n][0] - tg[n][1]) < 5.0 * est[n][1]


def test_poisson_variance_exact_for_small_truncation(rng: np.random.Generator) -> None:
    tau2, z = 0.25, 5.0
    for eps_j in (1e-3, 1e-4):
        s = cts.sample_cts_poisson(tau2, z, 20_000, rng, eps_j)
        assert s.var() == pytest.approx(tau2, rel=0.05)
        assert abs(s.mean()) < 5.0 * s.std() / np.sqrt(len(s))


def test_fft_sampler_cumulants_and_agreement_with_poisson(rng: np.random.Generator) -> None:
    tau2, z = 0.25, 10.0
    s = exp7.cts.sample_cts_cf(tau2, z, N, rng)
    est = exp7.block_cumulants(s, (2, 3, 4), 20)
    assert abs(s.mean()) < 5.0 * s.std() / np.sqrt(N)
    for n in (2, 3, 4):
        target = tau2 if n == 2 else cts.cts_cumulant(tau2, z, n)
        assert abs(est[n][0] - target) < 5.0 * est[n][1]
    p = cts.sample_cts_poisson(tau2, z, 10_000, rng, 1e-3)
    assert stats.ks_2samp(p, s[:10_000]).pvalue > 1e-3


def test_library_fft_sampler_variance(rng: np.random.Generator) -> None:
    tau2, z = 0.25, 10.0
    s = cts.sample_cts_cf(tau2, z, 50_000, rng)
    assert s.var() == pytest.approx(tau2, rel=0.05)


@pytest.mark.parametrize("zeta", [1, -1])
def test_ntsr_converges_to_lnn_and_matches_gsas(zeta: int, rng: np.random.Generator) -> None:
    tau2 = 0.25
    small, _ = exp7.ntsr_cell(tau2, 5.0, zeta, N, rng)
    large, q = exp7.ntsr_cell(tau2, 300.0, zeta, N, rng)
    assert large["gap_tm_lnn"] < 0.03 and large["gap_prime_lnn"] < 0.03 and large["gap_tm_prime"] < 0.03
    assert large["exkurt_tm_exact"] == pytest.approx(lnn.lnn_moments(np.sqrt(tau2))["exkurt"], rel=0.05)
    assert large["exkurt_prime_exact"] == pytest.approx(lnn.lnn_moments(np.sqrt(tau2))["exkurt"], rel=0.05)
    assert small["exkurt_tm_exact"] != pytest.approx(small["exkurt_prime_exact"], rel=1e-3)
    assert abs(large["exkurt_tm_exact"] - large["exkurt_lnn"]) < abs(small["exkurt_tm_exact"] - small["exkurt_lnn"])
    assert abs(large["var_prime_mc"] - large["var_prime_exact"]) < 5.0 * large["var_prime_se"]
    assert abs(large["var_tm_mc"] - large["var_tm_exact"]) < 5.0 * large["var_tm_se"]
    assert q.shape[0] == 3
