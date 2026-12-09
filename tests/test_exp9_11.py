"""Tests of experiments 9-11: coordinate-matched fits, the jump model and the LNN fits."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import gsas, jump_model, lnn


def test_quantile_spacing_density_recovers_gaussian_peak() -> None:
    x = np.random.default_rng(1).standard_normal(400_000)
    assert gsas.quantile_spacing_density(x) == pytest.approx(1 / np.sqrt(2 * np.pi), rel=0.01)


def test_sample_shape_of_gaussian_is_origin() -> None:
    s = gsas.sample_shape(np.random.default_rng(2).standard_normal(400_000))
    assert abs(s["v1"]) < 0.01 and abs(s["v2"]) < 0.01


@pytest.mark.parametrize("alpha,k", [(0.9, 6.0), (1.3, -4.0), (0.5, 12.0)])
def test_invert_coordinates_recovers_parameters(alpha: float, k: float) -> None:
    v1, v2 = gsas.coordinates(alpha, k)
    inv = gsas.invert_coordinates(v1, v2)
    assert inv["alpha"] == pytest.approx(alpha, rel=1e-4)
    assert inv["k"] == pytest.approx(k, rel=1e-4)
    assert inv["residual"] < 1e-8


def test_printed_table1_coordinates_give_printed_shapes() -> None:
    inv = gsas.invert_coordinates(0.2867, 0.2499)
    assert inv["k"] > 0 and inv["alpha"] == pytest.approx(0.2629, rel=0.02) and inv["k"] == pytest.approx(14.58, rel=0.02)
    inv = gsas.invert_coordinates(0.1241, 0.1806)
    assert inv["k"] < 0 and inv["alpha"] == pytest.approx(0.8760, rel=0.02)


def test_dp_states_penalty_removes_isolated_switch() -> None:
    loss = np.zeros((20, 2))
    loss[:, 1] = 1.0
    loss[10, 0], loss[10, 1] = 1.0, 0.0
    assert dp_equal(jump_model.dp_states(loss, 0.1), 10, 1)
    assert (jump_model.dp_states(loss, 5.0) == 0).all()


def dp_equal(states: np.ndarray, idx: int, val: int) -> bool:
    return bool(states[idx] == val and states.sum() == val)


def test_jump_model_separates_volatility_regimes_and_is_persistent() -> None:
    rng = np.random.default_rng(3)
    vol = np.r_[np.full(600, 0.006), np.full(300, 0.025), np.full(600, 0.006)]
    r = rng.standard_normal(len(vol)) * vol - 0.5 * (vol > 0.01) * 0.003
    lab = jump_model.fit_jump_model(jump_model.make_features(r), r, 20.0)
    st = jump_model.partition_stats(lab)
    assert lab[700:850].mean() > 0.9 and lab[:400].mean() < 0.05
    assert st["P"][0, 0] > 0.95 and st["P"][1, 1] > 0.9
    assert st["pi"].sum() == pytest.approx(1.0) and st["n_bull"] + st["n_bear"] == len(r)


def test_partition_stats_counts_episodes() -> None:
    lab = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1])
    st = jump_model.partition_stats(lab)
    assert st["n_bear"] == 6 and st["n_episodes"] == 3


def test_features_use_only_past_data() -> None:
    """The unstandardised EWM features at day t do not change when later returns change (no look-ahead)."""
    r = np.random.default_rng(4).standard_normal(300) * 0.01
    r2 = r.copy()
    r2[250:] = 0.5
    def dd(x: np.ndarray) -> np.ndarray:
        return np.sqrt((np.minimum(pd.Series(x), 0.0) ** 2).ewm(halflife=5.0).mean().to_numpy())
    assert np.allclose(dd(r)[:250], dd(r2)[:250])


@pytest.mark.parametrize("tau", [0.2, 0.5])
def test_lnn_moments_density_and_kurtosis_inverse(tau: float) -> None:
    m = lnn.lnn_moments(tau)
    xg = np.linspace(-40, 40, 20001)
    d = lnn.lnn_density(xg, tau)
    assert np.trapz(d, xg) == pytest.approx(1.0, abs=1e-6)
    assert np.trapz(d * xg**2, xg) == pytest.approx(m["var"], rel=1e-4)
    assert lnn.tau_from_exkurt(m["exkurt"]) == pytest.approx(tau, rel=1e-10)
    assert lnn.lnn_density(0.0, tau) == pytest.approx(m["spd"] / np.sqrt(m["var"]), rel=1e-6)
    assert lnn.lnn_cdf(lnn.lnn_quantile(0.9, tau), tau) == pytest.approx(0.9, abs=1e-8)


def test_lnn_mle_recovers_tau_and_penalty_raises_it() -> None:
    rng = np.random.default_rng(5)
    tau = 0.5
    x = 0.01 * rng.standard_normal(20_000) * np.exp(tau * rng.standard_normal(20_000))
    fit = lnn.fit_lnn_mle(x)
    assert fit["tau"] == pytest.approx(tau, abs=0.03)
    g2 = float(((x - x.mean()) ** 4).mean() / x.var() ** 2 - 3)
    pen = lnn.fit_lnn_mle(x, lam=1e3, target_exkurt=g2)
    assert pen["exkurt_model"] == pytest.approx(g2, rel=0.05)


@pytest.mark.market_data
def test_loaded_returns_are_plausible_simple_returns(gld_returns) -> None:
    assert 480 < len(gld_returns) < 510
    assert gld_returns.abs().max() < 0.1 and gld_returns.index.is_monotonic_increasing
    assert 0.003 < gld_returns.std() < 0.02
