"""Tests of experiment 2 (fractional gamma law): small sizes, real code paths."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import trapezoid

from exp import exp2
from src import fgamma

A_SMALL = (0.25, 0.5)


def failed(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df[~df.passed]


def test_wright_series_and_closed_forms() -> None:
    rows: list[dict] = []
    exp2.check_wright(rows, a_grid=(0.5,))
    assert failed(rows).empty
    assert {"wright_np_vs_mp", "M0_closed_form", "Mhalf_closed_form"} <= {r["check"] for r in rows}


def test_stable_normalisation_and_laplace() -> None:
    rows: list[dict] = []
    exp2.check_stable(rows, a_grid=(0.5,))
    assert failed(rows).empty
    assert sum(r["check"] == "stable_laplace" for r in rows) == 3


@pytest.mark.parametrize("a", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("p", [2.0, -1.0])
def test_density_normalises_and_matches_moments(a: float, p: float) -> None:
    sigma, d = 1.5, 0.5 * p
    assert exp2.integrate_density(a, sigma, d, p) == pytest.approx(1.0, abs=1e-6)
    x = sigma * np.geomspace(1e-4, 1e8, 6000)
    for r in (-0.5, 0.5):
        if (d + r) / p > -1:
            ref = fgamma.fg_moment(r, a, sigma, d, p)
            num = trapezoid(x**r * np.exp(exp2.ref_log_density(x, a, sigma, d, p)) * x, np.log(x))
            assert num == pytest.approx(ref, rel=1e-4)


def test_normalisation_check_over_grid() -> None:
    rows: list[dict] = []
    detail = exp2.check_normalisation(rows, a_grid=(0.5,))
    assert failed(rows).empty
    assert len(detail) == 3 * 5 * 5
    assert set(detail.p) == {0.5, 1.0, 2.0, -0.5, -1.0} and (detail.d == 0).any()


def test_inverse_map_and_special_cases() -> None:
    rows: list[dict] = []
    exp2.check_inverse_map(rows, a_grid=A_SMALL)
    exp2.check_special_cases(rows, a_grid=A_SMALL)
    assert failed(rows).empty
    with pytest.raises(ValueError):
        fgamma.fg_density(1.0, 0.5, 1.0, 2.0, -1.0)  # d/p = -2 is outside the domain


def test_removable_singularity_and_moment_divergence() -> None:
    rows: list[dict] = []
    exp2.check_singularity(rows)
    assert failed(rows).empty
    a, sigma, d, p = 0.5, 1.0, 1.0, 1.0
    assert math.isnan(fgamma.fg_moment(-2.0, a, sigma, d, p))  # (d+r)/p = -1
    assert fgamma.fg_moment(-1.99, a, sigma, d, p) > fgamma.fg_moment(-1.9, a, sigma, d, p) > 0
    c0 = math.exp(fgamma.fg_log_const(a, sigma, 0.0, p))
    assert c0 == pytest.approx(abs(p) / (a * sigma))  # C at d = 0


def test_half_is_shifted_generalized_gamma() -> None:
    rows: list[dict] = []
    exp2.check_half(rows)
    assert failed(rows).empty
    x = np.linspace(0.2, 4.0, 50)
    assert np.max(np.abs(fgamma.fg_density(x, 0.5, 1.0, 1.0, 1.0) - fgamma.gg_density(x, 1.0, 1.0, 1.0))) > 0.01
    assert np.allclose(fgamma.fg_density(x, 0.5, 1.0, 1.0, 1.0), fgamma.gg_density(x, 2.0, 2.0, 2.0), rtol=1e-8)


def test_monte_carlo_density_and_moments() -> None:
    rows: list[dict] = []
    grid = [(0.5, 1.0, 1.0), (0.25, -1.0, 0.0), (0.75, 0.5, 0.5)]
    detail = exp2.check_monte_carlo(rows, np.random.default_rng(7), 100_000, grid)
    assert failed(rows).empty
    assert set(detail.status.dropna()) <= {"tested", "skipped_low_power"}
    assert (detail[detail.kind == "moment"].dropna(subset=["z"]).z.abs() < 4.5).all()


def test_limits() -> None:
    rows: list[dict] = []
    detail = exp2.check_limit_zero(rows)
    assert failed(rows).empty
    assert detail.groupby(["sigma", "d", "p"]).density_max_abs.apply(lambda v: v.is_monotonic_decreasing).all()
    one = exp2.check_limit_one(rows, np.random.default_rng(8), 100_000)
    assert failed(rows).empty
    assert one.variance.is_monotonic_decreasing and (one.abs_dev_from_sigma.diff().dropna() < 0).all()
