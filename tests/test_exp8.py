"""Tests of experiment 8: density-moment coordinates, slope lemma, Student curve and attainable-region boundary."""
from __future__ import annotations

import numpy as np
import pytest

from exp import exp8
from src import coords, fchi, gsas, lnn


@pytest.mark.parametrize("alpha,k", [(0.6, 6.0), (1.4, 25.0), (0.8, -1.0), (1.8, -10.0)])
def test_coordinate_routes_agree(alpha: float, k: float) -> None:
    st = gsas.shape_stats(alpha, k)
    v1, v2 = gsas.coordinates(alpha, k)
    lm = {q: float(fchi.log_moment(alpha, k, q)) for q in (-4.0, -2.0, 1.0)}
    assert st["v1"] == pytest.approx(v1, abs=1e-12) and st["v2"] == pytest.approx(v2, abs=1e-12)
    assert v1 == pytest.approx(0.25 * (lm[-4.0] - 2.0 * lm[-2.0]), abs=1e-12)
    assert v2 == pytest.approx((2.0 / 3.0) * (lm[1.0] + 0.5 * lm[-2.0]), abs=1e-12)
    assert v1 == pytest.approx(0.25 * np.log1p(st["exkurt"] / 3.0), abs=1e-12)
    assert v2 == pytest.approx((2.0 / 3.0) * np.log(np.sqrt(2 * np.pi) * st["spd"]), abs=1e-12)


def test_lnn_points_on_the_diagonal_and_gaussian_origin() -> None:
    for t2 in (0.05, 0.25, 1.0):
        m = lnn.lnn_moments(np.sqrt(t2))
        assert 0.25 * np.log1p(m["exkurt"] / 3.0) == pytest.approx(t2, abs=1e-13)
        assert (2.0 / 3.0) * np.log(np.sqrt(2 * np.pi) * m["spd"]) == pytest.approx(t2, abs=1e-13)
    assert gsas.coordinates(2.0, 6.0) == pytest.approx((0.0, 0.0), abs=1e-12)


def test_constant_k_curves_side_of_diagonal_and_origin() -> None:
    for k in (4.5, 10.0):
        a, v1, v2 = exp8.curve(k)
        assert np.all(v1 > 0) and np.all(v2 > 0) and np.all(v2 < v1)
        assert v1[-1] < 1e-2
    for k in (-1.0, -6.0):
        a, v1, v2 = exp8.curve(k)
        assert np.all(v2 > v1) and v1[-1] < 1e-2


@pytest.mark.parametrize("zeta", [1, -1])
def test_slope_lemma_uniform_in_alpha(zeta: int) -> None:
    errs = []
    for z in (20.0, 100.0, 500.0):
        k = z + 1.0 if zeta > 0 else -z
        r = np.array([np.divide(*gsas.coordinates(a, k)[::-1]) for a in (0.05, 0.4, 1.0, 1.7)])
        errs.append(np.max(np.abs(r - coords.slope_H(z, zeta))) * z**2)
        assert np.ptp(r) * z**2 < 1.0
    assert max(errs) < 1.0 and errs[-1] <= errs[0] * 1.05
    assert coords.slope_H(100.0, 1) == pytest.approx((1 - 3 / 101) / (1 - 4 / (3 * 101)), rel=1e-12)


def test_student_curve_is_alpha_one() -> None:
    for k in (4.5, 10.0, 100.0):
        s = coords.student_coordinates(k)
        g = gsas.coordinates(1.0, k)
        assert float(s[0]) == pytest.approx(g[0], abs=1e-10) and float(s[1]) == pytest.approx(g[1], abs=1e-10)


def test_boundary_limits_and_printed_values() -> None:
    a = 1.0 + np.geomspace(1e-8, 0.9, 50)
    assert np.all(np.diff(coords.boundary_t(a)) < 0) and np.all(np.diff(coords.boundary_B(a)) < 0)
    assert float(coords.boundary_t(1.0 + 1e-8)) == pytest.approx(np.log(3.0) / 4.0, abs=1e-6)
    assert float(coords.boundary_B(1.0 + 1e-8)) > 10.0
    assert 3.0 * np.expm1(4.0 * coords.v1_asymptote()) == pytest.approx(6.0, rel=1e-12)
    assert exp8.boundary_value(0.1) == pytest.approx(0.4, abs=0.01)
    assert exp8.boundary_value(0.2) == pytest.approx(1.1, abs=0.01)
    assert np.isnan(exp8.boundary_value(0.3))


def test_exponential_power_and_small_k_curves_inside_region() -> None:
    star = coords.v1_asymptote()
    gaps = []
    for k in (-1.0, -0.1, -0.01):
        v1, v2 = gsas.coordinates(1.5, k)
        assert v1 < star
        gaps.append(exp8.boundary_value(v1) - v2)
    assert all(g > 0 for g in gaps) and gaps[0] > gaps[1] > gaps[2]


def test_empirical_points_are_attainable() -> None:
    rows: list[dict] = []
    df = exp8.check_empirical(rows)
    assert df.attainable.all() and all(r["passed"] for r in rows)
    assert df.set_index("name").loc["SPX bear", "R"] == pytest.approx(0.25735)
