"""Tests of experiment 1 (tilted stable law): small Monte Carlo sizes, real code paths."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from exp import exp1
from src import stable


def failed(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df[~df.passed]


def test_mellin_and_laplace() -> None:
    rows: list[dict] = []
    exp1.check_mellin(rows, np.random.default_rng(1), 200_000, a_grid=(0.5, 0.75))
    assert len(rows) == 2 * 7
    assert failed(rows).empty
    assert any(r["setting"].startswith("E[S^-q]") and "q=-" in r["setting"] for r in rows)  # q in (-a, 0) included


def test_normalizer_analytic_equals_numeric() -> None:
    rows: list[dict] = []
    exp1.check_normalizer(rows, a_grid=(0.25, 0.5, 0.75))
    assert len(rows) == 12 and failed(rows).empty
    assert stable.tilt_normalizer(0.5, 0.0) == pytest.approx(1.0)  # I_{a,0} = 1


def test_angular_sampler_uniform_at_b0_and_domain() -> None:
    rows: list[dict] = []
    exp1.check_angular(rows, np.random.default_rng(2), 50_000, a_grid=(0.5,), b_list=(0.0, 1.0))
    assert failed(rows).empty
    with pytest.raises(ValueError):
        stable.AngularSampler(0.5, -0.5)  # b must exceed -a


def test_moments_match_formula_and_diverge_outside_domain() -> None:
    rows: list[dict] = []
    detail = exp1.check_moments(rows, np.random.default_rng(3), 200_000, a_grid=(0.5,), c_grid=(1.0, -1.0, 2.0), sigma_grid=(0.5, 2.0))
    assert failed(rows).empty
    assert {"tested", "divergent", "infinite_variance"} <= set(detail.status)
    assert (detail.loc[detail.status == "divergent", "b_plus_cr"] <= -0.5).all()
    assert detail.loc[detail.status == "divergent", "formula"].isna().all()  # formula is nan outside b + cr > -a
    tested = detail[detail.status == "tested"]
    assert (tested.b_plus_cr > -0.5).all() and tested.formula.notna().all()
    div = detail[detail.divergence_order & (detail.sigma == 2.0)]
    assert (div.max_share > 0.1).all()  # one term dominates the sum when the mean is infinite


def test_biasing_shifts_tilt() -> None:
    rows: list[dict] = []
    exp1.check_biasing(rows, np.random.default_rng(4), 200_000, cases=((0.5, 1.0, 0.5), (0.5, 1.0, -0.5)))
    assert len(rows) == 6 and failed(rows).empty


def test_density_matches_histogram() -> None:
    rows: list[dict] = []
    exp1.check_density(rows, np.random.default_rng(5), 200_000, settings=((0.5, 0.0), (0.25, -0.1)), make_figure=False)
    assert len(rows) == 4 and failed(rows).empty


def test_crp_exact_moment_recursion() -> None:
    a, b = 0.5, 1.0
    m = exp1.crp_exact_moments(a, b, (1, 2, 3))
    assert m[0] == pytest.approx([1.0, 1.0])
    p1 = (b + a) / (1 + b)  # P(second customer opens a new table)
    assert m[1] == pytest.approx([1 + p1, 1 + 3 * p1])
    sim = exp1.crp_table_counts(a, b, (50,), 100_000, np.random.default_rng(6))[:, 0]
    exact = exp1.crp_exact_moments(a, b, (50,))[0]
    assert sim.mean() == pytest.approx(exact[0], rel=0.01)
    assert (sim**2).mean() == pytest.approx(exact[1], rel=0.02)


def test_crp_converges_to_tilted_stable_power() -> None:
    rows: list[dict] = []
    table = exp1.check_crp(rows, np.random.default_rng(7), (200, 5000), 400, 100_000, settings=((0.5, 1.0), (0.75, 3.0)), make_figure=False)
    assert failed(rows).empty
    last = table[table.n == 5000]
    assert np.allclose(last.exact_mean_ratio, 1.0, atol=0.03)
    assert np.allclose(last.exact_second_ratio, 1.0, atol=0.06)
