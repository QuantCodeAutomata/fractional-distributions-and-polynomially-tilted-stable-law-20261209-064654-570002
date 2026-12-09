"""Experiment 8: density-moment coordinates (v1, v2), the diagram of Figure 1 and the attainable-region boundary of
Figure 3 (paper Section 6.3, eqs. 6.21-6.24, Lemma 6.5).

Checks: (1) coordinate routes agree (shape statistics, moment formulas, gamma ratio, LNN, Gaussian origin);
(2) constant-k curves (quadrant, side of the LNN diagonal, approach to the origin); (3) the slope lemma
v2/v1 = H(z, zeta) + O(z^-2) uniformly in alpha; (4) Student curve; (5) boundary t(alpha), B(alpha), the limit
alpha -> 1+, the printed boundary values and the k -> 0- curves; (6) Figures 1 and 3 and the aggregate tables.
No random numbers are involved (all quantities are analytic).

Run as ``python -m exp.exp8 [--full]`` (--full is accepted for interface uniformity and changes nothing); writes
results/exp8_checks.csv, exp8_coordinates.csv, exp8_boundary.csv, exp8_slope.csv, exp8_empirical.csv,
exp8_figure1.png and exp8_figure3.png.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from src import config, coords, fchi, gsas, lnn, reporting  # noqa: E402

SQ2PI = float(np.sqrt(2.0 * np.pi))


def alpha_domain_min(k: float) -> float:
    """Lower edge of the alpha-domain with finite fourth moment of X: k > 5 - alpha (ordinary) or, for the moment
    m(1), |k| > 1 - alpha (characteristic)."""
    return max(0.0, 5.0 - k) if k > 0 else max(0.0, 1.0 - abs(k))


def alpha_grid(k: float) -> np.ndarray:
    """Alpha nodes of the constant-k curve: dense toward alpha = 2, geometric toward small alpha."""
    lo = max(config.EXP8_ALPHA_MIN, alpha_domain_min(k) + config.EXP8_DOMAIN_MARGIN)
    n = config.EXP8_ALPHA_POINTS // 2
    first = np.geomspace(lo, max(lo * 1.0001, 1.0), n) if lo < 1.0 else np.array([lo])
    return np.unique(np.concatenate([first, np.linspace(max(lo, 1.0), config.EXP8_ALPHA_MAX, n)]))


def curve(k: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(alpha, v1, v2) along the constant-k curve."""
    a = alpha_grid(k)
    v = np.array([gsas.coordinates(x, k) for x in a])
    return a, v[:, 0], v[:, 1]


def boundary_alpha(v1: float) -> float:
    """alpha in (1, 2) with t(alpha) = v1, for 0 < v1 < v1* (t decreases from v1* to 0)."""
    return float(brentq(lambda a: float(coords.boundary_t(a)) - v1, 1.0 + 1e-13, 2.0 - 1e-12, xtol=1e-15, rtol=1e-14))


def boundary_value(v1: float) -> float:
    """B(v1) of the attainable-region boundary for 0 < v1 < v1*; nan for v1 >= v1*."""
    if not 0.0 < v1 < coords.v1_asymptote():
        return float("nan")
    return float(coords.boundary_B(boundary_alpha(v1)))


def coordinates_table() -> pd.DataFrame:
    """Rows (k, alpha) -> (v1, v2, R) for the constant-k curves of Figure 1 and the k -> 0- curves."""
    frames = []
    for k in config.EXP8_K_POS + config.EXP8_K_NEG + config.EXP8_K_SMALL:
        a, v1, v2 = curve(k)
        frames.append(pd.DataFrame(dict(k=k, alpha=a, v1=v1, v2=v2, R=0.5 * (v1 + v2), v2_minus_v1=v2 - v1)))
    return pd.concat(frames, ignore_index=True)


def check_routes(rows: list[dict]) -> None:
    """Shape statistics, coordinates() and direct moment formulas agree; gamma-ratio form; LNN; Gaussian origin."""
    for a in config.EXP8_ROUTE_ALPHAS:
        for k in config.EXP8_ROUTE_K:
            if a <= alpha_domain_min(k):
                continue
            tag = f"alpha={a},k={k}"
            st, (c1, c2) = gsas.shape_stats(a, k), gsas.coordinates(a, k)
            lm = {q: float(fchi.log_moment(a, k, q)) for q in (-4.0, -2.0, 1.0)}
            d1, d2 = 0.25 * (lm[-4.0] - 2.0 * lm[-2.0]), (2.0 / 3.0) * (lm[1.0] + 0.5 * lm[-2.0])
            tol = config.EXP8_ROUTE_TOL
            reporting.add_check(rows, "route_stats_vs_coordinates_v1", tag, st["v1"], c1, tol)
            reporting.add_check(rows, "route_stats_vs_coordinates_v2", tag, st["v2"], c2, tol)
            reporting.add_check(rows, "route_direct_vs_coordinates_v1", tag, d1, c1, tol)
            reporting.add_check(rows, "route_direct_vs_coordinates_v2", tag, d2, c2, tol)
            reporting.add_check(rows, "route_exkurt_v1", tag, 0.25 * np.log1p(st["exkurt"] / 3.0), c1, tol)
            reporting.add_check(rows, "route_spd_v2", tag, (2.0 / 3.0) * np.log(SQ2PI * st["spd"]), c2, tol)
            if fchi.branch(k, a)[1] > 1.0:
                gr = {q: float(np.log(fchi.moment_gamma_ratio(a, k, q))) for q in (-4.0, -2.0, 1.0)}
                reporting.add_check(rows, "route_gamma_ratio_v1", tag, 0.25 * (gr[-4.0] - 2.0 * gr[-2.0]), c1,
                                    config.EXP8_GAMMA_RATIO_TOL)
                reporting.add_check(rows, "route_gamma_ratio_v2", tag, (2.0 / 3.0) * (gr[1.0] + 0.5 * gr[-2.0]), c2,
                                    config.EXP8_GAMMA_RATIO_TOL)
    for t2 in config.EXP8_LNN_TAU2:
        m = lnn.lnn_moments(np.sqrt(t2))
        v1, v2 = 0.25 * np.log1p(m["exkurt"] / 3.0), (2.0 / 3.0) * np.log(SQ2PI * m["spd"])
        tag = f"tau2={t2}"
        reporting.add_check(rows, "lnn_v1_equals_tau2", tag, v1, t2, 1e-13)
        reporting.add_check(rows, "lnn_v2_equals_tau2", tag, v2, t2, 1e-13)
        reporting.add_check(rows, "lnn_coordinates_function", tag, sum(gsas.lnn_coordinates(t2)), 2 * t2, 0.0)
    for k in (6.0, -1.0, -5.0):
        v1, v2 = gsas.coordinates(2.0, k)
        reporting.add_check(rows, "gaussian_origin", f"alpha=2,k={k}", abs(v1) + abs(v2), 0.0, 1e-12)
    reporting.add_check(rows, "gaussian_origin_lnn", "tau2=0", sum(gsas.lnn_coordinates(0.0)), 0.0, 0.0)


def check_curves(rows: list[dict], table: pd.DataFrame) -> None:
    """Quadrant, side of the diagonal, decay to the origin of the constant-k curves."""
    for k, g in table.groupby("k", sort=False):
        tag = f"k={k}"
        reporting.add_check(rows, "curve_finite_first_quadrant_violations", tag,
                            float(((~np.isfinite(g.v1)) | (~np.isfinite(g.v2)) | (g.v1 <= 0) | (g.v2 <= 0)).sum()), 0.0, 0.0)
        wrong = (g.v2 >= g.v1) if k > 0 else (g.v2 <= g.v1)
        reporting.add_check(rows, "curve_diagonal_side_violations", tag, float(wrong.sum()), 0.0, 0.0)
        reporting.add_check(rows, "curve_v1_decreasing_in_alpha_violations", tag, float((np.diff(g.v1.to_numpy()) >= 0).sum()), 0.0, 0.0)
        last = g.iloc[-1]
        reporting.add_check(rows, "curve_reaches_origin", tag, last.v1, 0.0, config.EXP8_ORIGIN_ALPHA_TOL)


def check_slope(rows: list[dict]) -> pd.DataFrame:
    """Lemma 6.5: z^2 |v2/v1 - H(z, zeta)| bounded uniformly in alpha, both branches."""
    lo, hi, n = config.EXP8_SLOPE_ALPHAS
    alphas = np.geomspace(lo, hi, n)
    out = []
    for zeta in (1, -1):
        for z in config.EXP8_Z:
            k = z + 1.0 if zeta > 0 else -z
            v = np.array([gsas.coordinates(a, k) for a in alphas])
            ratio = v[:, 1] / v[:, 0]
            err_h = np.abs(ratio - coords.slope_H(z, zeta)) * z**2
            err_f = np.abs(ratio - coords.slope_first_order(z, zeta)) * z**2
            out.append(dict(zeta=zeta, z=z, k=k, ratio_min=ratio.min(), ratio_max=ratio.max(), H=coords.slope_H(z, zeta),
                            first_order=coords.slope_first_order(z, zeta), max_z2_err_H=err_h.max(), max_z2_err_first=err_f.max(),
                            alpha_spread=ratio.max() - ratio.min()))
            tag = f"zeta={zeta},z={z}"
            reporting.add_check(rows, "slope_z2_error_H_bounded", tag, err_h.max(), 0.0, config.EXP8_SLOPE_C_H)
            reporting.add_check(rows, "slope_z2_error_first_order_bounded", tag, err_f.max(), 0.0, config.EXP8_SLOPE_C_FIRST)
            reporting.add_check(rows, "slope_alpha_spread_O_z2", tag, (ratio.max() - ratio.min()) * z**2, 0.0, config.EXP8_SLOPE_C_H)
    table = pd.DataFrame(out)
    for zeta, g in table.groupby("zeta"):
        reporting.add_check(rows, "slope_error_not_growing_in_z", f"zeta={zeta}",
                            float(g.max_z2_err_H.iloc[-1] <= 1.05 * g.max_z2_err_H.iloc[0]), 1.0, 0.0)
        reporting.add_check(rows, "slope_ordinary_form", f"zeta={zeta}", float(coords.slope_H(g.z.iloc[0], zeta)),
                            (1 - 3 / (g.z.iloc[0] + 1)) / (1 - 4 / (3 * (g.z.iloc[0] + 1))) if zeta > 0 else coords.slope_H(g.z.iloc[0], zeta), 1e-12)
    return table


def check_student(rows: list[dict]) -> None:
    """Student coordinates equal the alpha = 1 GSaS coordinates for k > 4."""
    for k in config.EXP8_STUDENT_K:
        s1, s2 = coords.student_coordinates(k)
        g1, g2 = gsas.coordinates(1.0, k)
        reporting.add_check(rows, "student_v1", f"k={k}", float(s1), g1, config.EXP8_STUDENT_TOL)
        reporting.add_check(rows, "student_v2", f"k={k}", float(s2), g2, config.EXP8_STUDENT_TOL)
        reporting.add_check(rows, "student_below_diagonal", f"k={k}", float(s2 < s1), 1.0, 0.0)


def check_boundary(rows: list[dict], table: pd.DataFrame) -> pd.DataFrame:
    """Boundary curve, limit alpha -> 1+, printed values and the k -> 0- curves."""
    v1_star = coords.v1_asymptote()
    a = 1.0 + np.concatenate([np.geomspace(config.EXP8_BOUNDARY_ALPHA_MIN, 0.5, config.EXP8_BOUNDARY_POINTS), [0.9999, 0.99999999]])
    a = np.unique(a)
    t, b = coords.boundary_t(a), coords.boundary_B(a)
    reporting.add_check(rows, "boundary_t_decreasing_in_alpha_violations", "alpha in (1,2)", float((np.diff(t) >= 0).sum()), 0.0, 0.0)
    reporting.add_check(rows, "boundary_B_decreasing_in_alpha_violations", "alpha in (1,2)", float((np.diff(b) >= 0).sum()), 0.0, 0.0)
    reporting.add_check(rows, "boundary_t_below_asymptote", "alpha in (1,2)", float(max(0.0, np.max(t) - v1_star)), 0.0, 0.0)
    reporting.add_check(rows, "boundary_limit_t", f"alpha=1+{config.EXP8_BOUNDARY_ALPHA_MIN:g}", float(t[0]), v1_star, config.EXP8_BOUNDARY_LIMIT_TOL)
    reporting.add_check(rows, "boundary_limit_B_diverges", f"alpha=1+{config.EXP8_BOUNDARY_ALPHA_MIN:g}", float(b[0] > config.EXP8_BOUNDARY_B_MIN), 1.0, 0.0)
    reporting.add_check(rows, "boundary_v1_star_excess_kurtosis_6", "v1*", 3.0 * np.expm1(4.0 * v1_star), 6.0, 1e-12)
    reporting.add_check(rows, "boundary_t_to_origin_at_alpha_2", "alpha=2-1e-9", float(coords.boundary_t(2.0 - 1e-9)), 0.0, 1e-8)
    frames = [pd.DataFrame(dict(kind="boundary", k=np.nan, alpha=a, v1=t, B=b, v2=np.nan, gap=np.nan, printed_B=np.nan))]
    printed = []
    for v1p, bp in config.EXP8_PRINTED_B:
        bc = boundary_value(v1p) if v1p < v1_star else float("nan")
        printed.append(dict(kind="printed", k=np.nan, alpha=np.nan, v1=v1p, B=bc, v2=np.nan, gap=bc - bp, printed_B=bp))
    for v1p, bp in config.EXP8_PRINTED_B[:2]:
        reporting.add_check(rows, "boundary_printed_value", f"v1={v1p}", boundary_value(v1p), bp, config.EXP8_PRINTED_B_TOL)
    frames.append(pd.DataFrame(printed))
    gaps = {}
    for k, g in table.groupby("k", sort=False):
        if k >= 0:
            continue
        g = g[(g.alpha > 1.0) & (g.v1 < v1_star)]
        bound = np.array([boundary_value(v) for v in g.v1])
        gap = bound - g.v2.to_numpy()
        gaps[k] = gap
        frames.append(pd.DataFrame(dict(kind="k_curve", k=k, alpha=g.alpha.to_numpy(), v1=g.v1.to_numpy(), B=bound,
                                        v2=g.v2.to_numpy(), gap=gap, printed_B=np.nan)))
        reporting.add_check(rows, "k_curve_inside_attainable_region_violations", f"k={k}", float((gap <= 0).sum()), 0.0, 0.0)
    ks = sorted((k for k in gaps if k >= -1.0), reverse=True)
    mid = np.array([np.argmin(np.abs(table[(table.k == k) & (table.alpha > 1.0) & (table.v1 < v1_star)].alpha.to_numpy() - 1.5)) for k in ks])
    gap_mid = [float(gaps[k][i]) for k, i in zip(ks, mid)]
    reporting.add_check(rows, "k_to_zero_gap_shrinks_monotone", "k=" + ",".join(f"{k:g}" for k in ks),
                        float(all(x < y for x, y in zip(gap_mid[:-1], gap_mid[1:]))), 1.0, 0.0)
    reporting.add_check(rows, "k_to_zero_gap_small_at_alpha_1.5", f"k={ks[0]:g}", gap_mid[0], 0.0, 1e-2)
    return pd.concat(frames, ignore_index=True)


def check_empirical(rows: list[dict]) -> pd.DataFrame:
    """Empirical points of Figure 1: R and membership in the attainable region."""
    out = []
    for name, v1, v2, kind in config.EXP8_EMPIRICAL:
        bnd = boundary_value(v1)
        inside = bool(np.isnan(bnd) or v2 < bnd)
        out.append(dict(name=name, v1=v1, v2=v2, R=0.5 * (v1 + v2), side="below diagonal" if v2 < v1 else "above diagonal",
                        boundary_B=bnd, attainable=inside))
        reporting.add_check(rows, "empirical_point_attainable", name, float(inside), 1.0, 0.0)
    return pd.DataFrame(out)


def student_curve() -> tuple[np.ndarray, np.ndarray]:
    """(v1, v2) of Student's t over the k nodes of the dotted curve."""
    k = np.geomspace(min(config.EXP8_STUDENT_PLOT_K), max(config.EXP8_STUDENT_PLOT_K), 300)
    v1, v2 = coords.student_coordinates(k)
    return np.asarray(v1), np.asarray(v2)


def plot_empirical(ax: plt.Axes) -> None:
    """Purple squares and black dots of Figure 1."""
    for name, v1, v2, kind in config.EXP8_EMPIRICAL:
        ax.plot(v1, v2, marker="s" if kind == "square" else "o", color="purple" if kind == "square" else "black", ms=6, ls="")
        ax.annotate(name, (v1, v2), textcoords="offset points", xytext=(4, 4), fontsize=7)


def plot_figure1(table: pd.DataFrame) -> None:
    """Figure 1: constant-k curves, Student curve, LNN diagonal, R contours and empirical points."""
    xmax, ymax = config.EXP8_FIG1_LIMITS
    fig, ax = plt.subplots(figsize=(7.0, 6.5))
    for k, g in table.groupby("k", sort=False):
        if k in config.EXP8_K_SMALL:
            continue
        ax.plot(g.v1, g.v2, color="tab:blue" if k > 0 else "tab:red", lw=1.2)
        inside = g[(g.v1 < xmax) & (g.v2 < ymax)]
        ax.annotate(f"k={k:g}", (inside.v1.iloc[0], inside.v2.iloc[0]), textcoords="offset points", xytext=(3, -10), fontsize=7,
                    color="tab:blue" if k > 0 else "tab:red")
    sv1, sv2 = student_curve()
    ax.plot(sv1, sv2, color="k", ls=":", lw=1.4, label="Student t (alpha=1, k>4)")
    ax.plot([0, xmax], [0, xmax], color="k", lw=1.0, label="LNN: k -> inf")
    for r in config.EXP8_R_LEVELS:
        ax.plot([0, 2 * r], [2 * r, 0], color="gray", ls="--", lw=0.8)
        ax.annotate(f"R={r:g}", (r, r), textcoords="offset points", xytext=(6, 6), fontsize=7, color="gray")
    plot_empirical(ax)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("v1 = (1/4) log(1 + gamma2/3)")
    ax.set_ylabel("v2 = (2/3) log(sqrt(2 pi) SPD)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Density-moment coordinates (blue: k>0 ordinary, red: k<0 characteristic)")
    reporting.save_figure(fig, "exp8_figure1")


def plot_figure3(table: pd.DataFrame, boundary: pd.DataFrame) -> None:
    """Figure 3: attainable-region boundary; (a) equal axis scales, (b) expanded ordinate."""
    amax, ymax = config.EXP8_FIG3_LIMITS
    v1_star = coords.v1_asymptote()
    bd = boundary[boundary.kind == "boundary"].sort_values("v1")
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.0))
    for i, ax in enumerate(axes):
        top = amax if i == 0 else ymax
        ax.plot(bd.v1, bd.B, color="k", lw=1.5, label="boundary B(t(alpha))")
        ax.axvline(v1_star, color="k", ls="--", lw=0.8, label="v1* = log(3)/4")
        v1g = np.concatenate([[0.0], bd.v1.to_numpy(), [v1_star]])
        bg = np.concatenate([[0.0], bd.B.to_numpy(), [1e6]])
        ax.fill_between(v1g, np.minimum(bg, top), top, where=v1g <= v1_star, color="lightgray", alpha=0.7, label="excluded region")
        for k, col in zip((-1.0, -0.01, -0.001), ("tab:red", "tab:orange", "tab:green")):
            g = table[table.k == k]
            ax.plot(g.v1, g.v2, color=col, lw=1.2, label=f"k={k:g}")
        plot_empirical(ax)
        ax.set_xlim(0, amax if i == 0 else 0.35)
        ax.set_ylim(0, top)
        ax.set_xlabel("v1")
        ax.set_ylabel("v2 = B")
        ax.set_title("(a) equal axis scales" if i == 0 else "(b) expanded ordinate")
        if i == 0:
            ax.set_aspect("equal")
    axes[1].legend(loc="upper left", fontsize=8)
    reporting.save_figure(fig, "exp8_figure3")


def run(full: bool = False) -> pd.DataFrame:
    """Run experiment 8 (analytic, ``full`` has no effect) and return the check table (saved to results/exp8_checks.csv)."""
    rows: list[dict] = []
    table = coordinates_table()
    check_routes(rows)
    check_curves(rows, table[~table.k.isin(config.EXP8_K_SMALL)])
    slope = check_slope(rows)
    check_student(rows)
    boundary = check_boundary(rows, table)
    empirical = check_empirical(rows)
    reporting.save_table(table, "exp8_coordinates")
    reporting.save_table(boundary, "exp8_boundary")
    reporting.save_table(slope, "exp8_slope")
    reporting.save_table(empirical, "exp8_empirical")
    plot_figure1(table)
    plot_figure3(table, boundary)
    return reporting.save_checks(rows, "exp8_checks")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="accepted for uniformity; experiment 8 has no Monte Carlo")
    df = run(parser.parse_args().full)
    print(df.groupby("check")["passed"].agg(["sum", "count"]).to_string())
    print(df[~df["passed"]].to_string())
    b = pd.read_csv(reporting.RESULTS_DIR / "exp8_boundary.csv")
    print(b[b.kind == "printed"].to_string())
    print(pd.read_csv(reporting.RESULTS_DIR / "exp8_slope.csv").to_string())


if __name__ == "__main__":
    main()
