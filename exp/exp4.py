"""Experiment 4: generalized symmetric alpha-stable (GSaS) law X = Z / V_{alpha,k} (paper Section 5).

Checks: quadrature density and characteristic function, closed-form special cases (SaS for k = 1, generalized
normal for k = -1, Student t for alpha = 1), absolute moments (5.5), shape statistics (5.9), the duality of
Proposition 5.2, tail exponents k + alpha and the Gaussian limits.

Run as ``python -m exp.exp4 [--full]``; writes results/exp4_checks.csv, results/exp4_tails.csv,
results/exp4_special_cases.png and results/exp4_tails.png.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.special import gammaln, logsumexp  # noqa: E402

from src import config, fchi, gsas, logchi, reporting  # noqa: E402

SQ2PI = float(np.sqrt(2.0 * np.pi))


def configs() -> list[tuple[float, float]]:
    """Grid of (alpha, k): ordinary k in EXP4_K_ORDINARY and characteristic k = -r for r in EXP4_R_CHAR."""
    ks = list(config.EXP4_K_ORDINARY) + [-r for r in config.EXP4_R_CHAR]
    return [(a, k) for a in config.EXP4_ALPHAS for k in ks]


def tail_index(alpha: float, k: float) -> float:
    """Exponent such that E|X|^q is finite iff q < tail_index: k + alpha - 1 (ordinary), infinity (characteristic)."""
    return k + alpha - 1.0 if k > 0 else np.inf


def _log_m(alpha: float, k: float, q: np.ndarray | float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return fchi.log_moment(alpha, k, q)


def normalisation(alpha: float, k: float, grid: tuple[np.ndarray, np.ndarray]) -> float:
    """int_{-X}^{X} l(x) dx with X = EXP4_NORM_X_MAX, trapezoid rule on a log-spaced grid of x > 0 (l is even)."""
    x = np.geomspace(1e-6, config.EXP4_NORM_X_MAX, config.EXP4_NORM_POINTS)
    d = gsas.density(x, alpha, k, grid)
    l0 = float(gsas.density(0.0, alpha, k, grid)[0])
    return 2.0 * (float(np.trapz(d, x)) + 0.5 * (l0 + d[0]) * x[0])


def check_density(rows: list[dict]) -> None:
    """Check 1: normalisation and symmetry of the quadrature density, CF(0) = 1, FFT-inverted CF versus quadrature."""
    stride = config.EXP4_FFT_STRIDE
    for alpha, k in configs():
        tag = f"alpha={alpha}, k={k}"
        grid = gsas.mixing_grid(alpha, k)
        reporting.add_check(rows, "density_normalisation", tag, normalisation(alpha, k, grid), 1.0, config.EXP4_NORM_TOL)
        x = np.linspace(0.0, 10.0, 41)
        sym = float(np.max(np.abs(gsas.density(x, alpha, k, grid) - gsas.density(-x, alpha, k, grid))))
        reporting.add_check(rows, "density_symmetry", tag, sym, 0.0, 1e-14)
        reporting.add_check(rows, "cf_at_zero", tag, float(gsas.char_function(0.0, alpha, k, grid)[0]), 1.0,
                            config.EXP4_NORM_TOL)
        xf, lf = gsas.density_from_cf(alpha, k, grid=grid)
        xs = xf[::stride]
        lq = gsas.density(xs, alpha, k, grid)
        err = float(np.max(np.abs(lf[::stride] - lq)) / lq.max())
        reporting.add_check(rows, "cf_fft_vs_quadrature_density", tag, err, 0.0, config.EXP4_CF_DENSITY_TOL)


def mc_blocks(alpha: float, k: float, n: int, rng: np.random.Generator) -> dict:
    """Chunked Monte Carlo of X: per-block shape statistics, sums of |X|^q, divergence indicator and sign counts."""
    qs = np.array(config.EXP4_ABS_Q)
    q_div = 1.5 * tail_index(alpha, k) if k > 0 else None
    nb, m = config.EXP4_BLOCKS, n // config.EXP4_BLOCKS
    shapes, sums, pos = [], np.empty((nb, len(qs))), 0
    log_sum_div, log_max_div = [], -np.inf
    inv = np.nan
    for b in range(nb):
        x = gsas.sample_X(alpha, k, m, rng)
        shapes.append(gsas.sample_shape(x))
        sums[b] = [np.mean(np.abs(x) ** q) for q in qs]
        pos += int(np.sum(x > 0))
        if b == 0:
            s2 = gsas.sample_shape(config.EXP4_SHAPE_SCALE * x + config.EXP4_SHAPE_SHIFT)
            inv = abs(s2["spd"] / shapes[0]["spd"] - 1.0)
            inv_kurt = abs(s2["exkurt"] - shapes[0]["exkurt"])
        if q_div is not None:
            t = q_div * np.log(np.abs(x))
            log_sum_div.append(logsumexp(t))
            log_max_div = max(log_max_div, float(t.max()))
    share = float(np.exp(log_max_div - logsumexp(log_sum_div))) if q_div is not None else np.nan
    return dict(shapes=pd.DataFrame(shapes), abs_means=sums, n=nb * m, pos=pos, share=share, q_div=q_div,
                spd_invariance=float(inv), exkurt_invariance=float(inv_kurt))


def check_mc(rows: list[dict], n: int, rng: np.random.Generator) -> None:
    """Checks 3 and 4: absolute moments (5.5), moment thresholds, shape statistics (5.9), affine invariance."""
    qs = np.array(config.EXP4_ABS_Q)
    for alpha, k in configs():
        tag = f"alpha={alpha}, k={k}"
        res = mc_blocks(alpha, k, n, rng)
        nn = res["n"]
        zs = res["pos"]
        reporting.add_check(rows, "mc_sign_symmetry_zscore", tag, (zs - nn / 2) / np.sqrt(nn / 4), 0.0, config.EXP4_Z_TOL,
                            stat=(zs - nn / 2) / np.sqrt(nn / 4), use_stat=True)
        ti = tail_index(alpha, k)
        zlist = []
        for j, q in enumerate(qs):
            ref = float(gsas.abs_moment(alpha, k, q))
            if q < ti and ti / q > config.EXP4_ABS_TAIL_INDEX_MIN:
                m2 = float(gsas.abs_moment(alpha, k, 2 * q))
                zlist.append((res["abs_means"][:, j].mean() - ref) / np.sqrt((m2 - ref**2) / nn))
            reporting.add_check(rows, "abs_moment_domain_nan_iff_q_ge_threshold", f"{tag}, q={q}",
                                float(np.isnan(ref)), float(q >= ti), 0.0)
        if zlist:
            mz = float(np.max(np.abs(zlist)))
            reporting.add_check(rows, "abs_moment_mc_zscore", tag, mz, 0.0, config.EXP4_Z_TOL, stat=mz, use_stat=True)
        if k > 0:
            reporting.add_check(rows, "divergence_flagged_beyond_threshold",
                                f"{tag}, q={res['q_div']:.3g}, max-term share={res['share']:.3g}",
                                float(res["share"] > config.EXP4_DIVERGENCE_SHARE), 1.0, 0.0)
        shape_checks(rows, alpha, k, res["shapes"], tag)
        reporting.add_check(rows, "spd_affine_invariance", tag, res["spd_invariance"], 0.0, 1e-9)
        reporting.add_check(rows, "exkurt_affine_invariance", tag, res["exkurt_invariance"], 0.0, 1e-9)
    var_identity(rows)


def shape_checks(rows: list[dict], alpha: float, k: float, shapes: pd.DataFrame, tag: str) -> None:
    """Analytic (5.9) versus gsas.shape_stats and block Monte Carlo (sd, excess kurtosis, SPD)."""
    ti = tail_index(alpha, k)
    ss = gsas.shape_stats(alpha, k)
    grid = gsas.mixing_grid(alpha, k)
    m = lambda q: float(np.exp(_log_m(alpha, k, q)))  # noqa: E731
    if ti > 4.0:
        ref = dict(var=m(-2.0), exkurt=3.0 * m(-4.0) / m(-2.0) ** 2 - 3.0, spd=m(1.0) * np.sqrt(m(-2.0)) / SQ2PI)
        for key in ("var", "exkurt", "spd"):
            reporting.add_check(rows, f"shape_{key}_formula_vs_src", tag, ss[key], ref[key], 1e-9 * max(1.0, abs(ref[key])))
        spd_q = float(gsas.density(0.0, alpha, k, grid)[0]) * np.sqrt(ss["var"])
        reporting.add_check(rows, "spd_formula_vs_quadrature", tag, spd_q, ss["spd"], 1e-2 * ss["spd"])
    nb = len(shapes)
    f_pop = population_central_density(alpha, k, grid)
    l0 = float(gsas.density(0.0, alpha, k, grid)[0])
    reporting.add_check(rows, "spd_estimator_bias_central_density", tag, f_pop / l0, 1.0, config.EXP4_SPD_BIAS_TOL)
    f_blocks = (shapes["spd"] / shapes["sd"]).to_numpy()
    reporting.add_check(rows, "mc_central_density_vs_estimator_population", tag, f_blocks.mean(), f_pop,
                        config.EXP4_SHAPE_Z_TOL * f_blocks.std(ddof=1) / np.sqrt(nb) + config.EXP4_SHAPE_BIAS_TOL * f_pop)
    if ti > 4.4:
        v = shapes["sd"].to_numpy()
        reporting.add_check(rows, "mc_shape_sd", tag, v.mean(), np.sqrt(ss["var"]),
                            config.EXP4_SHAPE_Z_TOL * v.std(ddof=1) / np.sqrt(nb) + config.EXP4_SHAPE_BIAS_TOL * np.sqrt(ss["var"]))
        v = shapes["spd"].to_numpy()
        ref = f_pop * np.sqrt(ss["var"])
        reporting.add_check(rows, "mc_shape_spd_vs_estimator_population", tag, v.mean(), ref,
                            config.EXP4_SHAPE_Z_TOL * v.std(ddof=1) / np.sqrt(nb) + config.EXP4_SHAPE_BIAS_TOL * ref)
    if ti > 8.0:
        v = shapes["exkurt"].to_numpy()
        se = v.std(ddof=1) / np.sqrt(nb)
        reporting.add_check(rows, "mc_shape_exkurt", tag, v.mean(), ss["exkurt"],
                            config.EXP4_SHAPE_Z_TOL * se + config.EXP4_SHAPE_BIAS_TOL * max(1.0, abs(ss["exkurt"])))


def population_central_density(alpha: float, k: float, grid: tuple[np.ndarray, np.ndarray]) -> float:
    """Population value of the quantile-spacing estimator (7.1): the half-widths h of PEAK_HALF_WIDTHS are mapped to
    exact quantiles Q(1/2 + h) of the quadrature CDF; the estimator is the intercept of the regression of
    f_h = h / Q(1/2 + h) (symmetric law) on (1, h^2). Differs from l(0) by the estimator bias at cusped peaks."""
    x = np.geomspace(1e-7, 200.0, config.EXP4_POP_X_POINTS)
    d = gsas.density(x, alpha, k, grid)
    l0 = float(gsas.density(0.0, alpha, k, grid)[0])
    cdf = np.concatenate([[0.5 * (l0 + d[0]) * x[0]], 0.5 * (l0 + d[0]) * x[0] + np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(x))])
    hs = np.asarray(config.PEAK_HALF_WIDTHS, dtype=float)
    f = hs / np.interp(hs, cdf, x)
    return float(np.linalg.lstsq(np.column_stack([np.ones_like(hs), hs**2]), f, rcond=None)[0][0])


def var_identity(rows: list[dict]) -> None:
    """Gaussian anchor of the shape formulas: V = const gives Var X = const^-2 and kurtosis 0 exactly at alpha = 2."""
    for k, var in ((5.0, 2.0), (-5.0, 0.5)):
        s = gsas.shape_stats(2.0, k)
        reporting.add_check(rows, "alpha2_variance", f"k={k}", s["var"], var, 1e-12)
        reporting.add_check(rows, "alpha2_exkurt", f"k={k}", s["exkurt"], 0.0, 1e-12)
        reporting.add_check(rows, "alpha2_spd_is_gaussian", f"k={k}", s["spd"], 1.0 / SQ2PI, 1e-12)


def check_special_cases(rows: list[dict], n: int, rng: np.random.Generator) -> dict:
    """Check 2: k = 1 (SaS), k = -1 (generalized normal) and alpha = 1 (Student t) against closed forms."""
    out: dict = dict(sas={}, gennorm={}, student={})
    xs = np.array(config.EXP4_SPECIAL_X)
    reporting.add_check(rows, "scipy_levy_stable_convention_alpha1", "pdf(0) = 1/pi",
                        float(stats.levy_stable(1.0, 0.0).pdf(0.0)), 1.0 / np.pi, 1e-6)
    reporting.add_check(rows, "scipy_levy_stable_convention_alpha2", "pdf(0) = 1/(2 sqrt(pi)): cf exp(-t^2)",
                        float(stats.levy_stable(2.0, 0.0).pdf(0.0)), 0.5 / np.sqrt(np.pi), 1e-6)
    ts = np.array(config.EXP4_CF_T)
    for alpha in config.EXP4_ALPHAS:
        tag = f"alpha={alpha}"
        grid = gsas.mixing_grid(alpha, 1.0)
        tt = np.linspace(0.0, 6.0, 61)
        reporting.add_check(rows, "sas_cf_vs_exp_minus_t_alpha", tag,
                            float(np.max(np.abs(gsas.char_function(tt, alpha, 1.0, grid) - np.exp(-tt**alpha)))), 0.0,
                            config.EXP4_SPECIAL_TOL)
        ref = stats.levy_stable(alpha, 0.0).pdf(xs)
        dq = gsas.density(xs, alpha, 1.0, grid)
        xf, lf = gsas.density_from_cf(alpha, 1.0, grid=grid)
        reporting.add_check(rows, "sas_density_vs_levy_stable", tag, float(np.max(np.abs(dq - ref))), 0.0,
                            config.EXP4_SPECIAL_TOL)
        reporting.add_check(rows, "sas_fft_density_vs_levy_stable", tag, float(np.max(np.abs(np.interp(xs, xf, lf) - ref))),
                            0.0, config.EXP4_SPECIAL_TOL)
        x = gsas.sample_X(alpha, 1.0, n, rng)
        zmax = 0.0
        for t in ts:
            phi = np.exp(-t**alpha)
            se = np.sqrt((1 + np.exp(-(2 * t) ** alpha)) / 2 - phi**2) / np.sqrt(n)
            zmax = max(zmax, abs((np.mean(np.cos(t * x)) - phi) / se))
        reporting.add_check(rows, "sas_mc_empirical_cf_zscore", tag, zmax, 0.0, config.EXP4_Z_TOL, stat=zmax, use_stat=True)
        xg = np.linspace(0.0, 8.0, 81)
        out["sas"][alpha] = (xg, gsas.density(xg, alpha, 1.0, grid), stats.levy_stable(alpha, 0.0).pdf(xg[::4]))
    for alpha in config.EXP4_ALPHAS:
        tag = f"alpha={alpha}"
        xg = np.linspace(0.0, 6.0, 61)
        dq = gsas.density(xg, alpha, -1.0)
        gn = stats.gennorm(alpha)
        reporting.add_check(rows, "gennorm_density_max_abs_err", tag, float(np.max(np.abs(dq - gn.pdf(xg)))), 0.0,
                            config.EXP4_SPECIAL_TOL)
        reporting.add_check(rows, "gennorm_scale_ratio_at_0", tag, float(dq[0] / gn.pdf(0.0)), 1.0, config.EXP4_NORM_TOL)
        reporting.add_check(rows, "gennorm_variance", tag, gsas.shape_stats(alpha, -1.0)["var"], float(gn.var()), 1e-9)
        x = gsas.sample_X(alpha, -1.0, n, rng)
        d = stats.kstest(x, gn.cdf).statistic * np.sqrt(n)
        reporting.add_check(rows, "gennorm_mc_ks", tag, d, 0.0, config.EXP4_KS_TOL, stat=d, use_stat=True)
        out["gennorm"][alpha] = (xg, dq, gn.pdf(xg))
    for k in config.EXP4_K_ORDINARY:
        tag = f"k={k}"
        xg = np.linspace(0.0, 10.0, 101)
        dq = gsas.density(xg, 1.0, k)
        t = stats.t(df=k)
        reporting.add_check(rows, "student_density_max_abs_err", tag, float(np.max(np.abs(dq - t.pdf(xg)))), 0.0,
                            config.EXP4_SPECIAL_TOL)
        x = gsas.sample_X(1.0, k, n, rng)
        d = stats.kstest(x, t.cdf).statistic * np.sqrt(n)
        reporting.add_check(rows, "student_mc_ks", tag, d, 0.0, config.EXP4_KS_TOL, stat=d, use_stat=True)
        out["student"][k] = (xg, dq, t.pdf(xg))
    return out


def check_duality(rows: list[dict]) -> None:
    """Check 5 (Proposition 5.2): l_{alpha,-r}(x) = lhat_{alpha,r}(x) / (sqrt(2 pi) m_{alpha,r}(1)) =
    lhat_{alpha,r}(x) / (2 pi l_{alpha,r}(0)); and sqrt(2 pi) m_{alpha,r}(1) = 2 pi l_{alpha,r}(0)."""
    lo, hi, npts = config.EXP4_DUALITY_X
    x = np.linspace(lo, hi, int(npts))
    for alpha in config.EXP4_ALPHAS:
        for r in config.EXP4_R_CHAR:
            tag = f"alpha={alpha}, r={r}"
            g_ord = gsas.mixing_grid(alpha, r)
            direct = gsas.density(x, alpha, -r)
            lhat = gsas.char_function(x, alpha, r, g_ord)
            m1 = float(fchi.moment(alpha, r, 1.0))
            l0 = float(gsas.density(0.0, alpha, r, g_ord)[0])
            peak = direct.max()
            reporting.add_check(rows, "duality_cf_over_sqrt2pi_m1", tag, float(np.max(np.abs(lhat / (SQ2PI * m1) - direct)) / peak),
                                0.0, config.EXP4_DUALITY_TOL)
            reporting.add_check(rows, "duality_cf_over_2pi_l0", tag,
                                float(np.max(np.abs(lhat / (2 * np.pi * l0) - direct)) / peak), 0.0, config.EXP4_DUALITY_TOL)
            reporting.add_check(rows, "duality_constant_sqrt2pi_m1_eq_2pi_l0", tag, SQ2PI * m1, 2 * np.pi * l0,
                                config.EXP4_NORM_TOL * SQ2PI * m1)


def tail_slopes(alpha: float, k: float) -> dict:
    """Local log-log slopes of the quadrature density in the far tail, restricted to x <= EXP4_TAIL_EDGE_FACTOR / v_min
    (v_min = lower edge of the mixing window, beyond which the quadrature is truncated). The plateau slope is the mean of
    the right-most 3 consecutive local slopes that agree within EXP4_TAIL_PLATEAU_TOL; otherwise the window does not
    resolve the asymptotic regime (resolved = False)."""
    mu = logchi.log_mean(alpha, k)
    sd = np.sqrt(logchi.log_cumulant(alpha, k, 2))
    x_hi = config.EXP4_TAIL_EDGE_FACTOR / np.exp(mu - config.MIXING_WIDTH_SD * sd)
    x = np.geomspace(x_hi / 10.0**config.EXP4_TAIL_DECADES, x_hi, config.EXP4_TAIL_X_POINTS)
    d = gsas.density(x, alpha, k)
    ok = d > 0
    x, d = x[ok], d[ok]
    slope = -np.diff(np.log(d)) / np.diff(np.log(x))
    best, resolved = slope[-3:].mean(), False
    for i in range(len(slope) - 3, -1, -1):
        trio = slope[i:i + 3]
        if np.ptp(trio) < config.EXP4_TAIL_PLATEAU_TOL * abs(trio.mean()):
            best, resolved = float(trio.mean()), True
            break
    return dict(alpha=alpha, k=k, target=k + alpha, slope=float(best), resolved=resolved, x_max=float(x[-1]), x=x, density=d)


def check_tails(rows: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    """Check 6: far-tail exponent -> k + alpha (ordinary branch, including SaS k = 1 and Student alpha = 1)."""
    items = []
    for alpha in config.EXP4_ALPHAS:
        for k in (1.0,) + tuple(config.EXP4_K_ORDINARY):
            items.append(tail_slopes(alpha, k))
    table = pd.DataFrame([{key: v for key, v in it.items() if key not in ("x", "density")} for it in items])
    for it in items:
        if it["resolved"]:
            reporting.add_check(rows, "tail_slope_vs_k_plus_alpha", f"alpha={it['alpha']}, k={it['k']}", it["slope"],
                                it["target"], config.EXP4_TAIL_SLOPE_TOL * it["target"])
    n_res = int(table["resolved"].sum())
    reporting.add_check(rows, "tail_slopes_at_least_4_resolved", f"{n_res} of {len(table)} configurations resolved",
                        float(n_res >= 4), 1.0, 0.0)
    return table, items


def check_limits(rows: list[dict], n: int, rng: np.random.Generator) -> None:
    """Check 7: large-r Gaussian limits X_{alpha,+r} -> alpha^{1/alpha} Z and X_{alpha,-r} -> alpha^{-1/alpha} Z, and
    alpha -> 2 (sqrt 2 Z for k > 0, Z / sqrt 2 for k < 0)."""
    for alpha in config.EXP4_LIMIT_ALPHAS:
        for sign, expo in ((+1.0, 1.0), (-1.0, -1.0)):
            lim = alpha ** (expo / alpha)
            sds, kss = [], []
            for r in config.EXP4_LIMIT_R:
                x = gsas.sample_X(alpha, sign * r, n, rng)
                sds.append(float(x.std()))
                kss.append(float(stats.kstest(x, stats.norm(scale=lim).cdf).statistic))
            tag = f"alpha={alpha}, {'ordinary' if sign > 0 else 'characteristic'}, r={config.EXP4_LIMIT_R[-1]:g}"
            reporting.add_check(rows, "limit_sd_rel_err", tag, sds[-1] / lim, 1.0, config.EXP4_LIMIT_SD_TOL)
            reporting.add_check(rows, "limit_ks_distance", tag, kss[-1], 0.0, config.EXP4_LIMIT_KS_TOL)
            reporting.add_check(rows, "limit_ks_decreasing_in_r", tag, float(kss[-1] < kss[0]), 1.0, 0.0)
    for alpha in config.EXP4_NEAR2_ALPHAS:
        for k in config.EXP4_NEAR2_K:
            x = gsas.sample_X(alpha, k, n, rng)
            lim_sd = np.sqrt(2.0) if k > 0 else 1.0 / np.sqrt(2.0)
            ss = gsas.shape_stats(alpha, k)
            tag = f"alpha={alpha}, k={k}"
            tol = config.EXP4_NEAR2_TOL if alpha >= 1.999 else 5 * config.EXP4_NEAR2_TOL
            reporting.add_check(rows, "near2_sd_vs_gaussian", tag, float(x.std()), lim_sd, tol * lim_sd)
            reporting.add_check(rows, "near2_variance_analytic_vs_gaussian", tag, ss["var"], lim_sd**2, tol * lim_sd**2)
            reporting.add_check(rows, "near2_exkurt_analytic_small", tag, abs(ss["exkurt"]), 0.0, 0.1)
            reporting.add_check(rows, "near2_exkurt_mc_vs_analytic", tag, float(stats.kurtosis(x)), ss["exkurt"],
                                0.05 + 5.0 * np.sqrt(24.0 / n))


def plot_special(sp: dict) -> None:
    """Figure: SaS (k=1) vs scipy levy_stable, generalized normal (k=-1) and Student t (alpha=1)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for alpha, (xg, dq, ref) in sp["sas"].items():
        (line,) = axes[0].semilogy(xg, dq, label=f"GSaS k=1, alpha={alpha}")
        axes[0].semilogy(xg[::4], ref, "k.", ms=4)
    axes[0].set_title("k=1: SaS (dots: scipy levy_stable)")
    for alpha, (xg, dq, ref) in sp["gennorm"].items():
        axes[1].semilogy(xg, dq, label=f"alpha={alpha}")
        axes[1].semilogy(xg, ref, "k.", ms=4)
    axes[1].set_title("k=-1: generalized normal (dots: scipy gennorm)")
    for k, (xg, dq, ref) in sp["student"].items():
        axes[2].semilogy(xg, dq, label=f"k={k}")
        axes[2].semilogy(xg, ref, "k.", ms=4)
    axes[2].set_title("alpha=1: Student t_k (dots: scipy t)")
    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("density")
        ax.legend(fontsize=7)
    fig.tight_layout()
    reporting.save_figure(fig, "exp4_special_cases")


def plot_tails(items: list[dict]) -> None:
    """Figure: log-log far tails of the quadrature density with the k+alpha reference slope at the last node."""
    fig, axes = plt.subplots(1, len(config.EXP4_ALPHAS), figsize=(16, 4), sharey=False)
    for ax, alpha in zip(axes, config.EXP4_ALPHAS):
        for it in (i for i in items if i["alpha"] == alpha):
            (line,) = ax.loglog(it["x"], it["density"], label=f"k={it['k']:g}" + ("" if it["resolved"] else " (window-limited)"))
            x0, d0 = it["x"][-1], it["density"][-1]
            xr = np.array([it["x"][len(it["x"]) // 2], x0])
            ax.loglog(xr, d0 * (xr / x0) ** -it["target"], ":", color=line.get_color())
        ax.set_title(f"alpha={alpha} (dotted: slope -(k+alpha))")
        ax.set_xlabel("x")
        ax.legend(fontsize=6)
    axes[0].set_ylabel("l(x)")
    fig.tight_layout()
    reporting.save_figure(fig, "exp4_tails")


def run(full: bool = False) -> pd.DataFrame:
    """Run experiment 4 and return the check table (also saved to results/exp4_checks.csv)."""
    rng = np.random.default_rng(config.SEED + config.EXP4_SEED_OFFSET)
    n = config.EXP4_MC_N_PAPER if full else config.EXP4_MC_N_RUN
    rows: list[dict] = []
    check_density(rows)
    sp = check_special_cases(rows, n, rng)
    check_mc(rows, n, rng)
    check_duality(rows)
    table, items = check_tails(rows)
    check_limits(rows, n, rng)
    reporting.save_table(table, "exp4_tails")
    plot_special(sp)
    plot_tails(items)
    return reporting.save_checks(rows, "exp4_checks")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper's Monte Carlo sizes")
    df = run(parser.parse_args().full)
    print(df.groupby("check")["passed"].agg(["sum", "count"]))
    print(df[~df["passed"]].to_string())


if __name__ == "__main__":
    main()
