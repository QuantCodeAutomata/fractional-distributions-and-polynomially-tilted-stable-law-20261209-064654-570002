"""Experiment 5: fractional F law F_{alpha,d,k} = Q_d / (d V_{alpha,k}^2) (paper Section 5).

Checks: (1) two sampling paths (chi-square over fractional chi; gamma times tilted stable) agree; (2) the mixture
density (5.13) by quadrature and Monte Carlo; (3) moments (5.14) with their domain; (4) the classical F law at
alpha = 1; (5) the identity X^2 = F_{alpha,1,k} for the GSaS variable.

Run as ``python -m exp.exp5 [--full]``; writes results/exp5_checks.csv and results/exp5_qq.png.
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

from src import config, fchi, gsas, reporting  # noqa: E402
from src.stable import AngularSampler, sample_log_tilted_stable  # noqa: E402


def ks_configs() -> list[tuple[float, float]]:
    """Grid of (alpha, k) pairs."""
    ks = list(config.EXP5_K_ORDINARY) + list(config.EXP5_K_CHAR)
    return [(a, k) for a in config.EXP5_ALPHAS for k in ks]


def log_moment_F(alpha: float, d: float, k: float, q: np.ndarray | float) -> np.ndarray:
    """log E[F^q] = q log(2/d) + log Gamma(d/2+q) - log Gamma(d/2) + log m_{alpha,k}(-2q)  (5.14);
    nan unless q > -d/2 and z - 2 zeta q > -alpha."""
    q = np.asarray(q, dtype=float)
    with np.errstate(invalid="ignore"):
        out = (q * np.log(2.0 / d) + gammaln(d / 2.0 + q) - gammaln(d / 2.0) + fchi.log_moment(alpha, k, -2.0 * q))
    return np.where(q > -d / 2.0, out, np.nan)


def q_bounds(alpha: float, d: float, k: float) -> tuple[float, float]:
    """(lower, upper) open boundaries of the order q for which E[F^q] is finite."""
    zeta, z = fchi.branch(k, alpha)
    lo, hi = -d / 2.0, np.inf
    if zeta > 0:
        hi = (z + alpha) / 2.0
    else:
        lo = max(lo, -(z + alpha) / 2.0)
    return lo, hi


def sample_F_A(alpha: float, k: float, d: int, v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Path A: F = Q_d / (d V^2) with Q_d ~ chi2(d) independent of V."""
    return rng.chisquare(d, size=len(v)) / (d * v**2)


def sample_F_B(alpha: float, k: float, d: int, log_t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Path B (log space): F = (2/d) sigma^{-2 zeta} G_{d/2} T_{alpha/2,z/2}^{zeta}, G ~ Gamma(d/2, 1)."""
    zeta, _ = fchi.branch(k, alpha)
    log_sigma = fchi.log_sigma_scale(alpha, abs(k))
    log_g = np.log(rng.gamma(d / 2.0, size=len(log_t)))
    return np.exp(np.log(2.0 / d) - 2.0 * zeta * log_sigma + log_g + zeta * log_t)


def moment_ztests(alpha: float, d: int, k: float, f: np.ndarray) -> tuple[float, int]:
    """Max |z-score| of the sample means of F^q against (5.14) over EXP5_Q with variance existing (with margin)."""
    zeta, z = fchi.branch(k, alpha)
    n = len(f)
    zs = []
    for q in config.EXP5_Q:
        if not (z - 4.0 * zeta * q > -alpha + config.EXP5_VAR_MARGIN and q > -d / 4.0):
            continue
        mean = float(np.exp(log_moment_F(alpha, d, k, q)))
        var = float(np.exp(log_moment_F(alpha, d, k, 2.0 * q))) - mean**2
        zs.append((np.mean(f**q) - mean) / np.sqrt(var / n))
    return (float(np.max(np.abs(zs))) if zs else float("nan")), len(zs)


def qq_levels() -> np.ndarray:
    """Probability levels of the QQ comparisons."""
    lo, hi, n = config.EXP5_QQ_LEVELS
    return np.linspace(lo, hi, int(n))


def qq_tolerance(n: int) -> float:
    """Sampling-noise bound of the max log-quantile difference of two independent samples of size n."""
    return config.EXP5_QQ_SE_MULT * np.sqrt(2.0) * 2.0 / np.sqrt(config.EXP5_QQ_LEVELS[0] * n)


def density_F(x: np.ndarray, d: int, grid: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """f(x) = (d/2)^{d/2} x^{d/2-1} / Gamma(d/2) * sum_i w_i v_i^d exp(-d x v_i^2 / 2)  (5.13), quadrature over the
    fractional-chi mixing grid (nodes v, weights w)."""
    v, w = grid
    v, w = v[w > 0], w[w > 0]
    x = np.atleast_1d(np.asarray(x, dtype=float))
    log_c = 0.5 * d * np.log(0.5 * d) - gammaln(0.5 * d)
    out = np.empty_like(x)
    for i in range(0, len(x), 256):
        xs = x[i:i + 256, None]
        out[i:i + 256] = np.exp(log_c + (0.5 * d - 1.0) * np.log(xs[:, 0])
                                + logsumexp(np.log(w) + d * np.log(v) - 0.5 * d * xs * v**2, axis=1))
    return out


def density_cdf(d: int, grid: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-spaced x grid, density and cumulative integral (trapezoid in log x, plus the analytic mass below x_min
    from f ~ c x^{d/2-1})."""
    x = np.geomspace(config.EXP5_DENSITY_X_MIN, config.EXP5_DENSITY_X_MAX, config.EXP5_DENSITY_X_POINTS)
    f = density_F(x, d, grid)
    g = f * x
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(np.log(x)))]) + g[0] / (0.5 * d)
    return x, f, cdf


def check_paths_and_moments(rows: list[dict], n: int, rng: np.random.Generator) -> dict:
    """Checks 1 and 3: path A versus path B (two-sample KS, QQ, moment z-scores) and (5.14) with its domain."""
    store: dict = {}
    p = qq_levels()
    for alpha, k in ks_configs():
        zeta, z = fchi.branch(k, alpha)
        sampler = AngularSampler(alpha / 2.0, z / 2.0)
        v = np.exp(fchi.sample_log_V(alpha, k, n, rng, sampler))
        log_t = sample_log_tilted_stable(alpha / 2.0, z / 2.0, n, rng, sampler)
        for d in config.EXP5_D:
            tag = f"alpha={alpha}, k={k}, d={d}"
            fa, fb = sample_F_A(alpha, k, d, v, rng), sample_F_B(alpha, k, d, log_t, rng)
            ks = stats.ks_2samp(fa, fb).statistic * np.sqrt(n / 2.0)
            reporting.add_check(rows, "paths_AB_ks_scaled", tag, ks, 0.0, config.EXP5_KS_TOL, stat=ks, use_stat=True)
            dev = float(np.max(np.abs(np.log(np.quantile(fa, p)) - np.log(np.quantile(fb, p)))))
            reporting.add_check(rows, "paths_AB_qq_max_log_dev", tag, dev, 0.0, qq_tolerance(n))
            for name, f in (("A", fa), ("B", fb)):
                zmax, nq = moment_ztests(alpha, d, k, f)
                if nq:
                    reporting.add_check(rows, f"moment_zscore_path{name}", f"{tag}, {nq} orders", zmax, 0.0,
                                        config.EXP5_Z_TOL, stat=zmax, use_stat=True)
            check_domain(rows, alpha, d, k, tag, fa)
            if d == 5 and (alpha, k) in ((0.5, 3.0), (1.0, 5.0), (1.5, -2.0)):
                store[(alpha, k, d)] = (np.quantile(fa, p), np.quantile(fb, p))
    return store


def check_domain(rows: list[dict], alpha: float, d: int, k: float, tag: str, f: np.ndarray) -> None:
    """Analytic nan outside the moment domain and divergence indicator beyond the upper boundary."""
    lo, hi = q_bounds(alpha, d, k)
    inside = np.array([lo + 0.25 * (min(hi, lo + 8.0) - lo), lo + 0.75 * (min(hi, lo + 8.0) - lo)])
    reporting.add_check(rows, "moment_finite_inside_domain", tag, float(np.all(np.isfinite(log_moment_F(alpha, d, k, inside)))), 1.0, 0.0)
    reporting.add_check(rows, "moment_nan_below_lower_boundary", tag, float(np.isnan(log_moment_F(alpha, d, k, lo - 0.1))), 1.0, 0.0)
    reporting.add_check(rows, "moment_nan_at_lower_boundary", tag, float(np.isnan(log_moment_F(alpha, d, k, lo))), 1.0, 0.0)
    if np.isfinite(hi):
        reporting.add_check(rows, "moment_nan_at_upper_boundary", tag, float(np.isnan(log_moment_F(alpha, d, k, hi))), 1.0, 0.0)
        qd = config.EXP5_DIVERGENCE_FACTOR * hi
        t = qd * np.log(f)
        share = float(np.exp(t.max() - logsumexp(t)))
        reporting.add_check(rows, "divergence_flagged_beyond_upper_boundary", f"{tag}, q={qd:.3g}, max-term share={share:.3g}",
                            float(share > config.EXP5_DIVERGENCE_SHARE), 1.0, 0.0)
    else:
        reporting.add_check(rows, "all_positive_moments_finite_characteristic", tag,
                            float(np.all(np.isfinite(log_moment_F(alpha, d, k, np.array([1.0, 5.0, 20.0]))))), 1.0, 0.0)


def check_density(rows: list[dict], n: int, rng: np.random.Generator) -> None:
    """Check 2: density (5.13): normalisation, CDF versus path-A sample quantiles, and the MC expectation of the
    integrand E[V^d exp(-d x V^2 / 2)] against the quadrature."""
    lo, hi, m = config.EXP5_CDF_LEVELS
    p = np.linspace(lo, hi, int(m))
    for alpha, k in ks_configs():
        grid = gsas.mixing_grid(alpha, k)
        v = np.exp(fchi.sample_log_V(alpha, k, n, rng))
        for d in config.EXP5_D:
            tag = f"alpha={alpha}, k={k}, d={d}"
            x, f, cdf = density_cdf(d, grid)
            reporting.add_check(rows, "density_normalisation", tag, float(cdf[-1]), 1.0, config.EXP5_NORM_TOL)
            fa = sample_F_A(alpha, k, d, v, rng)
            dev = float(np.max(np.abs(np.interp(np.quantile(fa, p), x, cdf) - p)))
            reporting.add_check(rows, "density_cdf_vs_sample_quantiles", tag, dev, 0.0, config.EXP5_KS_TOL / np.sqrt(n) + config.EXP5_CDF_QUAD_TOL)
            xt = np.array(config.EXP5_DENSITY_X_TEST)
            quad = density_F(xt, d, grid)
            c = np.exp(0.5 * d * np.log(0.5 * d) - gammaln(0.5 * d) + (0.5 * d - 1.0) * np.log(xt))
            zmax = 0.0
            for xv, qv, cv in zip(xt, quad, c):
                term = v**d * np.exp(-0.5 * d * xv * v**2)
                se = cv * term.std() / np.sqrt(n)
                zmax = max(zmax, abs(cv * term.mean() - qv) / (se + config.EXP5_DENSITY_REL_TOL * qv))
            reporting.add_check(rows, "density_mc_expectation_zscore", tag, zmax, 0.0, config.EXP5_Z_TOL, stat=zmax, use_stat=True)


def check_classical(rows: list[dict], n: int, rng: np.random.Generator) -> None:
    """Check 4: alpha = 1, ordinary k: F_{1,d,k} is the classical F(d, k) law."""
    lo, hi, m = config.EXP5_CLASSICAL_X
    xg = np.linspace(lo, hi, int(m))
    for k in config.EXP5_K_ORDINARY:
        grid = gsas.mixing_grid(1.0, k)
        v = np.exp(fchi.sample_log_V(1.0, k, n, rng))
        for d in config.EXP5_D:
            tag = f"k={k}, d={d}"
            ref = stats.f(d, k)
            err = float(np.max(np.abs(density_F(xg, d, grid) - ref.pdf(xg))))
            reporting.add_check(rows, "classical_F_density_max_abs_err", tag, err, 0.0, config.EXP5_CLASSICAL_DENSITY_TOL)
            fa = sample_F_A(1.0, k, d, v, rng)
            ks = stats.kstest(fa, ref.cdf).statistic * np.sqrt(n)
            reporting.add_check(rows, "classical_F_ks_scaled", tag, ks, 0.0, config.EXP5_KS_TOL, stat=ks, use_stat=True)
            for q in config.EXP5_Q:
                formula = float(np.exp(log_moment_F(1.0, d, k, q)))
                closed = float((k / d) ** q * np.exp(gammaln(d / 2 + q) + gammaln(k / 2 - q) - gammaln(d / 2) - gammaln(k / 2))) \
                    if (q > -d / 2 and q < k / 2) else float("nan")
                if np.isnan(closed):
                    reporting.add_check(rows, "classical_F_moment_domain_nan", f"{tag}, q={q}", float(np.isnan(formula)), 1.0, 0.0)
                else:
                    reporting.add_check(rows, "classical_F_moment_vs_closed_form", f"{tag}, q={q}", formula, closed, 1e-9 * abs(closed))
                    if float(q).is_integer() and q > 0 and q < k / 2:
                        reporting.add_check(rows, "classical_F_moment_vs_scipy", f"{tag}, q={q}", formula, float(ref.moment(int(q))),
                                            1e-9 * abs(closed))


def check_gsas_square(rows: list[dict], n: int, rng: np.random.Generator) -> None:
    """Check 5: X^2 = Z^2 / V^2 has the law of F_{alpha,1,k}; E[X^2] = m(-2) = E[F_{alpha,1,k}]."""
    for alpha in config.EXP5_ALPHAS:
        for k in config.EXP5_SQUARE_K:
            tag = f"alpha={alpha}, k={k}"
            x2 = gsas.sample_X(alpha, k, n, rng) ** 2
            v = np.exp(fchi.sample_log_V(alpha, k, n, rng))
            f1 = sample_F_A(alpha, k, 1, v, rng)
            ks = stats.ks_2samp(x2, f1).statistic * np.sqrt(n / 2.0)
            reporting.add_check(rows, "X2_vs_F1_ks_scaled", tag, ks, 0.0, config.EXP5_KS_TOL, stat=ks, use_stat=True)
            dev = float(np.max(np.abs(np.log(np.quantile(x2, qq_levels())) - np.log(np.quantile(f1, qq_levels())))))
            reporting.add_check(rows, "X2_vs_F1_qq_max_log_dev", tag, dev, 0.0, qq_tolerance(n))
            ex2 = float(fchi.moment(alpha, k, -2.0))
            ef = float(np.exp(log_moment_F(alpha, 1, k, 1.0)))
            if np.isfinite(ex2):
                reporting.add_check(rows, "EX2_equals_m_minus2_equals_EF", tag, ef, ex2, 1e-10 * ex2)
                reporting.add_check(rows, "EX2_via_abs_moment", tag, float(gsas.abs_moment(alpha, k, 2.0)), ex2, 1e-10 * ex2)
                zeta, z = fchi.branch(k, alpha)
                if z - 4.0 * zeta > -alpha + config.EXP5_VAR_MARGIN:
                    var = 3.0 * float(fchi.moment(alpha, k, -4.0)) - ex2**2
                    for name, s in (("X2", x2), ("F1", f1)):
                        zs = (s.mean() - ex2) / np.sqrt(var / n)
                        reporting.add_check(rows, f"mean_zscore_{name}", tag, zs, 0.0, config.EXP5_Z_TOL, stat=zs, use_stat=True)
            else:
                reporting.add_check(rows, "EX2_nan_outside_domain", tag, float(np.isnan(ef)), 1.0, 0.0)


def plot_qq(store: dict) -> None:
    """Figure: QQ of path B against path A (log-log) for three representative configurations."""
    fig, axes = plt.subplots(1, len(store), figsize=(4.2 * len(store), 4))
    for ax, ((alpha, k, d), (qa, qb)) in zip(np.atleast_1d(axes), store.items()):
        ax.loglog(qa, qb, "o", ms=3)
        lim = [min(qa.min(), qb.min()), max(qa.max(), qb.max())]
        ax.loglog(lim, lim, "k-", lw=0.8)
        ax.set_title(f"alpha={alpha}, k={k}, d={d}")
        ax.set_xlabel("quantiles, path A: Q_d / (d V^2)")
        ax.set_ylabel("quantiles, path B: gamma x tilted stable")
    fig.tight_layout()
    reporting.save_figure(fig, "exp5_qq")


def run(full: bool = False) -> pd.DataFrame:
    """Run experiment 5 and return the check table (also saved to results/exp5_checks.csv)."""
    rng = np.random.default_rng(config.SEED + config.EXP5_SEED_OFFSET)
    n = config.EXP5_MC_N_PAPER if full else config.EXP5_MC_N_RUN
    rows: list[dict] = []
    store = check_paths_and_moments(rows, n, rng)
    check_density(rows, n, rng)
    check_classical(rows, n, rng)
    check_gsas_square(rows, n, rng)
    plot_qq(store)
    return reporting.save_checks(rows, "exp5_checks")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper's Monte Carlo sizes")
    df = run(parser.parse_args().full)
    print(df.groupby("check")["passed"].agg(["sum", "count"]))
    print(df[~df["passed"]].to_string())


if __name__ == "__main__":
    main()
