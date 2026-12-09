"""Experiment 6: centered logarithm of the fractional chi variable, its Levy-Khintchine form and the LNN limit
(paper Section 6.2-6.3, Lemma 6.2, Theorem 6.3).

U = log V - E log V has the CGF C(s) = K(s) - s mu_V. Checks: (1) analytic cumulants vs high-order differences of C
(mpmath); (2) Levy representation with kernel e^{-zr} and the literal printed kernel e^{-r}; (3) Levy cumulants vs
polygamma cumulants and Monte Carlo; (4) kernel and variance bounds; (5) LNN limit by Monte Carlo along the exact
path delta = tau^2 z on both branches; (6) parameter relations alpha -> 0, alpha |k| -> 1/tau^2.

Run as ``python -m exp.exp6 [--full]``; writes results/exp6_checks.csv, results/exp6_limit.csv and
results/exp6_lnn_qq.png.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src import config, fchi, gsas, lnn, logchi, reporting  # noqa: E402


def analytic_grid() -> list[tuple[float, float, int, float]]:
    """(alpha, k, zeta, z) over the analytic grid."""
    out = []
    for a in config.EXP6_ALPHAS:
        for k in config.EXP6_K_GRID:
            zeta, z = fchi.branch(k, a)
            out.append((a, k, zeta, z))
    return out


def s_grid(zeta: int, z: float) -> np.ndarray:
    """Points s in [-M, M] with z + zeta s > margin, s != 0."""
    s = np.linspace(-config.EXP6_S_MAX, config.EXP6_S_MAX, config.EXP6_S_POINTS)
    return s[(z + zeta * s > config.EXP6_S_MARGIN) & (s != 0.0)]


def mp_centered_cgf(alpha: float, k: float):
    """C(s) written with mpmath loggamma (independent of the numpy implementation)."""
    zeta, z = fchi.branch(k, alpha)
    eps, g = mp.mpf(1) / mp.mpf(alpha), mp.mpf(1) / 2
    zz = mp.mpf(z)
    mu = logchi.log_mean(alpha, k)
    ls = (mp.mpf(1) / 2 - eps) * mp.log(abs(k)) - mp.log(2) / 2

    def delta_fn(x):
        return mp.loggamma(eps * x) - mp.loggamma(g * x)

    def c(s):
        return zeta * s * ls + delta_fn(zz + zeta * s) - delta_fn(zz) - s * (zeta * ls + zeta * (eps * mp.digamma(eps * zz) - g * mp.digamma(g * zz)))
    return c


def check_analytic_cumulants(rows: list[dict]) -> None:
    """C(0) = C'(0) = 0 and kappa_n of log V vs the n-th derivative of C at 0 (mpmath differences)."""
    mp.mp.dps = config.EXP6_MP_DPS
    for a, k, zeta, z in analytic_grid():
        c = mp_centered_cgf(a, k)
        tag = f"alpha={a},k={k}"
        reporting.add_check(rows, "cgf_C0", tag, float(c(mp.mpf(0))), 0.0, 1e-12)
        reporting.add_check(rows, "cgf_C1_at_0", tag, float(mp.diff(c, 0, 1)), 0.0, 1e-9)
        for n in config.EXP6_CUMULANT_ORDERS:
            ref = logchi.log_cumulant(a, k, n)
            val = float(mp.diff(c, 0, n))
            reporting.add_check(rows, f"cumulant_vs_diff_n{n}", tag, val, ref, config.EXP6_DIFF_RTOL * max(abs(ref), 1e-6))
        s = s_grid(zeta, z)
        err = max(abs(float(c(mp.mpf(x))) - float(logchi.centered_cgf(a, k, x))) for x in s)
        reporting.add_check(rows, "cgf_mpmath_vs_numpy", tag, err, 0.0, 1e-9)


def check_levy(rows: list[dict]) -> pd.DataFrame:
    """Levy representation with kernel e^{-zr} (agrees) and the printed e^{-r} (agrees only at z = 1)."""
    printed = []
    for a, k, zeta, z in analytic_grid():
        tag = f"alpha={a},k={k}"
        errs = [abs(logchi.levy_centered_cgf(a, k, x, "z") - float(logchi.centered_cgf(a, k, x)))
                / max(abs(float(logchi.centered_cgf(a, k, x))), 1e-2) for x in s_grid(zeta, z)]
        reporting.add_check(rows, "levy_kernel_exp_minus_zr", tag, max(errs), 0.0, config.EXP6_LEVY_RTOL)
        sp = np.array([-config.EXP6_S_PRINTED, config.EXP6_S_PRINTED])
        e1 = max(abs(logchi.levy_centered_cgf(a, k, x, "one") - float(logchi.centered_cgf(a, k, x))) for x in sp)
        printed.append((tag, z, e1))
    min_err = min(e for _, z, e in printed if abs(z - 1.0) > 1e-9)
    # The printed kernel e^{-r} must NOT reproduce C(s) when z != 1 (the paper's proofs use e^{-zr}): flag = 1 if it fails.
    reporting.add_check(rows, "levy_printed_kernel_disagrees", f"min abs err={min_err:.3e}",
                        float(min_err > config.EXP6_PRINTED_MIN_ERR), 1.0, 0.0)
    return pd.DataFrame(printed, columns=["setting", "z", "abs_err_printed_kernel"])


def block_cumulants(u: np.ndarray, orders: tuple[int, ...], blocks: int) -> dict[int, tuple[float, float]]:
    """Mean and standard error over blocks of the sample cumulants (n = 2, 3, 4) of u."""
    est = {n: [] for n in orders}
    for b in np.array_split(u, blocks):
        c = b - b.mean()
        m2, m3, m4 = (c**2).mean(), (c**3).mean(), (c**4).mean()
        full = {2: m2, 3: m3, 4: m4 - 3.0 * m2**2}
        for n in orders:
            est[n].append(full[n])
    return {n: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(blocks))) for n, v in est.items()}


def check_levy_cumulants(rows: list[dict], n: int, rng: np.random.Generator) -> None:
    """Levy cumulants vs polygamma cumulants, bounds (6.10) and Monte Carlo cumulants of U."""
    for a, k, zeta, z in analytic_grid():
        tag = f"alpha={a},k={k}"
        for m in config.EXP6_CUMULANT_ORDERS:
            ref = logchi.log_cumulant(a, k, m)
            reporting.add_check(rows, f"levy_cumulant_n{m}", tag, logchi.levy_cumulant(a, k, m), ref,
                                config.EXP6_LEVY_RTOL * max(abs(ref), 1e-8))
    for a, k in config.EXP6_MC_SETTINGS:
        u = np.concatenate([fchi.sample_log_V(a, k, min(config.EXP6_MC_CHUNK, n - i), rng)
                            for i in range(0, n, config.EXP6_MC_CHUNK)]) - logchi.log_mean(a, k)
        est = block_cumulants(u, (2, 3, 4), config.EXP6_CUMULANT_BLOCKS)
        for m, (val, se) in est.items():
            ref = logchi.levy_cumulant(a, k, m)
            reporting.add_check(rows, f"mc_cumulant_n{m}", f"alpha={a},k={k}", val, ref, config.EXP6_CUM_MC_TOL,
                                stat=(val - ref) / se, use_stat=True)


def check_bounds(rows: list[dict]) -> None:
    """B_eps = delta/r - q_eps with 0 <= q <= delta r/(6 eps); 0 <= delta/z - kappa_2(U) <= delta/(3 eps z^3)."""
    lo, hi, npts = config.EXP6_KERNEL_R
    r = np.geomspace(lo, hi, npts)
    slack = config.EXP6_BOUND_SLACK
    for a in config.EXP6_KERNEL_ALPHAS:
        eps, _, delta = logchi.eps_g_delta(a)
        q = logchi.kernel_remainder(a, r)
        upper = delta * r / (6.0 * eps)
        reporting.add_check(rows, "kernel_q_nonneg", f"alpha={a}", float(max(0.0, -np.min(q / upper))), 0.0, slack)
        reporting.add_check(rows, "kernel_q_upper", f"alpha={a}", float(max(0.0, np.max(q / upper - 1.0))), 0.0, 1e-6)
        reporting.add_check(rows, "kernel_decomposition", f"alpha={a}",
                            float(np.max(np.abs(delta / r - q - logchi.bernoulli_kernel(a, r)))), 0.0, 1e-12)
    for a, k, zeta, z in analytic_grid():
        eps, _, delta = logchi.eps_g_delta(a)
        gap = delta / z - logchi.log_cumulant(a, k, 2)
        bound = delta / (3.0 * eps * z**3)
        tag = f"alpha={a},k={k}"
        reporting.add_check(rows, "variance_gap_nonneg", tag, max(0.0, -gap), 0.0, slack)
        reporting.add_check(rows, "variance_gap_upper", tag, max(0.0, gap - bound), 0.0, slack)


def sample_u(alpha: float, k: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """n draws of U = log V - E log V, in chunks."""
    mu = logchi.log_mean(alpha, k)
    return np.concatenate([fchi.sample_log_V(alpha, k, min(config.EXP6_MC_CHUNK, n - i), rng)
                           for i in range(0, n, config.EXP6_MC_CHUNK)]) - mu


def limit_cell(tau2: float, z: float, zeta: int, n: int, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """Monte Carlo and exact finite-z statistics of U on the exact path; returns (row, QQ deviations of U)."""
    a, k = logchi.exact_path(tau2, z, zeta)
    tau = np.sqrt(tau2)
    u = sample_u(a, k, n, rng)
    zz = rng.standard_normal(n)
    c = u - u.mean()
    m2, m3, m4 = (c**2).mean(), (c**3).mean(), (c**4).mean()
    k2, k3, k4 = (logchi.log_cumulant(a, k, j) for j in (2, 3, 4))
    row = dict(tau2=tau2, z=z, zeta=zeta, alpha=a, k=k, alpha_abs_k=a * abs(k), inv_tau2=1.0 / tau2,
               var_mc=m2, var_exact=k2, var_se=float(np.sqrt((m4 - m2**2) / n)),
               skew_mc=m3 / m2**1.5, skew_exact=k3 / k2**1.5,
               exkurt_mc=m4 / m2**2 - 3.0, exkurt_exact=k4 / k2**2)
    for q in config.EXP6_MOMENT_Q:
        e = np.exp(q * u)
        e2 = np.exp(2 * q * u)
        row[f"mom{int(q)}_mc"] = float(e.mean())
        row[f"mom{int(q)}_se"] = float(np.sqrt((e2.mean() - e.mean() ** 2) / n))
        row[f"mom{int(q)}_exact"] = float(np.exp(logchi.centered_cgf(a, k, q)))
        row[f"mom{int(q)}_limit"] = float(np.exp(q * q * tau2 / 2.0))
    lo, hi, m = config.EXP6_QQ_LEVELS
    p = np.linspace(lo, hi, m)
    dev = (np.quantile(u, p) - tau * stats.norm.ppf(p)) / tau
    row["qq_maxdev"] = float(np.abs(dev).max())
    # rescaled GSaS X' = Z / V' = Z e^{-U} against X_LNN = Z e^{tau W}
    xq = np.quantile(zz * np.exp(-u), p)
    lq = lnn.lnn_quantile(p, tau)
    row["x_gap"] = float(np.abs(xq - lq).max() / (lq[-1] - lq[0]))
    row["x_exkurt_exact"] = float(3.0 * np.exp(logchi.centered_cgf(a, k, -4.0) - 2.0 * logchi.centered_cgf(a, k, -2.0)) - 3.0)
    row["x_exkurt_lnn"] = lnn.lnn_moments(tau)["exkurt"]
    row["x_exkurt_mc"] = float(((zz * np.exp(-u)) ** 4).mean() / ((zz * np.exp(-u)) ** 2).mean() ** 2 - 3.0)
    return row, dev


def check_limit(rows: list[dict], cells: pd.DataFrame, n: int) -> None:
    """Checks of the LNN limit on the exact path."""
    zt = config.EXP6_Z_TOL
    se_skew, se_kurt = np.sqrt(6.0 / n), np.sqrt(24.0 / n)
    for r in cells.itertuples():
        tag = f"tau2={r.tau2},z={r.z},zeta={r.zeta}"
        reporting.add_check(rows, "limit_var_vs_exact", tag, r.var_mc, r.var_exact, zt,
                            stat=(r.var_mc - r.var_exact) / r.var_se, use_stat=True)
        reporting.add_check(rows, "limit_var_exact_vs_tau2", tag, r.var_exact, r.tau2, config.EXP6_LIMIT_TOL * r.tau2)
        reporting.add_check(rows, "limit_skew_vs_exact", tag, r.skew_mc, r.skew_exact, zt,
                            stat=(r.skew_mc - r.skew_exact) / se_skew, use_stat=True)
        reporting.add_check(rows, "limit_exkurt_vs_exact", tag, r.exkurt_mc, r.exkurt_exact, zt,
                            stat=(r.exkurt_mc - r.exkurt_exact) / se_kurt, use_stat=True)
        for q in config.EXP6_MOMENT_Q:
            mc, se, ex = (getattr(r, f"mom{int(q)}_{s}") for s in ("mc", "se", "exact"))
            tail_ok = r.zeta > 0 or r.z + r.alpha > config.EXP6_TAIL_ORDER * q
            if tail_ok and se / ex <= config.EXP6_MAX_REL_SE:
                reporting.add_check(rows, f"limit_moment_q{int(q)}_vs_exact", tag, mc, ex, zt,
                                    stat=(mc - ex) / se, use_stat=True)
    for (tau2, zeta), g in cells.groupby(["tau2", "zeta"]):
        g = g.sort_values("z")
        tag = f"tau2={tau2},zeta={zeta}"
        first, last = g.iloc[0], g.iloc[-1]
        reporting.add_check(rows, "limit_skew_shrinks", tag, float(abs(last.skew_exact) < abs(first.skew_exact)), 1.0, 0.0)
        reporting.add_check(rows, "limit_skew_scaling", tag, abs(last.skew_exact) * last.z * np.sqrt(tau2), 1.0, config.EXP6_LIMIT_TOL)
        reporting.add_check(rows, "limit_exkurt_scaling", tag, last.exkurt_exact * last.z**2 * tau2 / 2.0, 1.0, 5 * config.EXP6_LIMIT_TOL)
        reporting.add_check(rows, "limit_qq_shrinks", tag, float(last.qq_maxdev < first.qq_maxdev), 1.0, 0.0)
        reporting.add_check(rows, "limit_qq_maxdev_at_zmax", tag, last.qq_maxdev, 0.0, config.EXP6_QQ_TOL)
        reporting.add_check(rows, "limit_x_gap_shrinks", tag, float(last.x_gap < first.x_gap), 1.0, 0.0)
        reporting.add_check(rows, "limit_x_gap_at_zmax", tag, last.x_gap, 0.0, config.EXP6_X_GAP_TOL)
        reporting.add_check(rows, "limit_x_exkurt_exact_to_lnn", tag, last.x_exkurt_exact / last.x_exkurt_lnn, 1.0, 0.1)
        for q in config.EXP6_MOMENT_Q:
            ex, lim = getattr(last, f"mom{int(q)}_exact"), getattr(last, f"mom{int(q)}_limit")
            reporting.add_check(rows, f"limit_moment_q{int(q)}_exact_to_limit", tag, ex / lim, 1.0, config.EXP6_LIMIT_TOL)
        reporting.add_check(rows, "path_alpha_decreases", tag, float(last.alpha < first.alpha), 1.0, 0.0)
        reporting.add_check(rows, "path_alpha_k_to_inv_tau2", tag, last.alpha_abs_k * tau2, 1.0, config.EXP6_LIMIT_TOL)
    a, k, v1 = config.EXP6_SPX_BEAR
    reporting.add_check(rows, "spx_bear_alpha_k_vs_inv_v1", f"alpha={a},k={k}", a * k, 1.0 / v1,
                        config.EXP6_SPX_BEAR_RTOL / v1)
    c1, c2 = gsas.coordinates(a, k)
    reporting.add_check(rows, "spx_bear_v1", f"alpha={a},k={k}", c1, v1, 1e-4)
    reporting.add_check(rows, "spx_bear_v2", f"alpha={a},k={k}", c2, 0.2573, 1e-4)


def plot_qq(devs: dict[tuple[float, int, float], np.ndarray]) -> None:
    """QQ deviations (U quantile minus N(0, tau^2) quantile, in units of tau) for every (tau2, zeta, z)."""
    lo, hi, m = config.EXP6_QQ_LEVELS
    zq = stats.norm.ppf(np.linspace(lo, hi, m))
    fig, axes = plt.subplots(2, len(config.EXP6_TAU2), figsize=(4.0 * len(config.EXP6_TAU2), 6.5), sharex=True, sharey="row")
    for i, zeta in enumerate((1, -1)):
        for j, tau2 in enumerate(config.EXP6_TAU2):
            ax = axes[i, j]
            for z in config.EXP6_Z:
                ax.plot(zq, devs[(tau2, zeta, z)], label=f"z={z:g}")
            ax.axhline(0.0, color="k", lw=0.6)
            ax.set_title(f"tau^2={tau2}, zeta={zeta:+d}")
            ax.set_xlabel("normal quantile")
            if j == 0:
                ax.set_ylabel("(Q_U - Q_N) / tau")
    axes[0, 0].legend(fontsize=7)
    reporting.save_figure(fig, "exp6_lnn_qq")


def run(full: bool = False) -> pd.DataFrame:
    """Run experiment 6 and return the check table (also saved to results/exp6_checks.csv)."""
    rng = np.random.default_rng(config.SEED + config.EXP6_SEED_OFFSET)
    n = config.EXP6_MC_N_PAPER if full else config.EXP6_MC_N_RUN
    rows: list[dict] = []
    check_analytic_cumulants(rows)
    check_levy(rows)
    check_levy_cumulants(rows, n, rng)
    check_bounds(rows)
    cells, devs = [], {}
    for tau2 in config.EXP6_TAU2:
        for zeta in (1, -1):
            for z in config.EXP6_Z:
                row, dev = limit_cell(tau2, z, zeta, n, rng)
                cells.append(row)
                devs[(tau2, zeta, z)] = dev
    table = pd.DataFrame(cells)
    check_limit(rows, table, n)
    reporting.save_table(table, "exp6_limit")
    plot_qq(devs)
    return reporting.save_checks(rows, "exp6_checks")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper's Monte Carlo sizes")
    df = run(parser.parse_args().full)
    print(df.groupby("check")["passed"].agg(["sum", "count"]).to_string())
    print(df[~df["passed"]].to_string())
    lim = pd.read_csv(reporting.RESULTS_DIR / "exp6_limit.csv")
    print(lim[["tau2", "z", "zeta", "alpha", "k", "alpha_abs_k", "inv_tau2", "var_mc", "skew_mc", "exkurt_mc", "qq_maxdev", "x_gap"]].to_string())


if __name__ == "__main__":
    main()
