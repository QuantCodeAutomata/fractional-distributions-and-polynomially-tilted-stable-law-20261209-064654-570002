"""Experiment 7: classical tempered-stable approximation (CTS1) of the centered log chi and the NTSR1 ratio
(paper Section 6.3, Theorem 6.4, eqs. 6.16-6.19).

Checks: (1) C_TM differentiates to the closed-form cumulants and matches the CTS subordinator; (2) remainders
R_n = 1 - kappa_n(U)/kappa_n(U_TM), the bound 0 <= R_n <= n(n-1)/(6 eps z^2) and the decay of C - C_TM; (3) the
parameter map (6.17) round trip; (4) the CTS samplers (compound Poisson at several jump truncations, FFT inverse-CDF);
(5) NTSR1 X_TM = Z e^{zeta S} against the rescaled GSaS X' = Z/V' and the LNN law X_LNN = Z e^{tau W}.

Run as ``python -m exp.exp7 [--full]``; writes results/exp7_checks.csv, exp7_convergence.csv, exp7_samplers.csv and
exp7_ntsr_qq.png.
"""
from __future__ import annotations

import argparse
from math import factorial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.special import exp1, gamma, gammaincc  # noqa: E402

from exp.exp6 import block_cumulants  # noqa: E402
from src import config, cts, fchi, lnn, logchi, reporting  # noqa: E402


def cell_grid() -> list[tuple[float, float, int]]:
    """(tau2, z, zeta) over the experiment grid."""
    return [(t, z, zeta) for t in config.EXP7_TAU2 for zeta in (1, -1) for z in config.EXP7_Z]


def mp_tempered_cgf(tau2: float, z: float, zeta: int):
    """C_TM(s) with mpmath numbers."""
    t2, zz = mp.mpf(tau2), mp.mpf(z)

    def c(s):
        x = zeta * s / zz
        return t2 * zz**2 * ((1 + x) * mp.log(1 + x) - x)
    return c


def check_tempered(rows: list[dict]) -> None:
    """C_TM derivatives vs tempered_cumulant; consistency with the CTS subordinator S (U_TM = -zeta S)."""
    mp.mp.dps = config.EXP7_MP_DPS
    for tau2, z, zeta in cell_grid():
        tag = f"tau2={tau2},z={z},zeta={zeta}"
        c = mp_tempered_cgf(tau2, z, zeta)
        for n in config.EXP7_CUMULANT_ORDERS:
            ref = logchi.tempered_cumulant(tau2, z, zeta, n)
            reporting.add_check(rows, f"tempered_cumulant_n{n}", tag, float(mp.diff(c, 0, n)), ref,
                                config.EXP7_DIFF_RTOL * abs(ref))
            reporting.add_check(rows, f"cts_cumulant_n{n}", tag, (-zeta) ** n * cts.cts_cumulant(tau2, z, n), ref,
                                1e-12 * abs(ref))
        s = np.linspace(-config.EXP7_S_MAX, config.EXP7_S_MAX, 7)
        diff = np.abs(logchi.tempered_cgf(tau2, z, zeta, s) - cts.cts_cgf(tau2, z, -zeta * s))
        reporting.add_check(rows, "tempered_cgf_vs_cts_cgf", tag, float(diff.max()), 0.0, 1e-10)


def check_roundtrip(rows: list[dict]) -> None:
    """Parameter map (6.17): (tau2, z, zeta) -> (alpha, k) -> (alpha_TM = 1, delta_TM, lambda_TM)."""
    for tau2, z, zeta in cell_grid():
        alpha, k = logchi.exact_path(tau2, z, zeta)
        zeta_back, z_back = fchi.branch(k, alpha)
        delta_tm, lam_tm = 1.0 / alpha - 0.5, z_back
        tag = f"tau2={tau2},z={z},zeta={zeta}"
        reporting.add_check(rows, "roundtrip_lambda", tag, lam_tm, z, config.EXP7_ROUNDTRIP_TOL * z)
        reporting.add_check(rows, "roundtrip_delta", tag, delta_tm, tau2 * z, config.EXP7_ROUNDTRIP_TOL * tau2 * z)
        reporting.add_check(rows, "roundtrip_tau2", tag, delta_tm / lam_tm, tau2, config.EXP7_ROUNDTRIP_TOL)
        reporting.add_check(rows, "roundtrip_zeta", tag, zeta_back, zeta, 0.0)
        k_back = lam_tm + 1.0 if zeta_back > 0 else -lam_tm
        reporting.add_check(rows, "roundtrip_k", tag, k_back, k, config.EXP7_ROUNDTRIP_TOL * abs(k))


def structure_row(tau2: float, z: float, zeta: int) -> dict:
    """Exact finite-z comparison of U and U_TM on the exact path: R_n, bound ratios, sup |C - C_TM|."""
    alpha, k = logchi.exact_path(tau2, z, zeta)
    eps = 1.0 / alpha
    row = dict(tau2=tau2, z=z, zeta=zeta, alpha=alpha, k=k, delta=eps - 0.5, eps=eps)
    for n in config.EXP7_CUMULANT_ORDERS:
        r_n = 1.0 - logchi.log_cumulant(alpha, k, n) / logchi.tempered_cumulant(tau2, z, zeta, n)
        row[f"R{n}"] = r_n
        row[f"R{n}_bound"] = n * (n - 1) / (6.0 * eps * z**2)
        row[f"R{n}_bound_tau"] = n * (n - 1) / (6.0 * tau2 * z**3)
    s = np.linspace(-config.EXP7_S_MAX, config.EXP7_S_MAX, config.EXP7_S_POINTS)
    sup = float(np.max(np.abs(logchi.centered_cgf(alpha, k, s) - logchi.tempered_cgf(tau2, z, zeta, s))))
    row["cgf_sup_diff"], row["cgf_sup_diff_z3"] = sup, sup * z**3
    return row


def loglog_slope(z: np.ndarray, y: np.ndarray) -> float:
    """Least-squares exponent of y ~ z^p."""
    return float(np.polyfit(np.log(z), np.log(y), 1)[0])


def check_structure(rows: list[dict]) -> pd.DataFrame:
    """Bounds on R_n and decay rates of R_n and of the CGF difference."""
    table = pd.DataFrame([structure_row(*c) for c in cell_grid()])
    slack = config.EXP7_BOUND_SLACK
    for r in table.itertuples():
        tag = f"tau2={r.tau2},z={r.z},zeta={r.zeta}"
        for n in config.EXP7_CUMULANT_ORDERS:
            rn, b1, b2 = getattr(r, f"R{n}"), getattr(r, f"R{n}_bound"), getattr(r, f"R{n}_bound_tau")
            reporting.add_check(rows, f"R{n}_nonneg", tag, max(0.0, -rn), 0.0, slack)
            reporting.add_check(rows, f"R{n}_upper_bound", tag, max(0.0, rn - b1), 0.0, slack)
            reporting.add_check(rows, f"R{n}_bound_chain", tag, max(0.0, b1 - b2), 0.0, slack)
    lo_s, hi_s = config.EXP7_CGF_SLOPE_RANGE, config.EXP7_R_SLOPE_RANGE
    for (tau2, zeta), g in table.groupby(["tau2", "zeta"]):
        g = g[g.z >= config.EXP7_DECAY_Z_MIN]
        tag = f"tau2={tau2},zeta={zeta}"
        p = loglog_slope(g.z.to_numpy(), g.cgf_sup_diff.to_numpy())
        reporting.add_check(rows, "cgf_difference_slope", tag, p, 0.5 * (lo_s[0] + lo_s[1]), 0.5 * (lo_s[1] - lo_s[0]))
        for n in config.EXP7_CUMULANT_ORDERS:
            p = loglog_slope(g.z.to_numpy(), g[f"R{n}"].to_numpy())
            reporting.add_check(rows, f"R{n}_slope", tag, p, 0.5 * (hi_s[0] + hi_s[1]), 0.5 * (hi_s[1] - hi_s[0]))
    return table


def sampler_targets(tau2: float, z: float, eps_j: float) -> dict[int, tuple[float, float]]:
    """{n: (target (n-2)! delta/lam^{n-1}, cumulant of the truncated Poisson sampler)} for n = 3, 4; the sampler has
    kappa_n = delta int_{eps_j}^inf r^{n-2} e^{-lam r} dr = delta Gamma(n-1, lam eps_j)/lam^{n-1}."""
    delta, lam = tau2 * z, z
    return {n: (factorial(n - 2) * delta / lam ** (n - 1),
                delta * gamma(n - 1) * gammaincc(n - 1, lam * eps_j) / lam ** (n - 1)) for n in (3, 4)}


def moment_checks(rows: list[dict], name: str, tag: str, s: np.ndarray, targets: dict[int, float]) -> dict[str, float]:
    """z-tests of the mean (target 0) and of the cumulants n = 2, 3, 4 of the sample s; returns the estimates."""
    est = block_cumulants(s, (2, 3, 4), config.EXP7_CUMULANT_BLOCKS)
    out = {}
    se_mean = s.std() / np.sqrt(len(s))
    reporting.add_check(rows, f"{name}_mean", tag, s.mean(), 0.0, config.EXP7_Z_TOL, stat=s.mean() / se_mean, use_stat=True)
    for n, (val, se) in est.items():
        # block SEs are unreliable for few replicates: floor at the near-Gaussian SE sqrt(n!/N) sigma^n of the cumulant estimator
        se = max(se, np.sqrt(factorial(n) / len(s)) * s.var() ** (n / 2.0))
        reporting.add_check(rows, f"{name}_kappa{n}", tag, val, targets[n], config.EXP7_Z_TOL,
                            stat=(val - targets[n]) / se, use_stat=True)
        out[f"kappa{n}_mc"], out[f"kappa{n}_se"] = val, se
    return out


def poisson_cell(rows: list[dict], tau2: float, z: float, eps_j: float, full: bool,
                 rng: np.random.Generator) -> dict:
    """Validate the compound-Poisson sampler at one (tau2, z, eps_J): MC cumulants vs the sampler's own exact
    cumulants (test), the paper target and the analytic truncation bias (reported), KS against the FFT sampler."""
    delta, lam = tau2 * z, z
    big_lambda = delta * (np.exp(-lam * eps_j) / eps_j - lam * exp1(lam * eps_j))
    cap = config.EXP7_POISSON_N_PAPER if full else config.EXP7_POISSON_N_RUN
    budget = config.EXP7_POISSON_BUDGET_PAPER if full else config.EXP7_POISSON_BUDGET_RUN
    n_rep = int(min(cap, budget / big_lambda))
    tg = sampler_targets(tau2, z, eps_j)
    row = dict(method="poisson", tau2=tau2, z=z, eps_J=eps_j, jumps_per_rep=big_lambda, n_rep=n_rep if n_rep >= config.EXP7_POISSON_MIN_REPS else 0,
               rel_bias_kappa3=1.0 - tg[3][1] / tg[3][0], rel_bias_kappa4=1.0 - tg[4][1] / tg[4][0],
               target_kappa2=tau2, target_kappa3=tg[3][0], target_kappa4=tg[4][0])
    if n_rep < config.EXP7_POISSON_MIN_REPS:
        return row
    chunk = max(1, min(2000, int(config.EXP7_POISSON_CHUNK_JUMPS / big_lambda)))
    s = cts.sample_cts_poisson(tau2, z, n_rep, rng, eps_j, chunk=chunk)
    tag = f"tau2={tau2},z={z},eps_J={eps_j:g},n={n_rep}"
    out = moment_checks(rows, "poisson", tag, s, {2: tau2, 3: tg[3][1], 4: tg[4][1]})
    row.update(out, var_err_vs_tau2=out["kappa2_mc"] - tau2, kappa3_err_vs_target=out["kappa3_mc"] - tg[3][0],
               kappa4_err_vs_target=out["kappa4_mc"] - tg[4][0])
    ks = stats.ks_2samp(s, cts.sample_cts_cf(tau2, z, n_rep, rng)).statistic
    row["ks_vs_cf"] = float(ks)
    reporting.add_check(rows, "poisson_vs_cf_ks", tag, ks, 0.0, config.EXP7_KS_TOL, stat=ks * np.sqrt(n_rep / 2.0), use_stat=True)
    return row


def check_samplers(rows: list[dict], n: int, full: bool, rng: np.random.Generator) -> pd.DataFrame:
    """Poisson-sampler grid, FFT-sampler cumulants and the library FFT sampler (expected to fail, see module doc)."""
    table = []
    for tau2 in config.EXP7_TAU2:
        for z in config.EXP7_Z:
            for eps_j in config.EXP7_EPS_J:
                table.append(poisson_cell(rows, tau2, z, eps_j, full, rng))
            tg = {2: tau2, 3: cts.cts_cumulant(tau2, z, 3), 4: cts.cts_cumulant(tau2, z, 4)}
            tag = f"tau2={tau2},z={z},n={n}"
            out = moment_checks(rows, "cf", tag, cts.sample_cts_cf(tau2, z, n, rng), tg)
            table.append(dict(method="cf", tau2=tau2, z=z, n_rep=n, target_kappa2=tau2, target_kappa3=tg[3],
                              target_kappa4=tg[4], **out))
            s_lib = cts.sample_cts_cf(tau2, z, config.EXP7_CF_CHECK_N, rng)
            se = s_lib.std() / np.sqrt(len(s_lib))
            reporting.add_check(rows, "src_cts_cf_mean", tag, s_lib.mean(), 0.0, config.EXP7_Z_TOL,
                                stat=s_lib.mean() / se, use_stat=True)
            reporting.add_check(rows, "src_cts_cf_var", tag, s_lib.var(), tau2, 0.05 * tau2)
    return pd.DataFrame(table)


def ntsr_cell(tau2: float, z: float, zeta: int, n: int, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """Quantile / moment comparison of X_TM = Z e^{zeta S}, X' = Z/V' and X_LNN = Z e^{tau W} at one cell."""
    alpha, k = logchi.exact_path(tau2, z, zeta)
    tau = np.sqrt(tau2)
    mu = logchi.log_mean(alpha, k)
    x_tm = rng.standard_normal(n) * np.exp(zeta * cts.sample_cts_cf(tau2, z, n, rng))
    x_pr = rng.standard_normal(n) * np.exp(-(fchi.sample_log_V(alpha, k, n, rng) - mu))
    lo, hi, m = config.EXP7_QQ_LEVELS
    p = np.linspace(lo, hi, m)
    q_tm, q_pr, q_lnn = np.quantile(x_tm, p), np.quantile(x_pr, p), lnn.lnn_quantile(p, tau)
    width = q_lnn[-1] - q_lnn[0]
    c = logchi.centered_cgf
    row = dict(tau2=tau2, z=z, zeta=zeta, alpha=alpha, k=k,
               gap_tm_lnn=float(np.abs(q_tm - q_lnn).max() / width), gap_prime_lnn=float(np.abs(q_pr - q_lnn).max() / width),
               gap_tm_prime=float(np.abs(q_tm - q_pr).max() / width),
               var_tm_mc=float((x_tm**2).mean()), var_tm_se=float((x_tm**2).std() / np.sqrt(n)),
               var_tm_exact=float(np.exp(logchi.tempered_cgf(tau2, z, zeta, -2.0))),
               var_prime_mc=float((x_pr**2).mean()), var_prime_se=float((x_pr**2).std() / np.sqrt(n)),
               var_prime_exact=float(np.exp(c(alpha, k, -2.0))), var_lnn=lnn.lnn_moments(tau)["var"],
               m4_tm_mc=float((x_tm**4).mean()), m4_prime_mc=float((x_pr**4).mean()),
               exkurt_tm_exact=float(3.0 * np.exp(logchi.tempered_cgf(tau2, z, zeta, -4.0) - 2.0 * logchi.tempered_cgf(tau2, z, zeta, -2.0)) - 3.0),
               exkurt_prime_exact=float(3.0 * np.exp(c(alpha, k, -4.0) - 2.0 * c(alpha, k, -2.0)) - 3.0),
               exkurt_lnn=lnn.lnn_moments(tau)["exkurt"],
               exkurt_tm_mc=float((x_tm**4).mean() / (x_tm**2).mean() ** 2 - 3.0),
               exkurt_prime_mc=float((x_pr**4).mean() / (x_pr**2).mean() ** 2 - 3.0))
    return row, np.vstack([q_tm, q_pr, q_lnn])


def check_ntsr(rows: list[dict], table: pd.DataFrame, n: int) -> None:
    """Moment z-tests per cell and convergence of the quantile gaps and of the excess kurtosis in z."""
    zt = config.EXP7_Z_TOL
    for r in table.itertuples():
        tag = f"tau2={r.tau2},z={r.z},zeta={r.zeta}"
        if r.zeta < 0 or r.z > config.EXP7_TAIL_ORDER:
            reporting.add_check(rows, "ntsr_var_tm", tag, r.var_tm_mc, r.var_tm_exact, zt,
                                stat=(r.var_tm_mc - r.var_tm_exact) / r.var_tm_se, use_stat=True)
        if r.zeta < 0 or r.z + r.alpha > config.EXP7_TAIL_ORDER:
            reporting.add_check(rows, "ntsr_var_prime", tag, r.var_prime_mc, r.var_prime_exact, zt,
                                stat=(r.var_prime_mc - r.var_prime_exact) / r.var_prime_se, use_stat=True)
    for (tau2, zeta), g in table.groupby(["tau2", "zeta"]):
        g = g.sort_values("z")
        first, last = g.iloc[0], g.iloc[-1]
        tag = f"tau2={tau2},zeta={zeta}"
        for name in ("gap_tm_lnn", "gap_prime_lnn", "gap_tm_prime"):
            if name != "gap_tm_prime":  # TM and X' are both near the LNN law at large z; their mutual gap sits on the MC noise floor
                reporting.add_check(rows, f"{name}_shrinks", tag, float(last[name] < first[name]), 1.0, 0.0)
            reporting.add_check(rows, f"{name}_at_zmax", tag, last[name], 0.0, config.EXP7_GAP_TOL)
        for name in ("exkurt_tm_exact", "exkurt_prime_exact"):
            reporting.add_check(rows, f"{name}_to_lnn", tag, last[name] / last.exkurt_lnn, 1.0, config.EXP7_EXKURT_RTOL)


def plot_ntsr(qs: dict[tuple[float, int, float], np.ndarray], table: pd.DataFrame) -> None:
    """Quantile deviations of X_TM and X' from X_LNN (normalised by the LNN range) for every z."""
    lo, hi, m = config.EXP7_QQ_LEVELS
    p = np.linspace(lo, hi, m)
    fig, axes = plt.subplots(2, len(config.EXP7_TAU2), figsize=(4.2 * len(config.EXP7_TAU2), 6.8), sharex=True)
    for i, zeta in enumerate((1, -1)):
        for j, tau2 in enumerate(config.EXP7_TAU2):
            ax = axes[i, j]
            for z, col in zip(config.EXP7_Z, plt.cm.viridis(np.linspace(0.0, 0.9, len(config.EXP7_Z)))):
                q = qs[(tau2, zeta, z)]
                width = q[2, -1] - q[2, 0]
                ax.plot(p, (q[0] - q[2]) / width, color=col, label=f"X_TM, z={z:g}")
                ax.plot(p, (q[1] - q[2]) / width, color=col, ls="--")
            ax.axhline(0.0, color="k", lw=0.6)
            ax.set_title(f"tau^2={tau2}, zeta={zeta:+d}")
            ax.set_xlabel("probability level")
            if j == 0:
                ax.set_ylabel("(Q - Q_LNN) / LNN range")
    axes[0, 0].legend(fontsize=6, title="solid: X_TM, dashed: X'")
    reporting.save_figure(fig, "exp7_ntsr_qq")


def run(full: bool = False) -> pd.DataFrame:
    """Run experiment 7 and return the check table (also saved to results/exp7_checks.csv)."""
    rng = np.random.default_rng(config.SEED + config.EXP7_SEED_OFFSET)
    n = config.EXP7_MC_N_PAPER if full else config.EXP7_MC_N_RUN
    rows: list[dict] = []
    check_tempered(rows)
    check_roundtrip(rows)
    structure = check_structure(rows)
    samplers = check_samplers(rows, n, full, rng)
    reporting.save_table(samplers, "exp7_samplers")
    cells, qs = [], {}
    for tau2, z, zeta in cell_grid():
        row, q = ntsr_cell(tau2, z, zeta, n, rng)
        cells.append(row)
        qs[(tau2, zeta, z)] = q
    ntsr = pd.DataFrame(cells)
    check_ntsr(rows, ntsr, n)
    reporting.save_table(structure.merge(ntsr.drop(columns=["alpha", "k"]), on=["tau2", "z", "zeta"]), "exp7_convergence")
    plot_ntsr(qs, ntsr)
    return reporting.save_checks(rows, "exp7_checks")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper's Monte Carlo sizes")
    df = run(parser.parse_args().full)
    print(df.groupby("check")["passed"].agg(["sum", "count"]).to_string())
    print(df[~df["passed"]].to_string())
    conv = pd.read_csv(reporting.RESULTS_DIR / "exp7_convergence.csv")
    print(conv[["tau2", "z", "zeta", "R2", "R4", "cgf_sup_diff_z3", "gap_tm_lnn", "gap_prime_lnn", "gap_tm_prime"]].to_string())


if __name__ == "__main__":
    main()
