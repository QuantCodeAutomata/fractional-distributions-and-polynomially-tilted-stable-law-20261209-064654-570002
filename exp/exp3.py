"""Experiment 3: fractional chi V_{alpha,k} (paper Section 4).

Checks: two-branch representation and moment function (Theorem 4.1), divergence outside the moment domain,
the alpha = 1 classical chi case, the reflection V_{alpha,-r} =d 1/V*_{alpha,r} (Proposition 4.2), Gaussian
limits for large r (Proposition 6.1), moment existence thresholds and the geometric centring E log V'.

Run as ``python -m exp.exp3 [--full]``; writes results/exp3_checks.csv, results/exp3_moments.csv,
results/exp3_reflection_qq.png and results/exp3_gaussian_limits.png.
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

from src import config, fchi, logchi, reporting  # noqa: E402
from src.stable import AngularSampler, sample_log_tilted_stable, sample_tilted_stable  # noqa: E402


def _sampler(alpha: float, k: float) -> AngularSampler | None:
    """Angular sampler of T_{alpha/2, z/2} for V_{alpha,k}; None at alpha = 2 where V is a point mass."""
    if alpha >= 2.0:
        return None
    return AngularSampler(alpha / 2.0, fchi.branch(k, alpha)[1] / 2.0)


def _log_v_blocks(alpha: float, k: float, n: int, rng: np.random.Generator):
    """Yield EXP3_BLOCKS sequential blocks of log V_{alpha,k}; the angular sampler is built once."""
    sampler = _sampler(alpha, k)
    for _ in range(config.EXP3_BLOCKS):
        yield fchi.sample_log_V(alpha, k, n // config.EXP3_BLOCKS, rng, sampler)


def mc_log_sums(alpha: float, k: float, qs: np.ndarray, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Chunked Monte Carlo of E[V^q]: log block sums, log of the largest single term and the total sample size.
    Log-domain accumulation keeps divergent moments finite in floating point."""
    log_sums = np.empty((config.EXP3_BLOCKS, len(qs)))
    log_max = np.full(len(qs), -np.inf)
    n_used = 0
    for b, lv in enumerate(_log_v_blocks(alpha, k, n, rng)):
        for j, q in enumerate(qs):
            col = q * lv
            log_sums[b, j] = logsumexp(col)
            log_max[j] = max(log_max[j], col.max())
        n_used += len(lv)
    return dict(log_sums=log_sums, log_max=log_max, n=np.array(n_used))


def mc_moment_rows(alpha: float, k: float, qs: np.ndarray, n: int, rng: np.random.Generator) -> dict[str, float]:
    """Compare Monte Carlo moments with m_{alpha,k}(q) inside the domain (z-scores with the analytic standard
    error, only where Var V^q exists) and flag divergence outside it. Returns per-configuration aggregates."""
    zeta, z = fchi.branch(k, alpha)
    res = mc_log_sums(alpha, k, qs, n, rng)
    n_used = int(res["n"])
    log_total = logsumexp(res["log_sums"], axis=0)
    share = np.exp(res["log_max"] - log_total)
    zs, rel = [], []
    n_div, div_ok = 0, 0
    min_share = np.inf
    for j, q in enumerate(qs):
        in_domain = z + zeta * q > -alpha
        if in_domain and z + 2 * zeta * q > -alpha and alpha < 2.0:
            lm = float(_log_m(alpha, k, q))
            lm2 = float(_log_m(alpha, k, 2 * q))
            sd = np.exp(lm) * np.sqrt(np.expm1(lm2 - 2 * lm))
            mean = np.exp(log_total[j] - np.log(n_used))
            zs.append((mean - np.exp(lm)) / (sd / np.sqrt(n_used)))
            rel.append(abs(mean / np.exp(lm) - 1.0))
        elif not in_domain and alpha < 2.0:
            n_div += 1
            div_ok += int(bool(np.isnan(_log_m(alpha, k, q))) and share[j] > config.EXP3_DIVERGENCE_SHARE)
            min_share = min(min_share, share[j])
    return dict(max_abs_z=float(np.max(np.abs(zs))) if zs else np.nan, n_q_tested=len(zs),
                max_rel_err=float(np.max(rel)) if rel else np.nan, n_divergent=n_div, n_divergent_flagged=div_ok,
                min_share=float(min_share) if n_div else np.nan)


def _log_m(alpha: float, k: float, q: np.ndarray | float) -> np.ndarray:
    """fchi.log_moment with the invalid-value warning of the out-of-domain branch silenced (result is nan there)."""
    with np.errstate(invalid="ignore"):
        return fchi.log_moment(alpha, k, q)


def _all_configs() -> list[tuple[float, float]]:
    return [(a, k) for a in config.EXP3_ALPHAS for k in
            [kk for kk in config.EXP3_K_ORDINARY if kk > max(0.0, 1.0 - a)] + [-r for r in config.EXP3_R_CHAR]]


def check_moments(rows: list[dict], n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Check 1: moment forms, m(0) = 1, Monte Carlo moments, divergence outside the domain, alpha = 2 point mass."""
    qs = np.array(config.EXP3_Q_GRID)
    table = []
    for alpha, k in _all_configs():
        zeta, z = fchi.branch(k, alpha)
        tag = f"alpha={alpha}, k={k}"
        if z > 0:
            q_ok = qs[z + zeta * qs > 0]
            m1, m2 = fchi.moment(alpha, k, q_ok), fchi.moment_gamma_ratio(alpha, k, q_ok)
            reporting.add_check(rows, "moment_forms_agree", tag, float(np.max(np.abs(m1 / m2 - 1))), 0.0,
                                config.EXP3_MOMENT_FORM_TOL)
        reporting.add_check(rows, "moment_at_zero", tag, float(fchi.moment(alpha, k, 0.0)), 1.0, 1e-12)
        if alpha == 2.0:
            sigma_pow = fchi.sigma_scale(alpha, abs(k)) ** zeta
            v = fchi.sample_V(alpha, k, 1000, rng)
            reporting.add_check(rows, "alpha2_point_mass", tag, float(np.max(np.abs(v / sigma_pow - 1))), 0.0, 1e-12)
            reporting.add_check(rows, "alpha2_moment", tag,
                                float(np.max(np.abs(fchi.moment(alpha, k, qs) / sigma_pow ** qs - 1))), 0.0, 1e-12)
            continue
        agg = mc_moment_rows(alpha, k, qs, n, rng)
        if agg["n_q_tested"]:
            reporting.add_check(rows, "mc_moment_zscore", tag, agg["max_abs_z"], 0.0, config.EXP3_Z_TOL,
                                stat=agg["max_abs_z"], use_stat=True)
        if agg["n_divergent"]:
            reporting.add_check(rows, "divergence_flagged", tag, agg["n_divergent_flagged"], agg["n_divergent"], 0.0)
        table.append(dict(alpha=alpha, k=k, branch="ordinary" if zeta > 0 else "characteristic", n=n, **agg))
    return pd.DataFrame(table)


def check_chi_case(rows: list[dict], n: int, rng: np.random.Generator) -> None:
    """Check 2: alpha = 1 reduces to the classical chi / inverse-chi laws; closed-form T_{1/2,b}."""
    sq = np.sqrt(n)
    for k in config.EXP3_CHI_K:
        v = fchi.sample_V(1.0, k, n, rng)
        d = stats.kstest(v, stats.chi(k, scale=1.0 / np.sqrt(k)).cdf).statistic
        reporting.add_check(rows, "alpha1_chi_ks", f"k={k}", sq * d, 0.0, config.EXP3_KS_TOL, stat=sq * d, use_stat=True)
    ks_ = np.array(config.EXP3_CHI_K)
    reporting.add_check(rows, "alpha1_second_moment_is_one", "all k>0",
                        float(max(abs(fchi.moment(1.0, k, 2.0) - 1.0) for k in ks_)), 0.0, 1e-10)
    qs = np.array(config.EXP3_Q_GRID)
    err = 0.0
    for k in ks_:
        q = qs[qs > -k]
        ref = np.exp(0.5 * q * np.log(2.0 / k) + gammaln((k + q) / 2) - gammaln(k / 2))
        err = max(err, float(np.max(np.abs(fchi.moment(1.0, k, q) / ref - 1))))
    reporting.add_check(rows, "alpha1_moments_vs_chi", "all k>0, q grid", err, 0.0, 1e-10)
    for r in config.EXP3_CHI_R:
        v = fchi.sample_V(1.0, -r, n, rng)
        d = stats.kstest(v, lambda x: stats.chi2.sf(r / x**2, r + 1)).statistic
        reporting.add_check(rows, "alpha1_inverse_chi_ks", f"r={r}", sq * d, 0.0, config.EXP3_KS_TOL, stat=sq * d,
                            use_stat=True)
    for b in sorted({(k - 1.0) / 2.0 for k in config.EXP3_CHI_K} | {r / 2.0 for r in config.EXP3_CHI_R}):
        closed = np.log(1.0 / (4.0 * rng.gamma(b + 0.5, size=n)))
        general = np.log(sample_tilted_stable(0.5, b, n, rng))
        d = stats.ks_2samp(closed, general).statistic
        s = np.sqrt(n / 2.0) * d
        reporting.add_check(rows, "T_half_closed_form_vs_kanter_ks", f"b={b}", s, 0.0, config.EXP3_KS_TOL, stat=s,
                            use_stat=True)


def reflection_samples(alpha: float, r: float, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """log V_{alpha,-r} sampled directly and log(1/V*) with V* = sigma T_{alpha/2,r/2}^{-1/2} (Proposition 4.2)."""
    direct = fchi.sample_log_V(alpha, -r, n, rng)
    log_t = sample_log_tilted_stable(alpha / 2.0, r / 2.0, n, rng)
    return direct, -(fchi.log_sigma_scale(alpha, r) - 0.5 * log_t)


def check_reflection(rows: list[dict], n: int, rng: np.random.Generator, alphas: tuple[float, ...] | None = None,
                     rs: tuple[float, ...] | None = None) -> dict[tuple[float, float], tuple]:
    """Check 3: reflection in law (QQ, moments), moment and density identities, size-bias importance weighting.
    alphas and rs default to the configured reflection grids."""
    alphas = alphas or config.EXP3_REFLECT_ALPHAS
    rs = rs or config.EXP3_REFLECT_R
    lo, hi, npts = config.EXP3_QQ_LEVELS
    levels = np.linspace(lo, hi, npts)
    qs = np.array(config.EXP3_Q_GRID)
    qq_store: dict[tuple[float, float], tuple] = {}
    for alpha in alphas:
        for r in rs:
            tag = f"alpha={alpha}, r={r}"
            direct, refl = reflection_samples(alpha, r, n, rng)
            qd, qr = np.quantile(direct, levels), np.quantile(refl, levels)
            dev = float(np.max(np.abs(qd - qr)) / direct.std())
            reporting.add_check(rows, "reflection_qq_max_dev", tag, dev, 0.0, config.EXP3_QQ_TOL)
            ks = stats.ks_2samp(direct, refl).statistic * np.sqrt(n / 2.0)
            reporting.add_check(rows, "reflection_ks", tag, ks, 0.0, config.EXP3_KS_TOL, stat=ks, use_stat=True)
            qq_store[(alpha, r)] = (qd, qr)
            zeta, z = -1, r
            zs = []
            for q in qs:
                if z + zeta * q > -alpha and z + 2 * zeta * q > -alpha:
                    lm, lm2 = float(_log_m(alpha, -r, q)), float(_log_m(alpha, -r, 2 * q))
                    sd = np.exp(lm) * np.sqrt(np.expm1(lm2 - 2 * lm))
                    for sample in (direct, refl):
                        zs.append((np.mean(np.exp(q * sample)) - np.exp(lm)) / (sd / np.sqrt(n)))
            if zs:
                reporting.add_check(rows, "reflection_moment_zscore", tag, float(np.max(np.abs(zs))), 0.0,
                                    config.EXP3_Z_TOL, stat=float(np.max(np.abs(zs))), use_stat=True)
    for alpha in config.EXP3_ALPHAS:
        errs = []
        for r in rs:
            q = qs[(r - qs > -alpha)]
            lhs = _log_m(alpha, -r, q)
            rhs = _log_m(alpha, r, 1.0 - q) - _log_m(alpha, r, 1.0)
            errs.append(float(np.max(np.abs(lhs - rhs))))
        reporting.add_check(rows, "reflection_moment_identity", f"alpha={alpha}, all r>=1", max(errs), 0.0, 1e-10)
    for alpha in alphas:
        errs = []
        for r in rs:
            logv = np.linspace(-1.5, 1.5, config.EXP3_DENSITY_V_POINTS) * np.sqrt(
                logchi.log_cumulant(alpha, -r, 2)) + logchi.log_mean(alpha, -r)
            v = np.exp(logv)
            lhs = fchi.density(v, alpha, -r)
            rhs = v**-3 * fchi.density(1.0 / v, alpha, r) / float(fchi.moment(alpha, r, 1.0))
            errs.append(float(np.max(np.abs(lhs / rhs - 1))))
        reporting.add_check(rows, "reflection_density_identity", f"alpha={alpha}, all r>=1", max(errs), 0.0,
                            config.EXP3_DENSITY_IDENTITY_TOL)
    for alpha in (0.5, 1.5):
        for r in (2.0, 5.0):
            logv = fchi.sample_log_V(alpha, r, n, rng)
            w = np.exp(logv)
            worst = 0.0
            for q in (-0.5, 0.5):
                g = np.exp(q * logv)
                ratio = np.sum(w * g) / np.sum(w)
                se = np.sqrt(np.sum((w * (g - ratio)) ** 2)) / np.sum(w)
                ref = float(fchi.moment(alpha, r, 1.0 + q) / fchi.moment(alpha, r, 1.0))
                worst = max(worst, abs((ratio - ref) / se))
            reporting.add_check(rows, "size_bias_importance_weight_zscore", f"alpha={alpha}, r={r}", worst, 0.0,
                                config.EXP3_Z_TOL, stat=worst, use_stat=True)
    return qq_store


def gaussian_limits(rows: list[dict], n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Check 4 (Proposition 6.1): mean of V_{alpha,r} -> alpha^{-1/alpha}, of V_{alpha,-r} -> alpha^{1/alpha}, sd -> 0."""
    out = []
    for alpha in config.EXP3_GAUSS_ALPHAS:
        for sign in (+1.0, -1.0):
            limit = alpha ** (-sign / alpha)
            for r in config.EXP3_GAUSS_R:
                sampler = _sampler(alpha, sign * r)
                lv = fchi.sample_log_V(alpha, sign * r, n, rng, sampler)
                v = np.exp(lv)
                out.append(dict(alpha=alpha, branch="ordinary" if sign > 0 else "characteristic", r=r,
                                mean=float(v.mean()), sd=float(v.std()), limit=limit,
                                skew=float(stats.skew(v))))
    df = pd.DataFrame(out)
    for (alpha, br), g in df.groupby(["alpha", "branch"]):
        g = g.sort_values("r")
        last, first = g.iloc[-1], g.iloc[0]
        tag = f"alpha={alpha}, {br}"
        reporting.add_check(rows, "gauss_limit_mean_rel_err", tag + f", r={last['r']:g}",
                            abs(last["mean"] / last["limit"] - 1.0), 0.0, config.EXP3_GAUSS_MEAN_TOL)
        reporting.add_check(rows, "gauss_limit_sd_ratio_last_over_first", tag, float(last["sd"] / first["sd"]), 0.0, 1.0)
        prev = g.iloc[-2]
        ratio = last["sd"] * np.sqrt(last["r"]) / (prev["sd"] * np.sqrt(prev["r"]))
        reporting.add_check(rows, "gauss_limit_sd_sqrt_r_scaling", tag, float(ratio), 1.0, config.EXP3_GAUSS_SD_RATIO_TOL)
        reporting.add_check(rows, "gauss_limit_skew_ratio_last_over_first", tag,
                            abs(float(last["skew"])) / abs(float(first["skew"])), 0.0, 1.0)
    return df


def check_moment_existence(rows: list[dict]) -> None:
    """Check 5: E[V^{-4}] (fourth moment of X) is finite iff k > 5 - alpha on the ordinary branch;
    all absolute moments of X (m(-q), q > 0) exist on the characteristic branch."""
    for alpha in (a for a in config.EXP3_ALPHAS if a < 2.0):
        ok_all = True
        for k in config.EXP3_K_ORDINARY + (5.0 - alpha - 0.01, 5.0 - alpha + 0.01):
            if k <= max(0.0, 1.0 - alpha):
                continue
            finite = bool(np.isfinite(_log_m(alpha, k, -4.0)))
            ok_all &= finite == (k > 5.0 - alpha)
        reporting.add_check(rows, "fourth_moment_iff_k_gt_5_minus_alpha", f"alpha={alpha}", float(ok_all), 1.0, 0.0)
        ok_char = all(np.isfinite(_log_m(alpha, -r, -q)) for r in config.EXP3_R_CHAR
                      for q in (1.0, 2.0, 4.0, 8.0, 20.0))
        reporting.add_check(rows, "characteristic_all_moments_finite", f"alpha={alpha}", float(ok_char), 1.0, 0.0)


def geometric_centring(rows: list[dict], n: int, rng: np.random.Generator) -> None:
    """Check 6: E log V' = 0 for V' = V / exp(E log V), with E log V from logchi.log_mean (MC z-score and the
    log-derivative of the moment function at q = 0)."""
    h = 1e-5
    for alpha, k in [(a, kk) for a in (0.5, 1.0, 1.5) for kk in (2.0, 5.0, -1.0, -5.0)]:
        lv = fchi.sample_log_V(alpha, k, n, rng) - logchi.log_mean(alpha, k)
        z = lv.mean() / (lv.std() / np.sqrt(n))
        reporting.add_check(rows, "geometric_centring_zscore", f"alpha={alpha}, k={k}", float(z), 0.0,
                            config.EXP3_Z_TOL, stat=float(z), use_stat=True)
        d = (_log_m(alpha, k, h) - _log_m(alpha, k, -h)) / (2 * h)
        reporting.add_check(rows, "log_mean_is_log_moment_derivative", f"alpha={alpha}, k={k}", float(d),
                            logchi.log_mean(alpha, k), 1e-6)


def plot_reflection(qq_store: dict[tuple[float, float], tuple]) -> None:
    """Figure: QQ of log V_{alpha,-r} against log(1/V*_{alpha,r}) for selected (alpha, r)."""
    alphas = (0.5, 1.0, 1.5)
    rs = (1.0, 2.0, 5.0)
    fig, axes = plt.subplots(len(alphas), len(rs), figsize=(10, 9))
    for i, a in enumerate(alphas):
        for j, r in enumerate(rs):
            qd, qr = qq_store[(a, r)]
            ax = axes[i, j]
            ax.plot(qr, qd, "o", ms=3)
            lim = [min(qr.min(), qd.min()), max(qr.max(), qd.max())]
            ax.plot(lim, lim, "k--", lw=1)
            ax.set_title(f"alpha={a}, r={r}")
            ax.set_xlabel("quantiles of log(1/V*)")
            ax.set_ylabel("quantiles of log V(-r)")
    fig.tight_layout()
    reporting.save_figure(fig, "exp3_reflection_qq")


def plot_gaussian(df: pd.DataFrame) -> None:
    """Figure: sample mean (relative to the limit) and sd * sqrt(r) of V_{alpha,+-r} against r."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (alpha, br), g in df.groupby(["alpha", "branch"]):
        axes[0].semilogx(g["r"], g["mean"] / g["limit"], "o-", label=f"alpha={alpha}, {br}")
        axes[1].loglog(g["r"], g["sd"], "o-", label=f"alpha={alpha}, {br}")
    axes[0].axhline(1.0, color="k", ls="--")
    axes[0].set_xlabel("r")
    axes[0].set_ylabel("mean(V) / limit")
    r = np.array(config.EXP3_GAUSS_R)
    axes[1].loglog(r, r ** -0.5, "k--", label="r^(-1/2)")
    axes[1].set_xlabel("r")
    axes[1].set_ylabel("sd(V)")
    axes[1].legend(fontsize=7)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    reporting.save_figure(fig, "exp3_gaussian_limits")


def run(full: bool = False) -> pd.DataFrame:
    """Run experiment 3 and return the check table (also saved to results/exp3_checks.csv)."""
    rng = np.random.default_rng(config.SEED + config.EXP3_SEED_OFFSET)
    n = config.EXP3_MC_N_PAPER if full else config.EXP3_MC_N_RUN
    n_ks = config.EXP3_KS_N_PAPER if full else config.EXP3_KS_N_RUN
    rows: list[dict] = []
    table = check_moments(rows, n, rng)
    check_chi_case(rows, n_ks, rng)
    qq = check_reflection(rows, n, rng)
    gdf = gaussian_limits(rows, n, rng)
    check_moment_existence(rows)
    geometric_centring(rows, n, rng)
    reporting.save_table(table, "exp3_moments")
    plot_reflection(qq)
    plot_gaussian(gdf)
    return reporting.save_checks(rows, "exp3_checks")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper's Monte Carlo sizes")
    df = run(parser.parse_args().full)
    print(df.groupby("check")["passed"].agg(["sum", "count"]))
    print(df[~df["passed"]].to_string())


if __name__ == "__main__":
    main()
