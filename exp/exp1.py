"""Experiment 1: polynomially tilted positive stable law T_{a,b} (paper Sections 2.1-2.4).

Checks: Mellin identity and Laplace transform of S_a, normalizer I_{a,b} and angular sampler, scaled-power moments
E[(sigma T^{-c})^r] (Prop. 2.3) with a divergence indicator outside the admissible range, biasing Y by y^r (tilt shift
b -> b + c r), histogram versus tilted density, and convergence of the CRP table count K_n / n^a to T_{a,b}^{-a}.

Run: ``python -m exp.exp1 [--full]``. Only aggregate tables and static figures are written to results/.
"""
from __future__ import annotations

import argparse
import itertools
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from data.generate_synthetic import crp_table_counts  # noqa: E402
from src import config, reporting, stable, wright  # noqa: E402

CHUNK_MAX = 1_000_000


def b_grid(a: float) -> list[float]:
    """Tilts of the grid for a given a: -0.4 a and the non-negative values."""
    return [-config.EXP1_B_NEG_FRACTION * a, *config.EXP1_B_POS_GRID]


def iter_chunks(n: int, n_blocks: int, draw: Callable[[int], np.ndarray]):
    """Yield (block index, array) with ``n_blocks`` equal blocks of size n // n_blocks (each <= CHUNK_MAX)."""
    size = n // n_blocks
    if size > CHUNK_MAX:
        raise ValueError("block size exceeds the chunk limit; raise EXP1_N_BLOCKS")
    for k in range(n_blocks):
        yield k, draw(size)


# ---------------------------------------------------------------- 1. Mellin identity and Laplace transform
def check_mellin(rows: list[dict], rng: np.random.Generator, n: int, a_grid=None, n_blocks: int | None = None) -> None:
    """E[S_a^{-q}] = H_a(q) (z-scores, only q with finite variance) and E[exp(-t S_a)] = exp(-t^a)."""
    a_grid = a_grid or config.EXP1_A_GRID
    n_blocks = n_blocks or config.EXP1_N_BLOCKS
    for a in a_grid:
        qs = [-config.EXP1_MELLIN_Q_NEG_FRACTION * a, *config.EXP1_MELLIN_Q_POS]
        sampler = stable.AngularSampler(a, 0.0)
        s1 = np.zeros(len(qs) + len(config.EXP1_LAPLACE_T))
        s2 = np.zeros_like(s1)
        for _, logt in iter_chunks(n, n_blocks, lambda m: stable.sample_log_scaled_power(a, 0.0, -1.0, 1.0, m, rng, sampler)):
            vals = [np.exp(-q * logt) for q in qs] + [np.exp(-t * np.exp(logt)) for t in config.EXP1_LAPLACE_T]
            for i, v in enumerate(vals):
                s1[i] += v.sum()
                s2[i] += (v * v).sum()
        n_eff = (n // n_blocks) * n_blocks
        mean = s1 / n_eff
        se = np.sqrt(np.maximum(s2 / n_eff - mean**2, 0.0) / n_eff)
        refs = [float(stable.H(a, q)) for q in qs] + [float(np.exp(-t**a)) for t in config.EXP1_LAPLACE_T]
        names = [f"E[S^-q] a={a} q={q:.4g}" for q in qs] + [f"Laplace a={a} t={t}" for t in config.EXP1_LAPLACE_T]
        for i, name in enumerate(names):
            reporting.add_check(rows, "mellin_laplace", name, mean[i], refs[i], config.EXP1_Z_TOL,
                                stat=(mean[i] - refs[i]) / se[i], use_stat=True)


# ---------------------------------------------------------------- 2. normalizer and angular sampler
def check_normalizer(rows: list[dict], a_grid=None) -> None:
    """Relative difference of the analytic and the numeric normalizer I_{a,b} on the grid."""
    for a in a_grid or config.EXP1_A_GRID:
        for b in b_grid(a):
            ana, num = stable.tilt_normalizer(a, b), stable.tilt_normalizer_numeric(a, b)
            reporting.add_check(rows, "normalizer", f"a={a} b={b:.4g}", ana, num, config.EXP1_NORMALIZER_TOL * num)


def check_angular(rows: list[dict], rng: np.random.Generator, n: int, a_grid=None, b_list=None) -> None:
    """KS test of Q_{a,b} against the CDF I_{a,b} int_0^q A^{-b} (uniform for b = 0), Q recovered from log A_a(Q)."""
    q = np.linspace(0.0, 1.0, config.EXP1_KS_GRID_POINTS)[1:-1]
    crit = np.sqrt(-np.log(config.EXP1_KS_ALPHA / 2.0) / (2.0 * n))
    for a in a_grid or config.EXP1_A_GRID:
        log_a = stable.log_zolotarev_A(q, a)
        if not np.all(np.diff(log_a) > 0):
            raise ArithmeticError("A_a(q) is not increasing on the grid")
        for b in b_list if b_list is not None else config.EXP1_B_POS_GRID:
            dens = np.exp(-b * log_a)
            cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(q))])
            cdf *= stable.tilt_normalizer(a, b)
            qs = np.interp(stable.AngularSampler(a, b).sample_log_A(n, rng), log_a, q)
            ks = stats.kstest(qs, lambda x: np.interp(x, q, cdf)).statistic
            reporting.add_check(rows, "angular_ks", f"a={a} b={b:.4g} (CDF end value {cdf[-1]:.6f})", ks, 0.0, crit)


# ---------------------------------------------------------------- 3. scaled-power moments
def moment_orders(a: float, b: float, c: float) -> list[float]:
    """Grid of orders r plus the near-boundary order (c r just above -(a+b)/2, finite variance)."""
    r_edge = -config.EXP1_R_EDGE_FRACTION * (a + b) / (2.0 * c)
    return [*config.EXP1_R_GRID, r_edge]


def check_moments(rows: list[dict], rng: np.random.Generator, n: int, a_grid=None, c_grid=None, sigma_grid=None,
                  n_blocks: int | None = None) -> pd.DataFrame:
    """z-scores of mean(Y^r) vs sigma^r H_a(b+cr)/H_a(b) and the divergence indicator for b + c r <= -a.

    Returns the detail table (one row per tested (a, b, c, sigma, r)); summary rows go to ``rows``.
    """
    n_blocks = n_blocks or config.EXP1_N_BLOCKS
    n_eff = (n // n_blocks) * n_blocks
    detail: list[dict] = []
    for a in a_grid or config.EXP1_A_GRID:
        for b in b_grid(a):
            sampler = stable.AngularSampler(a, b)
            for c in c_grid or config.EXP1_C_GRID:
                orders = moment_orders(a, b, c) + [-config.EXP1_DIVERGE_FACTOR * (a + b) / c]
                for sigma in sigma_grid or config.EXP1_SIGMA_GRID:
                    blk = np.zeros((len(orders), n_blocks))
                    sq = np.zeros(len(orders))
                    top = np.zeros(len(orders))
                    for k, logy in iter_chunks(n, n_blocks, lambda m: stable.sample_log_scaled_power(a, b, c, sigma, m, rng, sampler)):
                        for i, r in enumerate(orders):
                            y = np.exp(r * logy)
                            blk[i, k] = y.sum()
                            top[i] = max(top[i], y.max())
                            with np.errstate(over="ignore"):
                                sq[i] += (y * y).sum()
                    for i, r in enumerate(orders):
                        detail.append(_moment_row(a, b, c, sigma, r, blk[i], sq[i], top[i], n_eff, n_blocks, i == len(orders) - 1))
    df = pd.DataFrame(detail)
    _summarize_moments(rows, df)
    return df


def _moment_row(a: float, b: float, c: float, sigma: float, r: float, blk: np.ndarray, sq: float, top: float, n_eff: int,
                n_blocks: int, is_divergence_order: bool) -> dict:
    """One detail row: z-score if the variance exists, divergence indicators otherwise."""
    q, q2 = b + c * r, b + 2 * c * r
    mean = blk.sum() / n_eff
    block_means = blk / (n_eff / n_blocks)
    with np.errstate(over="ignore", invalid="ignore"):
        block_cv = float(block_means.std(ddof=1) / abs(block_means.mean()))
    row = dict(a=a, b=b, c=c, sigma=sigma, r=r, b_plus_cr=q, mean=mean, formula=stable.moment_scaled_power(a, b, c, sigma, r),
               z=np.nan, status="", block_cv=block_cv,
               mean_over_median_block=float(mean / np.median(block_means)), max_share=float(top / blk.sum()), divergence_order=is_divergence_order)
    if q <= -a:
        row["status"] = "divergent"
    elif q2 <= -a:
        row["status"] = "infinite_variance"
    else:
        rel_var = float(np.exp(stable.log_H(a, q2) + stable.log_H(a, b) - 2 * stable.log_H(a, q)) - 1.0)
        if np.sqrt(rel_var / n_eff) > config.EXP1_MAX_REL_SE:
            row["status"] = "skipped_low_power"
        else:
            se = np.sqrt(max(sq / n_eff - mean**2, 0.0) / n_eff)
            row["z"] = (mean - row["formula"]) / se
            row["status"] = "tested"
    return row


def _summarize_moments(rows: list[dict], df: pd.DataFrame) -> None:
    tested = df[df.status == "tested"]
    for (a, b, c), g in tested.groupby(["a", "b", "c"]):
        reporting.add_check(rows, "moments_max_abs_z", f"a={a} b={b:.4g} c={c} ({len(g)} tests)", g.z.abs().max(), 0.0,
                            config.EXP1_Z_TOL, stat=g.z.abs().max(), use_stat=True)
    frac = float((tested.z.abs() < config.EXP1_Z_REPORT).mean())
    reporting.add_check(rows, "moments_fraction_abs_z_lt_3", f"{len(tested)} tests over the grid", frac, 1.0,
                        config.EXP1_FRACTION_TOL)
    div = df[(df.divergence_order) & (df.sigma == 1.0)]
    for _, rr in div.iterrows():
        assert rr.status == "divergent"
        reporting.add_check(rows, "moments_divergence_indicator",
                            f"a={rr.a} b={rr.b:.4g} c={rr.c} r={rr.r:.4g} (b+cr={rr.b_plus_cr:.3g}, block CV={rr.block_cv:.2f}, "
                            f"mean/median block={rr.mean_over_median_block:.2f}, max share={rr.max_share:.2f})",
                            float(rr.max_share > config.EXP1_DIVERGE_MAX_SHARE), 1.0, 0.0, stat=rr.max_share)


# ---------------------------------------------------------------- 4. biasing by y^r
def _weighted_ecdf_distance(y: np.ndarray, w: np.ndarray, direct: np.ndarray) -> tuple[float, float]:
    """sup distance between the weighted ECDF of y and the ECDF of ``direct`` and the effective sample size."""
    order = np.argsort(y)
    ys, cw = y[order], np.cumsum(w[order])
    cw /= cw[-1]
    grid = np.quantile(direct, np.linspace(0.001, 0.999, 999))
    fw = np.where((idx := np.searchsorted(ys, grid, side="right")) > 0, cw[np.maximum(idx - 1, 0)], 0.0)
    fd = np.searchsorted(np.sort(direct), grid, side="right") / len(direct)
    return float(np.abs(fw - fd).max()), float(w.sum() ** 2 / (w * w).sum())


def check_biasing(rows: list[dict], rng: np.random.Generator, n: int, cases=None) -> None:
    """Weight Y = T_{a,b}^{-1} by y^r: weighted E[Y^s] and ECDF match the tilt b + r (c = 1)."""
    for a, b, r in cases or config.EXP1_BIAS_CASES:
        y = np.exp(stable.sample_log_scaled_power(a, b, 1.0, 1.0, n, rng))
        w = y**r
        direct = np.exp(stable.sample_log_scaled_power(a, b + r, 1.0, 1.0, n, rng))
        for s in config.EXP1_BIAS_S_GRID:
            ratio = (w * y**s).sum() / w.sum()
            se = np.sqrt(((w * (y**s - ratio)) ** 2).sum()) / w.sum()
            ref = stable.moment_scaled_power(a, b + r, 1.0, 1.0, s)
            reporting.add_check(rows, "biasing_moment", f"a={a} b={b:.4g} r={r} s={s}: weighted E[Y^s] vs tilt b+r", ratio, ref,
                                config.EXP1_Z_TOL, stat=(ratio - ref) / se, use_stat=True)
        dist, n_eff = _weighted_ecdf_distance(y, w, direct)
        tol = config.EXP1_BIAS_KS_FACTOR * np.sqrt(1.0 / n_eff + 1.0 / n)
        reporting.add_check(rows, "biasing_ecdf", f"a={a} b={b:.4g} r={r}: weighted vs direct ECDF (n_eff={n_eff:.0f})", dist, 0.0, tol)


# ---------------------------------------------------------------- 5. density
def bin_probabilities(a: float, b: float, edges: np.ndarray) -> np.ndarray:
    """Probabilities of [0, e_0), [e_i, e_{i+1}) and [e_K, inf) under f_{a,b} (Gauss-Legendre in log s; last bin is the complement)."""
    x, w = np.polynomial.legendre.leggauss(config.EXP1_DENSITY_GL_NODES)
    lo_nodes = np.exp(np.log(edges[0]) + 5.0 * (x - 1.0))
    lo_w = w * 5.0 * lo_nodes
    p_lo = float((lo_w * wright.tilted_density(a, b, lo_nodes)).sum())
    le = np.log(edges)
    mid = np.exp(0.5 * (le[1:] + le[:-1])[:, None] + 0.5 * (le[1:] - le[:-1])[:, None] * x[None, :])
    dens = wright.tilted_density(a, b, mid.ravel()).reshape(mid.shape)
    p_mid = 0.5 * (le[1:] - le[:-1]) * (w[None, :] * mid * dens).sum(axis=1)
    return np.concatenate([[p_lo], p_mid, [1.0 - p_lo - p_mid.sum()]])


def check_density(rows: list[dict], rng: np.random.Generator, n: int, settings=None, make_figure: bool = True) -> None:
    """Histogram of T_{a,b} against bin probabilities of the density (chi-square, max abs deviation) + figure."""
    settings = settings or config.EXP1_DENSITY_SETTINGS
    fig, axes = plt.subplots(2, 2, figsize=(10, 7)) if make_figure else (None, None)
    for k, (a, b) in enumerate(settings):
        sampler = stable.AngularSampler(a, b)
        pilot = stable.sample_tilted_stable(a, b, 50_000, rng)
        lo, hi = config.EXP1_DENSITY_QUANTILE_RANGE
        edges = np.quantile(pilot, np.linspace(lo, hi, config.EXP1_DENSITY_N_BINS + 1))
        exp_p = bin_probabilities(a, b, edges)
        counts = np.zeros(len(exp_p))
        for _, logt in iter_chunks(n, config.EXP1_N_BLOCKS, lambda m: stable.sample_log_tilted_stable(a, b, m, rng, sampler)):
            counts += np.bincount(np.searchsorted(edges, np.exp(logt), side="right"), minlength=len(exp_p))
        n_eff = counts.sum()
        chi2 = float((((counts - n_eff * exp_p) ** 2) / (n_eff * exp_p)).sum())
        df = len(exp_p) - 1
        tol = float(stats.chi2.isf(config.EXP1_CHI2_ALPHA, df) - df)
        max_dev = float(np.abs(counts / n_eff - exp_p).max())
        z_chi = (chi2 - df) / np.sqrt(2 * df)
        reporting.add_check(rows, "density_chi2", f"a={a} b={b:.4g}: chi2 vs df={df} (z={z_chi:.2f})", chi2, df, tol)
        reporting.add_check(rows, "density_max_bin_dev", f"a={a} b={b:.4g}: max |bin freq - bin prob|", max_dev, 0.0,
                            config.EXP1_Z_TOL * np.sqrt(exp_p.max() / n_eff))
        if make_figure:
            ax = axes.ravel()[k]
            ax.stairs(counts[1:-1] / n_eff / np.diff(np.log(edges)), edges, fill=True, alpha=0.5, label="MC histogram")
            grid = np.geomspace(edges[0], edges[-1], 300)
            ax.plot(grid, grid * wright.tilted_density(a, b, grid), "r", lw=1.5, label=r"$s f_{a,b}(s)$")
            ax.set(title=f"a={a}, b={b:g}", xlabel="s (log scale)", xscale="log", ylabel="density in log s")
            ax.legend()
    if make_figure:
        fig.tight_layout()
        reporting.save_figure(fig, "exp1_density")


# ---------------------------------------------------------------- 6. CRP convergence
def flag(rows: list[dict], check: str, setting: str, ok: bool) -> None:
    """Append a boolean check row (value 1 = condition holds)."""
    reporting.add_check(rows, check, setting, float(bool(ok)), 1.0, 0.0)


def crp_exact_moments(a: float, b: float, checkpoints: tuple[int, ...]) -> np.ndarray:
    """Exact (E[K_n], E[K_n^2]) at the checkpoints from the moment recursion of the table-count Markov chain."""
    m1, m2, out = 1.0, 1.0, {}
    for n in range(1, max(checkpoints) + 1):
        if n in checkpoints:
            out[n] = (m1, m2)
        m1, m2 = (m1 + (b + a * m1) / (n + b),
                  m2 + (2 * a * m2 + (2 * b + a) * m1 + b) / (n + b))
    return np.array([out[n] for n in checkpoints])


def check_crp(rows: list[dict], rng: np.random.Generator, n_list: tuple[int, ...], n_rep: int, n_ref: int,
              settings=None, make_figure: bool = True) -> pd.DataFrame:
    """K_n / n^a versus T_{a,b}^{-a}: moments, exact finite-n moments, KS and Wasserstein distances, QQ figure."""
    settings = settings or config.EXP1_CRP_SETTINGS
    n_list = tuple(sorted(n_list))
    table: list[dict] = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 8)) if make_figure else (None, None)
    levels = np.linspace(0.01, 0.99, config.EXP1_CRP_QQ_LEVELS)
    for k, (a, b) in enumerate(settings):
        k_n = crp_table_counts(a, b, n_list, n_rep, rng)
        ref = np.exp(-a * np.concatenate([stable.sample_log_tilted_stable(a, b, min(CHUNK_MAX, n_ref), rng)
                                          for _ in range(max(1, n_ref // CHUNK_MAX))]))
        lim1, lim2 = float(stable.H(a, b + a) / stable.H(a, b)), float(stable.H(a, b + 2 * a) / stable.H(a, b))
        exact = crp_exact_moments(a, b, n_list)
        ref_q = np.quantile(ref, levels)
        for j, n in enumerate(n_list):
            x = k_n[:, j] / n**a
            m1, m2 = x.mean(), (x * x).mean()
            se1 = x.std(ddof=1) / np.sqrt(n_rep)
            ex1, ex2 = exact[j, 0] / n**a, exact[j, 1] / n ** (2 * a)
            reporting.add_check(rows, "crp_mean_vs_exact", f"a={a} b={b} n={n}: mean K_n/n^a vs exact E[K_n]/n^a", m1, ex1,
                                config.EXP1_Z_TOL, stat=(m1 - ex1) / se1, use_stat=True)
            table.append(dict(a=a, b=b, n=n, n_rep=n_rep, mean=m1, mean_limit=lim1, mean_ratio=m1 / lim1, exact_mean_ratio=ex1 / lim1,
                              second_moment=m2, second_limit=lim2, second_ratio=m2 / lim2, exact_second_ratio=ex2 / lim2,
                              ks=stats.ks_2samp(x, ref).statistic, wasserstein=stats.wasserstein_distance(x, ref)))
            if make_figure:
                axes.ravel()[k].plot(ref_q, np.quantile(x, levels), ".-", ms=3, label=f"n={n}")
        if make_figure:
            ax = axes.ravel()[k]
            ax.plot(ref_q, ref_q, "k--", lw=1)
            ax.set(title=f"a={a}, b={b:g}", xlabel=r"quantiles of $T_{a,b}^{-a}$", ylabel=r"quantiles of $K_n/n^a$")
            ax.legend()
        sub = pd.DataFrame(table[-len(n_list):])
        floor = 2 * ref.std() / np.sqrt(n_rep)
        err1, err2 = (sub.exact_mean_ratio - 1).abs().to_numpy(), (sub.exact_second_ratio - 1).abs().to_numpy()
        w1 = sub.wasserstein.to_numpy()
        flag(rows, "crp_exact_mean_ratio_to_limit", f"a={a} b={b}: |E[K_n]/n^a / E[T^-a] - 1| = {err1[0]:.4f} -> {err1[-1]:.4f}",
             err1[-1] <= err1[0])
        flag(rows, "crp_exact_second_ratio_to_limit", f"a={a} b={b}: |E[K_n^2]/n^2a / E[T^-2a] - 1| = {err2[0]:.4f} -> {err2[-1]:.4f}",
             err2[-1] <= err2[0])
        flag(rows, "crp_w1_decreases", f"a={a} b={b}: W1(K_n/n^a, T^-a) = {w1[0]:.4f} -> {w1[-1]:.4f} (noise floor {floor:.4f})",
             w1[-1] <= w1[0] + floor)
    if make_figure:
        fig.tight_layout()
        reporting.save_figure(fig, "exp1_crp_qq")
    return pd.DataFrame(table)


# ---------------------------------------------------------------- driver
def run(full: bool = False) -> pd.DataFrame:
    """Run every check of the experiment; saves results/exp1_checks.csv and returns the check table."""
    rows: list[dict] = []
    seeds = itertools.count()

    def new_rng() -> np.random.Generator:
        return np.random.default_rng(config.SEED + config.EXP1_SEED_OFFSET + next(seeds))

    n_mc = config.EXP1_MC_N_PAPER if full else config.EXP1_MC_N_RUN
    check_mellin(rows, new_rng(), n_mc)
    check_normalizer(rows)
    check_angular(rows, new_rng(), 200_000)
    moments = check_moments(rows, new_rng(), n_mc)
    reporting.save_table(moments, "exp1_moments")
    check_biasing(rows, new_rng(), min(n_mc, 1_000_000))
    check_density(rows, new_rng(), config.EXP1_DENSITY_MC_N_PAPER if full else config.EXP1_DENSITY_MC_N_RUN)
    crp = check_crp(rows, new_rng(), config.EXP1_CRP_N_PAPER if full else config.EXP1_CRP_N_RUN,
                    config.EXP1_CRP_REPS_PAPER if full else config.EXP1_CRP_REPS_RUN,
                    config.EXP1_CRP_REF_N_PAPER if full else config.EXP1_CRP_REF_N_RUN)
    reporting.save_table(crp, "exp1_crp")
    return reporting.save_checks(rows, "exp1_checks")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper-scale sample sizes")
    df = run(parser.parse_args().full)
    print(df.groupby("check").passed.agg(["sum", "count"]))
    print(df[~df.passed].to_string())


if __name__ == "__main__":
    main()
