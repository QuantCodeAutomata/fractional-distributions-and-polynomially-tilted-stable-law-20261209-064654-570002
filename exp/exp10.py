"""Experiment 10: SPX bull/bear regimes from a two-state statistical jump model and coordinate-matched GSaS fits
(paper Section 7.3, Figures 5-6).

Run as ``python -m exp.exp10``; writes results/exp10_partition.csv, exp10_fits.csv, exp10_checks.csv,
exp10_figure5.png and exp10_figure6.png.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader
from src import config, gsas, jump_model, reporting

REGIMES = ("full", "bull", "bear")


def figure5(ret: pd.Series, labels: np.ndarray, summary: dict) -> None:
    """Cumulative log return with bear-labelled days shaded."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    cum = np.log1p(ret).cumsum()
    ax.plot(cum.index, cum.values, "k-", lw=0.8)
    ymin, ymax = cum.min(), cum.max()
    ax.fill_between(cum.index, ymin, ymax, where=labels == 1, color="red", alpha=0.25, step="mid", label="bear state")
    ax.set_title("SPX cumulative log return (AnnRet {ann:+.2%}, Vol {vol:.2%}, Sharpe {sh:.2f}, MDD {mdd:.2%})".format(**summary))
    ax.set_xlabel("date")
    ax.set_ylabel("cumulative log return")
    ax.legend()
    reporting.save_figure(fig, "exp10_figure5")


def figure6(samples: dict[str, np.ndarray], fits: dict[str, dict]) -> None:
    """Histograms with GSaS overlays for the three samples and the log-density comparison of bull and bear fits."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, name in zip(axes.ravel()[:3], REGIMES):
        x, f = samples[name], fits[name]
        lo, hi = np.quantile(x, [0.002, 0.998])
        ax.hist(x, bins=80, range=(lo, hi), density=True, color="lightgray")
        xg = np.linspace(lo, hi, 600)
        ax.plot(xg, gsas.fitted_density(xg, f), "b-", label=f"alpha={f['alpha']:.4g}, k={f['k']:.5g}")
        ax.plot([f["mean"]], [f["spd"] / f["sd"]], "rs", label="bin-free peak")
        ax.set_title(name)
        ax.set_xlabel("daily simple return")
        ax.set_ylabel("density")
        ax.legend(fontsize=7)
    ax = axes[1, 1]
    for name, c in (("bull", "g"), ("bear", "r")):
        x, f = samples[name], fits[name]
        xg = np.linspace(-0.08, 0.08, 800)
        ax.semilogy(xg, gsas.fitted_density(xg, f), c, label=name)
    ax.set_title("log-density of the bull and bear fits")
    ax.set_xlabel("daily simple return")
    ax.set_ylabel("density (log scale)")
    ax.legend()
    reporting.save_figure(fig, "exp10_figure6")


def performance_summary(ret: pd.Series) -> dict:
    """Annualised return (252 days, geometric), volatility, Sharpe (zero risk-free rate) and maximum drawdown of the price path."""
    growth = (1 + ret).cumprod()
    years = len(ret) / 252.0
    ann = growth.iloc[-1] ** (1 / years) - 1
    vol = ret.std() * np.sqrt(252)
    mdd = (growth / growth.cummax() - 1).min()
    return dict(ann=ann, vol=vol, sh=ann / vol, mdd=mdd)


def run(full: bool = False) -> pd.DataFrame:
    """Partition, regime statistics, coordinate fits and figures."""
    ret, meta = data_loader.load_returns("SPX", config.EXP10_START_DATE, config.EXP10_END_DATE)
    x = ret.values
    reg = jump_model.regime_labels(x)
    lab = reg["labels"]
    samples = {"full": x, "bull": x[lab == 0], "bear": x[lab == 1]}
    rows: list[dict] = []
    reporting.add_check(rows, "n_returns", "SPX", len(x), config.EXP10_PAPER_N, 0)
    reporting.add_check(rows, "n_bull", "SPX", reg["n_bull"], config.EXP10_PAPER_BULL_N, 0.02 * config.EXP10_PAPER_BULL_N)
    reporting.add_check(rows, "n_bear", "SPX", reg["n_bear"], config.EXP10_PAPER_BEAR_N, 0.02 * config.EXP10_PAPER_BEAR_N)
    reporting.add_check(rows, "bear_episodes", "SPX", reg["n_episodes"], config.EXP10_PAPER_EPISODES, 0.3 * config.EXP10_PAPER_EPISODES)
    reporting.add_check(rows, "P_bull_bull", "SPX", reg["P"][0, 0], 0.9940, 0.005)
    reporting.add_check(rows, "P_bear_bear", "SPX", reg["P"][1, 1], 0.9884, 0.005)
    reporting.add_check(rows, "pi_bull", "SPX", reg["pi"][0], 0.6591, 0.03)
    table, fits = [], {}
    for name in REGIMES:
        p = config.EXP10_PAPER_STATS[name]
        fit = gsas.fit_gsas(samples[name])
        fits[name] = fit
        table.append(dict(regime=name, n=len(samples[name]), mean=fit["mean"], sd=fit["sd"], exkurt=fit["exkurt"],
                          spd=fit["spd"], v1=fit["v1"], v2=fit["v2"], alpha=fit["alpha"], k=fit["k"],
                          branch=fit["branch"], residual=fit["residual"], paper_exkurt=p[0], paper_spd=p[1],
                          paper_v1=p[2], paper_v2=p[3], paper_alpha=p[4], paper_k=p[5]))
        reporting.add_check(rows, "exkurt", name, fit["exkurt"], p[0], 0.1 * p[0])
        reporting.add_check(rows, "spd", name, fit["spd"], p[1], 0.05 * p[1])
        reporting.add_check(rows, "v1", name, fit["v1"], p[2], 0.01)
        reporting.add_check(rows, "v2", name, fit["v2"], p[3], 0.01)
        reporting.add_check(rows, "branch_matches_paper", name, float(np.sign(fit["k"]) == np.sign(p[5])), 1.0, 0.0)
        reporting.add_check(rows, "k_rel_err", name, abs(fit["k"] / p[5] - 1), 0.0, 0.1)
    inv_rows = []
    for name in REGIMES:
        p = config.EXP10_PAPER_STATS[name]
        inv = gsas.invert_coordinates(p[2], p[3])
        inv_rows.append(dict(regime=name, v1=p[2], v2=p[3], alpha=inv["alpha"], k=inv["k"], paper_alpha=p[4],
                             paper_k=p[5], branch=inv["branch"], residual=inv["residual"]))
        reporting.add_check(rows, "printed_coordinates_alpha_rel_err", name, abs(inv["alpha"] / p[4] - 1), 0.0, 0.1)
        reporting.add_check(rows, "printed_coordinates_k_rel_err", name, abs(inv["k"] / p[5] - 1), 0.0, 0.1)
    reporting.save_table(pd.DataFrame(inv_rows), "exp10_printed_coordinate_inversion")
    bear = fits["bear"]
    reporting.add_check(rows, "bear_alpha_times_k", "bear", abs(bear["alpha"] * bear["k"]), 1.0 / bear["v1"], 0.05 * 1.0 / bear["v1"])
    reporting.add_check(rows, "bull_above_diagonal", "bull", float(fits["bull"]["v2"] > fits["bull"]["v1"]), 1.0, 0.0)
    summary = performance_summary(ret)
    for key, ref in (("ann", 0.1127), ("vol", 0.1803), ("sh", 0.54), ("mdd", -0.5525)):
        reporting.add_check(rows, f"figure5_{key}", "SPX", summary[key], ref, 0.05 * abs(ref))
    part = dict(penalty=reg["penalty"], n_bull=reg["n_bull"], n_bear=reg["n_bear"], n_episodes=reg["n_episodes"],
                P_bb=reg["P"][0, 0], P_br=reg["P"][0, 1], P_rb=reg["P"][1, 0], P_rr=reg["P"][1, 1],
                pi_bull=reg["pi"][0], pi_bear=reg["pi"][1], first_bear=str(ret.index[lab == 1][0].date()),
                last_bear=str(ret.index[lab == 1][-1].date()), **{f"fig5_{k}": v for k, v in summary.items()})
    reporting.save_table(pd.DataFrame([part]), "exp10_partition")
    reporting.save_table(pd.DataFrame(table), "exp10_fits")
    figure5(ret, lab, summary)
    figure6(samples, fits)
    return reporting.save_checks(rows, "exp10_checks")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="paper configuration (identical to the default here)")
    out = run(parser.parse_args().full)
    print(out[["check", "setting", "value", "reference", "abs_err", "passed"]].to_string())


if __name__ == "__main__":
    main()
