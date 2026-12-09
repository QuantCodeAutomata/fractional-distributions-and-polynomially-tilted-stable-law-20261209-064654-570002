"""Experiment 9: coordinate-matched symmetric GSaS fits to daily simple returns of GLD, TLT, BTC and DXY
(paper Section 7.2, Table 1, Figure 4).

For each asset: sample moments, bin-free central density (7.1), coordinates (6.21), inversion of (6.22) for (alpha, k),
location/scale matching, Figure 4 overlays and the GLD Student comparison. BTC is additionally evaluated on the
Yahoo Finance series (the vendor convention of the printed table) to isolate the effect of the daily-bar convention.

Run as ``python -m exp.exp9``; writes results/exp9_fits.csv, exp9_checks.csv, exp9_student.csv, exp9_figure4.png.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data import data_loader
from src import config, gsas, reporting

ASSETS = ("GLD", "TLT", "BTC", "DXY")


def load_assets() -> tuple[dict[str, np.ndarray], list[dict]]:
    """Daily simple returns per asset (plus the BTC Yahoo series) and the metadata of each load."""
    rets: dict[str, np.ndarray] = {}
    metas: list[dict] = []
    for a in ASSETS + ("BTC_YAHOO",):
        key = "BTC" if a == "BTC_YAHOO" else a
        r, meta = data_loader.load_returns(a, config.EXP9_START_DATES[key], config.EXP9_END_DATE,
                                           nyse_days_only=config.EXP9_NYSE_ONLY[key])
        rets[a] = r.values
        metas.append(meta)
    return rets, metas


def fit_row(name: str, x: np.ndarray, paper_key: str) -> dict:
    """Sample statistics, coordinates and the (alpha, k) fit of one return sample next to the printed Table 1 values."""
    fit = gsas.fit_gsas(x)
    p = config.EXP9_PAPER_STATS[paper_key]
    return dict(asset=name, n=len(x), mean=fit["mean"], sd=fit["sd"], exkurt=fit["exkurt"], spd=fit["spd"],
                v1=fit["v1"], v2=fit["v2"], alpha=fit["alpha"], k=fit["k"], branch=fit["branch"],
                residual=fit["residual"], paper_exkurt=p[0], paper_spd=p[1], paper_v1=p[2], paper_v2=p[3],
                paper_alpha=p[4], paper_k=p[5], paper_n=config.EXP9_PAPER_N[paper_key]), fit


def student_comparison(x: np.ndarray) -> dict:
    """Student law matching the sample excess kurtosis (k = 4 + 6/g2) and its standardized peak density."""
    g2 = gsas.sample_shape(x)["exkurt"]
    k = 4.0 + 6.0 / g2
    peak = stats.t.pdf(0.0, k) * np.sqrt(k / (k - 2.0))
    return dict(exkurt=g2, student_k=k, student_peak=peak, sample_spd=gsas.sample_shape(x)["spd"])


def figure4(rets: dict[str, np.ndarray], fits: dict[str, dict]) -> None:
    """Histograms of returns with coordinate-matched GSaS densities and the bin-free central-density estimates."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, a in zip(axes.ravel(), ASSETS):
        x, f = rets[a], fits[a]
        lo, hi = np.quantile(x, [0.002, 0.998])
        ax.hist(x, bins=config.EXP9_HIST_BINS, range=(lo, hi), density=True, color="lightgray", label="returns")
        xg = np.linspace(lo, hi, 600)
        ax.plot(xg, gsas.fitted_density(xg, f), "b-", label=f"GSaS (alpha={f['alpha']:.4g}, k={f['k']:.4g})")
        ax.plot([f["mean"]], [f["spd"] / f["sd"]], "rs", label="bin-free central density")
        ax.set_title(a)
        ax.set_xlabel("daily simple return")
        ax.set_ylabel("density")
        ax.legend(fontsize=7)
    reporting.save_figure(fig, "exp9_figure4")


def run(full: bool = False) -> pd.DataFrame:
    """Fit all assets; the configuration is the same for full and reduced runs (no scalable counts)."""
    rets, metas = load_assets()
    rows: list[dict] = []
    table: list[dict] = []
    fits: dict[str, dict] = {}
    for a in ASSETS + ("BTC_YAHOO",):
        key = "BTC" if a == "BTC_YAHOO" else a
        row, fit = fit_row(a, rets[a], key)
        fits[a] = fit
        table.append(row)
        if a == "BTC_YAHOO":
            tag = "BTC_YAHOO"
        else:
            tag = a
        reporting.add_check(rows, "v1", tag, row["v1"], row["paper_v1"], config.EXP9_V_TOL)
        reporting.add_check(rows, "v2", tag, row["v2"], row["paper_v2"], config.EXP9_V_TOL)
        reporting.add_check(rows, "alpha_rel_err", tag, abs(row["alpha"] / row["paper_alpha"] - 1), 0.0,
                            config.EXP9_FIT_REL_TOL)
        reporting.add_check(rows, "k_rel_err", tag, abs(row["k"] / row["paper_k"] - 1), 0.0, config.EXP9_FIT_REL_TOL)
        reporting.add_check(rows, "fit_residual", tag, row["residual"], 0.0, 1e-8)
        expected = "ordinary" if row["paper_k"] > 0 else "characteristic"
        reporting.add_check(rows, "branch_matches_paper", tag, float(row["branch"] == expected), 1.0, 0.0)
    fit_df = pd.DataFrame(table)
    reporting.save_table(fit_df, "exp9_fits")
    st = student_comparison(rets["GLD"])
    reporting.save_table(pd.DataFrame([st]), "exp9_student")
    reporting.add_check(rows, "student_k", "GLD", st["student_k"], 4.93, 0.01)
    reporting.add_check(rows, "student_peak", "GLD", st["student_peak"], 0.492, 0.002)
    reporting.add_check(rows, "student_misses_spd", "GLD", abs(st["student_peak"] - st["sample_spd"]), 0.0885, 0.01)
    figure4(rets, fits)
    pd.DataFrame(metas).drop(columns=["warnings"], errors="ignore").to_csv(reporting.RESULTS_DIR / "exp9_data_sources.csv",
                                                                           index=False)
    return reporting.save_checks(rows, "exp9_checks")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="paper configuration (identical to the default here)")
    out = run(parser.parse_args().full)
    print(out[["check", "setting", "value", "reference", "abs_err", "passed"]].to_string())


if __name__ == "__main__":
    main()
