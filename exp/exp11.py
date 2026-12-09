"""Experiment 11: lognormal-normal (LNN) fits to the SPX bear-state returns (paper Section 7.3, Figure 7).

Three fits of r = mu + s * X_LNN, X_LNN = Z exp(tau W): unpenalized maximum likelihood, kurtosis-penalized
maximum likelihood (lambda = EXP11_PENALTY) and the kurtosis-matched fit tau^2 = (1/4) log(1 + g2/3).

Run as ``python -m exp.exp11``; writes results/exp11_fits.csv, exp11_checks.csv and exp11_figure7.png.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data import data_loader
from src import config, gsas, jump_model, lnn, reporting

FITS = ("mle", "penalized", "matched")


def bear_returns() -> tuple[np.ndarray, float]:
    """Bear-state returns from the two-state jump model (Section 7.3) and the exact jump-model penalty used."""
    ret, _ = data_loader.load_returns("SPX", config.EXP10_START_DATE, config.EXP10_END_DATE)
    reg = jump_model.regime_labels(ret.values)
    return ret.values[reg["labels"] == 1], reg["penalty"]


def fit_all(x: np.ndarray, g2: float) -> dict[str, dict]:
    """Unpenalized, kurtosis-penalized and kurtosis-matched LNN fits (location and scale fitted separately from tau)."""
    out = {"mle": lnn.fit_lnn_mle(x), "penalized": lnn.fit_lnn_mle(x, lam=config.EXP11_PENALTY, target_exkurt=g2)}
    tau = lnn.tau_from_exkurt(g2)
    # Location and scale: maximum likelihood with tau held fixed at the kurtosis-matched value.
    best = lnn.fit_lnn_mle(x, lam=1e12, target_exkurt=3.0 * np.expm1(4 * tau * tau))
    out["matched"] = dict(mu=best["mu"], s=best["s"], tau=tau, exkurt_model=3.0 * float(np.expm1(4 * tau * tau)))
    return out


def figure7(x: np.ndarray, fits: dict[str, dict]) -> None:
    """Histogram + density, log-density and Q-Q panels of the three LNN fits."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    lo, hi = np.quantile(x, [0.002, 0.998])
    xg = np.linspace(lo, hi, 500)
    colors = dict(mle="tab:blue", penalized="tab:orange", matched="tab:green")
    axes[0, 0].hist(x, bins=70, range=(lo, hi), density=True, color="lightgray")
    axes[0, 1].hist(x, bins=70, range=(lo, hi), density=True, color="lightgray")
    for name, f in fits.items():
        dens = lnn.lnn_density((xg - f["mu"]) / f["s"], f["tau"]) / f["s"]
        label = f"{name}: tau={f['tau']:.3f}, kurt={f['exkurt_model']:.2f}"
        axes[0, 0].plot(xg, dens, color=colors[name], label=label)
        axes[0, 1].plot(xg, dens, color=colors[name])
    axes[0, 1].set_yscale("log")
    axes[0, 0].set_title("density")
    axes[0, 1].set_title("log density")
    axes[0, 0].legend(fontsize=7)
    p = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    xs = np.sort(x)
    for ax, name in zip(axes[1], FITS):
        f = fits[name]
        q = f["mu"] + f["s"] * lnn.lnn_quantile(p, f["tau"])
        ax.plot(q, xs, ".", ms=3, color=colors[name])
        ax.plot([xs[0], xs[-1]], [xs[0], xs[-1]], "k--", lw=0.8)
        ax.set_title(f"Q-Q: {name}")
        ax.set_xlabel("model quantile")
        ax.set_ylabel("data quantile")
    for ax in axes[0]:
        ax.set_xlabel("daily simple return")
    axes[1, 0].set_ylabel("data quantile")
    reporting.save_figure(fig, "exp11_figure7")


def run(full: bool = False) -> pd.DataFrame:
    """Bear-state LNN fits, consistency checks and Figure 7."""
    x, penalty = bear_returns()
    shape = gsas.sample_shape(x)
    g2 = shape["exkurt"]
    fits = fit_all(x, g2)
    rows: list[dict] = []
    p = config.EXP11_PAPER_TAU
    reporting.add_check(rows, "n_bear", "bear", len(x), config.EXP10_PAPER_BEAR_N, 0.02 * config.EXP10_PAPER_BEAR_N)
    reporting.add_check(rows, "exkurt", "bear", g2, 5.401, 0.1 * 5.401)
    for name in FITS:
        reporting.add_check(rows, "tau", name, fits[name]["tau"], p[name], 0.1 * p[name])
    reporting.add_check(rows, "exkurt_model", "penalized", fits["penalized"]["exkurt_model"], config.EXP11_PAPER_PENALIZED_KURT,
                        0.1 * config.EXP11_PAPER_PENALIZED_KURT)
    reporting.add_check(rows, "tau_ordering_mle_below_matched", "bear", float(fits["mle"]["tau"] < fits["matched"]["tau"]), 1.0, 0.0)
    reporting.add_check(rows, "mle_model_kurt_below_sample", "bear", float(fits["mle"]["exkurt_model"] < g2), 1.0, 0.0)
    # Kurtosis-matched tau^2 at the printed bear kurtosis 5.40 equals the printed bear v1 (Section 7.3).
    reporting.add_check(rows, "tau2_matched_at_printed_kurt", "printed", lnn.tau_from_exkurt(5.40) ** 2, 0.2574, 5e-4)
    reporting.add_check(rows, "tau2_matched_equals_v1", "bear", lnn.tau_from_exkurt(g2) ** 2, shape["v1"], 1e-12)
    # Q-Q agreement: relative quantile deviation inside the central 98% vs the extreme 1% tails.
    probs = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    xs = np.sort(x)
    table = []
    for name in FITS:
        f = fits[name]
        q = f["mu"] + f["s"] * lnn.lnn_quantile(probs, f["tau"])
        central = (probs > 0.01) & (probs < 0.99)
        sd = x.std()
        dev_c = float(np.max(np.abs(q[central] - xs[central])) / sd)
        dev_t = float(np.max(np.abs(q[~central] - xs[~central])) / sd)
        reporting.add_check(rows, "qq_max_dev_central_over_sd", name, dev_c, 0.0, 0.25)
        reporting.add_check(rows, "qq_central_smaller_than_tail", name, float(dev_c < dev_t), 1.0, 0.0)
        table.append(dict(fit=name, mu=f["mu"], s=f["s"], tau=f["tau"], tau2=f["tau"] ** 2, exkurt_model=f["exkurt_model"],
                          loglik=float(np.sum(lnn.lnn_logpdf((x - f["mu"]) / f["s"], f["tau"]) - np.log(f["s"]))),
                          qq_dev_central=dev_c, qq_dev_tail=dev_t, paper_tau=p[name], n=len(x), sample_exkurt=g2,
                          jump_penalty=penalty))
    reporting.save_table(pd.DataFrame(table), "exp11_fits")
    figure7(x, fits)
    return reporting.save_checks(rows, "exp11_checks")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="paper configuration (identical to the default here)")
    out = run(parser.parse_args().full)
    print(out[["check", "setting", "value", "reference", "abs_err", "passed"]].to_string())


if __name__ == "__main__":
    main()
