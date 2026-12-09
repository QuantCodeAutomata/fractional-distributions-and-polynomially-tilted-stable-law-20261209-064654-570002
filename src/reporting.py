"""Aggregate result tables and static figures (results/ holds only summary rows and .png files)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CHECK_COLUMNS = ["check", "setting", "value", "reference", "abs_err", "stat", "tol", "passed"]


def add_check(rows: list[dict], check: str, setting: str, value: float, reference: float, tol: float,
              stat: float | None = None, use_stat: bool = False) -> bool:
    """Append one comparison row. The check passes when |value - reference| <= tol, or, with use_stat, when |stat| <= tol
    (stat is typically a Monte Carlo z-score). Returns the pass flag."""
    err = abs(float(value) - float(reference))
    passed = bool(abs(stat) <= tol) if use_stat and stat is not None else bool(err <= tol)
    rows.append(dict(check=check, setting=setting, value=float(value), reference=float(reference), abs_err=err,
                     stat=float("nan") if stat is None else float(stat), tol=float(tol), passed=passed))
    return passed


def save_checks(rows: list[dict], name: str) -> pd.DataFrame:
    """Write the check rows to results/<name>.csv (rows indexed by check and setting, never by date)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    df = pd.DataFrame(rows, columns=CHECK_COLUMNS)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    return df


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table (rows are models, parameter settings or quantile levels) to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Write a static figure to results/<name>.png and close it."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def zscore(sample_mean: float, sample_se: float, expected: float) -> float:
    """(sample mean - expected)/standard error."""
    return (sample_mean - expected) / sample_se
