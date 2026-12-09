"""Synthetic data for the experiments: the two-parameter Chinese restaurant process (paper Section 2.3, eq. 2.5)."""
from __future__ import annotations

import numpy as np


def crp_table_counts(a: float, b: float, checkpoints: tuple[int, ...], n_rep: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Number of tables K_n at each checkpoint n for n_rep independent two-parameter CRP(a, b) replications.

    Customer n+1 starts a new table with probability (b + a K_n)/(n + b) and otherwise joins an existing table;
    the new-table probability depends on the table sizes only through K_n, so the table count is simulated exactly as a
    Markov chain started with one table of size 1. Returns an array of shape (n_rep, len(checkpoints)).
    """
    if not (0 < a < 1 and b > -a):
        raise ValueError("need 0 < a < 1 and b > -a")
    checkpoints = tuple(sorted(checkpoints))
    k = np.ones(n_rep)
    out = np.empty((n_rep, len(checkpoints)))
    j = 0
    for n in range(1, checkpoints[-1] + 1):
        if n == checkpoints[j]:
            out[:, j] = k
            j += 1
            if j == len(checkpoints):
                break
        k += rng.random(n_rep) < (b + a * k) / (n + b)
    return out
