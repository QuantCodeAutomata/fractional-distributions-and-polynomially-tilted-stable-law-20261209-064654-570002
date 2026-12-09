"""Classical tempered-stable approximation of index one (CTS1) and the normal-tempered-stable ratio NTSR1
(paper Theorem 6.4, eqs. 6.16-6.19).

The positive-jump subordinator S has Levy measure rho(dr) = delta e^{-lam r} / r^2 dr, mean zero after compensation, and
CGF C_S(theta) = log E e^{theta S} = tau2 z^2 [(1 - theta/z) log(1 - theta/z) + theta/z], with delta = tau2 z, lam = z.
U_TM = -zeta S has the CGF C_TM(s) of Theorem 6.4.

Public signatures
-----------------
cts_cgf(tau2, z, theta) -> ndarray                      C_S(theta)
cts_cumulant(tau2, z, n) -> float                       kappa_n(S) = (n-2)! delta / lam^{n-1}, n >= 2
sample_cts_poisson(tau2, z, n, rng, eps_j) -> ndarray   truncated compound Poisson + Gaussian small-jump proxy
sample_cts_cf(tau2, z, n, rng, n_grid=None) -> ndarray  inverse-CDF sampling from the FFT-inverted characteristic function
sample_ntsr1(tau2, z, zeta, n, rng, method="cf", eps_j=None) -> ndarray   X_TM = Z exp(zeta S)  (6.18)
"""
from __future__ import annotations

from math import factorial

import numpy as np
from scipy.special import exp1

from src import config


def cts_cgf(tau2: float, z: float, theta: np.ndarray | float) -> np.ndarray:
    """C_S(theta) = tau2 z^2 [(1 - theta/z) log(1 - theta/z) + theta/z], theta < z."""
    x = np.asarray(theta, dtype=float) / z
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(x == 1.0, 0.0, (1.0 - x) * np.log1p(-x))
    return tau2 * z * z * (term + x)


def cts_cumulant(tau2: float, z: float, n: int) -> float:
    """kappa_n(S) = (n-2)! delta_TM / lam_TM^{n-1} with delta_TM = tau2 z, lam_TM = z, n >= 2."""
    if n < 2:
        raise ValueError("n >= 2 required (kappa_1(S) = 0)")
    return factorial(n - 2) * tau2 * z / z ** (n - 1)


def _pareto_tempered_jumps(m: int, lam: float, eps_j: float, rng: np.random.Generator) -> np.ndarray:
    """m draws from the density proportional to e^{-lam r} / r^2 on (eps_j, inf): Pareto(eps_j, 1) proposal
    eps_j / r^2, accepted with probability e^{-lam (r - eps_j)}."""
    out = np.empty(0)
    while len(out) < m:
        need = m - len(out)
        r = eps_j / rng.random(int(need * 1.3) + 16)
        keep = rng.random(len(r)) < np.exp(-lam * (r - eps_j))
        out = np.concatenate([out, r[keep]])
    return out[:m]


def sample_cts_poisson(tau2: float, z: float, n: int, rng: np.random.Generator, eps_j: float,
                       chunk: int = 2000) -> np.ndarray:
    """S = sum of jumps > eps_j - delta E1(lam eps_j) + N(0, v), v = delta (1 - e^{-lam eps_j}) / lam (Section 6.3).

    The number of jumps is Poisson(Lambda), Lambda = delta (e^{-lam eps_j}/eps_j - lam E1(lam eps_j))."""
    delta, lam = tau2 * z, z
    big_lambda = delta * (np.exp(-lam * eps_j) / eps_j - lam * exp1(lam * eps_j))
    mean_jumps = delta * exp1(lam * eps_j)
    var_small = delta * (1.0 - np.exp(-lam * eps_j)) / lam
    out = np.empty(n)
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        counts = rng.poisson(big_lambda, size=m)
        jumps = _pareto_tempered_jumps(int(counts.sum()), lam, eps_j, rng)
        ids = np.repeat(np.arange(m), counts)
        sums = np.bincount(ids, weights=jumps, minlength=m)
        out[start:start + m] = sums - mean_jumps + np.sqrt(var_small) * rng.standard_normal(m)
    return out


def sample_cts_cf(tau2: float, z: float, n: int, rng: np.random.Generator, n_grid: int | None = None,
                  half_width_sd: float = 12.0) -> np.ndarray:
    """Inverse-CDF sampling of S: density on a grid by FFT inversion of exp(C_S(i u)), then monotone interpolation of
    the cumulative distribution. S is supported on (-delta/lam * ..., inf) with a gamma-like right tail of rate z."""
    n_grid = n_grid or config.CTS_CF_GRID
    sd = np.sqrt(tau2)
    lo = -half_width_sd * sd
    hi = half_width_sd * sd + 40.0 / z
    xs = np.linspace(lo, hi, n_grid)
    dx = xs[1] - xs[0]
    u = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=dx)
    cf = np.exp(cts_cgf(tau2, z, 1j * u))
    cf = cf * np.exp(-1j * u * lo)
    dens = np.real(np.fft.fft(cf)) / (n_grid * dx)
    dens = np.maximum(dens, 0.0)
    cdf = np.cumsum(dens) * dx
    cdf = (cdf - 0.5 * dens * dx)
    cdf /= cdf[-1]
    cdf, uniq = np.unique(cdf, return_index=True)
    return np.interp(rng.random(n), cdf, xs[uniq])


def sample_ntsr1(tau2: float, z: float, zeta: int, n: int, rng: np.random.Generator,
                 method: str = "cf", eps_j: float | None = None) -> np.ndarray:
    """X_TM = Z exp(zeta S) with U_TM = -zeta S and Z ~ N(0,1) independent (6.18), computed as Z * exp(.)."""
    if method == "cf":
        s = sample_cts_cf(tau2, z, n, rng)
    elif method == "poisson":
        s = sample_cts_poisson(tau2, z, n, rng, eps_j if eps_j is not None else config.CTS_EPS_J)
    else:
        raise ValueError(method)
    return rng.standard_normal(n) * np.exp(zeta * s)
