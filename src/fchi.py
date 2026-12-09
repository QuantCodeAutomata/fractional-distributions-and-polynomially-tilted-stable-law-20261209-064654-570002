"""Fractional chi family V_{alpha,k} (paper Section 4) and the GSaS-related moment function.

Public signatures
-----------------
branch(k, alpha) -> (zeta, z)                            zeta = sign(k); z = k-1 (k>0) or |k| (k<0)
sigma_scale(alpha, r) -> float                           sigma_{alpha,r} = r^{1/2-1/alpha}/sqrt(2)
log_moment(alpha, k, q) -> ndarray                       log m_{alpha,k}(q), nan outside z + zeta q > -alpha
moment(alpha, k, q) -> ndarray                           m_{alpha,k}(q) = E[V^q]
moment_gamma_ratio(alpha, k, q) -> ndarray               gamma-ratio form (valid for z > 0)
sample_log_V(alpha, k, n, rng, sampler=None) -> ndarray  log V_{alpha,k} (Theorem 4.1)
sample_V(alpha, k, n, rng) -> ndarray
log_density(v, alpha, k) -> ndarray / density(v, alpha, k) -> ndarray   fractional-chi density via N_{alpha/2}
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from src import fgamma
from src.stable import AngularSampler, log_H, sample_log_tilted_stable


def branch(k: float, alpha: float) -> tuple[int, float]:
    """(zeta, z): ordinary branch k > max(0, 1-alpha) has z = k-1; characteristic branch k < 0 has z = |k|."""
    if not 0 < alpha <= 2:
        raise ValueError("alpha must lie in (0,2]")
    if k < 0:
        return -1, -k
    if k > max(0.0, 1.0 - alpha):
        return 1, k - 1.0
    raise ValueError(f"k={k} outside both branches for alpha={alpha}")


def sigma_scale(alpha: float, r: float) -> float:
    """sigma_{alpha,r} = r^{1/2 - 1/alpha} / sqrt(2)  (Theorem 4.1)."""
    return float(np.exp((0.5 - 1.0 / alpha) * np.log(r) - 0.5 * np.log(2.0)))


def log_sigma_scale(alpha: float, r: float) -> float:
    """log sigma_{alpha,r}, finite even where sigma itself underflows (small alpha, large r)."""
    return float((0.5 - 1.0 / alpha) * np.log(r) - 0.5 * np.log(2.0))


def log_moment(alpha: float, k: float, q: np.ndarray | float) -> np.ndarray:
    """log m_{alpha,k}(q) = zeta q log sigma + log H_{alpha/2}((z+zeta q)/2) - log H_{alpha/2}(z/2);
    nan where z + zeta q <= -alpha (moment does not exist)."""
    zeta, z = branch(k, alpha)
    q = np.asarray(q, dtype=float)
    ls = log_sigma_scale(alpha, abs(k))
    if alpha == 2.0:  # degenerate V = sigma^zeta: H_1 = 1
        return zeta * q * ls
    a = alpha / 2.0
    x = z + zeta * q
    out = zeta * q * ls + log_H(a, x / 2.0) - log_H(a, z / 2.0)
    return np.where(x > -alpha, out, np.nan)


def moment(alpha: float, k: float, q: np.ndarray | float) -> np.ndarray:
    """m_{alpha,k}(q) = E[V_{alpha,k}^q]."""
    return np.exp(log_moment(alpha, k, q))


def moment_gamma_ratio(alpha: float, k: float, q: np.ndarray | float) -> np.ndarray:
    """m = sigma^{zeta q} [Gamma((z+zeta q)/alpha)/Gamma(z/alpha)] [Gamma(z/2)/Gamma((z+zeta q)/2)], z > 0."""
    zeta, z = branch(k, alpha)
    if z <= 0:
        raise ValueError("gamma-ratio form requires z > 0")
    q = np.asarray(q, dtype=float)
    x = z + zeta * q
    ls = log_sigma_scale(alpha, abs(k))
    with np.errstate(invalid="ignore"):
        out = (zeta * q * ls + gammaln(x / alpha) - gammaln(z / alpha) + gammaln(z / 2) - gammaln(x / 2))
    return np.where(x > 0, np.exp(out), np.nan)


def sample_log_V(alpha: float, k: float, n: int, rng: np.random.Generator,
                 sampler: AngularSampler | None = None) -> np.ndarray:
    """log V = zeta log sigma - (zeta/2) log T_{alpha/2, z/2}  (Theorem 4.1); V = sigma^zeta at alpha = 2."""
    zeta, z = branch(k, alpha)
    ls = zeta * log_sigma_scale(alpha, abs(k))
    if alpha >= 2.0:
        return np.full(n, ls)
    return ls - 0.5 * zeta * sample_log_tilted_stable(alpha / 2.0, z / 2.0, n, rng, sampler)


def sample_V(alpha: float, k: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """n draws of V_{alpha,k}."""
    return np.exp(sample_log_V(alpha, k, n, rng))


def log_density(v: np.ndarray | float, alpha: float, k: float, method: str = "kanter") -> np.ndarray:
    """log density of V_{alpha,k}: N_{alpha/2}(v; sigma, k-1, alpha) (ordinary) or
    N_{alpha/2}(v; 1/sigma, -r, -alpha) (characteristic), alpha < 2 (eq. 4.1)."""
    zeta, _ = branch(k, alpha)
    s = sigma_scale(alpha, abs(k))
    if zeta > 0:
        return fgamma.fg_log_density(v, alpha / 2, s, k - 1.0, alpha, method)
    return fgamma.fg_log_density(v, alpha / 2, 1.0 / s, k, -alpha, method)


def density(v: np.ndarray | float, alpha: float, k: float, method: str = "kanter") -> np.ndarray:
    """Fractional-chi density v_{alpha,k}(v)."""
    return np.exp(log_density(v, alpha, k, method))
