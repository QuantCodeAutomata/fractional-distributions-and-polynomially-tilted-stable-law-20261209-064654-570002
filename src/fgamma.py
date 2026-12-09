"""Fractional gamma family N_a(sigma, d, p) (paper Section 3) and generalized-gamma helpers.

Public signatures
-----------------
fg_log_const(a, sigma, d, p) -> float                    log C_{a,sigma,d,p}, eq. (3.4)
fg_log_density(x, a, sigma, d, p, method="kanter") -> ndarray    log N_a(x; sigma, d, p), eq. (3.3)
fg_density(x, a, sigma, d, p, method="kanter") -> ndarray
fg_moment(r, a, sigma, d, p) -> float                    E[X^r], eq. (3.6); nan if (d+r)/p <= -1
fg_to_tilted(a, sigma, d, p) -> (sigma, b, c)            Theorem 3.2 map
tilted_to_fg(a, sigma, b, c) -> (sigma, d, p)            converse map
fg_sample(n, a, sigma, d, p, rng, sampler=None) -> ndarray       X = sigma T_{a,ad/p}^{-a/p}
gg_density(x, sigma, d, p) -> ndarray                    generalized gamma density (3.8)
gg_moment(r, sigma, d, p) -> float
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from src import wright
from src.stable import AngularSampler, sample_log_scaled_power


def _check(a: float, sigma: float, d: float, p: float) -> None:
    if not 0 < a < 1 or sigma <= 0 or p == 0 or d / p <= -1:
        raise ValueError(f"outside fractional-gamma domain: a={a}, sigma={sigma}, d={d}, p={p}")


def fg_log_const(a: float, sigma: float, d: float, p: float) -> float:
    """log C = log(|p|/(a sigma)) + lgamma(1 + a d/p) - lgamma(1 + d/p)  (eq. 3.4)."""
    _check(a, sigma, d, p)
    return float(np.log(abs(p) / (a * sigma)) + gammaln(1 + a * d / p) - gammaln(1 + d / p))


def fg_log_density(x: np.ndarray | float, a: float, sigma: float, d: float, p: float,
                   method: str = "kanter") -> np.ndarray:
    """log N_a(x; sigma, d, p) = log C + (d-1) log(x/sigma) + log F_a((x/sigma)^p), x > 0 (eq. 3.3)."""
    x = np.asarray(x, dtype=float)
    y = x / sigma
    return fg_log_const(a, sigma, d, p) + (d - 1.0) * np.log(y) + wright.log_F(a, y ** p, method)


def fg_density(x: np.ndarray | float, a: float, sigma: float, d: float, p: float,
               method: str = "kanter") -> np.ndarray:
    """Fractional-gamma density N_a(x; sigma, d, p)."""
    return np.exp(fg_log_density(x, a, sigma, d, p, method))


def fg_moment(r: float, a: float, sigma: float, d: float, p: float) -> float:
    """E[X^r] = sigma^r [Gamma(1+(d+r)/p)/Gamma(1+a(d+r)/p)] [Gamma(1+ad/p)/Gamma(1+d/p)] (eq. 3.6)."""
    _check(a, sigma, d, p)
    y = (d + r) / p
    if y <= -1:
        return float("nan")
    return float(np.exp(r * np.log(sigma) + gammaln(1 + y) - gammaln(1 + a * y)
                        + gammaln(1 + a * d / p) - gammaln(1 + d / p)))


def fg_to_tilted(a: float, sigma: float, d: float, p: float) -> tuple[float, float, float]:
    """Theorem 3.2: X = sigma T_{a,b}^{-c} with b = a d/p, c = a/p."""
    _check(a, sigma, d, p)
    return sigma, a * d / p, a / p


def tilted_to_fg(a: float, sigma: float, b: float, c: float) -> tuple[float, float, float]:
    """Converse of Theorem 3.2 for c != 0, b > -a: p = a/c, d = b/c."""
    if c == 0 or b <= -a:
        raise ValueError("need c != 0 and b > -a")
    return sigma, b / c, a / c


def fg_sample(n: int, a: float, sigma: float, d: float, p: float, rng: np.random.Generator,
              sampler: AngularSampler | None = None) -> np.ndarray:
    """n draws of X = sigma T_{a,ad/p}^{-a/p} (Theorem 3.2), computed in log space (eq. 2.9)."""
    _, b, c = fg_to_tilted(a, sigma, d, p)
    return np.exp(sample_log_scaled_power(a, b, c, sigma, n, rng, sampler))


def gg_density(x: np.ndarray | float, sigma: float, d: float, p: float) -> np.ndarray:
    """Generalized gamma GG(sigma,d,p): |p|/(sigma Gamma(d/p)) (x/sigma)^{d-1} exp(-(x/sigma)^p), d/p > 0 (eq. 3.8)."""
    if d / p <= 0:
        raise ValueError("GG requires d/p > 0")
    y = np.asarray(x, dtype=float) / sigma
    return np.exp(np.log(abs(p) / sigma) - gammaln(d / p) + (d - 1.0) * np.log(y) - y ** p)


def gg_moment(r: float, sigma: float, d: float, p: float) -> float:
    """E[X^r] = sigma^r Gamma((d+r)/p)/Gamma(d/p) for GG(sigma,d,p)."""
    if (d + r) / p <= 0:
        return float("nan")
    return float(np.exp(r * np.log(sigma) + gammaln((d + r) / p) - gammaln(d / p)))
