"""Density-moment coordinate diagnostics (paper Section 6.3 and Lemma 6.5): Student curve, large-z slope,
attainable-region boundary of the characteristic branch as k -> 0-.

Public signatures
-----------------
student_coordinates(k) -> (v1, v2)                       t_k, k > 4: g2 = 6/(k-4), SPD = Gamma((k+1)/2)/(Gamma(k/2) sqrt(pi (k-2)))
slope_H(z, zeta) -> float                                H(z, zeta) = (z - 2 zeta)/(z - zeta/3)
slope_first_order(z, zeta) -> float                      1 - 5 zeta/(3 z)
boundary_t(alpha) -> ndarray                             t(alpha) = (1/4) log[alpha Gamma(4/alpha) / (2 Gamma(2/alpha)^2)]
boundary_B(alpha) -> ndarray                             B(t(alpha)) = (1/3) log[2 Gamma(1-1/alpha)^2 Gamma(2/alpha) / (pi alpha)]
v1_asymptote() -> float                                  log(3)/4
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

SQ2PI = float(np.sqrt(2.0 * np.pi))


def student_coordinates(k: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """(v1, v2) of Student's t with k > 4 degrees of freedom."""
    k = np.asarray(k, dtype=float)
    g2 = 6.0 / (k - 4.0)
    log_spd = gammaln((k + 1.0) / 2.0) - gammaln(k / 2.0) - 0.5 * np.log(np.pi * (k - 2.0))
    return 0.25 * np.log1p(g2 / 3.0), (2.0 / 3.0) * (np.log(SQ2PI) + log_spd)


def slope_H(z: float, zeta: int) -> float:
    """H(z, zeta) = (z - 2 zeta) / (z - zeta/3) (Lemma 6.5)."""
    return (z - 2.0 * zeta) / (z - zeta / 3.0)


def slope_first_order(z: float, zeta: int) -> float:
    """1 - 5 zeta / (3 z), the first-order form of H (Lemma 6.5)."""
    return 1.0 - 5.0 * zeta / (3.0 * z)


def boundary_t(alpha: np.ndarray | float) -> np.ndarray:
    """t(alpha) = (1/4) log[alpha Gamma(4/alpha) / (2 Gamma(2/alpha)^2)] (6.24), 1 < alpha < 2."""
    a = np.asarray(alpha, dtype=float)
    return 0.25 * (np.log(a) + gammaln(4.0 / a) - np.log(2.0) - 2.0 * gammaln(2.0 / a))


def boundary_B(alpha: np.ndarray | float) -> np.ndarray:
    """B(t(alpha)) = (1/3) log[2 Gamma(1 - 1/alpha)^2 Gamma(2/alpha) / (pi alpha)] (6.24), 1 < alpha < 2."""
    a = np.asarray(alpha, dtype=float)
    return (np.log(2.0) + 2.0 * gammaln(1.0 - 1.0 / a) + gammaln(2.0 / a) - np.log(np.pi * a)) / 3.0


def v1_asymptote() -> float:
    """v1* = log(3)/4, the limit of t(alpha) as alpha decreases to 1 (excess kurtosis 6)."""
    return float(np.log(3.0) / 4.0)
