"""Wright functions, M-Wright / F functions and the positive-stable and tilted densities (paper Sections 2.4, 3).

Public signatures
-----------------
wright_series_mp(lam, mu, z, dps=None) -> mpmath.mpf       W_{lam,mu}(z) = sum_j z^j / (j! Gamma(lam j + mu))
wright_series_np(lam, mu, z) -> (value, abs_error_estimate)   float series with compensated summation
log_M(a, u) -> ndarray                                       log M_a(u), M_a(u) = W_{-a,1-a}(-u), u > 0
log_F(a, u) -> ndarray                                       log F_a(u), F_a(u) = a u M_a(u) = W_{-a,0}(-u)
M(a, u) / F(a, u) -> ndarray
log_stable_density(a, s) -> ndarray                          log g_a(s), g_a(s) = s^{-1} F_a(s^{-a})
stable_density(a, s) -> ndarray
tilted_density(a, b, s) -> ndarray                           f_{a,b}(s) = s^{-b} g_a(s) / H_a(b)
M_asymptotic_log(a, u) -> ndarray                            large-u saddle-point form of log M_a(u)
"""
from __future__ import annotations

import math

import mpmath as mp
import numpy as np
from scipy.special import gammaln

from src import config
from src.stable import log_H, log_zolotarev_A


def wright_series_mp(lam: float, mu: float, z: float, dps: int | None = None) -> mp.mpf:
    """W_{lam,mu}(z) = sum_{j>=0} z^j / (j! Gamma(lam j + mu)) in arbitrary precision (mpmath).

    Terms are summed until every remaining |term| is below 10^(L - dps), L = log10 of the largest term,
    i.e. below the working-precision rounding error of the sum.
    """
    dps = dps or config.WRIGHT_MP_DPS
    n = config.WRIGHT_MAX_TERMS
    jj = np.arange(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lt = (jj * np.log(abs(z)) if z != 0 else np.where(jj == 0, 0.0, -np.inf)) - gammaln(jj + 1.0) - gammaln(lam * jj + mu)
    lt = np.where(np.isfinite(lt), lt, -np.inf)
    log10_max = lt.max() / np.log(10.0)
    thresh = (log10_max - dps) * np.log(10.0)
    above = np.where(lt > thresh)[0]
    j_last = int(above.max())
    if j_last >= n - 1:
        raise ArithmeticError("Wright series did not converge within WRIGHT_MAX_TERMS")
    with mp.workdps(dps):
        lam_, mu_, z_ = mp.mpf(lam), mp.mpf(mu), mp.mpf(z)
        total = mp.mpf(0)
        zj_over_fact = mp.mpf(1)
        for j in range(j_last + 1):
            total += zj_over_fact * mp.rgamma(lam_ * j + mu_)
            zj_over_fact = zj_over_fact * z_ / (j + 1)
        return total


def wright_series_np(lam: float, mu: float, z: float, n_terms: int = 200) -> tuple[float, float]:
    """Float evaluation of the Wright series with compensated (fsum) summation.

    Returns (value, error_estimate) where the error estimate is machine epsilon times the largest term.
    """
    terms = []
    log_fact = 0.0
    for j in range(n_terms):
        if j > 0:
            log_fact += math.log(j)
        x = lam * j + mu
        if x <= 0 and abs(x - round(x)) < 1e-13:
            continue  # 1/Gamma has a zero at non-positive integers
        lg, sg = math.lgamma(x), (1.0 if x > 0 or int(math.floor(x)) % 2 == 0 else -1.0)
        if z == 0.0:
            val = 1.0 / math.gamma(x) if j == 0 else 0.0
        else:
            sz = 1.0 if (z > 0 or j % 2 == 0) else -1.0
            val = sz * sg * math.exp(j * math.log(abs(z)) - log_fact - lg)
        terms.append(val)
        if j > 20 and abs(val) < 1e-30 * max(abs(t) for t in terms):
            break
    return math.fsum(terms), 2.3e-16 * max(abs(t) for t in terms)


def M_asymptotic_log(a: float, u: np.ndarray | float) -> np.ndarray:
    """Leading saddle-point form of log M_a(u) for large u (Mainardi, Appendix F):
    M_a(u) ~ A u^{(a-1/2)/(1-a)} exp(-B u^{1/(1-a)}), A = [2 pi (1-a)]^{-1/2} a^{(a-1/2)/(1-a)}, B = (1-a) a^{a/(1-a)}.
    """
    u = np.asarray(u, dtype=float)
    A = -0.5 * np.log(2 * np.pi * (1 - a)) + (a - 0.5) / (1 - a) * np.log(a)
    B = (1 - a) * a ** (a / (1 - a))
    return A + (a - 0.5) / (1 - a) * np.log(u) - B * u ** (1.0 / (1 - a))


def _log10_max_term(a: float, u: float) -> float:
    """log10 of the largest |term| of the series W_{-a,1-a}(-u) (sets the precision lost to cancellation)."""
    j = np.arange(config.WRIGHT_MAX_TERMS, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lt = j * np.log(u) - gammaln(j + 1.0) - gammaln(1.0 - a - a * j)
    lt = lt[np.isfinite(lt)]
    return float(lt.max() / np.log(10.0))


def _log_M_scalar(a: float, u: float) -> float:
    """log M_a(u): series in mpmath with precision matched to the cancellation; for u beyond the range
    where the result is representable (log M < -config.WRIGHT_LOG_CUTOFF) the saddle-point form is used."""
    if u <= 0.0:
        return float(-math.lgamma(1 - a))  # M_a(0) = 1/Gamma(1-a)
    approx = float(M_asymptotic_log(a, u))
    if u > 5.0 and approx < -config.WRIGHT_LOG_CUTOFF:
        return approx
    digits = int(30 + max(_log10_max_term(a, u), 0.0) - approx / math.log(10.0))
    digits = max(digits, config.WRIGHT_MP_DPS)
    v = wright_series_mp(-a, 1 - a, -u, dps=digits)
    if v <= 0:
        raise ArithmeticError(f"non-positive M_a(u) at a={a}, u={u}; increase WRIGHT_MP_DPS / WRIGHT_MAX_TERMS")
    return float(mp.log(v))


def log_M_series(a: float, u: np.ndarray | float) -> np.ndarray:
    """log M_a(u) from the Wright series (mpmath, adaptive precision); practical for a <= 0.75 and moderate u."""
    u = np.asarray(u, dtype=float)
    out = np.array([_log_M_scalar(a, float(x)) for x in u.ravel()])
    return out.reshape(u.shape)


def log_stable_density_kanter(a: float, s: np.ndarray | float, n_q: int | None = None) -> np.ndarray:
    """log g_a(s) from the exact Kanter mixture
    g_a(s) = E_Q[(1/theta) A^{1/theta} s^{-1/(1-a)} exp(-(A/s)^{1/theta})], A = A_a(Q), Q ~ U(0,1),
    theta = (1-a)/a (Kanter's representation S_a = A_a(Q) G_1^{-theta}).
    Midpoint rule in q in log space; positive integrand, no cancellation, valid for all a in (0,1).
    """
    s = np.atleast_1d(np.asarray(s, dtype=float))
    n_q = n_q or config.KANTER_MIXTURE_POINTS
    th = (1.0 - a) / a
    q = (np.arange(n_q) + 0.5) / n_q
    logA = log_zolotarev_A(q, a)
    out = np.empty_like(s)
    for k, sv in enumerate(s):
        z = (logA - np.log(sv)) / th
        lw = -np.log(th) + logA / th - np.log(sv) / (1 - a) - np.exp(np.minimum(z, 700.0))
        lw = np.where(z > 700.0, -np.inf, lw)
        m = lw.max()
        out[k] = -np.inf if not np.isfinite(m) else m + np.log(np.exp(lw - m).sum() / n_q)
    return out


def log_M(a: float, u: np.ndarray | float, method: str = "kanter") -> np.ndarray:
    """log M_a(u), M_a(u) = W_{-a,1-a}(-u), via F_a(u) = a u M_a(u) = s g_a(s) with s = u^{-1/a}.

    method 'kanter' (default, all a) uses the Kanter mixture for g_a; 'series' uses the Wright series.
    """
    u = np.asarray(u, dtype=float)
    if method == "series":
        return log_M_series(a, u)
    sv = u ** (-1.0 / a)
    return np.log(sv) + log_stable_density_kanter(a, sv.ravel()).reshape(u.shape) - np.log(a * u)


def log_F(a: float, u: np.ndarray | float, method: str = "kanter") -> np.ndarray:
    """log F_a(u) = log a + log u + log M_a(u)."""
    u = np.asarray(u, dtype=float)
    return np.log(a) + np.log(u) + log_M(a, u, method)


def M(a: float, u: np.ndarray | float, method: str = "kanter") -> np.ndarray:
    """M-Wright function M_a(u) = W_{-a,1-a}(-u)."""
    return np.exp(log_M(a, u, method))


def F(a: float, u: np.ndarray | float, method: str = "kanter") -> np.ndarray:
    """F_a(u) = W_{-a,0}(-u) = a u M_a(u)."""
    return np.exp(log_F(a, u, method))


def log_stable_density(a: float, s: np.ndarray | float, method: str = "kanter") -> np.ndarray:
    """log g_a(s), g_a(s) = s^{-1} F_a(s^{-a}) (density of S_a with E exp(-t S_a) = exp(-t^a))."""
    s = np.asarray(s, dtype=float)
    return -np.log(s) + log_F(a, s ** (-a), method)


def stable_density(a: float, s: np.ndarray | float, method: str = "kanter") -> np.ndarray:
    """Positive stable density g_a(s) in Wright form."""
    return np.exp(log_stable_density(a, s, method))


def tilted_density(a: float, b: float, s: np.ndarray | float, method: str = "kanter") -> np.ndarray:
    """Density of T_{a,b}: f_{a,b}(s) = s^{-b} g_a(s) / H_a(b), b > -a (paper eq. 2.7)."""
    s = np.asarray(s, dtype=float)
    return np.exp(-b * np.log(s) + log_stable_density(a, s, method) - log_H(a, b))
