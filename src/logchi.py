"""Centered logarithm of the fractional chi variable: cumulants, Levy kernel, tempered-stable approximation
(paper Section 6, Lemma 6.2, Theorems 6.3-6.4).

Public signatures
-----------------
eps_g_delta(alpha) -> (eps, g, delta)                    eps = 1/alpha, g = 1/2, delta = eps - g
log_gamma_diff(alpha, x) -> ndarray                      Delta_alpha(x) = lgamma(eps x) - lgamma(g x)
cgf(alpha, k, s) -> ndarray                              K(s) = log E[V^s] = zeta s log sigma + Delta(z+zeta s) - Delta(z)
log_mean(alpha, k) -> float                              mu_V = E[log V]
log_cumulant(alpha, k, n) -> float                       kappa_n(log V), n >= 1 (n=1 gives mu_V)
centered_cgf(alpha, k, s) -> ndarray                     C(s) = K(s) - s mu_V
bernoulli_kernel(alpha, r) -> ndarray                    B_eps(r) = 1/(1-e^{-alpha r}) - 1/(1-e^{-2 r})
levy_centered_cgf(alpha, k, s, kernel_exponent="z") -> float   Levy integral of C(s) (6.8)-(6.9)
levy_cumulant(alpha, k, n) -> float                      kappa_n(U) = (-zeta)^n int r^{n-1} e^{-zr} B(r) dr
tempered_cgf(tau2, z, zeta, s) -> ndarray                C_TM(s) (Theorem 6.4)
tempered_cumulant(tau2, z, zeta, n) -> float             kappa_n(U_TM) = (n-2)! tau2 (-zeta/z)^{n-2}
exact_path(tau2, z, zeta) -> (alpha, k)                  alpha = 1/(tau2 z + 1/2); k = z+1 (zeta=+1) or -z (zeta=-1)
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.special import digamma, gammaln, loggamma, polygamma

from src.fchi import branch, log_sigma_scale


def eps_g_delta(alpha: float) -> tuple[float, float, float]:
    """(eps, g, delta) = (1/alpha, 1/2, 1/alpha - 1/2)."""
    return 1.0 / alpha, 0.5, 1.0 / alpha - 0.5


def log_gamma_diff(alpha: float, x: np.ndarray | float) -> np.ndarray:
    """Delta_alpha(x) = log Gamma(eps x) - log Gamma(g x)."""
    eps, g, _ = eps_g_delta(alpha)
    x = np.asarray(x, dtype=float)
    # gammaln(eps x) - gammaln(g x) written with Gamma(1 + y) so that x = 0 has the limit log(g/eps)
    return gammaln(1.0 + eps * x) - gammaln(1.0 + g * x) + np.log(g / eps)


def cgf(alpha: float, k: float, s: np.ndarray | float) -> np.ndarray:
    """K(s) = zeta s log sigma_{alpha,|k|} + Delta(z + zeta s) - Delta(z), for z > 0 and z + zeta s > 0."""
    zeta, z = branch(k, alpha)
    if z < 0:
        raise ValueError("requires z >= 0")
    s = np.asarray(s, dtype=float)
    return zeta * s * log_sigma_scale(alpha, abs(k)) + log_gamma_diff(alpha, z + zeta * s) - log_gamma_diff(alpha, z)


def log_mean(alpha: float, k: float) -> float:
    """mu_V = E[log V] = zeta log sigma + zeta [eps psi(eps z) - g psi(g z)]."""
    zeta, z = branch(k, alpha)
    eps, g, _ = eps_g_delta(alpha)
    return float(zeta * log_sigma_scale(alpha, abs(k)) + zeta * (eps * digamma(1.0 + eps * z) - g * digamma(1.0 + g * z)))


def log_cumulant(alpha: float, k: float, n: int) -> float:
    """kappa_n(log V) = zeta^n [eps^n psi^{(n-1)}(eps z) - g^n psi^{(n-1)}(g z)] for n >= 2; n = 1 is mu_V."""
    if n == 1:
        return log_mean(alpha, k)
    zeta, z = branch(k, alpha)
    eps, g, _ = eps_g_delta(alpha)
    return float(zeta**n * (eps**n * polygamma(n - 1, 1.0 + eps * z) - g**n * polygamma(n - 1, 1.0 + g * z)))


def centered_cgf(alpha: float, k: float, s: np.ndarray | float) -> np.ndarray:
    """C(s) = K(s) - s mu_V, the CGF of U = log V - E log V."""
    return cgf(alpha, k, s) - np.asarray(s, dtype=float) * log_mean(alpha, k)


def bernoulli_kernel(alpha: float, r: np.ndarray | float) -> np.ndarray:
    """B_eps(r) = 1/(1 - e^{-alpha r}) - 1/(1 - e^{-2 r}), evaluated with expm1 for small r."""
    r = np.asarray(r, dtype=float)
    return -1.0 / np.expm1(-alpha * r) + 1.0 / np.expm1(-2.0 * r)


def kernel_remainder(alpha: float, r: np.ndarray | float) -> np.ndarray:
    """q_eps(r) = delta/r - B_eps(r) (paper eq. 6.10), bounded by 0 <= q <= delta r / (6 eps)."""
    _, _, delta = eps_g_delta(alpha)
    r = np.asarray(r, dtype=float)
    return delta / r - bernoulli_kernel(alpha, r)


def levy_centered_cgf(alpha: float, k: float, s: float, kernel_exponent: str = "z") -> float:
    """C(s) = int_0^inf (e^{-zeta s r} - 1 + zeta s r) e^{-c r} B_eps(r)/r dr with c = z ('z') or 1 ('one').

    The 'one' variant is the literal printed kernel e^{-r}; it is kept to test the printed formula numerically.
    """
    zeta, z = branch(k, alpha)
    c = z if kernel_exponent == "z" else 1.0
    zs = zeta * s

    def integrand(r: float) -> float:
        return float((np.expm1(-zs * r) + zs * r) * np.exp(-c * r) * bernoulli_kernel(alpha, r) / r)

    scale = 1.0 / c
    total = 0.0
    edges = [0.0, 0.5 * scale, 2 * scale, 10 * scale, 60 * scale, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        total += quad(integrand, lo, hi, limit=400, epsabs=1e-14, epsrel=1e-12)[0]
    return float(total)


def levy_cumulant(alpha: float, k: float, n: int) -> float:
    """kappa_n(U) = (-zeta)^n int_0^inf r^{n-1} e^{-z r} B_eps(r) dr, n >= 2."""
    zeta, z = branch(k, alpha)

    def integrand(r: float) -> float:
        return float(r ** (n - 1) * np.exp(-z * r) * bernoulli_kernel(alpha, r))

    scale = 1.0 / z
    edges = [0.0, 0.5 * scale, 2 * scale, 10 * scale, 60 * scale, np.inf]
    total = sum(quad(integrand, lo, hi, limit=400, epsabs=1e-16, epsrel=1e-12)[0]
                for lo, hi in zip(edges[:-1], edges[1:]))
    return float((-zeta) ** n * total)


def log_density_cf(alpha: float, k: float, u: np.ndarray, n_s: int = 2001, s_width_sd: float = 14.0) -> np.ndarray:
    """Density at u of U = log V - E log V (z > 0), by inverting the characteristic function
    E[e^{i s U}] = exp(C(i s)) with C(s) = K(s) - s mu_V (complex log-gamma, Section 6):
    p(u) = (1/pi) int_0^inf Re[e^{-i s u} exp(C(i s))] ds. The log sigma term cancels, and unlike the
    Wright-series density this stays accurate for tiny alpha, where V itself over- or underflows."""
    zeta, z = branch(k, alpha)
    if z <= 0:
        raise ValueError("requires z > 0")
    eps, g, _ = eps_g_delta(alpha)
    sd = np.sqrt(log_cumulant(alpha, k, 2))
    m0 = zeta * (eps * digamma(eps * z) - g * digamma(g * z))
    s = np.linspace(0.0, s_width_sd / sd, n_s)
    zs = z + zeta * 1j * s
    phi = np.exp((loggamma(eps * zs) - loggamma(g * zs)) - (loggamma(eps * z) - loggamma(g * z)) - 1j * s * m0)
    phi[0] *= 0.5
    u = np.asarray(u, dtype=float)
    ds = s[1] - s[0]
    out = np.empty_like(u)
    for i in range(0, len(u), 1024):
        out[i:i + 1024] = ds / np.pi * np.real(np.exp(-1j * np.outer(u[i:i + 1024], s)) @ phi)
    return np.maximum(out, 0.0)


def tempered_cgf(tau2: float, z: float, zeta: int, s: np.ndarray | float) -> np.ndarray:
    """C_TM(s) = tau2 z^2 [(1 + zeta s/z) log(1 + zeta s/z) - zeta s/z] on z + zeta s > 0 (Theorem 6.4)."""
    x = zeta * np.asarray(s, dtype=float) / z
    if np.any(1.0 + x <= 0):
        raise ValueError("requires z + zeta s > 0")
    return tau2 * z**2 * ((1.0 + x) * np.log1p(x) - x)


def tempered_cumulant(tau2: float, z: float, zeta: int, n: int) -> float:
    """kappa_n(U_TM) = (n-2)! tau2 (-zeta/z)^{n-2}, n >= 2."""
    return float(np.exp(gammaln(n - 1)) * tau2 * (-zeta / z) ** (n - 2))


def exact_path(tau2: float, z: float, zeta: int) -> tuple[float, float]:
    """Exact path delta = tau2 z: alpha = 1/(delta + 1/2); k = z + 1 (zeta = +1) or k = -z (zeta = -1)."""
    alpha = 1.0 / (tau2 * z + 0.5)
    return alpha, (z + 1.0 if zeta > 0 else -z)
