"""Lognormal-normal (LNN) law X = Z exp(tau W) with independent standard normals Z, W (paper Section 6.2, eq. 6.20).

Public signatures
-----------------
lnn_density(x, tau) -> ndarray              l(x; tau) = E[e^{tau W} phi(x e^{tau W})]
lnn_logpdf(x, tau) -> ndarray
lnn_cdf(x, tau) -> ndarray                  E[Phi(x e^{tau W})]
lnn_quantile(p, tau) -> ndarray             numerical inversion of the CDF
lnn_moments(tau) -> dict(var, exkurt, spd)  (6.20)
tau_from_exkurt(g2) -> float                tau^2 = (1/4) log(1 + g2/3)
fit_lnn_mle(r, lam=0.0, target_exkurt=None) -> dict(mu, s, tau, exkurt_model, nll)   (penalized) maximum likelihood
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.special import ndtr

from src import config

SQ2PI = float(np.sqrt(2.0 * np.pi))


def _nodes() -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite (probabilists') nodes w_i and weights normalised to a N(0,1) expectation."""
    w, wt = hermegauss(config.LNN_QUAD_NODES)
    return w, wt / wt.sum()


def lnn_density(x: np.ndarray | float, tau: float) -> np.ndarray:
    """l(x; tau) = E[e^{tau W} phi(x e^{tau W})] (Gaussian scale mixture, X | W ~ N(0, e^{-2 tau W}))."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    w, wt = _nodes()
    e = np.exp(tau * w)
    return (wt[None, :] * e[None, :] * np.exp(-0.5 * (x[:, None] * e[None, :]) ** 2) / SQ2PI).sum(axis=1)


def lnn_logpdf(x: np.ndarray | float, tau: float) -> np.ndarray:
    """log l(x; tau), by log-sum-exp over the quadrature nodes."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    w, wt = _nodes()
    e = np.exp(tau * w)
    terms = np.log(wt)[None, :] + tau * w[None, :] - 0.5 * (x[:, None] * e[None, :]) ** 2 - np.log(SQ2PI)
    m = terms.max(axis=1)
    return m + np.log(np.exp(terms - m[:, None]).sum(axis=1))


def lnn_cdf(x: np.ndarray | float, tau: float) -> np.ndarray:
    """F(x; tau) = E[Phi(x e^{tau W})]."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    w, wt = _nodes()
    return (wt[None, :] * ndtr(x[:, None] * np.exp(tau * w)[None, :])).sum(axis=1)


def lnn_quantile(p: np.ndarray | float, tau: float) -> np.ndarray:
    """Quantiles by monotone interpolation of the CDF on a fine grid, refined by bisection."""
    p = np.atleast_1d(np.asarray(p, dtype=float))
    lo = np.full_like(p, -1.0)
    hi = np.full_like(p, 1.0)
    while np.any(lnn_cdf(hi, tau) < p):
        hi = np.where(lnn_cdf(hi, tau) < p, hi * 2.0, hi)
    while np.any(lnn_cdf(lo, tau) > p):
        lo = np.where(lnn_cdf(lo, tau) > p, lo * 2.0, lo)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        below = lnn_cdf(mid, tau) < p
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def lnn_moments(tau: float) -> dict[str, float]:
    """Var = e^{2 tau^2}, excess kurtosis 3 (e^{4 tau^2} - 1), SPD = e^{3 tau^2/2} / sqrt(2 pi)  (6.20)."""
    t2 = tau * tau
    return dict(var=float(np.exp(2 * t2)), exkurt=float(3.0 * np.expm1(4 * t2)), spd=float(np.exp(1.5 * t2) / SQ2PI))


def tau_from_exkurt(g2: float) -> float:
    """Kurtosis-matched log-standard deviation: tau^2 = (1/4) log(1 + g2/3)."""
    return float(np.sqrt(0.25 * np.log1p(g2 / 3.0)))


def fit_lnn_mle(r: np.ndarray, lam: float = 0.0, target_exkurt: float | None = None,
                tau0: float = 0.4) -> dict[str, float]:
    """Maximise sum_i log[(1/s) l((r_i - mu)/s; tau)] over (mu, log s, log tau) minus the penalty
    n * lam * (3(e^{4 tau^2} - 1) - target_exkurt)^2 on the model excess kurtosis (sample value when target is None).

    The penalty form is not specified in the paper; lam = 0 is the unpenalized maximum likelihood.
    """
    r = np.asarray(r, dtype=float)
    n = len(r)
    if target_exkurt is None:
        c = r - r.mean()
        target_exkurt = float((c**4).mean() / (c**2).mean() ** 2 - 3.0)

    def obj(par: np.ndarray) -> float:
        mu, ls, lt = par
        s, tau = np.exp(ls), np.exp(lt)
        nll = -(lnn_logpdf((r - mu) / s, tau).sum() - n * ls) / n
        pen = lam * (3.0 * np.expm1(4 * tau * tau) - target_exkurt) ** 2 if lam > 0 else 0.0
        return nll + pen

    x0 = np.array([r.mean(), np.log(r.std()), np.log(tau0)])
    best = None
    for t0 in (tau0, 0.2, 0.6):
        res = minimize(obj, np.array([x0[0], x0[1], np.log(t0)]), method="Nelder-Mead",
                       options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000))
        if best is None or res.fun < best.fun:
            best = res
    mu, s, tau = best.x[0], float(np.exp(best.x[1])), float(np.exp(best.x[2]))
    return dict(mu=float(mu), s=s, tau=tau, exkurt_model=float(3.0 * np.expm1(4 * tau * tau)), nll=float(best.fun))
