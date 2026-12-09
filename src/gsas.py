"""Generalized symmetric alpha-stable (GSaS) law X = Z / V_{alpha,k} (paper Section 5) and its coordinates
(v1, v2) (Section 6.3).

Public signatures
-----------------
abs_moment(alpha, k, q) -> ndarray                       E|X|^q = 2^{q/2} Gamma((q+1)/2)/sqrt(pi) m(-q)   (5.5)
shape_stats(alpha, k) -> dict(var, exkurt, spd, v1, v2)  (5.9), (6.21)
coordinates(alpha, k) -> (v1, v2)                        from m(1), m(-2), m(-4)                           (6.22)
sample_X(alpha, k, n, rng) -> ndarray                    Z / V_{alpha,k}
mixing_grid(alpha, k, n_grid=None) -> (v, w)             log-spaced nodes v and trapezoid weights times density
density(x, alpha, k) -> ndarray                          l_{alpha,k}(x) = int v phi(x v) v_{alpha,k}(v) dv  (5.2)
char_function(t, alpha, k) -> ndarray                    E exp(-t^2/(2 V^2))                              (5.3)
density_from_cf(alpha, k, n_fft=None, t_max=None) -> (x, l)   FFT inversion of the characteristic function
lnn_coordinates(tau2) -> (v1, v2)
quantile_spacing_density(x, hs=None) -> float            bin-free central density estimator (7.1)
sample_shape(x) -> dict(n, mean, sd, exkurt, spd, v1, v2)
invert_coordinates(v1, v2) -> dict(alpha, k, branch, residual)    solve (6.22)
fit_gsas(x) -> dict                                      coordinate-matched fit with location and scale
fitted_density(xg, fit) -> ndarray                       (1/sd) l((x-mean)/sd; alpha, k) with standardized sd
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.stats import kurtosis

from src import config, fchi, logchi

SQ2PI = float(np.sqrt(2.0 * np.pi))


def abs_moment(alpha: float, k: float, q: np.ndarray | float) -> np.ndarray:
    """E|X_{alpha,k}|^q = 2^{q/2} Gamma((q+1)/2)/sqrt(pi) m_{alpha,k}(-q)  (5.5); nan outside the domain."""
    q = np.asarray(q, dtype=float)
    return np.exp(0.5 * q * np.log(2.0) + gammaln((q + 1.0) / 2.0) - 0.5 * np.log(np.pi)
                  + fchi.log_moment(alpha, k, -q))


def _log_m(alpha: float, k: float, q: float) -> float:
    return float(fchi.log_moment(alpha, k, q))


def coordinates(alpha: float, k: float) -> tuple[float, float]:
    """v1 = (1/4)[log m(-4) - 2 log m(-2)],  v2 = (2/3)[log m(1) + (1/2) log m(-2)]  (6.22)."""
    lm4, lm2, lm1 = _log_m(alpha, k, -4.0), _log_m(alpha, k, -2.0), _log_m(alpha, k, 1.0)
    return 0.25 * (lm4 - 2.0 * lm2), (2.0 / 3.0) * (lm1 + 0.5 * lm2)


def shape_stats(alpha: float, k: float) -> dict[str, float]:
    """Variance m(-2), excess kurtosis 3 m(-4)/m(-2)^2 - 3, SPD = m(1) sqrt(m(-2))/sqrt(2 pi)  (5.9) and (v1, v2)."""
    lm4, lm2, lm1 = _log_m(alpha, k, -4.0), _log_m(alpha, k, -2.0), _log_m(alpha, k, 1.0)
    v1, v2 = coordinates(alpha, k)
    return dict(var=float(np.exp(lm2)), exkurt=float(3.0 * np.exp(lm4 - 2.0 * lm2) - 3.0),
                spd=float(np.exp(lm1 + 0.5 * lm2) / SQ2PI), v1=v1, v2=v2)


def sample_X(alpha: float, k: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """X = Z / V_{alpha,k} with Z ~ N(0,1) independent of V (Definition 5.1), computed through log V."""
    logv = fchi.sample_log_V(alpha, k, n, rng)
    return rng.standard_normal(n) * np.exp(-logv)


def mixing_grid(alpha: float, k: float, n_grid: int | None = None,
                centered: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Log-spaced nodes v_i and weights w_i = density of log V at log v_i times the log-step (trapezoid), so that
    E f(V) = sum_i w_i f(v_i). The window is mean(log V) +- MIXING_WIDTH_SD standard deviations of log V.
    With centered=True the nodes are those of V' = V / exp(E log V) (Section 6.3), which stays representable
    for tiny alpha."""
    n_grid = n_grid or config.MIXING_GRID_POINTS
    mu = logchi.log_mean(alpha, k)
    sd = np.sqrt(max(logchi.log_cumulant(alpha, k, 2), 1e-12))
    u = np.linspace(-config.MIXING_WIDTH_SD * sd, config.MIXING_WIDTH_SD * sd, n_grid)
    if logchi.branch(k, alpha)[1] > 0:
        dens_logv = logchi.log_density_cf(alpha, k, u)
    else:  # z = 0 (k = 1, symmetric alpha-stable): no characteristic function of log V; use the Wright density
        dens_logv = np.exp(fchi.log_density(np.exp(u + mu), alpha, k) + u + mu)
    logv = u if centered else u + mu
    logv_step = u[1] - u[0]
    w = dens_logv * logv_step
    w[0] *= 0.5
    w[-1] *= 0.5
    return np.exp(logv), w


def density(x: np.ndarray | float, alpha: float, k: float,
            grid: tuple[np.ndarray, np.ndarray] | None = None, centered: bool = False) -> np.ndarray:
    """l_{alpha,k}(x) = E[V phi(x V)] by quadrature over the fractional-chi mixing density (5.2).
    With centered (and a grid built with centered) it is the density of Z / V'."""
    v, w = grid or mixing_grid(alpha, k, centered=centered)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x)
    for i in range(0, len(x), 512):
        xs = x[i:i + 512, None]
        out[i:i + 512] = (w * v * np.exp(-0.5 * (xs * v) ** 2) / SQ2PI).sum(axis=1)
    return out


def char_function(t: np.ndarray | float, alpha: float, k: float,
                  grid: tuple[np.ndarray, np.ndarray] | None = None, centered: bool = False) -> np.ndarray:
    """l-hat(t) = E exp(-t^2 / (2 V^2)) by quadrature (5.3)."""
    v, w = grid or mixing_grid(alpha, k, centered=centered)
    t = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.empty_like(t)
    for i in range(0, len(t), 512):
        ts = t[i:i + 512, None]
        out[i:i + 512] = (w * np.exp(-0.5 * (ts / v) ** 2)).sum(axis=1)
    return out


def density_from_cf(alpha: float, k: float, n_fft: int | None = None, x_max: float = 40.0,
                    grid: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Density on x_j = (j - N/2) dx, dx = 2 x_max / N, by FFT inversion of the characteristic function of the
    symmetric X: l(x) = (1/pi) int_0^inf cf(t) cos(t x) dt, trapezoid rule with dt = 2 pi / (N dx)."""
    n_fft = n_fft or config.FFT_POINTS
    dx = 2.0 * x_max / n_fft
    dt = 2.0 * np.pi / (n_fft * dx)
    m = np.arange(n_fft)
    cf = char_function(m * dt, alpha, k, grid)
    cf[0] *= 0.5
    dens = (dt / np.pi) * np.real(n_fft * np.fft.ifft(cf * (-1.0) ** m))
    return (m - n_fft // 2) * dx, dens


def lnn_coordinates(tau2: float) -> tuple[float, float]:
    """LNN(tau^2) boundary (6.20): (v1, v2) = (tau^2, tau^2)."""
    return tau2, tau2


def quantile_spacing_density(x: np.ndarray, hs: np.ndarray | None = None) -> float:
    """Bin-free central density (7.1): f_h = 2h / (Q(1/2+h) - Q(1/2-h)); the intercept of the least-squares
    regression of f_h on (1, h^2). Q uses numpy's default linear interpolation."""
    hs = np.asarray(config.PEAK_HALF_WIDTHS if hs is None else hs, dtype=float)
    q = np.quantile(np.asarray(x, dtype=float), np.concatenate([0.5 - hs, 0.5 + hs]))
    f = 2.0 * hs / (q[len(hs):] - q[:len(hs)])
    design = np.column_stack([np.ones_like(hs), hs**2])
    return float(np.linalg.lstsq(design, f, rcond=None)[0][0])


def sample_shape(x: np.ndarray) -> dict[str, float]:
    """Sample mean, sd (population convention), excess kurtosis mu4/mu2^2 - 3, SPD = central density x sd, and
    the coordinates v1 = (1/4) log(1 + g2/3), v2 = (2/3) log(sqrt(2 pi) SPD) (6.21)."""
    x = np.asarray(x, dtype=float)
    sd = float(x.std())
    g2 = float(kurtosis(x, fisher=True, bias=True))
    spd = quantile_spacing_density(x) * sd
    return dict(n=int(len(x)), mean=float(x.mean()), sd=sd, exkurt=g2, spd=spd,
                v1=0.25 * np.log1p(g2 / 3.0), v2=(2.0 / 3.0) * np.log(SQ2PI * spd))


def _alpha_for_v1(k: float, v1_target: float, a_lo: float, a_hi: float) -> float | None:
    """alpha solving v1(alpha, k) = v1_target on the finite-kurtosis domain, or None."""
    lo = max(a_lo, (5.0 - k if k > 0 else 1.0 - abs(k)) + 1e-9)
    if lo >= a_hi:
        return None

    def f(a: float) -> float:
        return coordinates(a, k)[0] - v1_target

    flo, fhi = f(lo), f(a_hi)
    if not (np.isfinite(flo) and np.isfinite(fhi)) or flo * fhi > 0:
        return None
    return float(brentq(f, lo, a_hi, xtol=1e-14, rtol=1e-13))


def invert_coordinates(v1: float, v2: float, a_lo: float = 1e-4, a_hi: float = 1.999999,
                       k_max: float = 1e6) -> dict[str, float | str]:
    """Solve coordinates(alpha, k) = (v1, v2) for (alpha, k) over both branches (6.22).

    For every k the first equation fixes alpha(k); the second equation is then solved by bracketing a sign
    change of v2(alpha(k), k) - v2 along k (ordinary branch k > 0 and characteristic branch k < 0). The branch
    is k > 0 below the LNN diagonal v2 = v1 and k < 0 above it.
    """
    ks_pos = np.concatenate([np.linspace(0.05, 20.0, 400), np.geomspace(20.0, k_max, 300)[1:]])
    out: dict[str, float | str] = dict(alpha=np.nan, k=np.nan, branch="none", residual=np.nan)
    for sign in (+1.0, -1.0):
        ks = sign * ks_pos

        def g(k: float) -> float:
            a = _alpha_for_v1(k, v1, a_lo, a_hi)
            return np.nan if a is None else coordinates(a, k)[1] - v2

        vals = np.array([g(k) for k in ks])
        for i in range(len(ks) - 1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] <= 0:
                kroot = brentq(g, ks[i], ks[i + 1], xtol=1e-12, rtol=1e-13)
                a = _alpha_for_v1(kroot, v1, a_lo, a_hi)
                c1, c2 = coordinates(a, kroot)
                out = dict(alpha=float(a), k=float(kroot), branch="ordinary" if kroot > 0 else "characteristic",
                           residual=float(max(abs(c1 - v1), abs(c2 - v2))))
                return out
    return out


def fit_gsas(x: np.ndarray) -> dict[str, float | str]:
    """Coordinate-matched symmetric GSaS fit: sample (g2, SPD) -> (v1, v2) -> (alpha, k); location = sample
    mean, scale = sample sd (Section 7.2)."""
    s = sample_shape(x)
    inv = invert_coordinates(s["v1"], s["v2"])
    return {**s, **inv}


def fitted_density(xg: np.ndarray, fit: dict[str, float | str]) -> np.ndarray:
    """(1/s) l'((x - mean)/s) with s = sd / sqrt(Var X'), X' = Z / V', V' = V / exp(E log V), so that the fitted law has the
    sample location and sd; the unit-scale law is used because sigma underflows near alpha -> 0."""
    alpha, k = float(fit["alpha"]), float(fit["k"])
    zeta = 1.0 if k > 0 else -1.0
    log_var0 = 2.0 * logchi.log_mean(alpha, k) + _log_m(alpha, k, -2.0)
    scale = float(fit["sd"]) / np.exp(0.5 * log_var0)
    return density((np.asarray(xg) - float(fit["mean"])) / scale, alpha, k, centered=True) / scale
