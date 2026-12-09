"""Polynomially tilted positive stable variable T_{a,b} (paper Sections 2.1-2.3).

Public signatures
-----------------
log_zolotarev_A(q, a) -> ndarray                   log A_a(q), q in (0,1)
log_H(a, q) -> ndarray / H(a, q) -> ndarray        H_a(q) = Gamma(1+q/a)/Gamma(1+q)  (Prop. 2.1)
tilt_normalizer(a, b) -> float                     I_{a,b} = Gamma(1+b)Gamma(1+theta b)/Gamma(1+b/a)
tilt_normalizer_numeric(a, b) -> float             1/int_0^1 A_a(q)^{-b} dq by adaptive quadrature
AngularSampler(a, b, n_grid=...)                   inverse-CDF sampler for f_{Q_{a,b}}; .sample(n, rng)
sample_log_tilted_stable(a, b, n, rng, sampler=None) -> ndarray   log T_{a,b}  (Prop. 2.4)
sample_tilted_stable(a, b, n, rng) -> ndarray      T_{a,b}
sample_log_scaled_power(a, b, c, sigma, n, rng) -> ndarray        log(sigma T^{-c})   (eq. 2.9)
moment_scaled_power(a, b, c, sigma, r) -> float    E[(sigma T^{-c})^r]  (Prop. 2.3), nan if b+cr <= -a
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.special import gammaln

from src import config


def theta_of(a: float) -> float:
    """theta = (1-a)/a (paper eq. before Prop. 2.4)."""
    return (1.0 - a) / a


def log_zolotarev_A(q: np.ndarray, a: float, w: np.ndarray | None = None) -> np.ndarray:
    """log of the Zolotarev function A_a(q) = sin(a pi q) sin(pi q)^{-1/a} sin((1-a) pi q)^{(1-a)/a}.

    ``w = 1 - q`` may be passed to keep full precision close to q = 1.
    """
    q = np.asarray(q, dtype=float)
    w = 1.0 - q if w is None else np.asarray(w, dtype=float)
    th = theta_of(a)
    with np.errstate(divide="ignore"):
        out = (np.log(np.sin(a * np.pi * q)) - np.log(np.sin(np.pi * np.minimum(q, w))) / a
               + th * np.log(np.sin((1.0 - a) * np.pi * q)))
    # limit A_a(0+) = a (1-a)^theta (paper, boundary behaviour)
    return np.where(q <= 0.0, np.log(a) + th * np.log1p(-a), out)


def log_H(a: float, q: np.ndarray | float) -> np.ndarray:
    """log H_a(q) = gammaln(1 + q/a) - gammaln(1 + q); valid for q > -a (Prop. 2.1)."""
    q = np.asarray(q, dtype=float)
    return gammaln(1.0 + q / a) - gammaln(1.0 + q)


def H(a: float, q: np.ndarray | float) -> np.ndarray:
    """H_a(q) = Gamma(1+q/a)/Gamma(1+q) = E[S_a^{-q}] (Prop. 2.1); positive for q > -a."""
    return np.exp(log_H(a, q))


def tilt_normalizer(a: float, b: float) -> float:
    """I_{a,b} = Gamma(1+b) Gamma(1+theta b) / Gamma(1+b/a) (Prop. 2.4)."""
    th = theta_of(a)
    return float(np.exp(gammaln(1 + b) + gammaln(1 + th * b) - gammaln(1 + b / a)))


def tilt_normalizer_numeric(a: float, b: float) -> float:
    """1 / int_0^1 A_a(q)^{-b} dq, by adaptive quadrature (algebraic end-point weight if b < 0)."""
    if b < 0:
        beta = b / a

        def g(q: float) -> float:
            w = 1.0 - q
            if w <= 0.0:  # A_a(q) ~ [sin(a pi)/(pi w)]^{1/a} as q -> 1
                return float((np.sin(a * np.pi) / np.pi) ** (-beta))
            return float(np.exp(-b * log_zolotarev_A(np.array(q), a, np.array(w)) - beta * np.log(w)))

        val, _ = quad(g, 0.0, 1.0, weight="alg", wvar=(0.0, beta), epsabs=0, epsrel=1e-13, limit=400)
    else:
        def f(q: float) -> float:
            return float(np.exp(-b * log_zolotarev_A(np.array(q), a)))

        val, _ = quad(f, 0.0, 1.0, epsabs=0, epsrel=1e-13, limit=400)
    return 1.0 / val


class AngularSampler:
    """Inverse-CDF sampler of Q_{a,b}, density f_Q(q) = I_{a,b} A_a(q)^{-b} on (0,1), b > -a.

    The CDF is built by cumulative trapezoidal quadrature on a dense grid and inverted by monotone cubic
    (PCHIP) interpolation. For b < 0 the end-point singularity (1-q)^{b/a} is removed by the substitution
    x = (1-q)^{1+b/a}; for b >= 0 the grid is restricted to the region carrying the mass of the density.
    """

    def __init__(self, a: float, b: float, n_grid: int | None = None) -> None:
        if not 0 < a < 1:
            raise ValueError("a must lie in (0,1)")
        if b <= -a:
            raise ValueError("tilt b must exceed -a")
        self.a, self.b = a, b
        n_grid = n_grid or config.ANGULAR_GRID_POINTS
        if b < 0:
            self._build_singular(n_grid)
        else:
            self._build_regular(n_grid)

    def _log_f(self, q: np.ndarray, w: np.ndarray) -> np.ndarray:
        return -self.b * log_zolotarev_A(q, self.a, w)

    def _build_singular(self, n: int) -> None:
        a, b = self.a, self.b
        kappa = 1.0 + b / a
        x = np.linspace(0.0, 1.0, n)
        xi = np.maximum(x, 1e-300)
        w = xi ** (1.0 / kappa)
        q = 1.0 - w
        q = np.clip(q, 1e-15, 1.0)
        w = np.maximum(w, 1e-300)
        log_h = self._log_f(q, w) + (1.0 / kappa - 1.0) * np.log(xi) - np.log(kappa)
        h = np.exp(log_h - log_h[1:].max())
        h[0] = 2 * h[1] - h[2]  # finite limit at q = 1
        cdf_x = np.concatenate([[0.0], np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(x))])
        # x decreases as q increases: survival in q equals cdf in x; CDF in q = 1 - cdf_x/total
        total = cdf_x[-1]
        self._u_of_x = 1.0 - cdf_x / total  # decreasing in x
        self._x = x
        self._kappa = kappa
        self._mode = "x"
        self._finalize_inverse(self._u_of_x[::-1], x[::-1])

    def _build_regular(self, n: int) -> None:
        coarse = np.concatenate([np.geomspace(1e-12, 1e-2, 500), np.linspace(1e-2, 1 - 1e-12, 8000)[1:]])
        lf = self._log_f(coarse, 1.0 - coarse)
        keep = np.where(lf > lf.max() - config.ANGULAR_LOG_CUTOFF)[0]
        lo = coarse[max(keep[0] - 1, 0)]
        hi = coarse[min(keep[-1] + 1, len(coarse) - 1)]
        lo = 0.0 if lo < 2e-12 else lo
        q = np.linspace(lo, hi, n)
        qq = np.clip(q, 1e-15, 1 - 1e-15)
        lh = self._log_f(qq, 1.0 - qq)
        h = np.exp(lh - lh.max())
        if lo == 0.0:
            h[0] = 2 * h[1] - h[2]
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(q))])
        cdf /= cdf[-1]
        self._mode = "q"
        self._finalize_inverse(cdf, q)

    def _finalize_inverse(self, u: np.ndarray, grid: np.ndarray) -> None:
        u, idx = np.unique(u, return_index=True)
        self._inv = PchipInterpolator(u, grid[idx], extrapolate=False)
        self._u_min, self._u_max = u[0], u[-1]

    def sample_log_A(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n values of log A_a(Q_{a,b})."""
        u = np.clip(rng.random(n), self._u_min, self._u_max)
        g = self._inv(u)
        if self._mode == "x":
            w = np.maximum(g, 1e-300) ** (1.0 / self._kappa)
            q = np.clip(1.0 - w, 1e-15, 1.0)
        else:
            q = np.clip(g, 1e-15, 1 - 1e-15)
            w = 1.0 - q
        return log_zolotarev_A(q, self.a, w)


def sample_log_tilted_stable(a: float, b: float, n: int, rng: np.random.Generator,
                             sampler: AngularSampler | None = None) -> np.ndarray:
    """log T_{a,b} = log A_a(Q_{a,b}) - theta log G_{1+theta b} (tilted Kanter, Prop. 2.4).

    For a >= 1 the degenerate case S_1 = T_{1,b} = 1 gives log T = 0.
    """
    if a >= 1.0:
        return np.zeros(n)
    sampler = sampler or AngularSampler(a, b)
    th = theta_of(a)
    g = rng.gamma(shape=1.0 + th * b, scale=1.0, size=n)
    return sampler.sample_log_A(n, rng) - th * np.log(g)


def sample_tilted_stable(a: float, b: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """T_{a,b}, n independent draws (computed in log space)."""
    return np.exp(sample_log_tilted_stable(a, b, n, rng))


def sample_log_scaled_power(a: float, b: float, c: float, sigma: float, n: int, rng: np.random.Generator,
                            sampler: AngularSampler | None = None) -> np.ndarray:
    """log Y for Y = sigma T_{a,b}^{-c}: log sigma - c log A + c theta log G (paper eq. 2.9)."""
    return np.log(sigma) - c * sample_log_tilted_stable(a, b, n, rng, sampler)


def moment_scaled_power(a: float, b: float, c: float, sigma: float, r: float) -> float:
    """E[(sigma T_{a,b}^{-c})^r] = sigma^r H_a(b+cr)/H_a(b) (Prop. 2.3); nan if b + cr <= -a."""
    if b + c * r <= -a:
        return float("nan")
    return float(np.exp(r * np.log(sigma) + log_H(a, b + c * r) - log_H(a, b)))
