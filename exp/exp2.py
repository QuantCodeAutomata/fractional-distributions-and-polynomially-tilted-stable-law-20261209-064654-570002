"""Experiment 2: fractional gamma law N_a(sigma, d, p) (paper Section 3).

Checks: Wright series (numpy vs mpmath, closed forms for a = 0 and 1/2), normalisation of g_a and N_a and the Laplace
transform of S_a, Monte Carlo (Theorem 3.2 sampler) against the density and the moment formula (3.6), inverse parameter map,
removable singularity of the constant C and divergence of the moment at (d+r)/p -> -1, the exact a = 1/2 generalized-gamma
identity, the limits a -> 0 (GG(sigma, d+p, p)) and a -> 1 (point mass at sigma), and the special cases g_a, M_a.

A reference M_a (series for small u, Kanter mixture for large u, cubic spline in log u) is used for tail-sensitive checks because
the default Kanter mixture of src.wright is inaccurate for small u (see the ``exp2_kanter_domain`` table).

Run: ``python -m exp.exp2 [--full]``. Only aggregate tables and static figures are written to results/.
"""
from __future__ import annotations

import argparse
import itertools
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.special import digamma, gammaln, polygamma, rgamma  # noqa: E402

from src import config, fgamma, reporting, stable, wright  # noqa: E402

SERIES_U_SPLINE_SPLIT = 1e-4  # below this u the reference log M_a is a 5-term Taylor series in u, sampled sparsely
_REF_CACHE: dict[float, "WrightRef"] = {}


# ---------------------------------------------------------------- reference M_a
class WrightRef:
    """Reference log M_a(u): Wright series for u <= EXP2_REF_U_SWITCH, Kanter mixture above, cubic spline in log u."""

    def __init__(self, a: float) -> None:
        self.a = a
        self.u_max = self._find_u_max()
        t = np.concatenate([np.linspace(np.log(config.EXP2_REF_U_MIN), np.log(SERIES_U_SPLINE_SPLIT), 60)[:-1],
                            np.linspace(np.log(SERIES_U_SPLINE_SPLIT), np.log(config.EXP2_REF_U_SWITCH), config.EXP2_REF_NODES)])
        u = np.exp(t)
        tiny = u < SERIES_U_SPLINE_SPLIT
        lm = np.empty_like(t)
        lm[tiny] = np.log(sum((-u[tiny]) ** j / math.factorial(j) * rgamma(1.0 - a - a * j) for j in range(5)))
        lm[~tiny] = wright.log_M(a, u[~tiny], "series")
        self.t_min, self.t_max = t[0], t[-1]
        self.log_m0 = -math.lgamma(1.0 - a)
        self._spline = CubicSpline(t, lm)

    def _find_u_max(self) -> float:
        """Smallest u (on a 5% grid) with log M_a(u) below -EXP2_REF_LOG_CUTOFF, capped so that u^{-1/a} does not underflow."""
        cap = 10.0 ** (290.0 * self.a)
        u = 1.0
        while wright.M_asymptotic_log(self.a, u) > -config.EXP2_REF_LOG_CUTOFF and u < cap:
            u *= 1.05
        return min(u, cap)

    def log_M(self, u: np.ndarray | float) -> np.ndarray:
        """log M_a(u): spline for u <= EXP2_REF_U_SWITCH, Kanter mixture above (-inf beyond u_max), M_a(0) below the smallest node."""
        u = np.asarray(u, dtype=float)
        shape, u = u.shape, u.ravel()
        t = np.log(u)
        out = np.where(t < self.t_min, self.log_m0, self._spline(np.clip(t, self.t_min, self.t_max)))
        high = (u > config.EXP2_REF_U_SWITCH) & (u <= self.u_max)
        out = np.where(u > self.u_max, -np.inf, out)
        if high.any():
            out[high] = wright.log_M(self.a, u[high], "kanter")
        return out.reshape(shape)


def get_ref(a: float) -> WrightRef:
    if a not in _REF_CACHE:
        _REF_CACHE[a] = WrightRef(a)
    return _REF_CACHE[a]


def ref_log_density(x: np.ndarray | float, a: float, sigma: float, d: float, p: float) -> np.ndarray:
    """log N_a(x; sigma, d, p) with the reference M_a (eq. 3.3, F_a(u) = a u M_a(u))."""
    y = np.asarray(x, dtype=float) / sigma
    u = y**p
    return fgamma.fg_log_const(a, sigma, d, p) + (d - 1.0) * np.log(y) + np.log(a) + np.log(u) + get_ref(a).log_M(u)


def log_x_moments(a: float, d: float, p: float) -> tuple[float, float]:
    """Mean and standard deviation of log(X/sigma) from the cumulant function of (3.6)."""
    m = (digamma(1 + d / p) - a * digamma(1 + a * d / p)) / p
    v = (polygamma(1, 1 + d / p) - a * a * polygamma(1, 1 + a * d / p)) / p**2
    return float(m), float(np.sqrt(v))


def log_x_range(a: float, sigma: float, d: float, p: float) -> tuple[float, float]:
    """Window of t = log(x/sigma) carrying the mass: where u = e^{pt} lies in the reference range, within 60 sd of the mean."""
    m, sd = log_x_moments(a, d, p)
    ends = sorted([np.log(config.EXP2_REF_U_MIN) / p, np.log(get_ref(a).u_max) / p])
    return max(ends[0], m - 60 * sd), min(ends[1], m + 60 * sd)


def integrate_density(a: float, sigma: float, d: float, p: float, lo: float | None = None, hi: float | None = None) -> float:
    """int N_a(x) dx over t = log(x/sigma) in [lo, hi] (default: the whole mass window), by adaptive quadrature in t."""
    m, sd = log_x_moments(a, d, p)
    w_lo, w_hi = log_x_range(a, sigma, d, p)
    lo, hi = w_lo if lo is None else max(lo, w_lo), w_hi if hi is None else min(hi, w_hi)
    if hi <= lo:
        return 0.0

    def f(t: float) -> float:
        with np.errstate(over="ignore", invalid="ignore"):
            v = float(np.exp(ref_log_density(sigma * np.exp(t), a, sigma, d, p) + np.log(sigma) + t))
        return v if np.isfinite(v) else 0.0

    pts = sorted({t for t in (m - 3 * sd, m - sd, m, m + sd, m + 3 * sd) if lo < t < hi})
    edges = [lo, *pts, hi]
    return float(sum(quad(f, e0, e1, limit=400, epsabs=1e-13, epsrel=1e-12)[0] for e0, e1 in zip(edges[:-1], edges[1:])))


def u_grid(a: float, p: float, sigma: float, n: int | None = None, lib_domain: bool = True) -> np.ndarray:
    """x = sigma u^{1/p} on a geometric u grid inside [EXP2_U_RANGE] and (if lib_domain) the region where Kanter is reliable."""
    lo = max(config.EXP2_U_RANGE[0], kanter_u_min(a) if lib_domain else 0.0)
    hi = min(config.EXP2_U_RANGE[1], get_ref(a).u_max)
    return sigma * np.geomspace(lo, hi, n or config.EXP2_GRID_POINTS) ** (1.0 / p)


_KANTER_U_MIN: dict[float, float] = {}


def kanter_u_min(a: float) -> float:
    """Smallest u of a geometric grid above which log M_a(Kanter) agrees with the reference within 1e-6 (diagnostic scan)."""
    if a not in _KANTER_U_MIN:
        ref = get_ref(a)
        u = np.geomspace(1e-4, min(ref.u_max, 30.0), 120)
        lm = ref.log_M(u)
        err = np.where(lm > lm.max() - 25.0, np.abs(wright.log_M(a, u, "kanter") - lm), 0.0)
        bad = np.where(~(err < 1e-6))[0]
        _KANTER_U_MIN[a] = float(u[bad.max() + 1]) if len(bad) else float(u[0])
    return _KANTER_U_MIN[a]


# ---------------------------------------------------------------- 1. Wright function
def check_wright(rows: list[dict], a_grid: tuple[float, ...] | None = None) -> pd.DataFrame:
    """numpy vs mpmath series W_{-a,1-a}(-u); closed forms M_0 = e^{-u}, M_{1/2} = pi^{-1/2} exp(-u^2/4); Kanter-vs-series table."""
    rtol = config.EXP2_WRIGHT_RTOL
    n_unreliable = 0
    for a, u in itertools.product(config.EXP2_WRIGHT_A_VALUES, config.EXP2_WRIGHT_U_VALUES):
        val, err = wright.wright_series_np(-a, 1 - a, -u, config.EXP2_WRIGHT_NP_TERMS)
        if err > config.EXP2_WRIGHT_MAX_EST_ERR:  # catastrophic cancellation in float arithmetic: the library itself flags it
            n_unreliable += 1
            continue
        ref = float(wright.wright_series_mp(-a, 1 - a, -u, dps=60))
        reporting.add_check(rows, "wright_np_vs_mp", f"a={a} u={u} (est. err {err:.1e})", val, ref, rtol * abs(ref) + 1e3 * err)
    reporting.add_check(rows, "wright_np_unreliable_flagged", f"{n_unreliable} (a, u) pairs skipped: estimated float error > {config.EXP2_WRIGHT_MAX_EST_ERR:g}",
                        float(n_unreliable), float(n_unreliable), 0.0)
    for u in config.EXP2_WRIGHT_U_VALUES:
        for name, val in (("mp", float(wright.wright_series_mp(0.0, 1.0, -u, dps=40))), ("np", wright.wright_series_np(0.0, 1.0, -u, config.EXP2_WRIGHT_NP_TERMS)[0])):
            reporting.add_check(rows, "M0_closed_form", f"{name} u={u}", val, math.exp(-u), rtol * math.exp(-u))
        exact = math.exp(-u * u / 4) / math.sqrt(math.pi)
        for name, val in (("mp", float(wright.wright_series_mp(-0.5, 0.5, -u, dps=40))), ("np", wright.wright_series_np(-0.5, 0.5, -u, config.EXP2_WRIGHT_NP_TERMS)[0]),
                          ("kanter", float(wright.M(0.5, u))), ("series", float(wright.M(0.5, u, "series")))):
            tol = {"kanter": 1e-6 * exact, "np": rtol * exact + 1e-11}.get(name, rtol * exact)  # float series loses digits to cancellation
            reporting.add_check(rows, "Mhalf_closed_form", f"{name} u={u}", val, exact, tol)
    out = []
    for a in a_grid or config.EXP2_A_GRID:
        ref = get_ref(a)
        u = np.geomspace(1e-3, min(ref.u_max, 30.0), 60)
        err = np.abs(wright.log_M(a, u, "kanter") - ref.log_M(u))
        err = np.where(ref.log_M(u) > ref.log_M(u).max() - 25.0, err, 0.0)
        out.append(dict(a=a, kanter_u_min_reliable=kanter_u_min(a), max_log_err_u_ge_1e_2=float(err[u >= 1e-2].max()),
                        max_log_err_u_ge_u_min=float(err[u >= kanter_u_min(a)].max()), u_max_reference=ref.u_max))
        reporting.add_check(rows, "kanter_vs_series_log_M", f"a={a}: max |log M kanter - reference| for u in [u_min_reliable, u_max]",
                            out[-1]["max_log_err_u_ge_u_min"], 0.0, 1e-5)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 2. g_a normalisation and Laplace transform
def check_stable(rows: list[dict], a_grid: tuple[float, ...] | None = None) -> None:
    """int g_a = int M_a(u) du = 1, E exp(-t S_a) = exp(-t^a), closed form g_{1/2}(s) = s^{-3/2} exp(-1/(4s)) / (2 sqrt(pi))."""
    for a in a_grid or config.EXP2_LAPLACE_A:
        ref = get_ref(a)
        edges = sorted({0.0, 1.0, ref.u_max, *np.linspace(0.0, ref.u_max, 9)[1:-1]})
        pts = [e for e in (0.6, 0.9, 1.0, 1.1) if e < ref.u_max]
        edges = sorted(set(edges) | set(pts))

        def integral(weight) -> float:
            def f(u: float) -> float:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    v = float(np.exp(ref.log_M(u)) * weight(u))
                return v if np.isfinite(v) else 0.0
            return sum(quad(f, e0, e1, limit=400, epsabs=1e-13, epsrel=1e-12)[0] for e0, e1 in zip(edges[:-1], edges[1:]))

        reporting.add_check(rows, "stable_normalisation", f"a={a}: int g_a = int M_a du", integral(lambda u: 1.0), 1.0, config.EXP2_NORM_TOL)
        for t in config.EXP2_LAPLACE_T:
            reporting.add_check(rows, "stable_laplace", f"a={a} t={t}", integral(lambda u, t=t: math.exp(-t * u ** (-1.0 / a))),
                                math.exp(-t**a), config.EXP2_LAPLACE_TOL)
    s = np.geomspace(0.02, 50.0, 80)
    exact = np.exp(-1.0 / (4 * s)) / (2 * np.sqrt(np.pi) * s**1.5)
    reporting.add_check(rows, "stable_half_closed_form", "max rel. error of wright.stable_density(0.5, s), s in [0.02, 50]",
                        float(np.max(np.abs(wright.stable_density(0.5, s) / exact - 1.0))), 0.0, 1e-6)


# ---------------------------------------------------------------- 3. normalisation of N_a
def fg_grid(a_grid: tuple[float, ...] | None = None) -> list[tuple[float, float, float, float]]:
    """All (a, sigma, d, p) of the grid with d = p (d/p)."""
    return [(a, s, p * r, p) for a, s, p, r in itertools.product(a_grid or config.EXP2_A_GRID, config.EXP2_SIGMA_GRID, config.EXP2_P_GRID,
                                                                  config.EXP2_DP_GRID)]


def check_normalisation(rows: list[dict], a_grid: tuple[float, ...] | None = None) -> pd.DataFrame:
    """int N_a(x; sigma, d, p) dx = 1 over the grid (reference density); one summary row per (a, p) plus a detail table."""
    detail = [dict(a=a, sigma=s, d=d, p=p, integral=integrate_density(a, s, d, p)) for a, s, d, p in fg_grid(a_grid)]
    df = pd.DataFrame(detail)
    df["abs_dev"] = (df.integral - 1.0).abs()
    for (a, p), g in df.groupby(["a", "p"]):
        reporting.add_check(rows, "normalisation_max_dev", f"a={a} p={p} ({len(g)} settings)", g.abs_dev.max(), 0.0, config.EXP2_NORM_TOL)
    return df


# ---------------------------------------------------------------- 5. inverse map and law equality
def check_inverse_map(rows: list[dict], a_grid: tuple[float, ...] | None = None) -> None:
    """(a, sigma, d, p) -> (sigma, b, c) -> (sigma, d, p) round trip and equality of the laws of sigma T^{-c} and N_a."""
    err_fg, err_tilt, err_law, n_law = 0.0, 0.0, 0.0, 0
    for a, s, d, p in fg_grid(a_grid):
        s2, d2, p2 = fgamma.tilted_to_fg(a, s, *fgamma.fg_to_tilted(a, s, d, p)[1:])
        err_fg = max(err_fg, abs(s2 - s), abs(d2 - d), abs(p2 - p))
    for a, s, b, c in itertools.product(a_grid or config.EXP2_A_GRID, config.EXP2_SIGMA_GRID, (-0.4, 0.0, 1.0, 3.0), (0.5, 1.0, 2.0, -1.0)):
        b = b * a if b < 0 else b
        s2, d, p = fgamma.tilted_to_fg(a, s, b, c)
        _, b2, c2 = fgamma.fg_to_tilted(a, s2, d, p)
        err_tilt = max(err_tilt, abs(b2 - b), abs(c2 - c))
        x = u_grid(a, p, s, 40)
        t = (x / s) ** (-1.0 / c)
        f_y = wright.tilted_density(a, b, t) * t / (abs(c) * x)
        err_law = max(err_law, float(np.max(np.abs(f_y / fgamma.fg_density(x, a, s, d, p) - 1.0))))
        n_law += 1
    tol = config.EXP2_INV_TOL
    reporting.add_check(rows, "inverse_map_round_trip_fg", f"max |difference| over {len(fg_grid(a_grid))} settings", err_fg, 0.0, tol)
    reporting.add_check(rows, "inverse_map_round_trip_tilted", "max |difference| in (b, c)", err_tilt, 0.0, tol)
    reporting.add_check(rows, "inverse_map_same_law", f"max rel. density difference of sigma T^-c and N_a over {n_law} (b,c) settings",
                        err_law, 0.0, 1e-8)


# ---------------------------------------------------------------- 6. removable singularity
def check_singularity(rows: list[dict]) -> None:
    """Two forms of C agree (incl. d = 0), and E[X^r] blows up like 1/eps as eps = (d+r)/p + 1 -> 0+."""
    worst_form, worst_d0, worst_lim = 0.0, 0.0, 0.0
    increasing = True
    for a, s, d, p in fg_grid():
        c1 = math.exp(fgamma.fg_log_const(a, s, d, p))
        if d != 0.0:
            c2 = abs(p) / s * float(np.exp(gammaln(a * d / p) - gammaln(d / p)) * np.sign(math.gamma(a * d / p)) * np.sign(math.gamma(d / p)))
            worst_form = max(worst_form, abs(c1 / c2 - 1.0))
        else:
            worst_d0 = max(worst_d0, abs(c1 / (abs(p) / (a * s)) - 1.0))
        vals = []
        for eps in config.EXP2_SING_EPS:
            r = p * (eps - 1.0) - d
            vals.append(fgamma.fg_moment(r, a, s, d, p) / s**r * eps)
        limit = math.gamma(1 + a * d / p) / (math.gamma(1 - a) * math.gamma(1 + d / p))
        worst_lim = max(worst_lim, abs(vals[-1] / limit - 1.0))
        raw = [fgamma.fg_moment(p * (e - 1.0) - d, a, 1.0, d, p) for e in config.EXP2_SING_EPS]
        increasing &= all(x < y for x, y in zip(raw[:-1], raw[1:]))
        r_out = p * (-1.0) - d
        increasing &= math.isnan(fgamma.fg_moment(r_out, a, s, d, p))
    reporting.add_check(rows, "singularity_C_two_forms", "max rel. difference, d != 0", worst_form, 0.0, 1e-10)
    reporting.add_check(rows, "singularity_C_at_d0", "max rel. difference of C(d=0) and |p|/(a sigma)", worst_d0, 0.0, 1e-12)
    reporting.add_check(rows, "singularity_moment_limit", "max rel. error of eps*E[X^r]/sigma^r vs Gamma(1+ad/p)/(Gamma(1-a)Gamma(1+d/p)) at smallest eps",
                        worst_lim, 0.0, config.EXP2_SING_RTOL)
    reporting.add_check(rows, "singularity_moment_diverges", "E[X^r] increases as eps decreases and is nan at (d+r)/p = -1", float(increasing), 1.0, 0.0)


# ---------------------------------------------------------------- 7. a = 1/2
def check_half(rows: list[dict]) -> None:
    """N_{1/2}(sigma,d,p) = GG(2^{1/p} sigma, d+p, 2p) pointwise, differs from GG(sigma,d,p); GG vs scipy gengamma."""
    err, diff_min, err_sp = 0.0, np.inf, 0.0
    for s, p, r in itertools.product(config.EXP2_SIGMA_GRID, config.EXP2_P_GRID, config.EXP2_DP_GRID):
        d = p * r
        x = u_grid(0.5, p, s)
        n_half = fgamma.fg_density(x, 0.5, s, d, p)
        gg = fgamma.gg_density(x, 2.0 ** (1.0 / p) * s, d + p, 2 * p)
        err = max(err, float(np.max(np.abs(n_half / gg - 1.0))))
        if r > 0:
            diff = float(np.max(np.abs(n_half - fgamma.gg_density(x, s, d, p))))
            diff_min = min(diff_min, diff)
            err_sp = max(err_sp, float(np.max(np.abs(fgamma.gg_density(x, s, d, p) / stats.gengamma(a=r, c=p, scale=s).pdf(x) - 1.0))))
    reporting.add_check(rows, "half_GG_identity", "max rel. error N_1/2(sigma,d,p) vs GG(2^{1/p} sigma, d+p, 2p)", err, 0.0, config.EXP2_GG_RTOL)
    reporting.add_check(rows, "half_shifts_essential", "min over settings (d/p>0) of max |N_1/2(sigma,d,p) - GG(sigma,d,p)|", diff_min,
                        config.EXP2_GG_ESSENTIAL_MIN, np.inf if diff_min > config.EXP2_GG_ESSENTIAL_MIN else 0.0)
    reporting.add_check(rows, "gg_density_vs_scipy", "max rel. error vs scipy.stats.gengamma", err_sp, 0.0, 1e-10)


# ---------------------------------------------------------------- 9. special cases
def check_special_cases(rows: list[dict], a_grid: tuple[float, ...] | None = None) -> None:
    """g_a(s) = N_a(s; 1, 0, -a) and M_a(u) = N_a(u; 1, 0, 1)."""
    e_g, e_m = 0.0, 0.0
    for a in a_grid or config.EXP2_A_GRID:
        u_lo = max(kanter_u_min(a), 0.02)
        u = np.geomspace(u_lo, min(5.0, get_ref(a).u_max), 80)
        s = u ** (-1.0 / a)
        e_g = max(e_g, float(np.max(np.abs(fgamma.fg_density(s, a, 1.0, 0.0, -a) / wright.stable_density(a, s) - 1.0))))
        e_m = max(e_m, float(np.max(np.abs(fgamma.fg_density(u, a, 1.0, 0.0, 1.0) / wright.M(a, u) - 1.0))))
    reporting.add_check(rows, "special_g_equals_N", "max rel. error g_a(s) vs N_a(s; 1, 0, -a)", e_g, 0.0, 1e-10)
    reporting.add_check(rows, "special_M_equals_N", "max rel. error M_a(u) vs N_a(u; 1, 0, 1)", e_m, 0.0, 1e-10)


# ---------------------------------------------------------------- 4. Monte Carlo against density and moments
def bin_probabilities(a: float, sigma: float, d: float, p: float, edges: np.ndarray) -> np.ndarray:
    """Probabilities of (0, e_0), [e_i, e_{i+1}) and [e_K, inf) under N_a (reference density, Gauss-Legendre in log x; tails by quadrature)."""
    x, w = np.polynomial.legendre.leggauss(config.EXP2_DENSITY_GL_NODES)
    te = np.log(edges / sigma)
    t = 0.5 * (te[1:] + te[:-1])[:, None] + 0.5 * (te[1:] - te[:-1])[:, None] * x[None, :]
    dens = np.exp(ref_log_density(sigma * np.exp(t.ravel()), a, sigma, d, p) + np.log(sigma) + t.ravel()).reshape(t.shape)
    mid = 0.5 * (te[1:] - te[:-1]) * (w[None, :] * dens).sum(axis=1)
    return np.concatenate([[integrate_density(a, sigma, d, p, hi=te[0])], mid, [integrate_density(a, sigma, d, p, lo=te[-1])]])


def mc_setting(a: float, sigma: float, d: float, p: float, n: int, rng: np.random.Generator) -> tuple[dict, list[dict]]:
    """Sample N_a with fg_sample (chunks); return the histogram statistics and one dict per tested moment order."""
    b = a * d / p
    sampler = stable.AngularSampler(a, b)
    lo, hi = config.EXP2_DENSITY_QUANTILE_RANGE
    edges = np.quantile(fgamma.fg_sample(20_000, a, sigma, d, p, rng, sampler), np.linspace(lo, hi, config.EXP2_DENSITY_N_BINS + 1))
    exp_p = bin_probabilities(a, sigma, d, p, edges)
    orders = [r for r in config.EXP2_R_GRID if not math.isnan(fgamma.fg_moment(r, a, sigma, d, p)) and not math.isnan(fgamma.fg_moment(2 * r, a, sigma, d, p))]
    s1, s2, counts, done = np.zeros(len(orders)), np.zeros(len(orders)), np.zeros(len(exp_p)), 0
    while done < n:
        m = min(config.EXP2_MC_CHUNK, n - done)
        x = fgamma.fg_sample(m, a, sigma, d, p, rng, sampler)
        counts += np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(exp_p))
        for i, r in enumerate(orders):
            y = x**r
            s1[i] += y.sum()
            s2[i] += (y * y).sum()
        done += m
    chi2 = float((((counts - n * exp_p) ** 2) / (n * exp_p)).sum())
    df = len(exp_p) - 1
    hist = dict(chi2=chi2, df=df, z_chi2=(chi2 - df) / math.sqrt(2 * df), max_bin_dev=float(np.abs(counts / n - exp_p).max()),
                prob_sum=float(exp_p.sum()))
    moments = []
    for i, r in enumerate(orders):
        mean = s1[i] / n
        ref = fgamma.fg_moment(r, a, sigma, d, p)
        rel_var = fgamma.fg_moment(2 * r, a, sigma, d, p) / ref**2 - 1.0
        status = "skipped_low_power" if math.sqrt(rel_var / n) > config.EXP2_MAX_REL_SE else "tested"
        se = math.sqrt(max(s2[i] / n - mean**2, 0.0) / n)
        moments.append(dict(r=r, mean=mean, formula=ref, status=status, z=(mean - ref) / se if status == "tested" else np.nan))
    return hist, moments


def check_monte_carlo(rows: list[dict], rng: np.random.Generator, n: int, grid=None) -> pd.DataFrame:
    """Histogram chi-square against the density and moment z-scores for every grid setting (sigma cycles through the grid)."""
    detail = []
    for k, (a, p, ratio) in enumerate(grid or itertools.product(config.EXP2_A_GRID, config.EXP2_P_GRID, config.EXP2_DP_GRID)):
        sigma, d = config.EXP2_SIGMA_GRID[k % len(config.EXP2_SIGMA_GRID)], p * ratio
        hist, moments = mc_setting(a, sigma, d, p, n, rng)
        detail.append(dict(a=a, sigma=sigma, d=d, p=p, kind="histogram", **hist))
        detail.extend(dict(a=a, sigma=sigma, d=d, p=p, kind="moment", **m) for m in moments)
    df = pd.DataFrame(detail)
    hist, mom = df[df.kind == "histogram"], df[(df.kind == "moment") & (df.status == "tested")]
    for (a, p), g in hist.groupby(["a", "p"]):
        zm = mom[(mom.a == a) & (mom.p == p)].z.abs()
        reporting.add_check(rows, "mc_histogram_chi2_max_z", f"a={a} p={p} ({len(g)} settings)", g.z_chi2.max(), 0.0, config.EXP2_CHI2_Z_TOL,
                            stat=g.z_chi2.max(), use_stat=True)
        if len(zm):
            reporting.add_check(rows, "mc_moments_max_abs_z", f"a={a} p={p} ({len(zm)} tests)", zm.max(), 0.0, config.EXP2_Z_TOL,
                                stat=zm.max(), use_stat=True)
    reporting.add_check(rows, "mc_moments_fraction_abs_z_lt_3", f"{len(mom)} tests ({(df.status == 'skipped_low_power').sum()} skipped for low power)",
                        float((mom.z.abs() < config.EXP2_Z_REPORT).mean()), 1.0, config.EXP2_FRACTION_TOL)
    reporting.add_check(rows, "mc_bin_probabilities_sum", "max |sum of bin probabilities - 1|", float((hist.prob_sum - 1.0).abs().max()), 0.0, 1e-6)
    return df


# ---------------------------------------------------------------- 8. limits
def check_limit_zero(rows: list[dict]) -> pd.DataFrame:
    """a -> 0: N_a(sigma,d,p) -> GG(sigma, d+p, p) in density (max abs) and moments (max rel); errors must shrink with a."""
    out = []
    for sigma, d, p in config.EXP2_LIMIT_SETTINGS:
        x = sigma * np.geomspace(0.02, 15.0, 200) ** (1.0 / p)
        for a in config.EXP2_LIMIT_A:
            dens = np.exp(ref_log_density(x, a, sigma, d, p))
            gg = fgamma.gg_density(x, sigma, d + p, p)
            rel = [abs(fgamma.fg_moment(r, a, sigma, d, p) / (sigma**r * math.exp(gammaln(1 + (d + r) / p) - gammaln(1 + d / p))) - 1.0)
                   for r in config.EXP2_LIMIT_R if (d + r) / p > -1]
            out.append(dict(sigma=sigma, d=d, p=p, a=a, density_max_abs=float(np.abs(dens - gg).max()), moment_max_rel=max(rel)))
    df = pd.DataFrame(out)
    for (sigma, d, p), g in df.groupby(["sigma", "d", "p"], sort=False):
        for col in ("density_max_abs", "moment_max_rel"):
            v = g[col].to_numpy()  # ordered by decreasing a
            reporting.add_check(rows, f"limit_a0_{col}_monotone", f"sigma={sigma} d={d} p={p}: " + " > ".join(f"{e:.2e}" for e in v),
                                float(np.all(np.diff(v) < 0)), 1.0, 0.0)
        reporting.add_check(rows, "limit_a0_smallest_a", f"sigma={sigma} d={d} p={p}: max rel moment error at a={g.a.min()}",
                            g.moment_max_rel.iloc[-1], 0.0, 5.0 * g.a.min())
    return df


def check_limit_one(rows: list[dict], rng: np.random.Generator, n: int) -> pd.DataFrame:
    """a -> 1: mean -> sigma and variance -> 0 (exact formulas) and a Monte Carlo check at a = 0.99."""
    sigma, d, p = config.EXP2_LIMIT_ONE_SETTING
    out = []
    for a in config.EXP2_LIMIT_ONE_A:
        m1, m2 = fgamma.fg_moment(1.0, a, sigma, d, p), fgamma.fg_moment(2.0, a, sigma, d, p)
        out.append(dict(a=a, mean=m1, abs_dev_from_sigma=abs(m1 - sigma), variance=m2 - m1 * m1, variance_over_one_minus_a=(m2 - m1 * m1) / (1 - a)))
    df = pd.DataFrame(out)
    reporting.add_check(rows, "limit_a1_mean_to_sigma", f"|mean - sigma| at a = {config.EXP2_LIMIT_ONE_A}: " + ", ".join(f"{v:.2e}" for v in df.abs_dev_from_sigma),
                        float(np.all(np.diff(df.abs_dev_from_sigma) < 0)), 1.0, 0.0)
    reporting.add_check(rows, "limit_a1_variance_to_zero", "variance decreases with a and is positive: " + ", ".join(f"{v:.2e}" for v in df.variance),
                        float(np.all(np.diff(df.variance) < 0) and np.all(df.variance > 0)), 1.0, 0.0)
    reporting.add_check(rows, "limit_a1_variance_scaling", f"variance/(1-a) at a=0.9 and 0.999 within a factor 2 ({df.variance_over_one_minus_a.iloc[0]:.3g}, {df.variance_over_one_minus_a.iloc[-1]:.3g})",
                        float(df.variance_over_one_minus_a.iloc[0] / df.variance_over_one_minus_a.iloc[-1] < 2.0), 1.0, 0.0)
    a = config.EXP2_LIMIT_ONE_MC_A
    sampler = stable.AngularSampler(a, a * d / p)
    s1, s2, done = 0.0, 0.0, 0
    while done < n:
        m = min(config.EXP2_MC_CHUNK, n - done)
        x = fgamma.fg_sample(m, a, sigma, d, p, rng, sampler)
        s1, s2, done = s1 + x.sum(), s2 + (x * x).sum(), done + m
    mean, m2 = s1 / n, s2 / n
    se_mean = math.sqrt((m2 - mean**2) / n)
    for name, val, ref, se in (("mean", mean, fgamma.fg_moment(1.0, a, sigma, d, p), se_mean),
                               ("second moment", m2, fgamma.fg_moment(2.0, a, sigma, d, p), 2.0 * sigma * se_mean)):
        reporting.add_check(rows, "limit_a1_mc", f"a={a}: MC {name} vs formula (se {se:.1e})", val, ref, config.EXP2_Z_TOL, stat=(val - ref) / se, use_stat=True)
    reporting.add_check(rows, "limit_a1_mc_variance", f"a={a}: MC variance vs exact (relative)", (m2 - mean**2) / df.variance.iloc[1] - 1.0, 0.0, 0.05)
    return df


# ---------------------------------------------------------------- figures
def figure_density(rng: np.random.Generator) -> None:
    """MC histogram (density per unit log x) against x N_a(x) for the settings of EXP2_FIG_SETTINGS."""
    fig, axes = plt.subplots(1, len(config.EXP2_FIG_SETTINGS), figsize=(5 * len(config.EXP2_FIG_SETTINGS), 4))
    for ax, (a, sigma, d, p) in zip(axes, config.EXP2_FIG_SETTINGS):
        x = fgamma.fg_sample(config.EXP2_FIG_MC_N, a, sigma, d, p, rng)
        edges = np.quantile(x, np.linspace(0.005, 0.995, 61))
        counts = np.histogram(x, bins=edges)[0]
        ax.stairs(counts / len(x) / np.diff(np.log(edges)), edges, fill=True, alpha=0.5, label="MC histogram")
        grid = np.geomspace(edges[0], edges[-1], 300)
        ax.plot(grid, grid * np.exp(ref_log_density(grid, a, sigma, d, p)), "r", label=r"$x\,N_a(x)$")
        ax.set(xscale="log", xlabel="x (log scale)", ylabel="density in log x", title=f"a={a}, sigma={sigma:g}, d={d:g}, p={p:g}")
        ax.minorticks_off()
        ax.legend()
    fig.tight_layout()
    reporting.save_figure(fig, "exp2_density")


def figure_limits(limit0: pd.DataFrame) -> None:
    """Left: N_a for decreasing a against the GG limit; right: errors of the a -> 0 limit versus a."""
    sigma, d, p = config.EXP2_LIMIT_SETTINGS[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    x = np.linspace(0.02, 8.0, 300)
    for a in (0.5, 0.1, *config.EXP2_LIMIT_A[:1], config.EXP2_LIMIT_A[-1]):
        ax1.plot(x, np.exp(ref_log_density(x, a, sigma, d, p)), label=f"a={a}")
    ax1.plot(x, fgamma.gg_density(x, sigma, d + p, p), "k--", label="GG(sigma, d+p, p)")
    ax1.set(xlabel="x", ylabel="density", title=f"sigma={sigma:g}, d={d:g}, p={p:g}")
    ax1.legend()
    for (s, dd, pp), g in limit0.groupby(["sigma", "d", "p"], sort=False):
        ax2.loglog(g.a, g.density_max_abs, "o-", label=f"density (sigma={s:g}, d={dd:g}, p={pp:g})")
        ax2.loglog(g.a, g.moment_max_rel, "s--", label=f"moments (sigma={s:g}, d={dd:g}, p={pp:g})")
    ax2.set(xlabel="a", ylabel="max error", title="a -> 0 limit")
    ax2.legend(fontsize=6)
    fig.tight_layout()
    reporting.save_figure(fig, "exp2_limits")


# ---------------------------------------------------------------- driver
def run(full: bool = False) -> pd.DataFrame:
    """Run every check of the experiment; saves results/exp2_checks.csv and returns the check table."""
    rows: list[dict] = []
    seeds = itertools.count()

    def new_rng() -> np.random.Generator:
        return np.random.default_rng(config.SEED + config.EXP2_SEED_OFFSET + next(seeds))

    reporting.save_table(check_wright(rows), "exp2_kanter_domain")
    check_stable(rows)
    reporting.save_table(check_normalisation(rows), "exp2_normalisation")
    reporting.save_table(check_monte_carlo(rows, new_rng(), config.EXP2_MC_N_PAPER if full else config.EXP2_MC_N_RUN), "exp2_monte_carlo")
    check_inverse_map(rows)
    check_singularity(rows)
    check_half(rows)
    limit0 = check_limit_zero(rows)
    reporting.save_table(limit0, "exp2_limit_zero")
    reporting.save_table(check_limit_one(rows, new_rng(), config.EXP2_LIMIT_ONE_MC_N_PAPER if full else config.EXP2_LIMIT_ONE_MC_N_RUN), "exp2_limit_one")
    check_special_cases(rows)
    figure_density(new_rng())
    figure_limits(limit0)
    return reporting.save_checks(rows, "exp2_checks")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper-scale sample sizes")
    df = run(parser.parse_args().full)
    print(df.groupby("check").passed.agg(["sum", "count"]))
    print(df[~df.passed].to_string())


if __name__ == "__main__":
    main()
