"""All experiment parameters (module-level variables)."""
import numpy as np  # noqa: F401

# ---- Shared numerical settings
SEED = 20261209  # master random seed for every Monte Carlo run (not specified in the paper)
ANGULAR_GRID_POINTS = 200_001  # grid points of the angular-density CDF in the tilted Kanter sampler (implementation choice)
ANGULAR_LOG_CUTOFF = 45.0  # angular density region kept: log f > max log f - cutoff (implementation choice)

# ---- Wright-function evaluation
WRIGHT_MP_DPS = 40  # default mpmath working precision for the Wright series (implementation choice)
WRIGHT_MAX_TERMS = 8000  # maximum number of series terms (implementation choice)
WRIGHT_MP_MAX_DPS = 400  # above this precision the saddle-point asymptotic form of M_a is used (implementation choice)
WRIGHT_LOG_CUTOFF = 200.0  # for log M_a(u) below -cutoff the saddle-point form replaces the series (value is negligible; implementation choice)
KANTER_MIXTURE_POINTS = 20_000  # midpoint-rule nodes for the Kanter mixture of the stable density (implementation choice)

# --- GSaS mixture quadrature (Section 5; grids are not specified in the paper) ---
MIXING_GRID_POINTS = 6001  # log-spaced nodes of the fractional-chi mixing density (implementation choice)
MIXING_WIDTH_SD = 12.0  # half-width of the log V window in standard deviations of log V (implementation choice)
FFT_POINTS = 2**14  # FFT size for CF inversion (paper's experiment text: 2^14 points)
PEAK_HALF_WIDTHS = (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)  # quantile half-widths h of the central-density estimator (7.1)

# --- LNN law (Section 6.2) ---
LNN_QUAD_NODES = 200  # Gauss-Hermite nodes for the mixture over W (implementation choice)
LNN_PENALTY_LAMBDA = 1e-2  # weight of the kurtosis penalty in the penalized LNN fit (printed in Figure 7)
LNN_PEAK_SEED_TAU = 0.4  # starting log-standard deviation of the optimizer (implementation choice)

# --- Experiment 7: CTS1 / NTSR1 (Section 6.3) ---
CTS_CF_GRID = 2**17  # FFT grid points for inverse-CDF sampling of S (implementation choice)
CTS_EPS_J = 1e-4  # default jump truncation threshold of the compound-Poisson sampler (paper: not specified)

# --- Experiments 10-11: jump model (Section 7.3) ---
JUMP_HALFLIVES = (5.0, 10.0, 21.0)  # EWM half-lives in trading days of the jump-model features (paper: not specified)
JUMP_MAX_ITER = 50  # maximum alternating iterations of the jump-model fit (not specified in the paper)
JUMP_PENALTY_GRID = (5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 140.0, 200.0)  # candidate switch penalties (paper: not specified)
