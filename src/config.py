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
