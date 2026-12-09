# Results: Fractional distributions and polynomially tilted stable law

Paper: Stephen H. Lihn, *Fractional distributions and polynomially tilted stable law*, arXiv:2612.12082 (q-fin.ST), 7 Dec 2026.

All numbers below come from the files written by the final run into `results/` (`exp<N>_checks.csv` holds every individual check with
its value, reference, tolerance and pass flag; the other tables and `.png` figures are named in each section).
Experiments 1-7 were run with `--full` (paper Monte Carlo sizes); experiments 8-11 have a single configuration.

Verdict rule: *reproduced* = within 10 % of the paper's value with the same sign (or an identity holding within Monte Carlo/quadrature
tolerance); *not reproduced* = difference above 50 %, opposite sign or a qualitative claim failing; otherwise *partially reproduced*.
The paper's Sections 2-6 state identities rather than numbers, so for experiments 1-8 a verdict refers to the identity holding
within the stated tolerance (Monte Carlo checks: |z| < 4.5 over many cells; the fraction of |z| < 3 is also tested).

## Summary

| Exp | Title (short) | Checks passed | Verdict |
|---|---|---|---|
| 1 | Tilted stable law, Kanter sampler, CRP | 186 / 186 | reproduced |
| 2 | Fractional gamma | 220 / 220 | reproduced |
| 3 | Fractional chi | 452 / 452 | reproduced |
| 4 | GSaS law | 890 / 890 | reproduced |
| 5 | Fractional F | 890 / 890 | reproduced |
| 6 | Centered log fractional chi, LNN limit | 733 / 733 | reproduced |
| 7 | CTS1 and NTSR1 | 1533 / 1533 | reproduced |
| 8 | Coordinates, diagram, attainable region | 385 / 385 | reproduced |
| 9 | GLD, TLT, BTC, DXY fits | 30 / 33 | reproduced for GLD, TLT, DXY and BTC (Yahoo series); not reproduced for BTC (Dataloader/Massive series) |
| 10 | SPX bull/bear regimes | 21 / 37 | partially reproduced (partition not matched) |
| 11 | LNN fits, bear state | 13 / 16 | partially reproduced |

## Experiment 1: Polynomially tilted positive stable variables (Sections 2.1-2.4)

Grids as in the paper: a in {0.25, 0.5, 0.75}, b in {-0.4a, 0, 1, 3}, Monte Carlo size 2e6 per setting (`exp1_moments.csv`, `exp1_checks.csv`).
- Stable Mellin identity and Laplace transform E[exp(-t S_a)] = exp(-t^a): all 21 cells pass.
- Normalizer I_{a,b} = Gamma(1+b)Gamma(1+theta b)/Gamma(1+b/a) against 1/integral of A_a^{-b}: all 12 cells pass (tolerance 1e-9).
- Scaled-power moments sigma^r H_a(b+cr)/H_a(b): largest |z| = 2.63 over 48 cells; the divergence indicator is correct in all 48 cells (moments with b + cr <= -a flagged as non-finite).
- Biasing (tilts add), tilted density against Monte Carlo histogram (Wright form; `exp1_density.png`): all checks pass.
- Chinese restaurant process (`exp1_crp.csv`, `exp1_crp_qq.png`), n in {1e3, 1e4, 1e5}, 2000 replications: the exact mean ratio E[K_n]/n^a / E[T^{-a}] moves from
  0.972 to 0.997 (a=0.5, b=1), 0.99991 to 1.0 (a=0.25, b=0), 0.990 to 0.9996 (a=0.75, b=3), 1.016 to 1.002 (a=0.5, b=-0.2); the Wasserstein-1 distance between K_n/n^a
  and T^{-a} decreases with n in every setting. Verdict: reproduced.

## Experiment 2: Fractional gamma distribution (Section 3)

All 220 checks pass (`exp2_checks.csv`, `exp2_normalisation.csv`, `exp2_monte_carlo.csv`, `exp2_limit_zero.csv`, `exp2_limit_one.csv`, `exp2_density.png`, `exp2_limits.png`):
Wright series (numpy against mpmath), M_0 and M_{1/2} closed forms, normalization of the density (3.3) over the grid (including p < 0), Monte Carlo
histograms and moments of sigma T_{a,ad/p}^{-a/p} (largest moment |z| = 3.18, below the 4.5 tolerance), the inverse parameter map,
removable-singularity forms of C, the a = 1/2 generalized-gamma identity (3.9) and the essential parameter shifts, the limit a -> 0 (relative moment error at a = 0.005
at most 0.56 %) and a -> 1 (mean -> sigma, variance -> 0). Verdict: reproduced.

## Experiment 3: Fractional chi distribution (Section 4)

All 452 checks pass (`exp3_checks.csv`, `exp3_moments.csv`, `exp3_gaussian_limits.png`, `exp3_reflection_qq.png`): both forms of the moment function agree and m(0) = 1; Monte Carlo moments on both branches
(largest |z| over the file = 3.24, below the 4.5 tolerance); divergence flagged outside z + zeta q > -alpha; alpha = 1 chi case (KS) and inverse chi case, closed form T_{1/2,b} = 1/(4 G_{b+1/2}) against the general sampler;
reflection of Proposition 4.2 (QQ, moment and density identities pass); Gaussian limits at r up to 300 (means approach the limits and the standard deviation shrinks with r); fourth moments finite iff k > 5 - alpha on the ordinary branch and always on the characteristic branch. Verdict: reproduced.

## Experiment 4: GSaS law (Section 5)

All 890 checks pass (`exp4_checks.csv`, `exp4_tails.csv`, `exp4_special_cases.png`, `exp4_tails.png`): density normalization and CF by quadrature with FFT inversion; symmetric alpha-stable special case
(CF exp(-|t|^alpha); the scipy `levy_stable` convention was verified first), exponential-power case at k = -1 against `gennorm`, Student t at alpha = 1; the absolute-moment formula (5.5) and its existence threshold;
shape statistics (5.9) and affine invariance of SPD; duality of Proposition 5.2; tail exponent k + alpha (fitted slopes against the theoretical value are in `exp4_tails.csv`); Gaussian limits for r up to 100 (KS distances in the checks file) and alpha -> 2. Verdict: reproduced.

## Experiment 5: Fractional F distribution (Section 5)

All 890 checks pass (`exp5_checks.csv`, `exp5_qq.png`): the two sampling paths agree (KS and QQ), density (5.13) normalizes, moments (5.14) match with correct domain behavior at both boundaries,
the alpha = 1 ordinary branch equals the Fisher-Snedecor law (`scipy.stats.f`) exactly, and X^2 equals F_{alpha,1,k} in law with E[X^2] = m(-2). Verdict: reproduced.

## Experiment 6: Centered logarithm of fractional chi (Section 6.1-6.2)

All 733 checks pass (`exp6_checks.csv`, `exp6_limit.csv`, `exp6_lnn_qq.png`): CGF and log-cumulants by numerical differentiation; the Lévy representation with kernel e^{-zr} B_eps(r)/r agrees with the analytic CGF
(the kernel with e^{-zeta r} as printed in (6.8)-(6.9) does not, so the e^{-zr} form was used); cumulants n = 2..6 from the Lévy integral and polygamma form; kernel bound (6.10) and variance bound; along the exact
path delta = tau^2 z the variance converges to tau^2 (see `exp6_limit.csv`), skewness and excess kurtosis shrink, E[(V')^q] -> exp(q^2 tau^2/2), the rescaled GSaS approaches the LNN law;
alpha |k| tau^2 -> 1 along the path (`exp6_limit.csv`); for the printed SPX-bear fit alpha k = 0.001286 x 3021.82 = 3.886 against 1/0.2574 = 3.885. Verdict: reproduced.

## Experiment 7: CTS1 approximation and NTSR1 (Section 6.3)

All 1533 checks pass (`exp7_checks.csv`, `exp7_samplers.csv`, `exp7_convergence.csv`, `exp7_ntsr_qq.png`): tempered-stable cumulants (n-2)! tau^2 (-zeta/z)^{n-2}, the parameter correspondence (6.17) and its inverse map,
bounds 0 <= R_n <= n(n-1)/(6 eps z^2) for n = 2..6, z^{-3} decay of |C - C_TM| (fitted log-log slopes in `exp7_convergence.csv`), the truncated compound Poisson sampler (eps_J in {1e-6, 1e-4, 1e-3}) and a
CF-inversion sampler against the exact cumulants, and the closing of the gap between X_TM, the rescaled GSaS and the LNN law as z grows. The Poisson sampler is simulated with fewer replicates as eps_J shrinks and is not simulated (`n_rep = 0` in `exp7_samplers.csv`; only its analytic truncation bias is reported) at eps_J = 1e-6 and in three cells at eps_J = 1e-4 (tau^2 = 0.25, z = 300; tau^2 = 0.5, z = 100 and 300), because the jump count per replicate exceeds the compute limit. Verdict: reproduced.

## Experiment 8: Density-moment coordinates and the attainable region (Section 6.3-6.4, Figures 1 and 3)

All 385 checks pass (`exp8_checks.csv`, `exp8_coordinates.csv`, `exp8_slope.csv`, `exp8_boundary.csv`, `exp8_empirical.csv`, `exp8_figure1.png`, `exp8_figure3.png`).

| Quantity | Paper | Here | Verdict |
|---|---|---|---|
| Routes (6.21) and (6.22) agree | identity | agree to numerical precision | reproduced |
| LNN points | v1 = v2 = tau^2 | exact | reproduced |
| Boundary asymptote v1* = log(3)/4 | 0.27465 | 0.27465 (limit of `exp8_boundary.csv` as alpha -> 1) | reproduced |
| Boundary B at v1 = 0.1 | about 0.4 | 0.40 (nearest grid point, v1 = 0.1008) | reproduced |
| Boundary B at v1 = 0.2 | about 1.1 | 1.08 (nearest grid point, v1 = 0.1983) | reproduced |
| Slope lemma, |v2/v1 - H(z,zeta)| z^2 for z up to 500 | O(1) | see `exp8_slope.csv` | reproduced |

Positive-k curves lie below the diagonal and negative-k curves above it, both in the first quadrant, and all approach the origin as alpha -> 2. The k = -1 curve and the seven empirical points lie in the
attainable region. The printed table values "about 2.5 at v1 = 0.27465 and 2.9 at 0.3" are not comparable: B diverges as v1 -> v1* (B = 3.08 at v1 = 0.2701, 7.9 at v1 = 0.27465) and the region (6.25) is defined only for v1 < v1*.
Figure 1 omits the 50 % bootstrap regions (see "Not reproduced").

## Experiment 9: Coordinate-matched GSaS fits to GLD, TLT, BTC and DXY (Section 7.2, Table 1, Figure 4)

Data: GLD and TLT from the QuantX Dataloader (dividend-adjusted closes; the Dataloader served them from Yahoo Finance through its built-in backstop, `data_source = yahoo`); BTC from the Dataloader (`X:BTCUSD`, source Massive) and, as a second row, BTC-USD from Yahoo Finance; DXY from Yahoo Finance (`DX-Y.NYB`);
BTC and DXY restricted to NYSE trading days. Sources are in `exp9_data_sources.csv`, fits in `exp9_fits.csv` and `exp9_checks.csv`, figure `exp9_figure4.png`.
Return counts are one less than the paper's n, which counts prices (GLD 5481 returns for n = 5,482; TLT 6063 for 6,064; BTC 2430 for 2,431; DXY 8958 for 8,959).

| Asset | Quantity | Paper | Here | Verdict |
|---|---|---|---|---|
| GLD | excess kurtosis / SPD | 6.443 / 0.5804 | 6.443 / 0.5807 | reproduced |
| GLD | (v1, v2) | (0.2867, 0.2499) | (0.2867, 0.2502) | reproduced |
| GLD | (alpha, k), ordinary | (0.2629, 14.58) | (0.2607, 14.69) | reproduced |
| TLT | excess kurtosis / SPD | 3.498 / 0.4580 | 3.500 / 0.4581 | reproduced |
| TLT | (v1, v2) | (0.1932, 0.0920) | (0.1933, 0.0922) | reproduced |
| TLT | (alpha, k), ordinary | (1.2214, 4.80) | (1.2203, 4.80) | reproduced |
| DXY | excess kurtosis / SPD | 1.929 / 0.5231 | 1.929 / 0.5236 | reproduced |
| DXY | (v1, v2) | (0.1241, 0.1806) | (0.1241, 0.1812) | reproduced |
| DXY | (alpha, k), characteristic | (0.8760, -3.24) | (0.8799, -3.20) | reproduced |
| BTC (Yahoo BTC-USD) | excess kurtosis / SPD | 6.554 / 0.6857 | 6.582 / 0.6856 | reproduced |
| BTC (Yahoo BTC-USD) | (v1, v2) | (0.2896, 0.3611) | (0.2903, 0.3610) | reproduced |
| BTC (Yahoo BTC-USD) | (alpha, k), characteristic | (0.3451, -6.35) | (0.3409, -6.45) | reproduced |
| BTC (Dataloader X:BTCUSD) | excess kurtosis / SPD | 6.554 / 0.6857 | 6.488 / 0.6166 | SPD not reproduced (10 % low) |
| BTC (Dataloader X:BTCUSD) | v2 | 0.3611 | 0.2902 | not reproduced |
| BTC (Dataloader X:BTCUSD) | (alpha, k) | (0.3451, -6.35) | (0.0169, -202) | not reproduced |

Branch assignments (GLD, TLT ordinary; BTC, DXY characteristic) agree with the paper for every row, and every fit reproduces its target coordinates to residual below 1e-6.
The Student comparison for GLD gives k = 4.931 and standardized peak 0.4920 against the paper's 4.93 and 0.492, while the sample SPD is 0.5807: reproduced.
The solver inverts the paper's printed full-sample and bull coordinates to within 0.3 % (see experiment 10), so the BTC discrepancy of the Dataloader series is a data difference: with
identical code the Yahoo series gives the paper's values. The bar-level cause of the difference was not identified.

## Experiment 10: SPX bull/bear regimes (Section 7.3, Figures 5-6)

Data: S&P 500 index history from Yahoo Finance (`^GSPC`), 8962 returns from 1991-02-01 to 2026-09-04. Files: `exp10_partition.csv`, `exp10_fits.csv`, `exp10_printed_coordinate_inversion.csv`, `exp10_checks.csv`, `exp10_figure5.png`, `exp10_figure6.png`.
The jump model uses exponentially weighted downside-deviation and Sortino features, k-means initialization and a switch penalty of 20 chosen to give about the printed number of bear episodes (the paper does not give the features or the penalty).

| Quantity | Paper | Here | Verdict |
|---|---|---|---|
| Returns | 8962 | 8962 | reproduced |
| Bull / bear days | 5966 / 2996 | 6761 / 2201 | partially reproduced (13 % / 27 % off) |
| Bear episodes | 35 | 35 (penalty calibrated to this count) | reproduced |
| P(bull->bull), P(bear->bear) | 0.9940, 0.9884 | 0.9948, 0.9841 | reproduced |
| Stationary bull share | 0.6591 | 0.7544 | partially reproduced (14 %) |
| Full sample: excess kurtosis / SPD | 10.772 / 0.6817 | 10.880 / 0.6917 | reproduced |
| Full: (v1, v2) | (0.3810, 0.3572) | (0.3830, 0.3669) | reproduced |
| Full: (alpha, k) | (0.0993, 28.15) | (0.0659, 41.33) | partially reproduced (34 %, 47 %) |
| Bull: excess kurtosis / SPD | 1.861 / 0.5190 | 1.330 / 0.5209 | partially reproduced (29 %) / reproduced |
| Bull: (v1, v2) | (0.1207, 0.1754) | (0.0917, 0.1778) | partially reproduced (24 %) / reproduced |
| Bull: (alpha, k) | (0.8884, -3.26) | (1.256, -1.304) | partially reproduced (41 %) / not reproduced (60 %) |
| Bear: excess kurtosis / SPD | 5.401 / 0.5868 | 4.246 / 0.5350 | partially reproduced (21 %) / reproduced (9 %) |
| Bear: (v1, v2) | (0.2574, 0.2573) | (0.2205, 0.1957) | partially reproduced (14 %, 24 %) |
| Bear: (alpha, k) | (0.001286, 3021.82) | (0.2906, 16.38) | not reproduced |
| Printed coordinates inverted: full | (0.0993, 28.15) | (0.0990, 28.22) | reproduced |
| Printed coordinates inverted: bull | (0.8884, -3.26) | (0.8883, -3.255) | reproduced |
| Printed coordinates inverted: bear | (0.001286, 3021.82) | (0.00091, 4291.7) | not reproduced (extreme near-boundary value; alpha k = 3.90 against 3.89 target) |
| Full-sample annualized volatility | 18.03 % | 18.03 % | reproduced |
| Annualized return (price index, 252-day) | 11.27 % | 9.14 % | partially reproduced (19 %) |
| Sharpe ratio | 0.54 | 0.507 | reproduced (6 %) |
| Maximum drawdown | -55.25 % | -56.78 % | reproduced (3 %) |

Qualitative findings: the bull fit lies on the characteristic branch above the diagonal (v2 > v1), as in the paper; the full-sample fit is on the ordinary branch. The fitted bear point is not on the LNN diagonal here (v1 = 0.2205, v2 = 0.1957)
because the partition differs; with the paper's printed bear coordinates the inversion returns alpha k = 3.90 against 1/tau^2 = 3.885. The inversion of the printed coordinates reproduces the paper's full and bull fits, so the (alpha, k) gaps in the table come from the partition and
the sensitivity of (alpha, k) to (v1, v2), not from the solver. The mean of the full sample (0.00041 against the paper's 0.00049) differs by 16 %, consistent with a price-only index series.
The cause of the partition mismatch was not identified.

## Experiment 11: LNN fits to the SPX bear-state returns (Section 7.3, Figure 7)

Bear-state returns come from the partition of experiment 10 (n = 2201 against 2996). Files: `exp11_fits.csv`, `exp11_checks.csv`, `exp11_figure7.png`.
The kurtosis penalty is n lambda (model excess kurtosis - sample excess kurtosis)^2 with lambda = 1e-2 (the paper does not give the functional form).

| Fit | Quantity | Paper | Here | Verdict |
|---|---|---|---|---|
| Unpenalized MLE | tau | 0.457 | 0.418 | reproduced (8.5 %) |
| Penalized | tau / model kurtosis | 0.506 / 5.35 | 0.467 / 4.18 | tau reproduced (7.7 %); kurtosis partially reproduced (22 %) |
| Kurtosis-matched | tau | 0.507 | 0.470 | reproduced (7.4 %) |
| Matched at the printed sample kurtosis 5.40 | tau^2 = (1/4) log(1 + 5.40/3) | 0.2574 | 0.2574 | reproduced |
| Bear sample size | 2996 | 2201 | partially reproduced |
| Bear sample excess kurtosis | 5.401 | 4.246 | partially reproduced (21 %) |

Qualitative findings hold: tau(MLE) < tau(penalized) <= tau(matched); the unpenalized MLE implies a model kurtosis (3.04) below the sample value; the three fits differ little in the centre (largest central Q-Q
deviation 0.20 standard deviations) and more in the tails (tail deviations 0.9-1.2 against 0.13-0.20 centrally). The matched tau^2 equals the v1 coordinate of the bear subsample (check `tau2_matched_equals_v1`).
The slightly lower tau values than the paper follow the lower sample kurtosis of the different partition; with the paper's printed kurtosis the matched tau^2 is exactly 0.2574.

## Deviations from the paper

- **Data sources (experiments 9-11).** The paper does not state its data vendor. GLD, TLT and BTC (`X:BTCUSD`, source Massive) come from the QuantX Dataloader with dividend-adjusted prices; GLD and TLT were served by the Dataloader's Yahoo backstop (`data_source = yahoo` in `exp9_data_sources.csv`); index series (DXY, SPX) are not served by the Dataloader/Massive plan used, so DXY (`DX-Y.NYB`) and SPX (`^GSPC`) come from Yahoo Finance, and so does the second BTC row (`BTC-USD`). The series that came from Yahoo Finance rather than Massive are GLD, TLT, DXY, SPX and the BTC-USD row (`exp9_data_sources.csv`).
  The Dataloader BTC series gives SPD 0.617 against the paper's 0.686; the Yahoo series reproduces the paper, so a provider difference is the isolated cause (same code, same window). The SPX series is a price index without dividends.
- **Crypto date convention.** Dataloader crypto daily bars are stamped at UTC midnight and are dated by their UTC date, not by the New York date.
- **Return counts.** Return counts are the paper's price counts minus one.
- **Statistical jump model (experiments 10-11).** The paper gives no features, penalty or fitting details. The implementation uses exponentially weighted downside deviation and Sortino ratios at three half-lives, a squared Euclidean loss, k-means
  initialization, a dynamic programme for the penalized state sequence, and a penalty (20) calibrated to the number of bear episodes. The resulting partition has 2201 bear days against 2996; the cause of this gap was not identified.
  Because experiments 10 and 11 depend on this partition, their statistics and fits differ from the paper's; the coordinate-inversion machinery itself reproduces the printed fits for the full and bull samples.
- **Kurtosis-penalized LNN fit (experiment 11).** The paper does not specify the penalty form; a quadratic penalty on the model excess kurtosis was used. The unexplained "milk" annotations of Figure 7 are not reproduced.
- **Figure 5 annualization.** The paper's annualization is not stated; geometric annualization with 252 days from closing prices was used.
- **Lévy kernel.** The kernel printed in (6.8)-(6.9) carries e^{-zeta r}; the analytic CGF is reproduced only with e^{-zr}, which is what the paper's proofs use, and this is what was implemented.
- **Sampler for T_{a,b} (experiments 1-7).** The paper cites Devroye's sampler without giving it; the angular density of the tilted Kanter representation is sampled by numerical inversion of its CDF (exact up to interpolation error, validated by the moment identities).
- **Tempered-stable sampling (experiment 7).** The paper gives no sampling algorithm for the CTS1 subordinator; a truncated compound Poisson scheme with a Gaussian small-jump proxy and a characteristic-function inversion sampler were used. The Poisson sampler is not simulated at eps_J = 1e-6 and in three cells at eps_J = 1e-4 (see `exp7_samplers.csv`) because simulating them exceeds the compute limit; replicate counts in the other cells are below the paper's 1e6 (column `n_rep`).
- **Experiment 9-11 return window.** Samples start at the Table 1 first-observation dates and end on 2026-09-04, as in the paper.

## Not reproduced

- The 50 % bootstrap regions of Figure 1: the paper does not specify the resampling scheme or the region definition.
- The SPX bear-state fit (alpha, k) = (0.001286, 3021.82) and the exact bear subsample of 2,996 observations (experiments 10-11): the partition of the statistical jump model of the paper is not reproduced (see Deviations).
- Bull and bear regime statistics of experiment 10 and the penalized-kurtosis value of experiment 11 listed above as partially or not reproduced follow from the same partition difference.
- The BTC fit from the Dataloader/Massive series (experiment 9): the Yahoo series reproduces it, the Dataloader series does not (see Deviations).
