# Fractional distributions and polynomially tilted stable law — replication

Paper: Stephen H. Lihn, *Fractional distributions and polynomially tilted stable law*, arXiv:2612.12082 (q-fin.ST), 7 Dec 2026
(reference implementations cited by the paper: https://github.com/slihn/gas-impl).

The repository implements the paper's distribution theory (polynomially tilted positive stable law, fractional gamma, chi, F and GSaS
families, the lognormal-normal limit and its tempered-stable approximation, density-moment coordinates) and its empirical fits
(Section 7: GLD, TLT, BTC, DXY and the SPX bull/bear regimes). Eleven experiments are implemented; their findings, deviations and
open points are in `results/RESULTS.md`.

| Experiment | Content | Module |
|---|---|---|
| 1 | Tilted stable T_{a,b}: Mellin identity, tilted Kanter sampler, scaled-power moments, Wright density, CRP limit | `exp/exp1.py` |
| 2 | Fractional gamma: Wright density, parameter mapping, moments, generalized-gamma case, limits a↓0 and a↑1 | `exp/exp2.py` |
| 3 | Fractional chi: two branches, moment function, alpha=1 chi case, reflection, Gaussian limits | `exp/exp3.py` |
| 4 | GSaS law: density/CF, special cases, shape statistics, duality, tails, Gaussian limits | `exp/exp4.py` |
| 5 | Fractional F: construction, density, moments, classical F, GSaS-square identity | `exp/exp5.py` |
| 6 | Centered log fractional chi: Lévy–Khintchine form, bounds, LNN limit | `exp/exp6.py` |
| 7 | CTS1 approximation and NTSR1 ratio | `exp/exp7.py` |
| 8 | Density-moment coordinates, Figure 1 diagram, attainable-region boundary (Figure 3) | `exp/exp8.py` |
| 9 | Coordinate-matched GSaS fits to GLD, TLT, BTC, DXY (Table 1, Figure 4) | `exp/exp9.py` |
| 10 | SPX bull/bear regimes by a two-state jump model, GSaS fits (Figures 5-6) | `exp/exp10.py` |
| 11 | LNN fits to the SPX bear-state returns (Figure 7) | `exp/exp11.py` |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY (needed by experiments 9-11 and the market_data tests)
```

Experiments 1-8 are synthetic and need no keys. Experiments 9-11 use daily closes: GLD, TLT and BTC through the QuantX Dataloader
(`POST /fetch-ohlcvs`), SPX and DXY index histories from Yahoo Finance (the Dataloader/Massive plan does not serve index symbols).

## Commands (run from the repository root)

```bash
python -m pytest -m "not market_data"     # unit tests on synthetic inputs
python -m pytest                           # also the market-data tests (need the API keys)
python -m exp.exp1 --full                  # paper-scale Monte Carlo sizes; without --full a reduced default size is used
python -m exp.exp2 --full ... python -m exp.exp7 --full
python -m exp.exp8 ; python -m exp.exp9 ; python -m exp.exp10 ; python -m exp.exp11
bash reproduce.sh                          # tests + all experiments at the paper configuration
```

Approximate run times at the paper configuration on 4 CPUs: exp1 109 s, exp2 173 s, exp3 64 s, exp4 162 s, exp5 66 s, exp6 49 s,
exp7 425 s, exp8 2 s, exp9 9 s, exp10 16 s, exp11 66 s (market data cached after the first download).
Every experiment overwrites its files in `results/` (aggregate check tables `exp*_checks.csv`, summary tables and static `.png` figures).

## Layout

- `src/` flat library modules; `src/config.py` holds all parameters (paper value and executed value side by side where they differ).
- `exp/` one script per experiment; `data/data_loader.py` the only market-data path; `data/generate_synthetic.py` the Chinese restaurant process generator.
- `tests/` pytest suite; `results/` aggregate tables, figures and `RESULTS.md`.
