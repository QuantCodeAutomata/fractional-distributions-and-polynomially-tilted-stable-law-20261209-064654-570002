# Guide for coding agents

Implements Lihn, *Fractional distributions and polynomially tilted stable law* (arXiv:2612.12082): experiments 1-11 (see README.md).

## Layout
- `src/` flat modules: `stable` (tilted stable sampler), `wright`, `fgamma`, `fchi`, `gsas`, `logchi`, `cts`, `lnn`, `coords`,
  `jump_model`, `reporting`, `config` (all parameters as module-level variables; `*_PAPER` = paper value, `*_RUN` = default run value).
- `exp/exp1.py ... exp11.py` experiment scripts (`python -m exp.expN [--full]`); they write tables/figures to `results/`.
- `data/data_loader.py` (QuantX Dataloader + Yahoo index histories), `data/generate_synthetic.py` (CRP simulation).
- `tests/` pytest; market-data tests carry the `market_data` marker and are skipped without `DATALOADER_API_KEY`.

## Commands
- Setup: `pip install -r requirements.txt`; copy `.env.example` to `.env` and fill in the keys (never commit `.env`).
- Tests: `python -m pytest -m "not market_data"` (all: `python -m pytest`).
- Experiments: `python -m exp.exp1 --full` ... `python -m exp.exp7 --full`, `python -m exp.exp8`, `exp9`, `exp10`, `exp11`; or `bash reproduce.sh`.
  `--full` selects the paper Monte Carlo sizes (experiments 1-7).

## Conventions
- Parameters only in `src/config.py`; market data only through `data/data_loader.py`; no `sys.path` edits.
- `results/` holds aggregate tables and static images only; downloaded series and caches stay outside Git (`data/cache/` is ignored).
- After a rerun the experiment commands overwrite `results/` files; the numbers and verdicts in `results/RESULTS.md` must be
  checked against the new files and updated by hand.
