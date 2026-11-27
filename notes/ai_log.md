# AI usage log

## 2026-11-27

- Removed the synthetic-data generator and `--demo` option from `ai_factor_starter.py`; normal runs now use the downloaded S&P membership, Yahoo Finance prices, and Ken French daily factors.
- Fixed Fama-French date handling for `PeriodIndex` data by converting periods to timestamps before aligning factor dates.
- Ran the real-data pipeline successfully in the `ai-factor` Conda environment. The run covered 2018-01-03 through 2026-09-30 (2,197 factor dates) and produced regressions for 405 non-tech stocks. Outputs are saved under `results/`; downloaded inputs are cached under `data/raw/`.
- Research-universe choice: use the current S&P 500 constituents throughout the historical sample for a fixed survivor-cohort comparison. This is survivorship-conditioned, not bias-free; results describe current constituents and exclude firms that left the index or ceased trading.
