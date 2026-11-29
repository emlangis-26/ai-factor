# AI usage log

## 2026-11-27

- Removed the synthetic-data generator and `--demo` option from `ai_factor_starter.py`; normal runs now use the downloaded S&P membership, Yahoo Finance prices, and Ken French daily factors.
- Fixed Fama-French date handling for `PeriodIndex` data by converting periods to timestamps before aligning factor dates.
- Ran the real-data pipeline successfully in the `ai-factor` Conda environment. The run covered 2018-01-03 through 2026-09-30 (2,197 factor dates) and produced regressions for 405 non-tech stocks. Outputs are saved under `results/`; downloaded inputs are cached under `data/raw/`.
- Research-universe choice: use the current S&P 500 constituents throughout the historical sample for a fixed survivor-cohort comparison. This is survivorship-conditioned, not bias-free; results describe current constituents and exclude firms that left the index or ceased trading.

## 2026-11-28

- Added a late-listing exclusion to `ai_factor_starter.py` (`LATE_LISTING_CUTOFF`, `find_late_listings`). Any stock whose first available price is on/after the ChatGPT date (2022-11-30) is now left out of the AI basket, comparable-tech basket, S&P 493 benchmark, the main regressions, the sector summary and the charts.
  - **Why:** these stocks (mostly recent spin-offs) have no pre-ChatGPT history, so they cannot contribute to pre/post comparisons, and their "full-sample" betas would cover only the post period, unlike every other stock.
  - **Cutoff choice:** first tried 2023-01-01 ("started trading after 2022"), but GEHC's first price is 2022-12-15 (when-issued trading), which is still after the ChatGPT date and gave it zero pre-period observations. Switched the cutoff to `CHATGPT_DATE` so the rule matches the goal. No stocks start between mid-2022 and the ChatGPT date, so GEHC was the only change.
  - **Excluded (10):** GEHC, VLTO, RDDT, SOLV, GEV, SNDK, Q, FDXF, HONA, VYLR. Listed with first dates and sectors in `results/late_listings.csv`.
  - **Kept for validation:** the 7 non-tech late listings are regressed separately on the same factors (post period only) and saved to `results/ai_betas_<factor>_<market>_late_listings.csv`. FDXF, HONA and VYLR have fewer than 250 days of data, so their rows are blank. GEV has a post-period AI beta of 0.42 (t = 4.8), consistent with data-center power demand.
  - **Effect on the main run (v2, 493):** the main regressions now cover 398 non-tech stocks (was 399 with GEHC). 287 have |t| > 1.96 on the AI factor.
- Small robustness fix: `regress_all` only sorts by `beta_ai_full` when that column exists, so a group where no stock has enough data no longer crashes.
