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

## 2026-11-29

- Added two market-neutral versions of AI_v2 (`add_market_neutral`, `--factor v3` / `--factor v4`), to test whether AI_v2's market exposure was distorting the AI betas.
  - **v3 (beta-hedged):** (AI_basket − RF) − h(COMP_tech − RF), h = β_AI / β_COMP.
  - **v4 (orthogonalized):** AI_v2 − b × market, b = market beta of AI_v2.
  - Betas are CAPM betas against the market chosen with `--market`, estimated separately pre/post ChatGPT. Both factors have exactly zero market beta in each period (checks saved to `results/market_neutral_betas_<market>.csv`).
- **Finding 1, AI_v2's market beta depends on the specification:** it differs by (a) which market factor is used and (b) whether the other 5 Fama-French factors are included:

  | Market factor | Other controls | Pre | Post |
  |---|---|---|---|
  | MKT_493_RF | none (used for v3/v4 hedging; h = 1.105 both periods) | 0.11 | 0.11 |
  | MKT_493_RF | + SMB, HML, RMW, CMA, UMD (matches the stock regressions) | 0.10 | 0.27 |
  | Mkt-RF | none | 0.17 | 0.57 |
  | Mkt-RF | + 5 FF factors (the earlier sanity check) | 0.13 | 0.43 |

  Compared like for like with the stock regressions (MKT_493_RF + 5 FF), the market tilt does rise after ChatGPT (0.10 → 0.27), though less than the 0.13 → 0.43 first reported against `Mkt-RF`. Correction: an earlier version of this entry said the beta was "0.11 pre and post", but that is the market-only figure.
  - **Why it does not bias the AI betas:** the stock regressions already include the market and the 5 FF factors, so the AI coefficient is estimated only from the part of the AI factor those regressors cannot explain (Frisch–Waugh–Lovell). The factor's market tilt is worth reporting when describing the factor, but it was not a source of inflated significance. Earlier framing of it as "Issue 1" that could inflate the significance count was wrong.
- **Finding 2, v4 is identical to v2 in the stock regressions:** pre and post AI betas match v2 exactly (max difference 0.0000); full sample differs by ≤ 0.001. This is expected (Frisch–Waugh–Lovell theorem): subtracting a multiple of the market from a regressor, when the market is already in the regression, cannot change that regressor's coefficient. Only the stock's market beta changes. v4 is still useful as a cleaner standalone factor series (returns, correlations, charts).
- **Finding 3, v3 barely moves the results:** per-stock AI betas correlate 0.998–0.999 with v2 and differ by at most 0.07. Significant stocks (full sample): v2 287, v3 280, v4 287 of 398.
- **Implication:** AI_v2's market exposure does not explain the high share (about 72%) of significant AI betas. Next candidates: size / mega-cap effects (the AI basket is all mega-caps, while MKT_493 is equal-weighted), growth exposure beyond HML, and multiple testing.
- Kept v2 as the default factor.

### Cap-weighted S&P 493 benchmark (`--market 493cw`)

- **Why:** test whether the high share of significant AI betas comes from a size / mega-cap mismatch (AI basket is all mega-caps; MKT_493 is equal-weighted).
- **Method (chosen):** weight on day t = current shares outstanding (yfinance `fast_info`, cached in `data/raw/shares_outstanding.csv`) × previous day's adjusted price, renormalized over stocks with a return that day. Comparable tech stays in the benchmark, same as the equal-weighted version.
  - **Limitations:** share counts are held at today's level (ignores buybacks and issuance), and adjusted prices make weights drift like buy-and-hold.
  - **Dual-class companies:** when classes report identical company-wide share counts (e.g. NWS/NWSA), the company is counted once (`dedupe_dual_class`). FOX/FOXA report class-specific counts and are kept.
- **Validation:** a cap-weighted S&P 500 rebuilt the same way vs `^SP500TR` has correlation 0.997, tracking error 1.6%/yr, and annual return 17.2% vs 15.4%. The return gap is mostly survivorship: current members are applied back to 2018, so later additions that were big winners are included throughout. Saved to `results/cap_weight_validation.csv`.
- **Composition:** top 10 weights are 31% of MKT_493CW: AAPL 10.0%, AMZN 5.4%, TSLA 2.9%, LLY, BRK-B, WMT, JPM, MU, V, XOM.
- **Fix found along the way:** GOOG (Alphabet Class C) was in the S&P 493 benchmark, because only GOOGL is in the AI basket. Added `BENCHMARK_EXCLUDE = ["GOOG"]`, which drops it from both the equal- and cap-weighted 493. Effect on the existing equal-weighted v2 results is negligible: max change in any full-sample AI beta is 0.0013, and significant stocks went from 287 to 288.
- **Results (398 non-tech stocks, significant at |t| > 1.96):**

  | Spec | Full | Pre | Post | Median abs. AI beta |
  |---|---|---|---|---|
  | v2, equal-weighted 493 | 288 | 190 | 223 | 0.127 |
  | v2, cap-weighted 493 | 282 | 185 | 220 | 0.127 |
  | v3, cap-weighted 493 | 268 | 176 | 189 | 0.102 |

  Per-stock AI betas under the equal- and cap-weighted benchmarks are essentially identical (correlation 1.000 full, 0.999 pre/change; max difference 0.03–0.07). Sector medians and their ordering are unchanged.
- **Implication:** the size / mega-cap hypothesis is not supported. Switching the market's weighting barely changes the AI betas, most likely because SMB already controls for size: the cap- and equal-weighted markets differ mainly along the size dimension that SMB spans. The high significance share is therefore not a benchmark artifact. With about 2,200 daily observations, even modest betas (median about 0.13) are precisely estimated. The negative betas for defensive sectors (Utilities, Staples, Health Care) suggest the factor also captures a risk-on vs defensive (or interest-rate) dimension not spanned by FF5 + UMD. Possible next test: add a rates/bond factor.

### Sensitivity to the choice of comparables (analysis only, no change to the main script)

- **Question:** are the high significance counts driven by which comparables are on the short side?
- **Setup:** full sample, same controls (MKT_493_RF + FF5 + UMD), HAC(5), 398 non-tech stocks.

  | AI factor | Significant | Positive | Negative | Median abs. beta | Corr. with v2 |
  |---|---|---|---|---|---|
  | v1 (no comparables) | 319 | 107 | 212 | 0.168 | 0.90 |
  | v2 (all 8 comparables) | 288 | 111 | 177 | 0.127 | 1.00 |
  | AI − software (ADBE, CRM, INTU, ACN, IBM) | 282 | 106 | 176 | 0.096 | 0.98 |
  | AI − hardware/semis (CSCO, TXN, QCOM) | 208 | 97 | 111 | 0.067 | 0.76 |
  | v2 dropping any one comparable | 279–289 | | | 0.115–0.134 | ≥ 0.997 |

- **Finding 1:** the comparables do not cause the high significance count. Without any comparables (v1) it is higher (319), and dropping any single comparable changes almost nothing.
- **Finding 2, the comparables do shape what the factor measures:** v2 behaves almost entirely like "AI − software". With a hardware/semis-only short leg, significance falls to 208, mostly through fewer negative betas (177 → 111), and the ranking changes (corr. 0.76).
- **Finding 3, many negative AI betas are partly a software effect:** e.g. VEEV −0.38 and FDS −0.39 under v2, but −0.004 and 0.005 under AI − hardware. A two-leg regression (AI basket and comparables as separate regressors) gives these stocks strong positive loadings on the comparables leg (VEEV 0.76, FDS 0.53, PAYX 0.44). Their "negative AI beta" means "moves with software". That may be the AI-disruption story economically, but it should be described as such.
- **Finding 4:** in the two-leg regression, 317 stocks are significant on the AI leg, 191 on the comparables leg (162 AI only, 36 comparables only, 155 both). Defensive sectors stay negative on the AI leg itself (Utilities −0.30, Real Estate −0.22, Staples −0.20, Health Care −0.18), consistent with the risk-on/defensive interpretation above. v2 also imposes b_AI = −b_COMP, which the data do not support for many stocks (e.g. VRT: AI leg 0.73, comparables leg −0.78).

### Are the comparables AI-contaminated? (analysis only)

- **Hypothesis tested:** after ChatGPT the "non-AI" comparables have absorbed AI exposure, and cleaner comparables would lower significance.
- **Contamination measure:** each stock's loading on the AI basket excess return, controlling for MKT_493_RF + FF5 + UMD, estimated pre and post ChatGPT.
  - The current comparables became **less** AI-exposed after ChatGPT, not more: median 0.19 pre → 0.06 post, and all 8 fell.
  - Post-ChatGPT loadings: ADBE 0.13, CRM 0.06, CSCO 0.07, IBM 0.00, INTU 0.01, ACN −0.10, TXN 0.32, QCOM 0.66.
  - They are among the least AI-exposed of the 40 largest non-AI tech stocks (median post loading 0.33). The semiconductor names TXN and QCOM are the exception.
- **Alternative sets,** chosen from those 40 by post-ChatGPT AI loading (diagnostic only: selection uses in-sample post loadings):

  | Comparable set | Avg. post AI loading | Significant | Pos / Neg | Corr. with current |
  |---|---|---|---|---|
  | current 8 | 0.14 | 288 | 111 / 177 | 1.00 |
  | lowest loading (T, VZ, TMUS, MSI, FTNT, ACN, CMCSA, PANW) | −0.16 | 310 | 116 / 194 | 0.95 |
  | closest to zero (IBM, INTU, PANW, CMCSA, DIS, CRM, CSCO, NFLX) | 0.02 | 283 | 104 / 179 | 0.98 |
  | highest loading (ANET, INTC, AMAT, KLAC, LRCX, MU, MPWR, MRVL) | 0.96 | 215 | 169 / 46 | −0.55 |

- **Finding:** cleaner comparables do not lower significance; they leave it unchanged (283) or raise it (310). Significance only falls with heavily AI-exposed comparables, and then the factor nets out the AI signal itself (corr. −0.55 with current, signs flip). Contamination works against finding AI exposure, not for it. The high significance count is not an artifact of the comparable choice.
- **Side finding:** many semis and AI-hardware stocks (MU, MRVL, MPWR, LRCX, KLAC, AMAT, ANET, INTC, DELL) load about 0.7–1.25 on the AI basket post-ChatGPT but sit in the "non-AI" 493 benchmark. That matters for v1 (AI − 493) and for how narrowly the AI basket is defined. Worth revisiting the AI basket membership.
- **Possible tweak:** QCOM (0.66) and TXN (0.32) are the most AI-exposed comparables. Dropping QCOM alone barely changes results (289 significant), so this is about the factor's interpretation, not the significance count.
- **Note:** the numbers in the two sections above were produced with the original 8 comparables (including QCOM).

### Removed QCOM from the comparables (later reverted, see below); saved the test scripts

- **Change:** `COMPARABLE_TECH` is now ADBE, CRM, CSCO, IBM, INTU, ACN, TXN (QCOM removed).
  - **Why:** QCOM was the most AI-exposed comparable (post-ChatGPT loading on the AI basket 0.66, vs a median of 0.06 for the others), which weakens the case that the short leg is "non-AI tech".
  - QCOM stays in the S&P 493 benchmark as an ordinary non-AI member.
- **Effect (v2, equal-weighted 493, 398 non-tech stocks):**
  - Significant stocks: full 288 → 289, pre 190 → 194, post 223 → 232.
  - Per-stock AI betas correlate 0.998 (full) and 0.992 (change) with the old ones; the largest change in a full-sample beta is 0.04. Sector ordering is unchanged apart from Consumer Discretionary and Industrials swapping 3rd/4th.
  - AI_v2's market beta vs MKT_493_RF rises slightly (pre 0.11 → 0.12, post 0.11 → 0.18), because the remaining comparables have lower market betas (about 1.01).
  - AI_v2 annualized return / vol: 24.8% / 21.7% (was 23.7% / 20.2%).
- **Saved the analysis scripts** as `scripts/comparables_test.py` and `scripts/comparables_contamination.py`. They now read `AI_BASKET`, `COMPARABLE_TECH`, `CHATGPT_DATE` and `BENCHMARK_EXCLUDE` from `ai_factor_starter.py`, so they follow config changes. Run `python ai_factor_starter.py` first, since they use its default-run outputs.
- **Re-run with 7 comparables:**
  - `comparables_test.py`: v2 289; AI − software (5) 282; AI − hardware (CSCO, TXN) 241; leave-one-out 285–291; two-leg: 317 AI leg, 195 comparables leg.
  - `comparables_contamination.py`: current set's average post AI loading is 0.07 (was 0.14). Alternative sets are unchanged: 310 / 283 / 215.

### Decision: QCOM restored to the comparables

- **Change:** `COMPARABLE_TECH` is back to the original 8 (ADBE, CRM, CSCO, IBM, INTU, ACN, TXN, QCOM). The without-QCOM run above is kept as a robustness check.
- **Why keep QCOM:**
  1. **Its loading mostly reflects the semiconductor cycle, not AI.** 4 of the 7 AI-basket stocks are semis (NVDA, AVGO, AMD, TSM), so any chip stock loads on the basket. QCOM's loading *fell* after ChatGPT (0.86 → 0.66), as did TXN's (0.60 → 0.32). That is the opposite of becoming more AI-exposed.
  2. **Industry matching.** The comparables exist to net out non-AI similarities with the AI basket, including the chip industry. Without QCOM only 1 of 7 comparables is a semi (vs 4 of 7 in the AI basket), leaving more chip-cycle variation in AI_v2 (its volatility rose from 20.2% to 21.7%).
  3. **Avoids an ex-post selection rule.** QCOM was flagged using its post-ChatGPT loading, i.e. the sample being studied. A comparable set justified by a rule stated in advance (large tech firms similar to the AI basket in size and industry mix) is easier to defend.
  4. **Results are essentially unaffected either way:** 288 vs 289 significant; beta correlation 0.998.
- **Suggested write-up line:** "Excluding QCOM, the most AI-correlated comparable, leaves the results essentially unchanged (per-stock AI betas correlate 0.998)."
- **Verified:** the re-run reproduces the earlier with-QCOM results exactly (max difference in any AI beta 0.0; significant: full 288, pre 190, post 223).
