"""
AI Spillover Factor Project - starter script (Week 1-2)

What it does
  1. Downloads S&P 500 members + sectors (Wikipedia), daily prices (Yahoo Finance),
     and Fama-French 5 factors + momentum (Ken French Data Library).
  2. Builds an equal-weighted "S&P 493" benchmark (S&P 500 minus the AI basket).
  3. Builds two AI factors:
       v1 = AI basket - S&P 493 (note that this is not actually the S&P 493, just a denotation for non-AI stocks)
       v2 = AI basket - comparable non-AI tech basket (long/short)
  4. Sanity-checks the factors (correlations with Fama-French factors).
  5. Runs, for every non-tech stock:
       R_i - RF = a + b_M(493 - RF) + SMB + HML + RMW + CMA + UMD + b_AI * AI + e
     for the full sample, pre-ChatGPT and post-ChatGPT, with Newey-West errors.
  6. Saves tables and two charts to results/.

Usage
  pip install yfinance pandas pandas_datareader statsmodels matplotlib lxml requests
  python ai_factor_starter.py                 # main run (S&P 493 benchmark, AI factor v2)
  python ai_factor_starter.py --factor v1     # use the simple AI factor
  python ai_factor_starter.py --market sp500  # robustness: S&P 500 total return as market
  python ai_factor_starter.py --refresh       # re-download data instead of using the cache

Downloaded data is cached in data/raw/ so later runs are fast.
"""

import argparse
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# CONFIG - edit these and record every change (and why) in notes/ai_log.md
# ----------------------------------------------------------------------------
START = "2018-01-01"
CHATGPT_DATE = "2022-11-30"  # splits the pre and post periods

# Long side of the AI factor. Document why each one is included.
AI_BASKET = ["NVDA", "MSFT", "GOOGL", "META", "AVGO", "AMD", "TSM"]

# Short side of AI factor v2: large tech firms of similar size/valuation but less
# AI exposure. PLACEHOLDER - this is a judgment call; revisit it in week 1.
COMPARABLE_TECH = ["ADBE", "CRM", "CSCO", "IBM", "INTU", "ACN", "TXN", "QCOM"]

# Sectors removed from the test universe ("non-tech" = everything else).
TECH_SECTORS = ["Information Technology", "Communication Services"]

# Stocks whose first price is on/after this date have no pre-ChatGPT history
# (mostly recent spin-offs, e.g. GEV, GEHC, SOLV, VLTO). They are excluded from
# the benchmark, the AI factors and the main regressions, and are regressed
# separately (post-period only) and saved for validation tests.
LATE_LISTING_CUTOFF = CHATGPT_DATE

MIN_OBS = 250       # skip stocks with less than ~1 year of data in a window
HAC_LAGS = 5        # Newey-West lags for daily data

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "results"
for d in (RAW, CLEAN, RESULTS):
    d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------------
def get_sp500_members(refresh=False):
    """Current S&P 500 members with GICS sectors. Note: survivorship bias."""
    path = RAW / "sp500_members.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    import requests

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = requests.get(url, headers={"User-Agent": "student-research-project"}, timeout=30).text
    table = pd.read_html(io.StringIO(html))[0]
    members = table[["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]].copy()
    members.columns = ["ticker", "name", "sector", "sub_industry"]
    members["ticker"] = members["ticker"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B
    members = members.drop_duplicates("ticker")
    members.to_csv(path, index=False)
    return members


def get_prices(tickers, refresh=False):
    """Daily adjusted closes (dividends included). Downloads in chunks."""
    path = RAW / "prices.csv"
    if path.exists() and not refresh:
        prices = pd.read_csv(path, index_col=0, parse_dates=True)
        missing = [t for t in tickers if t not in prices.columns]
        if not missing:
            return prices[tickers]
        print(f"Cache is missing {len(missing)} tickers; re-downloading.")
    import yfinance as yf

    frames = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        print(f"Downloading prices {i + 1}-{i + len(chunk)} of {len(tickers)}...")
        px = yf.download(chunk, start=START, auto_adjust=True, progress=False)["Close"]
        frames.append(px)
        time.sleep(1)
    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices.to_csv(path)
    return prices


def get_ff_factors(refresh=False):
    """Fama-French 5 factors + momentum, daily, converted from percent to decimals."""
    path = RAW / "ff_factors.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import pandas_datareader.data as web

    ff5 = web.DataReader("F-F_Research_Data_5_Factors_2x3_daily", "famafrench", start=START)[0]
    mom = web.DataReader("F-F_Momentum_Factor_daily", "famafrench", start=START)[0]
    mom.columns = ["UMD"]
    ff = ff5.join(mom, how="inner") / 100.0
    if isinstance(ff.index, pd.PeriodIndex):
        ff.index = ff.index.to_timestamp()
    else:
        ff.index = pd.to_datetime(ff.index)
    ff.columns = [c.strip() for c in ff.columns]
    ff.to_csv(path)
    return ff


def find_late_listings(prices, members):
    """Tickers whose first available price is on/after LATE_LISTING_CUTOFF."""
    first = pd.to_datetime(pd.Series({t: prices[t].first_valid_index() for t in prices.columns}))
    late = first[first >= pd.Timestamp(LATE_LISTING_CUTOFF)]
    late = late.rename("first_date").rename_axis("ticker").reset_index()
    info = members[["ticker", "name", "sector", "sub_industry"]].drop_duplicates("ticker")
    late = late.merge(info, on="ticker", how="left")
    late["first_date"] = late["first_date"].dt.date
    return late.sort_values("first_date").reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. FACTORS
# ----------------------------------------------------------------------------
def build_factors(members, rets, ff, exclude=()):
    """S&P 493 benchmark and AI factors v1/v2, aligned with Fama-French dates.

    Tickers in `exclude` (late listings) are left out of every basket.
    """
    exclude = set(exclude)
    ai = [t for t in AI_BASKET if t in rets.columns and t not in exclude]
    comp = [t for t in COMPARABLE_TECH if t in rets.columns and t not in exclude]
    non_ai = [t for t in members["ticker"]
              if t in rets.columns and t not in AI_BASKET and t not in exclude]

    f = pd.DataFrame(index=rets.index)
    f["AI_basket"] = rets[ai].mean(axis=1)
    f["COMP_tech"] = rets[comp].mean(axis=1)
    f["MKT_493"] = rets[non_ai].mean(axis=1)      # equal-weighted S&P 493
    if "^SP500TR" in rets.columns:
        f["MKT_SP500"] = rets["^SP500TR"]
    f["AI_v1"] = f["AI_basket"] - f["MKT_493"]
    f["AI_v2"] = f["AI_basket"] - f["COMP_tech"]

    f = f.join(ff, how="inner").dropna(subset=["AI_v1", "AI_v2", "MKT_493", "RF"])
    f["MKT_493_RF"] = f["MKT_493"] - f["RF"]
    if "MKT_SP500" in f:
        f["MKT_SP500_RF"] = f["MKT_SP500"] - f["RF"]
    return f


def sanity_check(f):
    cols = [c for c in ["AI_v1", "AI_v2", "MKT_493_RF", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"] if c in f]
    corr = f[cols].corr().round(2)
    corr.to_csv(RESULTS / "factor_correlations.csv")
    print("\nFactor correlations (expect AI vs HML negative, AI vs UMD positive):")
    print(corr.loc[["AI_v1", "AI_v2"]].to_string())

    ann = pd.DataFrame({
        "ann_return": f[["AI_v1", "AI_v2"]].mean() * 252,
        "ann_vol": f[["AI_v1", "AI_v2"]].std() * np.sqrt(252),
    }).round(3)
    print("\nAI factor annualized return / volatility:")
    print(ann.to_string())


# ----------------------------------------------------------------------------
# 3. REGRESSIONS
# ----------------------------------------------------------------------------
def regress_all(test_tickers, rets, f, members, ai_col, mkt_col):
    import statsmodels.api as sm

    x_cols = [mkt_col, "SMB", "HML", "RMW", "CMA", "UMD", ai_col]
    windows = {
        "full": (f.index.min(), f.index.max()),
        "pre": (f.index.min(), pd.Timestamp(CHATGPT_DATE) - pd.Timedelta(days=1)),
        "post": (pd.Timestamp(CHATGPT_DATE), f.index.max()),
    }
    sector = members.drop_duplicates("ticker").set_index("ticker")["sector"]
    out = []
    for t in test_tickers:
        y_all = (rets[t].reindex(f.index) - f["RF"]).rename("y")
        row = {"ticker": t, "sector": sector.get(t)}
        for w, (a, b) in windows.items():
            d = pd.concat([y_all, f[x_cols]], axis=1).loc[a:b].dropna()
            if len(d) < MIN_OBS:
                continue
            X = sm.add_constant(d[x_cols])
            res = sm.OLS(d["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
            row[f"beta_ai_{w}"] = res.params[ai_col]
            row[f"t_ai_{w}"] = res.tvalues[ai_col]
            row[f"beta_mkt_{w}"] = res.params[mkt_col]
            row[f"alpha_ann_{w}"] = res.params["const"] * 252
            row[f"r2_{w}"] = res.rsquared
            row[f"n_{w}"] = len(d)
        out.append(row)
    res = pd.DataFrame(out)
    if "beta_ai_post" in res and "beta_ai_pre" in res:
        res["beta_ai_change"] = res["beta_ai_post"] - res["beta_ai_pre"]
    if "beta_ai_full" in res:
        res = res.sort_values("beta_ai_full", ascending=False)
    return res


def summarize(res):
    agg = {"beta_ai_full": ["median", "mean", "count"]}
    for c in ["beta_ai_pre", "beta_ai_post", "beta_ai_change"]:
        if c in res:
            agg[c] = "median"
    sect = res.groupby("sector").agg(agg)
    sect.columns = ["_".join(c) if isinstance(c, tuple) else c for c in sect.columns]
    sect = sect.sort_values("beta_ai_full_median", ascending=False).round(3)
    sect.to_csv(RESULTS / "sector_ai_beta.csv")
    print("\nMedian AI beta by sector:")
    print(sect.to_string())

    sig = res["t_ai_full"].abs() > 1.96
    print(f"\n{sig.sum()} of {len(res)} stocks have |t| > 1.96 on the AI factor (full sample).")
    print(f"Note: with {len(res)} tests, about {round(0.05 * len(res))} would pass by chance alone.")

    cols = ["ticker", "sector", "beta_ai_full", "t_ai_full", "beta_ai_pre", "beta_ai_post"]
    cols = [c for c in cols if c in res]
    print("\nTop 10 AI beta:\n" + res[cols].head(10).round(3).to_string(index=False))
    print("\nBottom 10 AI beta:\n" + res[cols].tail(10).round(3).to_string(index=False))


def make_charts(f, res, ai_col):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    (1 + f[["AI_v1", "AI_v2"]]).cumprod().plot(ax=ax)
    ax.axvline(pd.Timestamp(CHATGPT_DATE), color="gray", ls="--", lw=1)
    ax.text(pd.Timestamp(CHATGPT_DATE), ax.get_ylim()[1] * 0.95, " ChatGPT launch", color="gray")
    ax.set_title("Cumulative return of AI factors (growth of $1)")
    ax.set_ylabel("Growth of $1")
    fig.tight_layout()
    fig.savefig(RESULTS / "ai_factor_cumulative.png", dpi=150)
    plt.close(fig)

    sect = res.groupby("sector")["beta_ai_full"].median().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(sect.index, sect.values, color=["#c0504d" if v < 0 else "#4f81bd" for v in sect.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"Median AI beta by sector ({ai_col}, full sample)")
    ax.set_xlabel("AI beta")
    fig.tight_layout()
    fig.savefig(RESULTS / "sector_ai_beta.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--factor", choices=["v1", "v2"], default="v2")
    p.add_argument("--market", choices=["493", "sp500", "ff"], default="493")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()

    members = get_sp500_members(args.refresh)
    tickers = sorted(set(members["ticker"]) | set(AI_BASKET) | set(COMPARABLE_TECH) | {"^SP500TR"})
    prices = get_prices(tickers, args.refresh)
    ff = get_ff_factors(args.refresh)

    rets = prices.sort_index().pct_change(fill_method=None)
    rets = rets.where(rets.abs() < 1.0)  # drop obviously bad prints (>100% daily moves)

    late = find_late_listings(prices, members)
    late_set = set(late["ticker"])
    late.to_csv(RESULTS / "late_listings.csv", index=False)
    print(f"Excluding {len(late)} late listings (first price on/after {LATE_LISTING_CUTOFF}) "
          f"from factors and main regressions: {', '.join(late['ticker'])}")

    f = build_factors(members, rets, ff, exclude=late_set)
    f.to_csv(CLEAN / "factors.csv")
    print(f"Factor data: {f.index.min().date()} to {f.index.max().date()} ({len(f)} days)")
    sanity_check(f)

    ai_col = f"AI_{args.factor}"
    mkt_col = {"493": "MKT_493_RF", "sp500": "MKT_SP500_RF", "ff": "Mkt-RF"}[args.market]
    test = members.loc[~members["sector"].isin(TECH_SECTORS), "ticker"]
    test = [t for t in test if t in rets.columns and t not in AI_BASKET + COMPARABLE_TECH]
    late_test = [t for t in test if t in late_set]
    test = [t for t in test if t not in late_set]
    print(f"\nRunning regressions for {len(test)} non-tech stocks "
          f"(AI factor {args.factor}, market {args.market})...")
    res = regress_all(test, rets, f, members, ai_col, mkt_col)
    out = RESULTS / f"ai_betas_{args.factor}_{args.market}.csv"
    res.to_csv(out, index=False)
    summarize(res)
    make_charts(f, res, ai_col)

    # Late listings: regressed against the same factors, but kept out of the
    # summaries/charts. They have no pre-period, so their "full" = post only.
    late_out = RESULTS / f"ai_betas_{args.factor}_{args.market}_late_listings.csv"
    late_res = regress_all(late_test, rets, f, members, ai_col, mkt_col)
    late_res.to_csv(late_out, index=False)
    print(f"\nLate listings regressed separately for validation ({len(late_test)} stocks) -> {late_out.name}")

    print(f"\nSaved: {out.name}, {late_out.name}, late_listings.csv, sector_ai_beta.csv, "
          f"factor_correlations.csv, and 2 charts in results/")


if __name__ == "__main__":
    main()
