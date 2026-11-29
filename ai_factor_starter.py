"""
AI Spillover Factor Project - starter script (Week 1-2)

What it does
  1. Downloads S&P 500 members + sectors (Wikipedia), daily prices (Yahoo Finance),
     and Fama-French 5 factors + momentum (Ken French Data Library).
  2. Builds an equal-weighted "S&P 493" benchmark (S&P 500 minus the AI basket).
  3. Builds four AI factors:
       v1 = AI basket - S&P 493 (note that this is not actually the S&P 493, just a denotation for non-AI stocks)
       v2 = AI basket - comparable non-AI tech basket (long/short)
       v3 = v2, beta-hedged: (AI - RF) - h(COMP - RF), h = beta_AI / beta_COMP
       v4 = v2, orthogonalized: v2 - b * market, b = market beta of v2
     v3 and v4 are market-neutral w.r.t. the chosen --market, with betas
     estimated separately pre- and post-ChatGPT.
  4. Sanity-checks the factors (correlations with Fama-French factors).
  5. Runs, for every non-tech stock:
       R_i - RF = a + b_M(493 - RF) + SMB + HML + RMW + CMA + UMD + b_AI * AI + e
     for the full sample, pre-ChatGPT and post-ChatGPT, with Newey-West errors.
  6. Saves tables and two charts to results/.

Usage
  pip install yfinance pandas pandas_datareader statsmodels matplotlib lxml requests
  python ai_factor_starter.py                 # main run (S&P 493 benchmark, AI factor v2)
  python ai_factor_starter.py --factor v1     # use the simple AI factor
  python ai_factor_starter.py --factor v3     # market-neutral, beta-hedged
  python ai_factor_starter.py --factor v4     # market-neutral, orthogonalized
  python ai_factor_starter.py --market 493cw  # cap-weighted S&P 493 as market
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
# QCOM kept (decided 2026-11-29): its high loading on the AI basket mostly reflects
# the semiconductor cycle (4 of 7 AI stocks are semis) and was higher pre-ChatGPT.
# Dropping QCOM is reported as a robustness check; see notes/ai_log.md.
COMPARABLE_TECH = ["ADBE", "CRM", "CSCO", "IBM", "INTU", "ACN", "TXN", "QCOM"]

# Extra tickers left out of the S&P 493 benchmarks (equal- and cap-weighted).
# GOOG is Alphabet Class C; Alphabet is already on the AI side via GOOGL.
BENCHMARK_EXCLUDE = ["GOOG"]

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


def get_shares_outstanding(tickers, refresh=False):
    """Current shares outstanding (yfinance), used for approximate cap weights."""
    path = RAW / "shares_outstanding.csv"
    shares, missing = pd.Series(dtype=float), list(tickers)
    if path.exists() and not refresh:
        shares = pd.read_csv(path, index_col=0)["shares"]
        missing = [t for t in tickers if t not in shares.index]
        if not missing:
            return shares
        print(f"Shares cache is missing {len(missing)} tickers; downloading them.")
    import yfinance as yf

    new = {}
    for i, t in enumerate(missing, 1):
        try:
            new[t] = yf.Ticker(t).fast_info["shares"]
        except Exception:
            new[t] = np.nan
        if i % 100 == 0:
            print(f"Downloaded shares for {i} of {len(missing)} tickers...")
    shares = pd.concat([shares, pd.Series(new, dtype=float)])
    shares.rename("shares").rename_axis("ticker").to_csv(path)
    return shares


def dedupe_dual_class(shares, members):
    """Count dual-class companies once.

    For some dual-class companies (e.g. NWS/NWSA) yfinance reports the same
    company-wide share count for every class, so cap-weighting both would count
    the company twice. When classes of one company report identical share counts,
    the first class keeps them and the others get 0. Classes with different counts
    (e.g. FOX/FOXA) are class-specific and kept as they are.
    """
    company = (members.drop_duplicates("ticker").set_index("ticker")["name"]
               .str.replace(r"\s*\(Class [A-Z]\)", "", regex=True))
    company = company[company.index.isin(shares.index)]
    out = shares.copy()
    for _, grp in company.groupby(company):
        tks = list(grp.index)
        if len(tks) > 1 and out[tks].nunique() == 1:
            out[tks[1:]] = 0.0
    return out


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
def cap_weighted_return(rets, prices, shares, tickers):
    """Daily return of a cap-weighted portfolio of `tickers`.

    Weight on day t = current shares outstanding x price on day t-1 (previous
    day, so no look-ahead), renormalized over stocks with a return that day.
    Approximation: share counts are held at today's level (ignores buybacks and
    issuance), and adjusted prices make weights drift like buy-and-hold.
    """
    tks = [t for t in tickers if t in rets.columns and shares.get(t, 0) > 0]
    cap = prices[tks].shift(1) * shares[tks]
    r = rets[tks]
    w = cap.where(r.notna())
    return (w * r).sum(axis=1, min_count=1) / w.sum(axis=1, min_count=1)


def build_factors(members, rets, ff, exclude=(), prices=None, shares=None):
    """S&P 493 benchmarks and AI factors v1/v2, aligned with Fama-French dates.

    Tickers in `exclude` (late listings) are left out of every basket. If
    `prices` and `shares` are given, also builds the cap-weighted MKT_493CW.
    """
    exclude = set(exclude)
    ai = [t for t in AI_BASKET if t in rets.columns and t not in exclude]
    comp = [t for t in COMPARABLE_TECH if t in rets.columns and t not in exclude]
    non_ai = [t for t in members["ticker"]
              if t in rets.columns and t not in AI_BASKET and t not in exclude
              and t not in BENCHMARK_EXCLUDE]

    f = pd.DataFrame(index=rets.index)
    f["AI_basket"] = rets[ai].mean(axis=1)
    f["COMP_tech"] = rets[comp].mean(axis=1)
    f["MKT_493"] = rets[non_ai].mean(axis=1)      # equal-weighted S&P 493
    if shares is not None:
        f["MKT_493CW"] = cap_weighted_return(rets, prices, shares, non_ai)  # cap-weighted
    if "^SP500TR" in rets.columns:
        f["MKT_SP500"] = rets["^SP500TR"]
    f["AI_v1"] = f["AI_basket"] - f["MKT_493"]
    f["AI_v2"] = f["AI_basket"] - f["COMP_tech"]

    f = f.join(ff, how="inner").dropna(subset=["AI_v1", "AI_v2", "MKT_493", "RF"])
    f["MKT_493_RF"] = f["MKT_493"] - f["RF"]
    if "MKT_493CW" in f:
        f["MKT_493CW_RF"] = f["MKT_493CW"] - f["RF"]
    if "MKT_SP500" in f:
        f["MKT_SP500_RF"] = f["MKT_SP500"] - f["RF"]
    return f


def add_market_neutral(f, mkt_col):
    """Add market-neutral versions of AI_v2, neutral to `mkt_col`.

    AI_v3 (beta-hedged):    (AI_basket - RF) - h * (COMP_tech - RF),  h = beta_AI / beta_COMP
    AI_v4 (orthogonalized): AI_v2 - b * market,                       b = market beta of AI_v2

    Betas are simple market-only (CAPM) betas, estimated separately for the pre- and
    post-ChatGPT periods, because the AI basket's beta shifts between them; a single
    full-sample beta would leave market exposure inside each sub-period.
    """
    f = f.copy()
    m = f[mkt_col]
    ai_ex = f["AI_basket"] - f["RF"]
    comp_ex = f["COMP_tech"] - f["RF"]
    post = f.index >= pd.Timestamp(CHATGPT_DATE)
    f["AI_v3"] = np.nan
    f["AI_v4"] = np.nan

    def beta(s, mask):
        return s[mask].cov(m[mask]) / m[mask].var()

    rows = []
    for period, mask in [("pre", ~post), ("post", post)]:
        b_ai, b_comp, b_v2 = beta(ai_ex, mask), beta(comp_ex, mask), beta(f["AI_v2"], mask)
        h = b_ai / b_comp
        f.loc[mask, "AI_v3"] = ai_ex[mask] - h * comp_ex[mask]
        f.loc[mask, "AI_v4"] = f.loc[mask, "AI_v2"] - b_v2 * m[mask]
        rows.append({"period": period, "beta_AI_basket": b_ai, "beta_COMP_tech": b_comp,
                     "hedge_ratio_h": h, "beta_AI_v2": b_v2,
                     "beta_AI_v3_check": beta(f["AI_v3"], mask),
                     "beta_AI_v4_check": beta(f["AI_v4"], mask)})

    tbl = pd.DataFrame(rows).set_index("period").round(3)
    tbl.to_csv(RESULTS / f"market_neutral_betas_{mkt_col}.csv")
    print(f"\nMarket-neutral AI factors (betas vs {mkt_col}; *_check columns should be ~0):")
    print(tbl.to_string())
    return f


def validate_cap_weights(rets, prices, shares, members, f, non_ai_cw):
    """Check the cap-weight approximation and show what dominates MKT_493CW.

    Builds a cap-weighted S&P 500 (all members, AI stocks included) the same way
    as MKT_493CW and compares it with the actual S&P 500 total return index.
    Close tracking means the 'current shares x past price' weights are good enough.
    """
    if "^SP500TR" not in rets.columns:
        return
    cw500 = cap_weighted_return(rets, prices, shares, members["ticker"])
    d = pd.concat([cw500.rename("cw500"), rets["^SP500TR"].rename("sp500tr")], axis=1)
    d = d.reindex(f.index).dropna()
    diff = d["cw500"] - d["sp500tr"]
    stats = pd.Series({
        "corr_with_SP500TR": d["cw500"].corr(d["sp500tr"]),
        "tracking_error_ann": diff.std() * np.sqrt(252),
        "ann_return_cw500": d["cw500"].mean() * 252,
        "ann_return_SP500TR": d["sp500tr"].mean() * 252,
    }).round(4)
    stats.to_csv(RESULTS / "cap_weight_validation.csv", header=["value"])
    print("\nCap-weight check (rebuilt cap-weighted S&P 500 vs ^SP500TR):")
    print(stats.to_string())

    last = prices.index.max()
    tks = [t for t in non_ai_cw if shares.get(t, 0) > 0]
    w = (prices.loc[last, tks] * shares[tks]).dropna()
    w = (w / w.sum()).sort_values(ascending=False)
    print(f"\nLargest MKT_493CW weights on {last.date()} (top 10 = {w.head(10).sum():.1%} of the benchmark):")
    print(w.head(10).round(4).to_string())


def sanity_check(f):
    ai_cols = [c for c in ["AI_v1", "AI_v2", "AI_v3", "AI_v4"] if c in f]
    cols = ai_cols + [c for c in ["MKT_493_RF", "MKT_493CW_RF", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
                      if c in f]
    corr = f[cols].corr().round(2)
    corr.to_csv(RESULTS / "factor_correlations.csv")
    print("\nFactor correlations (expect AI vs HML negative, AI vs UMD positive):")
    print(corr.loc[ai_cols].to_string())

    ann = pd.DataFrame({
        "ann_return": f[ai_cols].mean() * 252,
        "ann_vol": f[ai_cols].std() * np.sqrt(252),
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
    (1 + f[[c for c in ["AI_v1", "AI_v2", "AI_v3", "AI_v4"] if c in f]]).cumprod().plot(ax=ax)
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
    p.add_argument("--factor", choices=["v1", "v2", "v3", "v4"], default="v2")
    p.add_argument("--market", choices=["493", "493cw", "sp500", "ff"], default="493")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()

    members = get_sp500_members(args.refresh)
    tickers = sorted(set(members["ticker"]) | set(AI_BASKET) | set(COMPARABLE_TECH) | {"^SP500TR"})
    prices = get_prices(tickers, args.refresh)
    ff = get_ff_factors(args.refresh)
    shares = dedupe_dual_class(get_shares_outstanding(list(members["ticker"]), args.refresh), members)

    prices = prices.sort_index()
    rets = prices.pct_change(fill_method=None)
    rets = rets.where(rets.abs() < 1.0)  # drop obviously bad prints (>100% daily moves)

    late = find_late_listings(prices, members)
    late_set = set(late["ticker"])
    late.to_csv(RESULTS / "late_listings.csv", index=False)
    print(f"Excluding {len(late)} late listings (first price on/after {LATE_LISTING_CUTOFF}) "
          f"from factors and main regressions: {', '.join(late['ticker'])}")

    ai_col = f"AI_{args.factor}"
    mkt_col = {"493": "MKT_493_RF", "493cw": "MKT_493CW_RF",
               "sp500": "MKT_SP500_RF", "ff": "Mkt-RF"}[args.market]

    f = build_factors(members, rets, ff, exclude=late_set, prices=prices, shares=shares)
    non_ai_cw = [t for t in members["ticker"] if t in rets.columns and t not in AI_BASKET
                 and t not in late_set and t not in BENCHMARK_EXCLUDE]
    validate_cap_weights(rets, prices, shares, members, f, non_ai_cw)
    f = add_market_neutral(f, mkt_col)   # AI_v3/AI_v4 are neutral to the chosen market
    f.to_csv(CLEAN / "factors.csv")
    print(f"Factor data: {f.index.min().date()} to {f.index.max().date()} ({len(f)} days)")
    sanity_check(f)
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
