"""Are the comparables AI-contaminated, and would cleaner comparables lower significance?

1. For the 40 largest non-AI tech stocks (IT + Communication Services, excluding the AI
   basket, GOOG and late listings), estimate the loading on the AI basket (excess return),
   controlling for MKT_493_RF + FF5 + UMD, separately pre and post ChatGPT.
2. Build alternative comparable sets from those 40 by their post-period AI loading and
   count significant AI betas for the non-tech test stocks (full sample, same spec as main).

Uses cached data and the default-run outputs, so run `python ai_factor_starter.py` first.
AI basket and comparables are read from ai_factor_starter.py.

Usage (from the project folder):  python scripts/comparables_contamination.py
"""
import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from ai_factor_starter import AI_BASKET, COMPARABLE_TECH, CHATGPT_DATE, BENCHMARK_EXCLUDE  # noqa: E402
prices = pd.read_csv(f"{root}/data/raw/prices.csv", index_col=0, parse_dates=True).sort_index()
rets = prices.pct_change(fill_method=None)
rets = rets.where(rets.abs() < 1.0)
f = pd.read_csv(f"{root}/data/clean/factors.csv", index_col=0, parse_dates=True)
members = pd.read_csv(f"{root}/data/raw/sp500_members.csv")
shares = pd.read_csv(f"{root}/data/raw/shares_outstanding.csv", index_col=0)["shares"]
late = set(pd.read_csv(f"{root}/results/late_listings.csv")["ticker"])
base = pd.read_csv(f"{root}/results/ai_betas_v2_493.csv")
tests = list(base["ticker"])

AI = list(AI_BASKET)
COMP = list(COMPARABLE_TECH)
ctrl = ["MKT_493_RF", "SMB", "HML", "RMW", "CMA", "UMD"]
r = rets.reindex(f.index)
CHAT = pd.Timestamp(CHATGPT_DATE)


def fit(y, X):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    return sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})


# --- 1. AI loading of large non-AI tech stocks ---------------------------------
tech = members[members["sector"].isin(["Information Technology", "Communication Services"])]
tech = [t for t in tech["ticker"]
        if t not in AI and t not in BENCHMARK_EXCLUDE and t not in late and t in r.columns]
cap = (prices.iloc[-1][tech] * shares.reindex(tech)).dropna().sort_values(ascending=False)
universe = list(cap.head(40).index)
for c in COMP:  # make sure current comparables are included even if not top 40
    if c not in universe:
        universe.append(c)

Xai = pd.concat([f[ctrl], (f["AI_basket"] - f["RF"]).rename("AI")], axis=1)
load = {}
for t in universe:
    y = r[t] - f["RF"]
    row = {}
    for w, sl in [("pre", slice(None, CHAT - pd.Timedelta(days=1))), ("post", slice(CHAT, None))]:
        res = fit(y.loc[sl], Xai.loc[sl])
        row[f"ai_load_{w}"], row[f"t_{w}"] = res.params["AI"], res.tvalues["AI"]
    load[t] = row
load = pd.DataFrame(load).T
load["change"] = load["ai_load_post"] - load["ai_load_pre"]
load["current_comp"] = load.index.isin(COMP)
load["sub_industry"] = members.set_index("ticker")["sub_industry"].reindex(load.index)
load["mcap_$bn"] = (cap.reindex(load.index) / 1e9).round(0)

print("Current comparables: loading on AI basket (controls: market + FF5 + UMD)")
print(load.loc[COMP, ["ai_load_pre", "t_pre", "ai_load_post", "t_post", "change", "sub_industry"]].round(2).to_string())
print(f"\nMedian over current comparables: pre {load.loc[COMP, 'ai_load_pre'].median():+.2f}, "
      f"post {load.loc[COMP, 'ai_load_post'].median():+.2f}")
print(f"Median over 40 largest non-AI tech: pre {load['ai_load_pre'].median():+.2f}, "
      f"post {load['ai_load_post'].median():+.2f}")

big = load.loc[load.index.isin(cap.head(40).index)].sort_values("ai_load_post")
print("\n40 largest non-AI tech stocks, sorted by post-ChatGPT AI loading:")
print(big[["ai_load_pre", "ai_load_post", "t_post", "current_comp", "mcap_$bn", "sub_industry"]].round(2).to_string())

# --- 2. Alternative comparable sets --------------------------------------------
CUR = f"current {len(COMP)}"
sets = {
    CUR: COMP,
    "lowest post AI loading (8)": list(big.index[:8]),
    "closest to zero post (8)": list(big["ai_load_post"].abs().sort_values().index[:8]),
    "highest post AI loading (8)": list(big.index[-8:]),
}
rows = []
v2 = None
betas = {}
for name, comp in sets.items():
    fac = (f["AI_basket"] - r[comp].mean(axis=1)).rename("AI")
    X = pd.concat([f[ctrl], fac], axis=1)
    b, t = {}, {}
    for s in tests:
        res = fit(r[s] - f["RF"], X)
        b[s], t[s] = res.params["AI"], res.tvalues["AI"]
    b, t = pd.Series(b), pd.Series(t)
    betas[name] = b
    comp_load = load.loc[comp, "ai_load_post"].mean()
    rows.append({"comparable set": name, "tickers": ", ".join(comp),
                 "avg_post_ai_load_of_comps": comp_load,
                 "n_sig": int((t.abs() > 1.96).sum()), "n_pos": int((t > 1.96).sum()),
                 "n_neg": int((t < -1.96).sum()), "median_abs_beta": b.abs().median()})
tbl = pd.DataFrame(rows).set_index("comparable set")
tbl["corr_with_current"] = [betas[k].corr(betas[CUR]) for k in tbl.index]
pd.set_option("display.max_colwidth", 80)
print(f"\nSignificance by comparable set ({len(tests)} non-tech stocks, full sample):")
print(tbl.drop(columns="tickers").round(3).to_string())
print()
for k, v in tbl["tickers"].items():
    print(f"  {k}: {v}")
