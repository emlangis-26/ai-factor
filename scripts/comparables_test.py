"""How much do the AI-beta results depend on the choice of comparables?

Uses the cached prices and data/clean/factors.csv from the default run
(v2, equal-weighted 493), so run `python ai_factor_starter.py` first.
Full sample only, same controls and HAC(5) as the main script.
Comparables are read from COMPARABLE_TECH in ai_factor_starter.py.

Usage (from the project folder):  python scripts/comparables_test.py
"""
import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from ai_factor_starter import COMPARABLE_TECH  # noqa: E402
prices = pd.read_csv(f"{root}/data/raw/prices.csv", index_col=0, parse_dates=True).sort_index()
rets = prices.pct_change(fill_method=None)
rets = rets.where(rets.abs() < 1.0)
f = pd.read_csv(f"{root}/data/clean/factors.csv", index_col=0, parse_dates=True)
base = pd.read_csv(f"{root}/results/ai_betas_v2_493.csv")
tests = list(base["ticker"])
sector = base.set_index("ticker")["sector"]

COMP = list(COMPARABLE_TECH)
SOFT = [c for c in ["ADBE", "CRM", "INTU", "ACN", "IBM"] if c in COMP]   # software / IT services
HARD = [c for c in COMP if c not in SOFT]                                # hardware / semis
r = rets.reindex(f.index)
ai = f["AI_basket"]
ctrl = ["MKT_493_RF", "SMB", "HML", "RMW", "CMA", "UMD"]

V2 = f"v2 (all {len(COMP)})"
SOFT_NAME, HARD_NAME = f"AI - software ({len(SOFT)})", f"AI - hardware/semis ({len(HARD)})"
factors = {"v1 (no comparables)": f["AI_v1"], V2: ai - r[COMP].mean(axis=1),
           SOFT_NAME: ai - r[SOFT].mean(axis=1), HARD_NAME: ai - r[HARD].mean(axis=1)}
for c in COMP:
    factors[f"v2 without {c}"] = ai - r[[x for x in COMP if x != c]].mean(axis=1)


def fit(y, X):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    return sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})


betas, rows = {}, []
for name, fac in factors.items():
    X = pd.concat([f[ctrl], fac.rename("AI")], axis=1)
    b, t = {}, {}
    for s in tests:
        res = fit(r[s] - f["RF"], X)
        b[s], t[s] = res.params["AI"], res.tvalues["AI"]
    b, t = pd.Series(b), pd.Series(t)
    betas[name] = b
    rows.append({"factor": name, "n_sig": int((t.abs() > 1.96).sum()),
                 "n_sig_pos": int(((t > 1.96)).sum()), "n_sig_neg": int((t < -1.96).sum()),
                 "median_abs_beta": b.abs().median()})
tbl = pd.DataFrame(rows).set_index("factor")
v2 = betas[V2]
tbl["corr_with_v2"] = [betas[k].corr(v2) for k in tbl.index]
print(tbl.round(3).to_string())

# Two-leg regression: AI basket and comparables as separate regressors (excess returns).
X2 = pd.concat([f[ctrl], (ai - f["RF"]).rename("AI_leg"), (r[COMP].mean(axis=1) - f["RF"]).rename("COMP_leg")], axis=1)
leg = {}
for s in tests:
    res = fit(r[s] - f["RF"], X2)
    leg[s] = {"b_AI_leg": res.params["AI_leg"], "t_AI_leg": res.tvalues["AI_leg"],
              "b_COMP_leg": res.params["COMP_leg"], "t_COMP_leg": res.tvalues["COMP_leg"]}
leg = pd.DataFrame(leg).T
leg["sector"] = sector
print("\nTwo-leg regression (AI basket and comparables as separate regressors):")
print(f"  stocks with |t| > 1.96 on AI leg:   {(leg.t_AI_leg.abs() > 1.96).sum()}")
print(f"  stocks with |t| > 1.96 on COMP leg: {(leg.t_COMP_leg.abs() > 1.96).sum()}")
print(f"  ... significant on AI leg only: {((leg.t_AI_leg.abs() > 1.96) & (leg.t_COMP_leg.abs() <= 1.96)).sum()}, "
      f"COMP leg only: {((leg.t_COMP_leg.abs() > 1.96) & (leg.t_AI_leg.abs() <= 1.96)).sum()}, "
      f"both: {((leg.t_AI_leg.abs() > 1.96) & (leg.t_COMP_leg.abs() > 1.96)).sum()}")
print("\nSector medians, two-leg:")
print(leg.groupby("sector")[["b_AI_leg", "b_COMP_leg"]].median().sort_values("b_AI_leg", ascending=False).round(3).to_string())

v2b = base.set_index("ticker")["beta_ai_full"]
show = list(v2b.head(5).index) + list(v2b.tail(5).index)
print("\nTop/bottom 5 v2 stocks, decomposed:")
print(pd.concat([v2b.rename("beta_v2"), betas[SOFT_NAME].rename("beta_AI-soft"),
                 betas[HARD_NAME].rename("beta_AI-hard"),
                 betas["v1 (no comparables)"].rename("beta_v1"), leg[["b_AI_leg", "b_COMP_leg"]]], axis=1)
      .loc[show].astype(float).round(3).to_string())
