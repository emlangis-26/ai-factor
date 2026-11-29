import pandas as pd
res = pd.read_csv("results/ai_betas_v2_493.csv")
print(res["n_full"].describe())
print(res[res["n_full"] < 1000][["ticker", "n_full"]])