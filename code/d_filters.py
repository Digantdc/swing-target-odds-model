#!/usr/bin/env python3
"""Exclusion funnel (DEV doc §4): candidate (formation date x listed name) rows and what each filter removes, in order."""
import json, os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TV = os.path.dirname(ROOT)
uni = pd.read_csv(os.path.join(TV, "sp500-dashboard", "data", "universe.csv")); us = uni[uni.region == "US"]
etf = set(us[us.sector.isin(["ETF"]) | us.lists.fillna("").str.contains("ETF", case=False)].symbol)
px = pd.read_parquet(os.path.join(ROOT, "data", "panel.parquet"))
n_all = px.symbol.nunique(); px = px[~px.symbol.str.startswith("^")]; n_etf = px.symbol.isin(etf).sum(); px = px[~px.symbol.isin(etf)]
ds = pd.read_parquet(os.path.join(ROOT, "data", "dataset_swing.parquet"), columns=["fdate"]); fdates = np.sort(ds.fdate.unique())
C = px.pivot(index="date", columns="symbol", values="close"); V = px.pivot(index="date", columns="symbol", values="volume")
cnt = C.notna().sum(axis=1); med = cnt.rolling(21, center=True, min_periods=5).median(); keep = cnt >= 0.5 * med; C, V = C[keep], V[keep]
hist = C.notna().cumsum(); dv20 = (C * V).rolling(20, min_periods=15).median()
Cf, Hf, Df = C.reindex(fdates), hist.reindex(fdates), dv20.reindex(fdates)
has_bar = Cf.notna(); f1 = has_bar & (Hf >= 126); f2 = f1 & (Cf >= 2); f3 = f2 & (Df >= 2e6)
O1 = px.pivot(index="date", columns="symbol", values="open")[keep].shift(-1).reindex(fdates); f4 = f3 & (O1.notna() | (pd.Series(fdates) == fdates[-1]).values[:, None])
funnel = [("panel symbols (US, incl. 241 recovered delistings)", int(n_all), "universe"), ("ETF / index lines removed", int(len(etf)), "not a stock"),
          ("candidate rows = formation dates x names with a bar that day", int(has_bar.values.sum()), "1,995 formation dates"),
          ("history >= 126 sessions", int(f1.values.sum()), "features need 6 months of bars (new listings enter after ~6 months)"),
          ("close >= $2", int(f2.values.sum()), "sub-$2 names: spreads and manipulation dominate the plan"),
          ("20-day median dollar volume >= $2M", int(f3.values.sum()), "training floor; production floor is $10M/day"),
          ("next-session open exists (entry possible)", int(f4.values.sum()), "delisted at formation -> no trade")]
json.dump({"funnel": funnel, "note": "counts are (formation date x name) rows; the dataset's 3,161,755 rows also require a non-null ATR14"}, open(os.path.join(ROOT, "results", "filter_funnel.json"), "w"), indent=1)
for f in funnel: print(f"{f[0]:70s} {f[1]:>12,}  {f[2]}")
