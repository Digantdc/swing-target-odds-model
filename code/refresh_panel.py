#!/usr/bin/env python3
"""Production dependency: maintain M-021's own price panel data/panel.parquet = the M-001 repaired deep panel
(split-adjusted TradingView bars incl. recovered delistings) extended with the dashboard's nightly bars after
each symbol's last date. A session whose US symbol count is below 90% of the trailing-20 median is refused
(the 2026-07-16 thin-session defect). Idempotent; run before build_dataset.py in the daily job."""
import os, sys, time
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TV = os.path.dirname(ROOT)
SRC = os.path.join(TV, "growth-model", "data", "ohlcv_repaired.parquet")
DASH = os.path.join(TV, "sp500-dashboard", "data", "ohlcv.parquet")
OUT = os.path.join(ROOT, "data", "panel.parquet")
cols = ["symbol", "date", "open", "high", "low", "close", "volume"]
panel = pd.read_parquet(OUT if os.path.exists(OUT) else SRC, columns=cols)
dash = pd.read_parquet(DASH, columns=cols); dash = dash[dash.symbol.isin(panel.symbol.unique())]
cnt = dash.groupby("date").symbol.nunique().sort_index(); med = cnt.rolling(20, min_periods=5).median()
thin = cnt[(cnt < 0.9 * med) & (cnt.index > panel.date.max() - pd.Timedelta(days=400))]
if len(thin):
    print("WARNING thin sessions refused:", [str(d.date()) for d in thin.index]); dash = dash[~dash.date.isin(thin.index)]
last = panel.groupby("symbol").date.max()
new = dash.merge(last.rename("last"), left_on="symbol", right_index=True); new = new[new.date > new["last"]].drop(columns="last")
# guard: a >40% jump between the last panel close and the first appended bar means a split/mapping problem -> skip that symbol
if len(new):
    first = new.sort_values("date").groupby("symbol").first()
    prev = panel.sort_values("date").groupby("symbol").close.last().reindex(first.index)
    bad = first.index[((first.close / prev - 1).abs() > 0.4)]
    if len(bad): print("WARNING skipped (jump >40%):", list(bad)[:20], "…" if len(bad) > 20 else ""); new = new[~new.symbol.isin(bad)]
    out = pd.concat([panel, new], ignore_index=True).drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
    out.to_parquet(OUT, index=False)
    print(f"appended {len(new):,} bars for {new.symbol.nunique()} symbols; panel now ends {out.date.max().date()}")
elif not os.path.exists(OUT):
    panel.to_parquet(OUT, index=False); print("panel initialised from the repaired deep panel:", panel.date.max().date())
else:
    print("panel already current:", panel.date.max().date())
