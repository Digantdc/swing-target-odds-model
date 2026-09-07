#!/usr/bin/env python3
"""Extra exit plans computed from the raw panel for a configuration's floored top-K/day OOS picks (walk-forward years
+ acceptance window): (A) hold H sessions, no barriers; (B) wide barriers T=+10%, stop 2.0xATR, H=14; (C) trailing stop:
exit when the close falls 1.5xATR below the highest close since entry, or at H=14; (D) the owner's plan T=+5%, 1.5xATR, H=10
(control, must match the dataset label); (E) T=+10%, 1.5xATR, H=14. Reports mean/median trade, P(<0), worst trade,
share of trades < -10%, and month-block CI on the mean. Output results/plans_extra_<config>.json (+ appended to PLANS_EXTRA.md)."""
import json, os, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(ROOT, "results"); PRED = os.path.join(ROOT, "validation", "wf_preds")
FLOOR = float(np.log(1e7)); K = int(os.environ.get("K", 10)); COST = 0.0025
cfg = sys.argv[1]
ds = pd.read_parquet(os.path.join(ROOT, "data", "dataset_swing.parquet"), columns=["fdate", "symbol", "log_dv20", "daily", "matured_14", "atr_pct14", "plan_ret_p5_h10", "y_p5_h10"])
ds = ds[(ds.matured_14 == 1) & (ds.log_dv20 >= FLOOR)]
pr = pd.read_parquet(os.path.join(PRED, f"{cfg}.parquet")); d = ds.merge(pr, on=["fdate", "symbol"]); d["rk"] = d.groupby("fdate")["pred"].rank(ascending=False, method="first")
top = d[d.rk <= K].copy(); syms = top.symbol.unique()
px = pd.read_parquet(os.path.join(ROOT, "data", "panel.parquet"), columns=["symbol", "date", "open", "high", "low", "close"])
px = px[px.symbol.isin(syms)].sort_values(["symbol", "date"])
G = {s: (g.date.values, g.open.values, g.high.values, g.low.values, g.close.values) for s, g in px.groupby("symbol")}
def walk(s, d0, atr, plan):
    dates, O, H, L, C = G[s]; i = np.searchsorted(dates, np.datetime64(d0), side="right")
    if i >= len(dates): return np.nan
    E = O[i]; 
    if not (E > 0): return np.nan
    Hh = plan["H"]; T = plan.get("T"); sm = plan.get("stop"); trail = plan.get("trail")
    stop = E * (1 - sm * atr) if sm else -np.inf; tgt = E * (1 + T) if T else np.inf; hi_close = -np.inf
    for k in range(Hh):
        j = i + k
        if j >= len(dates): return C[j - 1] / E - 1 - COST
        if trail: 
            if C[j] > hi_close: hi_close = C[j]
        if L[j] <= stop: return min(stop, O[j]) / E - 1 - COST
        if H[j] >= tgt: return max(tgt, O[j]) / E - 1 - COST
        if trail and C[j] <= hi_close * (1 - trail * atr) and k > 0: return C[j] / E - 1 - COST
    return C[min(i + Hh - 1, len(dates) - 1)] / E - 1 - COST
PLANS = {"A_hold10": {"H": 10}, "A_hold14": {"H": 14}, "B_wide_t10_s2_h14": {"H": 14, "T": 0.10, "stop": 2.0}, "C_trail1.5_h14": {"H": 14, "trail": 1.5},
         "C_trail1.5_t10_h14": {"H": 14, "trail": 1.5, "T": 0.10}, "D_owner_t5_s1.5_h10": {"H": 10, "T": 0.05, "stop": 1.5}, "E_t10_s1.5_h14": {"H": 14, "T": 0.10, "stop": 1.5}, "F_t5_s2_h14": {"H": 14, "T": 0.05, "stop": 2.0}}
out = {}
for name, plan in PLANS.items():
    top[name] = [walk(s, d0, a, plan) for s, d0, a in zip(top.symbol.values, top.fdate.values, top.atr_pct14.values)]
chk = np.corrcoef(top["D_owner_t5_s1.5_h10"].fillna(0), top.plan_ret_p5_h10.fillna(0))[0, 1]
def stats(x, era_mask):
    x = x[era_mask].dropna(); per_day = x.groupby(top.loc[x.index, "fdate"]).mean()
    mo = per_day.index.to_period("M"); g = [per_day[mo == m].values for m in mo.unique()]; rng = np.random.RandomState(7); b = []
    for _ in range(300):
        pick = rng.randint(0, len(g), len(g)); b.append(np.concatenate([g[i] for i in pick]).mean())
    return {"n": int(len(x)), "mean_pct": float(x.mean() * 100), "ci_pct": [float(np.percentile(b, 2.5) * 100), float(np.percentile(b, 97.5) * 100)], "median_pct": float(x.median() * 100), "p_neg": float((x < 0).mean()),
            "worst_pct": float(x.min() * 100), "share_below_10": float((x < -0.10).mean()), "p05_pct": float(x.quantile(0.05) * 100), "p95_pct": float(x.quantile(0.95) * 100), "mean_over_median_abs": float(x.mean() / max(abs(x.median()), 1e-9))}
for name in PLANS:
    out[name] = {"wf": stats(top[name], top.daily == 0), "accept": stats(top[name], top.daily == 1)}
out["_control_corr_with_dataset_label"] = float(chk); out["config"] = cfg; out["K"] = K
json.dump(out, open(os.path.join(RES, f"plans_extra_{cfg}.json"), "w"), indent=1)
with open(os.path.join(RES, "PLANS_EXTRA.md"), "a") as f:
    f.write(f"\n## {cfg} — floored top-{K}/day, walk-forward 2016–2025 (accept 2025-09→2026-08 in brackets) — {time.strftime('%Y-%m-%d %H:%M')}; control corr with dataset label {chk:.4f}\n\n| plan | n | mean % [CI] | median % | P(<0) | 5th pct % | worst % | share < −10% |\n|---|---|---|---|---|---|---|---|\n")
    for name in PLANS:
        w, a = out[name]["wf"], out[name]["accept"]
        f.write(f"| {name} | {w['n']:,} | {w['mean_pct']:+.2f} [{w['ci_pct'][0]:+.2f},{w['ci_pct'][1]:+.2f}] ({a['mean_pct']:+.2f}) | {w['median_pct']:+.2f} ({a['median_pct']:+.2f}) | {w['p_neg']:.2f} | {w['p05_pct']:+.1f} | {w['worst_pct']:+.1f} | {w['share_below_10']:.3f} |\n")
for name in PLANS: print(f"{name:22s} wf mean {out[name]['wf']['mean_pct']:+.2f}% ci {np.round(out[name]['wf']['ci_pct'],2)} med {out[name]['wf']['median_pct']:+.2f} p_neg {out[name]['wf']['p_neg']:.2f} worst {out[name]['wf']['worst_pct']:+.1f} | accept {out[name]['accept']['mean_pct']:+.2f}%")
print("control corr", round(chk, 4))
