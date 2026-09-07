#!/usr/bin/env python3
"""LANE F step 5 — is one pooled model right?
Fits a deliberately simple pooled linear score (OLS of the within-date rank of plan_ret_p5_h10 on the
within-date ranks of the top-8 cluster representatives) on 2005-2015 rows, then measures its per-date
rank-IC inside segments on the 2016-2025 walk-forward years (production-floored rows).
A segment where the IC reverses sign or halves versus pooled is evidence the pooled model is wrong there.
Outputs SCRATCH/f5.json."""
import os, sys, time, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f_common import (FEATS, LABEL, RET, FLOOR, SCRATCH, audit_frame, wd_rank, date_codes,
                      per_date_corr, month_block_boot, jdump)

TRAIN = range(2005, 2016)
OOS = range(2016, 2026)
SEED = 7
NTOP = 8

f2 = json.load(open(os.path.join(SCRATCH, "f2.json")))
ic = f2["ic_used"]
reps = [f for f in f2["rep_set_after_vif"] if np.isfinite(ic.get(f, np.nan))]
TOP8 = sorted(reps, key=lambda f: -abs(ic.get(f, 0)))[:NTOP]
print("score features:", TOP8, flush=True)

# ---------------- fit on 2005-2015 (every 2nd formation date keeps it light and is unbiased)
Xs, ys = [], []
for Y in TRAIN:
    df = audit_frame(Y)
    d = pd.unique(df.fdate)
    df = df[df.fdate.isin(set(d[::2]))].reset_index(drop=True)
    R = wd_rank(df, TOP8).fillna(0.5) - 0.5
    ry = df.groupby("fdate")[RET].rank(pct=True).values.astype("float32") - 0.5
    Xs.append(R.values); ys.append(ry)
X = np.vstack(Xs); y = np.concatenate(ys)
ok = np.isfinite(y)
A = np.hstack([X[ok], np.ones((ok.sum(), 1))])
beta, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
coef = dict(zip(TOP8, beta[:-1].round(5).tolist()))
print(f"fitted on {ok.sum():,} rows: {coef}", flush=True)

# ---------------- score the 2016-2025 OOS years and slice
seg_ic = {}
seg_dt = {}
def add(seg, key, r, dts):
    seg_ic.setdefault(seg, {}).setdefault(key, []).append(r)
    seg_dt.setdefault(seg, {}).setdefault(key, []).append(dts)

t0 = time.time()
vix_all = []
for Y in OOS:
    df = audit_frame(Y)
    d = df[df.log_dv20 >= FLOOR].reset_index(drop=True)
    R = wd_rank(d, list(dict.fromkeys(TOP8 + ["atr_pct14"]))).fillna(0.5)
    score = ((R[TOP8].values - 0.5) * beta[:-1]).sum(axis=1)
    d = d.assign(score=score, atr_r=R["atr_pct14"].values)
    ry = d.groupby("fdate")[RET].rank(pct=True).values.astype("float32")
    c, u = date_codes(d.fdate)
    r_all, _ = per_date_corr(score, ry, c, len(u))
    add("pooled", "all", r_all, u)
    # date-level segments use the full cross-section IC of that date
    regime = d.groupby("fdate")["ew_r_63d"].first().reindex(u)
    add("regime_ew63", "up", np.where(regime.values > 0, r_all, np.nan), u)
    add("regime_ew63", "down", np.where(regime.values <= 0, r_all, np.nan), u)
    vx = d.groupby("fdate")["vix"].first().reindex(u)
    vix_all.append(pd.Series(vx.values, index=u))
    seg_dt.setdefault("_vix_raw", {}).setdefault("v", []).append((u, vx.values, r_all))
    # name-level segments: rank inside the cell, IC inside the cell
    d["terc_atr"] = np.digitize(d.atr_r.values, [1/3, 2/3])
    d["px_bucket"] = np.digitize(d.log_price.values, [np.log(10), np.log(50)])
    d["dv_terc"] = np.digitize(d.groupby("fdate")["log_dv20"].rank(pct=True).values, [1/3, 2/3])
    d["earn_w"] = np.where(d.earn_covered == 1, d.earn_window, np.nan)
    for seg, col, labels in [("atr_tercile", "terc_atr", {0: "T1_low", 1: "T2", 2: "T3_high"}),
                             ("price_bucket", "px_bucket", {0: "lt10", 1: "10_50", 2: "gt50"}),
                             ("dollarvol_tercile", "dv_terc", {0: "T1_small", 1: "T2", 2: "T3_large"}),
                             ("earn_window", "earn_w", {0.0: "no", 1.0: "yes"}),
                             ("sector", "sector", None)]:
        vals = d[col]
        for k, sub in d.groupby(vals, dropna=True):
            if len(sub) < 3000:
                continue
            s2 = sub.reset_index(drop=True)
            r2 = s2.groupby("fdate")[RET].rank(pct=True).values.astype("float32")
            c2, u2 = date_codes(s2.fdate)
            r, n = per_date_corr(s2.score.values, r2, c2, len(u2))
            add(seg, (labels or {}).get(k, str(k)), r, u2)
    print(f"{Y}: {len(d):,} floored rows ({time.time()-t0:.0f}s)", flush=True)

# vix terciles over the OOS window
vs = pd.concat(vix_all)
q1, q2 = np.nanpercentile(vs.values, [33.3, 66.7])
for u, vx, r in seg_dt["_vix_raw"]["v"]:
    t = np.digitize(vx, [q1, q2]).astype("float64")
    t[~np.isfinite(vx)] = np.nan
    for k, name in {0: "low", 1: "mid", 2: "high"}.items():
        add("vix_tercile", name, np.where(t == k, r, np.nan), u)
del seg_dt["_vix_raw"]

out = {"score_features": TOP8, "coef": coef, "train_years": [TRAIN[0], TRAIN[-1]],
       "oos_years": [OOS[0], OOS[-1]], "universe": "production-floored", "vix_terciles": [float(q1), float(q2)],
       "segments": {}}
pooled = float(np.nanmean(np.concatenate(seg_ic["pooled"]["all"])))
for seg, d in seg_ic.items():
    out["segments"][seg] = {}
    for k, arrs in d.items():
        v = np.concatenate(arrs)
        dts = pd.DatetimeIndex(np.concatenate([x.values for x in seg_dt[seg][k]]))
        m = float(np.nanmean(v))
        out["segments"][seg][k] = {"ic": round(m, 5), "ci": [round(x, 5) for x in month_block_boot(v, dts)],
                                   "n_dates": int(np.isfinite(v).sum()),
                                   "vs_pooled": round(m / pooled, 2) if pooled else None,
                                   "flag": ("SIGN REVERSAL" if np.sign(m) != np.sign(pooled) else
                                            ("HALVED" if abs(m) < 0.5 * abs(pooled) else "ok"))}
out["pooled_ic"] = round(pooled, 5)
jdump(out, os.path.join(SCRATCH, "f5.json"))
print(f"pooled IC {pooled:.4f}; flags "
      f"{[(s,k,v['flag']) for s,d in out['segments'].items() for k,v in d.items() if v['flag']!='ok']}", flush=True)
