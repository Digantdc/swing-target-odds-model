#!/usr/bin/env python3
"""LANE F step 4 — non-linearity and the volatility-conditional test.
(a) Decile tables (10 bins of the within-date rank, production-floored rows) of mean plan_ret_p5_h10 and
    P(y_p5_h10) for the top-15 features -> is the relation monotone or a tail effect?
(b) IC of the top features INSIDE each ATR tercile: the honest benchmark for this model is the ATR rank,
    so a feature that only proxies ATR must lose its IC once the tercile is held fixed. Ranks are
    recomputed inside each (date x ATR-tercile) cell so the comparison is like-for-like.
Outputs SCRATCH/f4.json."""
import os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f_common import (FEATS, LABEL, RET, FLOOR, SCRATCH, audit_frame, wd_rank, date_codes,
                      per_date_corr, month_block_boot, jdump, FEAT_BLOCK)

YEARS = list(range(int(os.environ.get("LF_Y0", 2005)), 2026))
NDEC = 10
EXTRA = ["accel", "rs_1m", "mom_score", "cs_atr_rank", "atr_pct14"]

z = np.load(os.path.join(SCRATCH, "f1.npz"), allow_pickle=True)
fe = list(z["feats"]); ICF = z["ICF"]
with np.errstate(invalid="ignore"):
    ic_mean = {f: float(np.nanmean(ICF[:, fe.index(f)])) for f in fe}
top15 = sorted([f for f in fe if np.isfinite(ic_mean[f])], key=lambda f: -abs(ic_mean[f]))[:15]
top10 = top15[:10]
TERC_F = list(dict.fromkeys(top10 + EXTRA))
FLAGS = ["earn_window", "earn_recent", "earn_covered", "vix_missing"]
print(f"top15 {top15}", flush=True)

dec_ret = {f: np.zeros(NDEC) for f in top15}
dec_y = {f: np.zeros(NDEC) for f in top15}
dec_n = {f: np.zeros(NDEC) for f in top15}
cell_ic = {f: {0: [], 1: [], 2: []} for f in TERC_F}
cell_dt = {0: [], 1: [], 2: []}
flag_acc = {f: {} for f in FLAGS}      # binary flags: group means, deciles are meaningless
t0 = time.time()
for Y in YEARS:
    df = audit_frame(Y)
    d = df[df.log_dv20 >= FLOOR].reset_index(drop=True)
    if len(d) < 5000:
        continue
    R = wd_rank(d, list(dict.fromkeys(top15 + TERC_F)))
    ret = d[RET].values.astype("float64"); yv = d[LABEL].values.astype("float64")
    for f in top15:
        b = np.clip((R[f].values * NDEC).astype("int32"), 0, NDEC - 1)
        ok = np.isfinite(R[f].values)
        dec_ret[f] += np.bincount(b[ok], weights=ret[ok], minlength=NDEC)
        dec_y[f] += np.bincount(b[ok], weights=yv[ok], minlength=NDEC)
        dec_n[f] += np.bincount(b[ok], minlength=NDEC)
    for f in FLAGS:
        if f in d.columns:
            g = d.groupby(d[f].fillna(-1))[[RET, LABEL]].agg(["sum", "count"])
            for k, row in g.iterrows():
                a = flag_acc[f].setdefault(float(k), [0.0, 0.0, 0.0])
                a[0] += float(row[(RET, "sum")]); a[1] += float(row[(LABEL, "sum")]); a[2] += float(row[(RET, "count")])
    # ---- ATR terciles (within date)
    ar = R["atr_pct14"].values
    terc = np.digitize(ar, [1/3, 2/3])
    terc[~np.isfinite(ar)] = -1
    dcode, uniq = date_codes(d.fdate)
    for t in (0, 1, 2):
        m = terc == t
        if m.sum() < 2000:
            continue
        sub = d.loc[m].reset_index(drop=True)
        Rc = wd_rank(sub, TERC_F)                       # ranks recomputed inside the cell
        ry = sub.groupby("fdate")[RET].rank(pct=True).values.astype("float32")
        c2, u2 = date_codes(sub.fdate)
        for f in TERC_F:
            r, n = per_date_corr(Rc[f].values, ry, c2, len(u2))
            cell_ic[f][t].append(r)
        cell_dt[t].append(u2)
    print(f"{Y}: floored {len(d):,} ({time.time()-t0:.0f}s)", flush=True)

out = {"years": [YEARS[0], YEARS[-1]], "universe": "production-floored (log_dv20 >= ln 1e7)",
       "top15": top15, "deciles": {}, "atr_tercile_ic": {}, "flag_groups": {
           f: {("na" if k == -1 else str(k)): {"mean_plan_ret_pct": round(v[0] / max(v[2], 1) * 100, 4),
                                               "p_hit": round(v[1] / max(v[2], 1), 4), "n": int(v[2])}
               for k, v in sorted(acc.items())} for f, acc in flag_acc.items()}}
for f in top15:
    n = np.maximum(dec_n[f], 1)
    out["deciles"][f] = {"block": FEAT_BLOCK.get(f), "n": dec_n[f].astype(int).tolist(),
                         "mean_plan_ret_pct": (dec_ret[f] / n * 100).round(3).tolist(),
                         "p_hit": (dec_y[f] / n).round(4).tolist(),
                         "monotone_ret": float(np.corrcoef(np.arange(NDEC), dec_ret[f] / n)[0, 1].round(3)),
                         "spread_d10_d1_pct": float(((dec_ret[f][-1] - dec_ret[f][0]) / n[-1] * 100).round(3))
                         if dec_n[f][0] else None}
    out["deciles"][f]["spread_d10_d1_pct"] = float(round((dec_ret[f][-1] / n[-1] - dec_ret[f][0] / n[0]) * 100, 3))
    out["deciles"][f]["p_hit_spread"] = float(round(dec_y[f][-1] / n[-1] - dec_y[f][0] / n[0], 4))
dts = {t: pd.DatetimeIndex(np.concatenate([u.values for u in cell_dt[t]])) for t in (0, 1, 2) if cell_dt[t]}
for f in TERC_F:
    row = {"block": FEAT_BLOCK.get(f), "ic_pooled_floored": round(ic_mean.get(f, float("nan")), 5)}
    for t in (0, 1, 2):
        if not cell_ic[f][t]:
            continue
        v = np.concatenate(cell_ic[f][t])
        row[f"terc{t+1}"] = {"ic": round(float(np.nanmean(v)), 5),
                             "ci": [round(x, 5) for x in month_block_boot(v, dts[t])],
                             "pos_share": round(float(np.nanmean(v > 0)), 3),
                             "n_cells": int(np.isfinite(v).sum())}
    ics = [row[f"terc{t}"]["ic"] for t in (1, 2, 3) if f"terc{t}" in row]
    row["survives_atr_control"] = bool(len(ics) == 3 and all(abs(x) >= 0.5 * abs(row["ic_pooled_floored"]) for x in ics)
                                       and len({np.sign(x) for x in ics}) == 1)
    out["atr_tercile_ic"][f] = row
jdump(out, os.path.join(SCRATCH, "f4.json"))
print(f"done {time.time()-t0:.0f}s", flush=True)
