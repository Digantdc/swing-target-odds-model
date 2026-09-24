"""Q4 — holding window: (T,H) surface, when targets get hit, marginal value of days 1-5 / 6-10 / 11-14."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_common import *

T_ = [3, 5, 10]; H_ = [5, 10, 14]
lab = [f"{p}_{h}" for p in ["y_p3", "y_p5", "y_p10"] for h in ["h5", "h10", "h14"]]
cols = []
for t in T_:
    for h in H_:
        cols += [f"y_p{t}_h{h}", f"plan_ret_p{t}_h{h}", f"exit_k_p{t}_h{h}"]
cols += ["mfe_5", "mfe_10", "mfe_14", "mae_5", "mae_10", "mae_14",
         "r_o1_c1", "r_o1_c5", "r_o1_c10", "r_o1_c14", "y_p5_h10_fix5", "plan_ret_p5_h10_fix5",
         "px_52wh", "px_sma200", "rs_1m"]
df = load(cols)
note(f"rows {len(df):,}")
OUT = {"universe": {"rows": int(len(df)), "span": f"{df.fdate.min().date()}..{df.fdate.max().date()}"}}


def surface(g):
    s = {}
    for t in T_:
        for h in H_:
            tag = f"p{t}_h{h}"
            m = g["mkey"].values
            hit = boot_mean(g[f"y_{tag}"].values, m, scale=100)
            ret = boot_mean(g[f"plan_ret_{tag}"].values, m, scale=100)
            ek = g[f"exit_k_{tag}"].values
            y = g[f"y_{tag}"].values
            thr = -(g["stop_pct_atr"].values + 0.0025) + 1e-6
            stop = (y == 0) & (g[f"plan_ret_{tag}"].values <= thr)
            # per-day-of-exposure return: mean plan return / mean days held
            days = float(np.nanmean(ek))
            s[tag] = {"hit_pct": hit, "ret_pp": ret, "stop_pct": boot_mean(stop.astype(float), m, scale=100),
                      "mean_days_held": round(days, 2),
                      "ret_per_day_bp": round(ret["est"] * 100 / max(days, 1e-9), 2) if ret["est"] is not None else None,
                      "med_hit_day": float(np.nanmedian(ek[y == 1])) if (y == 1).any() else None}
    return s


for fname, fmask in floors(df):
    tag = "floor10" if "10M" in fname else "all2M"
    sub = df[fmask].copy()
    sub["atr_t3"] = date_decile(sub["atr_pct14"].values, sub["dkey"].values, q=3)
    blk = {"label": fname, "n": int(len(sub))}
    blk["surface"] = {"ALL": surface(sub)}
    for split in ["TRAIN", "TEST"]:
        blk["surface"][split] = surface(sub[sub.split == split])
    note(f"  [{tag}] surface done")
    # per ATR tercile
    blk["surface_by_atr"] = {}
    for t in [1, 2, 3]:
        g = sub[sub["atr_t3"].values == t]
        blk["surface_by_atr"][f"atr_t{t}"] = {
            "atr_med_pct": round(float(np.nanmedian(g.atr_pct14.values) * 100), 2),
            "ALL": surface(g),
            "TEST": surface(g[g.split == "TEST"])}
        note(f"  [{tag}] atr_t{t} surface done")
    # marginal value of days: MFE/MAE and close-to-close by horizon
    marg = {}
    for t in [1, 2, 3]:
        g = sub[sub["atr_t3"].values == t]
        m = g["mkey"].values
        marg[f"atr_t{t}"] = {
            "mfe": {h: boot_mean(g[f"mfe_{h}"].values, m, scale=100) for h in [5, 10, 14]},
            "mae": {h: boot_mean(g[f"mae_{h}"].values, m, scale=100) for h in [5, 10, 14]},
            "r_o1_c": {h: boot_mean(g[f"r_o1_c{h}"].values, m, scale=100) for h in [1, 5, 10, 14]},
            "med_mfe": {h: boot_median(g[f"mfe_{h}"].values, m, scale=100) for h in [5, 10, 14]},
            "med_mae": {h: boot_median(g[f"mae_{h}"].values, m, scale=100) for h in [5, 10, 14]}}
        # exit-day distribution for T=5, H=14: share of the eventual +5% hits landing in each window
        ek = g["exit_k_p5_h14"].values; y = g["y_p5_h14"].values
        thr = -(g["stop_pct_atr"].values + 0.0025) + 1e-6
        stop = (y == 0) & (g["plan_ret_p5_h14"].values <= thr)
        n = len(g)
        marg[f"atr_t{t}"]["exit_windows_pct_of_all"] = {
            "hit_d1_5": round(100 * float(((y == 1) & (ek <= 5)).sum()) / n, 2),
            "hit_d6_10": round(100 * float(((y == 1) & (ek > 5) & (ek <= 10)).sum()) / n, 2),
            "hit_d11_14": round(100 * float(((y == 1) & (ek > 10)).sum()) / n, 2),
            "stop_d1_5": round(100 * float((stop & (ek <= 5)).sum()) / n, 2),
            "stop_d6_10": round(100 * float((stop & (ek > 5) & (ek <= 10)).sum()) / n, 2),
            "stop_d11_14": round(100 * float((stop & (ek > 10)).sum()) / n, 2),
            "timeout_d14": round(100 * float(((y == 0) & ~stop).sum()) / n, 2)}
        marg[f"atr_t{t}"]["hit_share_of_hits_by_day1_5"] = round(
            100 * float(((y == 1) & (ek <= 5)).sum()) / max(float((y == 1).sum()), 1), 1)
    blk["marginal_days"] = marg
    # fixed -5% stop variant vs ATR stop (H=10, T=5)
    m = sub["mkey"].values
    blk["stop_variant"] = {
        "atr_stop_1.5x": {"hit": boot_mean(sub["y_p5_h10"].values, m, scale=100),
                          "ret": boot_mean(sub["plan_ret_p5_h10"].values, m, scale=100)},
        "fixed_5pct": {"hit": boot_mean(sub["y_p5_h10_fix5"].values, m, scale=100),
                       "ret": boot_mean(sub["plan_ret_p5_h10_fix5"].values, m, scale=100)}}
    OUT[tag] = blk

write_part("q4", OUT)
