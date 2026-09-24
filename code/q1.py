"""Q1 — Is the dashboard's Accel (RS 1m - RS 6m) alone a useful ranking for the owner's plan?"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_common import *

FEATS = ["accel", "atr_pct14", "rs_1m", "rs_3m", "mom_score", "rvol_21"]
df = load(FEATS + LABEL_COLS + ["rs_6m", "px_52wh"])
note(f"rows {len(df):,} dates {df.dkey.nunique():,} names {df.symbol.nunique():,} "
     f"{df.fdate.min().date()}..{df.fdate.max().date()}")

OUT = {"universe": {"rows": int(len(df)), "dates": int(df.dkey.nunique()),
                    "names": int(df.symbol.nunique()),
                    "span": f"{df.fdate.min().date()}..{df.fdate.max().date()}",
                    "path": data_path()}}


def decile_rows(sub, col, full=True):
    """Within-date deciles of col inside sub; returns a compact row list."""
    sub = sub.copy()
    sub["dec"] = date_decile(sub[col].values, sub["dkey"].values)
    rows = []
    for d, g in sub.groupby("dec"):
        if not np.isfinite(d):
            continue
        o = outcomes(g, extra=full)
        o["decile"] = int(d)
        o["feat_med"] = round(float(np.nanmedian(g[col].values)), 4)
        rows.append(o)
    return rows


def spread(rows, key):
    """D10 - D1 in pp."""
    a = {r["decile"]: r for r in rows}
    if 1 in a and 10 in a and a[10][key]["est"] is not None:
        return round(a[10][key]["est"] - a[1][key]["est"], 2)
    return None


for fname, fmask in floors(df):
    sub_all = df[fmask]
    tag = "floor10" if "10M" in fname else "all2M"
    blk = {"label": fname, "n": int(len(sub_all))}
    # --- full decile table for accel (ALL / TRAIN / TEST)
    blk["accel_deciles"] = {}
    for split in ["ALL", "TRAIN", "TEST"]:
        s = sub_all if split == "ALL" else sub_all[sub_all.split == split]
        if len(s) < 5000:
            continue
        blk["accel_deciles"][split] = decile_rows(s, "accel", full=(split == "ALL"))
    # --- comparison features: spreads only
    cmp_blk = {}
    for f in FEATS:
        r_all = decile_rows(sub_all, f, full=False)
        e = {"ALL": {"p5_h10": spread(r_all, "p5_h10"), "ret_p5_h10": spread(r_all, "ret_p5_h10"),
                     "p10_h14": spread(r_all, "p10_h14"), "ret_p10_h14": spread(r_all, "ret_p10_h14")}}
        for split in ["TRAIN", "TEST"]:
            s = sub_all[sub_all.split == split]
            if len(s) < 5000:
                continue
            r = decile_rows(s, f, full=False)
            e[split] = {"p5_h10": spread(r, "p5_h10"), "ret_p5_h10": spread(r, "ret_p5_h10")}
        if f == "accel":
            e["deciles_top_bottom"] = {str(x["decile"]): x for x in r_all if x["decile"] in (1, 10)}
        cmp_blk[f] = e
        note(f"  [{tag}] {f}: D10-D1 p5_h10 {e['ALL']['p5_h10']}pp ret {e['ALL']['ret_p5_h10']}pp")
    blk["feature_spreads"] = cmp_blk
    # --- rank IC
    ic = {}
    for f in FEATS:
        ic[f] = {}
        for split in ["ALL", "TRAIN", "TEST"]:
            s = sub_all if split == "ALL" else sub_all[sub_all.split == split]
            if len(s) < 5000:
                continue
            ic[f][split] = {
                "vs_plan_ret_p5_h10": per_date_ic(s[f].values, s["plan_ret_p5_h10"].values,
                                                  s["dkey"].values, s["mkey"].values),
                "vs_r_o1_c10": per_date_ic(s[f].values, s["r_o1_c10"].values,
                                           s["dkey"].values, s["mkey"].values)}
        note(f"  [{tag}] IC {f}: plan {ic[f]['ALL']['vs_plan_ret_p5_h10']['est']} "
             f"r10 {ic[f]['ALL']['vs_r_o1_c10']['est']}")
    blk["rank_ic"] = ic
    # --- 2-D: accel tercile x ATR tercile
    s = sub_all.copy()
    s["at"] = date_decile(s["atr_pct14"].values, s["dkey"].values, q=3)
    s["ac"] = date_decile(s["accel"].values, s["dkey"].values, q=3)
    grid = []
    for (a, c), g in s.groupby(["at", "ac"]):
        if not (np.isfinite(a) and np.isfinite(c)):
            continue
        o = outcomes(g, extra=False)
        o["atr_tercile"] = int(a); o["accel_tercile"] = int(c)
        o["atr_med"] = round(float(np.nanmedian(g.atr_pct14.values) * 100), 2)
        grid.append(o)
    blk["accel_x_atr"] = grid
    # --- 2-year block stability of the accel D10-D1 spread
    s2 = sub_all.copy(); s2["blk"] = blocks(s2)
    bs = {}
    for b, g in s2[s2.blk != ""].groupby("blk"):
        if len(g) < 3000:
            continue
        r = decile_rows(g, "accel", full=False)
        bs[b] = {"p5_h10": spread(r, "p5_h10"), "ret_p5_h10": spread(r, "ret_p5_h10"), "n": int(len(g))}
    blk["accel_blocks"] = bs
    OUT[tag] = blk

write_part("q1", OUT)
