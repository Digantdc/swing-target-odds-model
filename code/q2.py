"""Q2 — 1-4 week returns: continuation or reversal at the 1-14 day horizon?"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_common import *

FEATS = ["r_2d", "r_5d", "r_10d", "r_21d"]
df = load(FEATS + LABEL_COLS + ["r_63d", "px_sma200"])
note(f"rows {len(df):,}")
OUT = {"universe": {"rows": int(len(df)), "span": f"{df.fdate.min().date()}..{df.fdate.max().date()}"}}


def dec_rows(sub, col, full=True):
    sub = sub.copy(); sub["dec"] = date_decile(sub[col].values, sub["dkey"].values)
    rows = []
    for d, g in sub.groupby("dec"):
        if not np.isfinite(d):
            continue
        o = outcomes(g, extra=full); o["decile"] = int(d)
        o["feat_med"] = round(float(np.nanmedian(g[col].values) * 100), 2)
        rows.append(o)
    return rows


def spread(rows, key):
    a = {r["decile"]: r for r in rows}
    if 1 in a and 10 in a and a[10][key]["est"] is not None:
        return round(a[10][key]["est"] - a[1][key]["est"], 2)
    return None


for fname, fmask in floors(df):
    tag = "floor10" if "10M" in fname else "all2M"
    sub_all = df[fmask]
    blk = {"label": fname, "n": int(len(sub_all)), "deciles": {}, "spreads": {}, "ic": {}, "blocks": {}}
    for f in FEATS:
        blk["deciles"][f] = {"ALL": dec_rows(sub_all, f, full=(f == "r_5d"))}
        sp = {"ALL": {k: spread(blk["deciles"][f]["ALL"], k)
                      for k in ["p5_h10", "ret_p5_h10", "p10_h14", "ret_p10_h14", "p3_h5"]}}
        for split in ["TRAIN", "TEST"]:
            s = sub_all[sub_all.split == split]
            r = dec_rows(s, f, full=False)
            blk["deciles"][f][split] = [x for x in r if x["decile"] in (1, 5, 10)]
            sp[split] = {k: spread(r, k) for k in ["p5_h10", "ret_p5_h10"]}
        blk["spreads"][f] = sp
        blk["ic"][f] = {sp2: per_date_ic(s2[f].values, s2["plan_ret_p5_h10"].values,
                                         s2["dkey"].values, s2["mkey"].values)
                        for sp2, s2 in [("ALL", sub_all), ("TRAIN", sub_all[sub_all.split == "TRAIN"]),
                                        ("TEST", sub_all[sub_all.split == "TEST"])]}
        # 2-year block stability of the top-decile ("buy last week's winners") plan return
        s2 = sub_all.copy(); s2["blk"] = blocks(s2)
        bb = {}
        for b, g in s2[s2.blk != ""].groupby("blk"):
            r = dec_rows(g, f, full=False)
            a = {x["decile"]: x for x in r}
            if 10 in a:
                bb[b] = {"top_ret": a[10]["ret_p5_h10"]["est"], "top_p5_h10": a[10]["p5_h10"]["est"],
                         "spread_ret": spread(r, "ret_p5_h10")}
        blk["blocks"][f] = bb
        note(f"  [{tag}] {f}: D10-D1 p5_h10 {sp['ALL']['p5_h10']}pp ret {sp['ALL']['ret_p5_h10']}pp "
             f"| TRAIN {sp['TRAIN']['ret_p5_h10']} TEST {sp['TEST']['ret_p5_h10']} "
             f"| IC {blk['ic'][f]['ALL']['est']}")
    # explicit "buy last week's winners" cell: top-decile r_5d, absolute economics
    s = sub_all.copy(); s["d5"] = date_decile(s["r_5d"].values, s["dkey"].values)
    win = s[s.d5 == 10]; los = s[s.d5 == 1]; mid = s[(s.d5 >= 5) & (s.d5 <= 6)]
    blk["winners_vs_losers"] = {}
    for nm, g in [("winners_D10_r5d", win), ("losers_D1_r5d", los), ("middle_D5-6", mid), ("cohort_all", sub_all)]:
        e = {"ALL": outcomes(g)}
        for split in ["TRAIN", "TEST"]:
            gg = g[g.split == split]
            if len(gg) > 2000:
                e[split] = outcomes(gg, extra=False)
        blk["winners_vs_losers"][nm] = e
    # trend interaction: winners inside vs outside an uptrend
    if "px_sma200" in s.columns:
        up = s.px_sma200 > 0
        blk["winners_by_trend"] = {
            "D10_r5d_above_sma200": outcomes(s[(s.d5 == 10) & up], extra=False),
            "D10_r5d_below_sma200": outcomes(s[(s.d5 == 10) & ~up], extra=False),
            "D1_r5d_above_sma200": outcomes(s[(s.d5 == 1) & up], extra=False),
            "D1_r5d_below_sma200": outcomes(s[(s.d5 == 1) & ~up], extra=False)}
    OUT[tag] = blk

write_part("q2", OUT)
