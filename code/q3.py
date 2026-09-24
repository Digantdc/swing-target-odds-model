"""Q3 — good business (leaders near highs) vs beaten-down / turnaround, defined from price data."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_common import *

df = load(["px_52wh", "px_ath", "px_sma50", "px_sma200", "rs_1m", "rs_3m", "rs_6m", "accel",
           "atr_pct14", "log_dv20"] + LABEL_COLS)
note(f"rows {len(df):,}")
OUT = {"universe": {"rows": int(len(df)), "span": f"{df.fdate.min().date()}..{df.fdate.max().date()}"}}

# top-decile liquidity is defined WITHIN each date (a $-volume threshold is not comparable across 28 years)
df["dv_dec"] = date_decile(df["log_dv20"].values, df["dkey"].values)


def buckets(d):
    h = d.px_52wh.values; s200 = d.px_sma200.values; s50 = d.px_sma50.values
    r1 = d.rs_1m.values; ath = d.px_ath.values; dvd = d.dv_dec.values
    return {
        "a_leaders_near_high": (h >= -0.08) & (s200 > 0),
        "b_pullback_in_uptrend": (h >= -0.20) & (h < -0.08) & (s200 > 0),
        "c_deep_drawdown": (h <= -0.40),
        "d_turnaround_bounced": (h <= -0.30) & (r1 >= 0.6),
        "e_megaliquid_10_30_below_ath": (dvd == 10) & (ath <= -0.10) & (ath >= -0.30) & (r1 >= 0.5),
        "x_cohort_all": np.ones(len(d), bool),
        "f_leaders_above_sma50_too": (h >= -0.08) & (s200 > 0) & (s50 > 0),
        "g_deep_dd_no_bounce": (h <= -0.40) & (r1 < 0.4),
    }


for fname, fmask in floors(df):
    tag = "floor10" if "10M" in fname else "all2M"
    sub = df[fmask].copy()
    B = buckets(sub)
    blk = {"label": fname, "n": int(len(sub)), "buckets": {}}
    for name, m in B.items():
        g = sub[m]
        if len(g) < 500:
            continue
        e = {"ALL": outcomes(g)}
        e["ALL"]["share_of_universe_pct"] = round(100 * len(g) / len(sub), 2)
        for split in ["TRAIN", "TEST"]:
            gg = g[g.split == split]
            if len(gg) > 1000:
                e[split] = outcomes(gg, extra=True)
        g2 = g.copy(); g2["blk"] = blocks(g2)
        e["blocks"] = {}
        for b, gg in g2[g2.blk != ""].groupby("blk"):
            if len(gg) > 500:
                o = outcomes(gg, extra=False)
                e["blocks"][b] = {"ret_p5_h10": o["ret_p5_h10"]["est"], "p5_h10": o["p5_h10"]["est"], "n": int(len(gg))}
        blk["buckets"][name] = e
        a = e["ALL"]
        note(f"  [{tag}] {name}: n={a['n']:,} P5/10={a['p5_h10']['est']}% "
             f"ret={a['ret_p5_h10']['est']}pp [{a['ret_p5_h10']['lo']},{a['ret_p5_h10']['hi']}] "
             f"stop={a['stop_share_p5_h10']['est']}% atr={a['atr_pct14']}%")
    # ATR-matched contrast: leaders vs deep drawdown inside the same within-date ATR tercile
    sub["atr_t3"] = date_decile(sub["atr_pct14"].values, sub["dkey"].values, q=3)
    mm = {}
    for nm in ["a_leaders_near_high", "c_deep_drawdown", "d_turnaround_bounced", "e_megaliquid_10_30_below_ath"]:
        for t in [1, 2, 3]:
            g = sub[B[nm] & (sub["atr_t3"].values == t)]
            if len(g) > 1000:
                o = outcomes(g, extra=False)
                mm[f"{nm}|atr_t{t}"] = {"n": o["n"], "p5_h10": o["p5_h10"], "ret_p5_h10": o["ret_p5_h10"],
                                        "p10_h14": o["p10_h14"], "ret_p10_h14": o["ret_p10_h14"]}
    blk["atr_matched"] = mm
    OUT[tag] = blk

write_part("q3", OUT)
