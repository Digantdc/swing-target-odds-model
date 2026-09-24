"""Q4b — is the STOP the thing that kills the plan? Decompose the exit rules.
Single-barrier plans are exact from mfe/mae (first touch of one barrier), gap-through ignored:
  A target+stop (dataset label)   B target only (no stop)   C stop only (no target)   D time exit only
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_common import *

df = load(["mfe_5", "mfe_10", "mfe_14", "mae_5", "mae_10", "mae_14", "r_o1_c5", "r_o1_c10",
           "r_o1_c14", "r_o1_c1", "px_52wh", "px_sma200", "rs_1m", "log_dv20",
           "plan_ret_p3_h10", "plan_ret_p10_h10"] + LABEL_COLS)
COST = 0.0025
OUT = {"universe": {"rows": int(len(df))},
       "caveat": "B/C are exact single-barrier plans from mfe/mae; fills at the barrier (gap-through ignored, so B/C are marginally optimistic)"}


def variants(g, T=0.05, H=10):
    mfe = g[f"mfe_{H}"].values; mae = g[f"mae_{H}"].values; rc = g[f"r_o1_c{H}"].values
    stop = g["stop_pct_atr"].values
    A = g[f"plan_ret_p{int(T*100)}_h{H}"].values if f"plan_ret_p{int(T*100)}_h{H}" in g else None
    B = np.where(mfe >= T, T, rc) - COST
    C = np.where(mae <= -stop, -stop, rc) - COST
    D = rc - COST
    m = g["mkey"].values
    out = {"A_target_and_stop": boot_mean(A, m, scale=100) if A is not None else None,
           "B_target_only": boot_mean(B, m, scale=100),
           "C_stop_only": boot_mean(C, m, scale=100),
           "D_time_exit_only": boot_mean(D, m, scale=100),
           "n": int(len(g))}
    return out


for fname, fmask in floors(df):
    tag = "floor10" if "10M" in fname else "all2M"
    sub = df[fmask].copy()
    sub["atr_t3"] = date_decile(sub["atr_pct14"].values, sub["dkey"].values, q=3)
    blk = {"label": fname}
    for T, H in [(0.05, 10), (0.03, 10), (0.10, 10), (0.05, 5), (0.05, 14)]:
        key = f"T{int(T*100)}_H{H}"
        blk[key] = {"ALL": variants(sub, T, H)}
        for split in ["TRAIN", "TEST"]:
            blk[key][split] = variants(sub[sub.split == split], T, H)
        for t in [1, 2, 3]:
            blk[key][f"atr_t{t}"] = variants(sub[sub["atr_t3"].values == t], T, H)
        v = blk[key]["ALL"]
        note(f"  [{tag}] {key}: A {v['A_target_and_stop']['est'] if v['A_target_and_stop'] else None} "
             f"B {v['B_target_only']['est']} C {v['C_stop_only']['est']} D {v['D_time_exit_only']['est']}")
    # the owner's real cohort: mega-liquid leaders/pullbacks
    lead = sub[(sub.px_52wh.values >= -0.20) & (sub.px_sma200.values > 0) & (sub.log_dv20.values >= np.log(5e8))]
    blk["owner_cohort_T5_H10"] = {"ALL": variants(lead), "TEST": variants(lead[lead.split == "TEST"])}
    blk["owner_cohort_T5_H5"] = {"ALL": variants(lead, 0.05, 5)}
    blk["owner_cohort_def"] = "within 20% of 52w high, above 200-DMA, >=$500M/day"
    OUT[tag] = blk

write_part("q4b", OUT)
