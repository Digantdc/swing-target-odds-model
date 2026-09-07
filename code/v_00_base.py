#!/usr/bin/env python3
"""LANE V - build a compact validation base: dataset columns needed + champion/benchmark OOS preds."""
import os, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
os.makedirs(SCR,exist_ok=True)
LAB=[f"{p}_{t}" for t in ["p3_h5","p3_h10","p3_h14","p5_h5","p5_h10","p5_h14","p10_h5","p10_h10","p10_h14"] for p in ("y","plan_ret")]
COLS=["fdate","symbol","sector","log_dv20","log_price","atr_pct14","matured_14","daily","entry_open",
      "ew_r_63d","vix","vix_missing","earn_window","px_52wh","rs_1m","accel","mfe_10","mae_10","r_o1_c10",
      "spy_ret_10","stop_pct_atr","exit_k_p5_h10","y_p5_h10_fix5","plan_ret_p5_h10_fix5","r_o1_c14","n_fwd_bars"]+LAB
ds=pd.read_parquet(os.path.join(ROOT,"data","dataset_swing.parquet"),columns=COLS)
ds=ds.sort_values(["fdate","symbol"]).reset_index(drop=True)
print("dataset",ds.shape)
for cfg in ("logit_rank","bench_atr","bench_random","xgb_reg_rank_from2016","bench_accel","xgb_rank"):
    p=pd.read_parquet(os.path.join(ROOT,"validation","wf_preds",f"{cfg}.parquet"))
    p=p.rename(columns={"pred":f"p_{cfg}"})
    ds=ds.merge(p,on=["fdate","symbol"],how="left")
    print(cfg,"merged non-null",int(ds[f"p_{cfg}"].notna().sum()))
keep=ds[["p_logit_rank","p_bench_atr"]].notna().any(axis=1)
ds=ds[keep].reset_index(drop=True)
ds["fyear"]=ds.fdate.dt.year
ds.to_parquet(os.path.join(SCR,"vbase.parquet"),index=False)
print("wrote vbase",ds.shape, ds.fdate.min(), ds.fdate.max())
