#!/usr/bin/env python3
"""LANE V - controls: (a) is the 'best exit plan' a model property or a plan property?
(b) NaN rates on the live scoring rows. (c) accept-window ranking of every configuration."""
import os, json, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
FLOOR=np.log(1e7)
d=pd.read_parquet(os.path.join(SCR,"vbase.parquet"))
d=d[(d.matured_14==1)&(d.log_dv20>=FLOOR)].copy()
oos=d[(d.daily==0)&d.fyear.between(2016,2025)]
res={}
print("=== exit-plan surface: champion top-10 vs ATR top-10 vs random top-10 vs the whole floored cohort ===")
print(f"{'plan':10s} {'logit':>8s} {'bench_atr':>10s} {'random':>8s} {'all names':>10s}")
tab={}
for T in (3,5,10):
    for H in (5,10,14):
        col=f"plan_ret_p{T}_h{H}"; r={}
        for nm,sc in (("logit","p_logit_rank"),("bench_atr","p_bench_atr"),("random","p_bench_random")):
            x=oos.assign(rk=oos.groupby("fdate")[sc].rank(ascending=False,method="first"))
            r[nm]=float(x[x.rk<=10].dropna(subset=[col]).groupby("fdate")[col].mean().mean()*100)
        r["all"]=float(oos.dropna(subset=[col]).groupby("fdate")[col].mean().mean()*100)
        tab[f"p{T}_h{H}"]=r
        print(f"p{T}%/h{H:<5d} {r['logit']:+8.3f} {r['bench_atr']:+10.3f} {r['random']:+8.3f} {r['all']:+10.3f}")
# buy-and-hold controls (no barriers): r_o1_c10 / r_o1_c14
print(f"\n{'hold':10s} {'logit':>8s} {'bench_atr':>10s} {'random':>8s} {'all names':>10s}")
for col,nm2 in (("r_o1_c10","hold10"),("r_o1_c14","hold14")):
    r={}
    for nm,sc in (("logit","p_logit_rank"),("bench_atr","p_bench_atr"),("random","p_bench_random")):
        x=oos.assign(rk=oos.groupby("fdate")[sc].rank(ascending=False,method="first"))
        r[nm]=float(x[x.rk<=10].dropna(subset=[col]).groupby("fdate")[col].mean().mean()*100)
    r["all"]=float(oos.dropna(subset=[col]).groupby("fdate")[col].mean().mean()*100)
    tab[nm2]=r
    print(f"{nm2:10s} {r['logit']:+8.3f} {r['bench_atr']:+10.3f} {r['random']:+8.3f} {r['all']:+10.3f}")
res["exit_plan_control"]=tab
# spy-relative of the champion top-10 vs all
x=oos.assign(rk=oos.groupby("fdate").p_logit_rank.rank(ascending=False,method="first"))
rel=(x.r_o1_c10-x.spy_ret_10)
res["spy_rel_10d_pct"]={"logit_top10":float(rel[x.rk<=10].groupby(x.fdate[x.rk<=10]).mean().mean()*100),
                        "all_floored":float(rel.groupby(x.fdate).mean().mean()*100)}
print(f"\nSPY-relative 10-session return: champion top-10 {res['spy_rel_10d_pct']['logit_top10']:+.3f}%  all floored names {res['spy_rel_10d_pct']['all_floored']:+.3f}%")
# --- NaN rates on the live scoring rows
import joblib
art=joblib.load(os.path.join(ROOT,"models","final_y_p5_h10.joblib")); feats=art["feats"]
meta=json.load(open(os.path.join(ROOT,"results","scores_meta.json"))); last=pd.Timestamp(meta["as_of"])
row=pd.read_parquet(os.path.join(ROOT,"data","dataset_swing.parquet"),columns=["fdate","symbol"]+feats,filters=[("fdate","==",last)])
na=row[feats].isna()
res["live_nan"]={"rows":int(len(row)),"rows_with_any_nan":int(na.any(axis=1).sum()),
                 "share_rows_any_nan":float(na.any(axis=1).mean()),
                 "worst_features":na.mean().sort_values(ascending=False).head(8).round(4).to_dict()}
print(f"\nlive scoring date {last.date()}: {res['live_nan']['rows_with_any_nan']}/{len(row)} rows carry at least one NaN feature "
      f"({res['live_nan']['share_rows_any_nan']:.1%}); worst: {res['live_nan']['worst_features']}")
json.dump(res,open(os.path.join(SCR,"v_control.json"),"w"),indent=1,default=str)
print("\nwrote v_control.json")
