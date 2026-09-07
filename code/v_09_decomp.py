#!/usr/bin/env python3
"""LANE V lane 1 - conceptual: decompose the plan return of the champion's top-10 and show the
objective/decision mismatch (maximise P(hit) => anti-select on the stop distance)."""
import os, json, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
FLOOR=np.log(1e7)
d=pd.read_parquet(os.path.join(SCR,"vbase.parquet"))
d=d[(d.matured_14==1)&(d.log_dv20>=FLOOR)&(d.daily==0)&d.fyear.between(2016,2025)&d.p_logit_rank.notna()].copy()
d["out"]=np.where(d.y_p5_h10==1,"target",np.where(d.exit_k_p5_h10<10,"stop","time"))
res={}
print(f"{'list':12s} {'n':>7s} {'stopdist%':>9s} {'P(hit)':>7s} {'r|hit%':>7s} {'P(stop)':>8s} {'r|stop%':>8s} {'P(time)':>8s} {'r|time%':>8s} {'total%':>7s} {'breakeven p':>11s}")
for nm,sc in (("champion","p_logit_rank"),("ATR rank","p_bench_atr"),("random","p_bench_random"),("all floored",None)):
    x=d if sc is None else d.assign(rk=d.groupby("fdate")[sc].rank(ascending=False,method="first")).query("rk<=10")
    g=x.groupby("out").plan_ret_p5_h10.agg(["mean","size"]); tot=g["size"].sum()
    sh={k:(g.loc[k,"size"]/tot if k in g.index else 0) for k in ("target","stop","time")}
    mn={k:(g.loc[k,"mean"]*100 if k in g.index else 0) for k in ("target","stop","time")}
    sd=float(x.stop_pct_atr.mean()*100)
    be=sd/(5.0+sd)
    row={"n":int(tot),"stop_dist_pct":sd,"p_hit":sh["target"],"r_hit":mn["target"],"p_stop":sh["stop"],
         "r_stop":mn["stop"],"p_time":sh["time"],"r_time":mn["time"],
         "total_pct":float(x.plan_ret_p5_h10.mean()*100),"breakeven_p":be}
    res[nm]=row
    print(f"{nm:12s} {tot:7d} {sd:9.2f} {sh['target']:7.3f} {mn['target']:+7.2f} {sh['stop']:8.3f} {mn['stop']:+8.2f} {sh['time']:8.3f} {mn['time']:+8.2f} {x.plan_ret_p5_h10.mean()*100:+7.3f} {be:11.3f}")
# anti-selection: P(hit) vs stop distance across ATR deciles
d["atr_d"]=pd.qcut(d.atr_pct14.rank(method="first"),10,labels=False)
t=d.groupby("atr_d").agg(atr_pct=("atr_pct14","mean"),stop=("stop_pct_atr","mean"),p_hit=("y_p5_h10","mean"),
                         plan=("plan_ret_p5_h10","mean"),share_top10=("p_logit_rank","size"))
x=d.assign(rk=d.groupby("fdate").p_logit_rank.rank(ascending=False,method="first"))
t["share_of_champ_top10"]=x[x.rk<=10].groupby("atr_d").size()/max((x.rk<=10).sum(),1)
t["breakeven_p"]=t.stop*100/(5.0+t.stop*100)
print("\n--- P(hit) vs the stop distance by ATR decile (the anti-selection) ---")
print(f"{'dec':>3s} {'ATR%':>6s} {'stop%':>6s} {'P(hit)':>7s} {'breakeven':>9s} {'edge p-be':>9s} {'plan%':>7s} {'% of champ top-10':>18s}")
for i,r in t.iterrows():
    print(f"{int(i):3d} {r.atr_pct*100:6.2f} {r.stop*100:6.2f} {r.p_hit:7.3f} {r.breakeven_p:9.3f} {r.p_hit-r.breakeven_p:+9.3f} {r.plan*100:+7.3f} {(r.share_of_champ_top10 if not np.isnan(r.share_of_champ_top10) else 0)*100:17.1f}%")
res["atr_deciles"]=t.reset_index().to_dict("records")
json.dump(res,open(os.path.join(SCR,"v_decomp.json"),"w"),indent=1,default=str)
print("\nwrote v_decomp.json")
