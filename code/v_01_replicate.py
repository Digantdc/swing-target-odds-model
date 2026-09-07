#!/usr/bin/env python3
"""LANE V lane 3 - independent replication of the headline walk-forward numbers.
Own code; nothing imported from code/wf_swing.py."""
import os, json, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
FLOOR=np.log(1e7)
d=pd.read_parquet(os.path.join(SCR,"vbase.parquet"))

def topk(df,scol,K=10,ycol="y_p5_h10",rcol="plan_ret_p5_h10",floor=True,nb=300,seed=7,ci=True):
    x=df[df.log_dv20>=FLOOR] if floor else df
    x=x[x[scol].notna()]
    if x.empty: return {}
    rk=x.groupby("fdate")[scol].rank(ascending=False,method="first")
    top=x[rk<=K]
    pd_=top.groupby("fdate").agg(prec=(ycol,"mean"),ret=(rcol,"mean"),n=(ycol,"size"))
    base=x.groupby("fdate")[ycol].mean().reindex(pd_.index)
    baser=x.groupby("fdate")[rcol].mean().reindex(pd_.index)
    o={"days":int(len(pd_)),"prec":float(pd_.prec.mean()),"base":float(base.mean()),
       "lift":float(pd_.prec.mean()/max(base.mean(),1e-9)),"ret_mean":float(pd_.ret.mean()),
       "ret_median":float(top[rcol].median()),"base_ret":float(baser.mean())}
    if ci:
        mo=pd_.index.to_period("M"); grp=[pd_[mo==m] for m in mo.unique()]
        rng=np.random.RandomState(seed); r=np.empty(nb); p=np.empty(nb)
        for b in range(nb):
            pick=rng.randint(0,len(grp),len(grp)); s=pd.concat([grp[i] for i in pick])
            r[b]=s.ret.mean(); p[b]=s.prec.mean()
        o["ret_ci"]=[float(np.percentile(r,2.5)),float(np.percentile(r,97.5))]
        o["prec_ci"]=[float(np.percentile(p,2.5)),float(np.percentile(p,97.5))]
    return o

wf=json.load(open(os.path.join(ROOT,"results","walkforward_swing.json")))
out={"tolerance":{"prec":0.002,"ret_pp":0.02,"lift":0.01},"configs":{}}
for cfg in ("logit_rank","bench_atr"):
    sc=f"p_{cfg}"
    oos=d[(d.matured_14==1)&(d.daily==0)&(d.fyear.between(2016,2025))&d[sc].notna()]
    acc=d[(d.matured_14==1)&(d.daily==1)&(d.fdate>="2025-09-01")&(d.fdate<="2026-08-14")&d[sc].notna()]
    rep={"pooled":topk(oos,sc),"accept":topk(acc,sc),"years":{}}
    for y,g in oos.groupby("fyear"):
        rep["years"][str(y)]=topk(g,sc,ci=False)
    dev=wf[cfg]
    cmp={"pooled":{},"years":{}}
    dp=dev["pooled"]["floored"]["top10"]; rp=rep["pooled"]
    for k in ("prec","base","lift","ret_mean","days"):
        cmp["pooled"][k]={"dev":dp.get(k),"val":rp.get(k),"diff":(rp.get(k)-dp.get(k)) if dp.get(k) is not None else None}
    cmp["pooled"]["ret_ci"]={"dev":dp.get("ret_ci"),"val":rp.get("ret_ci")}
    da=dev["folds"]["accept"]["floored"]["top10"]
    cmp["accept"]={k:{"dev":da.get(k),"val":rep["accept"].get(k),"diff":rep["accept"].get(k)-da.get(k)} for k in ("prec","base","ret_mean","days")}
    for y in map(str,range(2016,2026)):
        dy=dev["folds"][y]["floored"]["top10"]; vy=rep["years"][y]
        cmp["years"][y]={k:{"dev":dy.get(k),"val":vy.get(k),"diff":vy.get(k)-dy.get(k)} for k in ("prec","base","ret_mean","days")}
    out["configs"][cfg]={"replication":rep,"compare":cmp}
    print(f"\n=== {cfg} ===")
    print(f"pooled  dev prec {dp['prec']:.4f} ret {dp['ret_mean']*100:+.3f}% days {dp['days']}")
    print(f"pooled  val prec {rp['prec']:.4f} ret {rp['ret_mean']*100:+.3f}% days {rp['days']}  "
          f"| dprec {rp['prec']-dp['prec']:+.5f} dret {(rp['ret_mean']-dp['ret_mean'])*100:+.4f}pp")
    print(f"pooled CI dev {[round(z*100,3) for z in dp['ret_ci']]} val {[round(z*100,3) for z in rp['ret_ci']]}")
    print(f"accept  dev prec {da['prec']:.4f} ret {da['ret_mean']*100:+.3f}% | val prec {rep['accept']['prec']:.4f} ret {rep['accept']['ret_mean']*100:+.3f}%")
    for y in map(str,range(2016,2026)):
        c=cmp["years"][y]
        print(f"  {y} prec dev {c['prec']['dev']:.4f} val {c['prec']['val']:.4f} ({c['prec']['diff']:+.5f}) | "
              f"ret dev {c['ret_mean']['dev']*100:+.3f}% val {c['ret_mean']['val']*100:+.3f}% ({c['ret_mean']['diff']*100:+.4f}pp) | days {c['days']['dev']}/{c['days']['val']}")
json.dump(out,open(os.path.join(SCR,"v_replication.json"),"w"),indent=1,default=str)
print("\nwrote v_replication.json")
