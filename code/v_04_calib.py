#!/usr/bin/env python3
"""LANE V lane 5 - calibration from the raw OOS predictions (own computation)."""
import os, json, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
FLOOR=np.log(1e7)
d=pd.read_parquet(os.path.join(SCR,"vbase.parquet"))
d=d[(d.matured_14==1)&d.p_logit_rank.notna()&(d.log_dv20>=FLOOR)]
oos=d[(d.daily==0)&d.fyear.between(2016,2025)]
acc=d[(d.daily==1)&(d.fdate>="2025-09-01")&(d.fdate<="2026-08-14")]
res={}
def rel(x,tag):
    p=x.p_logit_rank.values; y=x.y_p5_h10.values
    q=pd.qcut(pd.Series(p).rank(method="first"),10,labels=False)
    t=pd.DataFrame({"p":p,"y":y,"q":q}).groupby("q").agg(pred=("p","mean"),obs=("y","mean"),n=("y","size"))
    ece=float((t.n/t.n.sum()*(t.pred-t.obs).abs()).sum())
    br=float(np.mean((p-y)**2)); base=float(y.mean()); br0=float(np.mean((base-y)**2))
    return {"tag":tag,"n":int(len(x)),"base":base,"brier":br,"brier_ref":br0,"brier_skill":float(1-br/br0),
            "ece":ece,"top_decile_pred":float(t.pred.iloc[-1]),"top_decile_obs":float(t.obs.iloc[-1]),
            "top_decile_ratio":float(t.pred.iloc[-1]/max(t.obs.iloc[-1],1e-9)),
            "slope":float(np.polyfit(t.pred,t.obs,1)[0]),"bins":t.reset_index().to_dict("records")}
res["pooled_wf"]=rel(oos,"pooled_wf"); res["accept"]=rel(acc,"accept")
res["by_year"]={}
print(f"{'seg':8s} {'n':>9s} {'base':>6s} {'BSS':>7s} {'ECE':>6s} {'top-dec pred/obs':>18s} {'slope':>6s}")
for y,g in oos.groupby("fyear"):
    r=rel(g,str(y)); res["by_year"][str(y)]=r
    print(f"{y:<8} {r['n']:9d} {r['base']:6.3f} {r['brier_skill']:+7.4f} {r['ece']:6.4f} {r['top_decile_pred']:8.3f}/{r['top_decile_obs']:.3f} ({r['top_decile_ratio']:.2f}) {r['slope']:6.2f}")
for k in ("pooled_wf","accept"):
    r=res[k]
    print(f"{k:8s} {r['n']:9d} {r['base']:6.3f} {r['brier_skill']:+7.4f} {r['ece']:6.4f} {r['top_decile_pred']:8.3f}/{r['top_decile_obs']:.3f} ({r['top_decile_ratio']:.2f}) {r['slope']:6.2f}")

# --- lift bands: do the champion.json bands hold in the acceptance window and per year?
bands=json.load(open(os.path.join(ROOT,"results","champion.json")))["lift_bands"]
def band_check(x,tag):
    x=x.copy(); x["rp"]=x.groupby("fdate").p_logit_rank.rank(ascending=False,pct=True)
    base=x.groupby("fdate").y_p5_h10.mean().mean()
    out=[]
    for b in bands:
        s=x[x.rp<=b["upto"]]
        if s.empty: continue
        pr=s.groupby("fdate").y_p5_h10.mean().mean(); rt=s.groupby("fdate").plan_ret_p5_h10.mean().mean()
        out.append({"band":b["label"],"card_lift":b["lift_median"],"val_lift":float(pr/base),
                    "card_prec":b["prec_median"],"val_prec":float(pr),
                    "card_ret_pct":b.get("accept_ret_pct") if tag=="accept" else b["ret_median_pct"],
                    "val_ret_pct":float(rt*100),"n":int(len(s))})
    print(f"\n--- lift bands, {tag} (base {base:.3f}) ---")
    print(f"{'band':9s} {'card lift':>9s} {'val lift':>9s} {'card prec':>9s} {'val prec':>9s} {'card ret%':>9s} {'val ret%':>9s}")
    for r in out: print(f"{r['band']:9s} {r['card_lift']:9.2f} {r['val_lift']:9.2f} {r['card_prec']:9.3f} {r['val_prec']:9.3f} {r['card_ret_pct']:+9.2f} {r['val_ret_pct']:+9.2f}")
    return out
res["bands_accept"]=band_check(acc,"accept")
res["bands_wf"]=band_check(oos,"walk-forward pooled")
json.dump(res,open(os.path.join(SCR,"v_calib.json"),"w"),indent=1,default=str)
print("\nwrote v_calib.json")
