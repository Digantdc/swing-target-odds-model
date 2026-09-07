#!/usr/bin/env python3
"""LANE V lane 6 - robustness / sensitivity grid + multiple-testing correction."""
import os, json, itertools, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
d=pd.read_parquet(os.path.join(SCR,"vbase.parquet"))
d=d[(d.matured_14==1)&d.p_logit_rank.notna()].copy()
d["gap"]=d.entry_open/np.exp(d.log_price)-1
d["veto"]=d.gap>=d.atr_pct14                      # gap-up >= 1x ATR at the open -> skip
PLANS=[(t,h) for t in (3,5,10) for h in (5,10,14)]
res={"cells":[]}
def mb_ci(s,nb=2000,seed=13):
    mo=s.index.to_period("M"); g=[s[mo==m].values for m in mo.unique()]
    rng=np.random.RandomState(seed); o=np.empty(nb)
    for b in range(nb):
        p=rng.randint(0,len(g),len(g)); o[b]=np.concatenate([g[i] for i in p]).mean()
    return float(np.percentile(o,2.5)),float(np.percentile(o,97.5))
for era,mask in (("wf",(d.daily==0)&d.fyear.between(2016,2025)),
                 ("accept",(d.daily==1)&(d.fdate>="2025-09-01")&(d.fdate<="2026-08-14"))):
    base=d[mask]
    for floor_m,fl in ((10,np.log(1e7)),(50,np.log(5e7))):
        for filt in ("none","gapveto","regime","both"):
            x=base[base.log_dv20>=fl]
            if filt in ("gapveto","both"): x=x[~x.veto]
            if filt in ("regime","both"): x=x[x.ew_r_63d>0]
            if len(x)<1000: continue
            x=x.assign(rk=x.groupby("fdate").p_logit_rank.rank(ascending=False,method="first"))
            for K in (5,10,20):
                t=x[x.rk<=K]
                for (T,H) in PLANS:
                    col=f"plan_ret_p{T}_h{H}"; yc=f"y_p{T}_h{H}"
                    s=t.dropna(subset=[col]).groupby("fdate")[col].mean()
                    if len(s)<20: continue
                    for cost in (0.0010,0.0025,0.0050):
                        adj=s+0.0025-cost
                        res["cells"].append({"era":era,"floor_m":floor_m,"filter":filt,"K":K,"T":T,"H":H,
                            "cost_bp":int(cost*1e4),"days":int(len(adj)),"ret_pct":float(adj.mean()*100),
                            "se_pct":float(adj.std()/np.sqrt(len(adj))*100),
                            "t":float(adj.mean()/max(adj.std()/np.sqrt(len(adj)),1e-12))})
C=pd.DataFrame(res["cells"])
print(f"cells evaluated: {len(C)}  (wf {int((C.era=='wf').sum())}, accept {int((C.era=='accept').sum())})")
wf=C[C.era=="wf"].sort_values("ret_pct",ascending=False)
print("\n=== top 12 walk-forward cells by mean net plan return ===")
print(wf.head(12).to_string(index=False,float_format=lambda v:f"{v:.3f}"))
print("\n=== worst 5 walk-forward cells (reverse stress) ===")
print(wf.tail(5).to_string(index=False,float_format=lambda v:f"{v:.3f}"))
acc=C[C.era=="accept"].sort_values("ret_pct",ascending=False)
print("\n=== top 6 acceptance-window cells ===")
print(acc.head(6).to_string(index=False,float_format=lambda v:f"{v:.3f}"))
# one-factor-at-a-time around the owner's plan (base = floor 10, none, K10, p5h10, 25bp)
b=C[(C.era=="wf")&(C.floor_m==10)&(C["filter"]=="none")&(C.K==10)&(C["T"]==5)&(C["H"]==10)&(C.cost_bp==25)]
print(f"\nbase cell (owner's plan): {float(b.ret_pct.iloc[0]):+.3f}% t={float(b.t.iloc[0]):+.2f} days {int(b["days"].iloc[0])}")
oat=[]
for k,vals in (("cost_bp",(10,25,50)),("floor_m",(10,50)),("K",(5,10,20)),("filter",("none","gapveto","regime","both"))):
    for v in vals:
        q=dict(era="wf",floor_m=10,K=10,T=5,H=10,cost_bp=25); q["filter"]="none"; q[k]=v
        r=C[(C.era=="wf")&(C.floor_m==q["floor_m"])&(C["filter"]==q["filter"])&(C.K==q["K"])&(C["T"]==5)&(C["H"]==10)&(C.cost_bp==q["cost_bp"])]
        if len(r): oat.append({"factor":k,"value":v,"ret_pct":float(r.ret_pct.iloc[0]),"t":float(r.t.iloc[0])})
print("\n=== one-factor sensitivity around the owner's plan (walk-forward) ===")
for o in oat: print(f"  {o['factor']:8s} = {str(o['value']):8s}  ret {o['ret_pct']:+.3f}%  t {o['t']:+.2f}")
res["oat"]=oat
# plan surface at base floor/K/cost
print("\n=== plan surface (floor $10M, K=10, cost 25bp, no filter), walk-forward mean net plan return % ===")
srf=wf[(wf.floor_m==10)&(wf["filter"]=="none")&(wf.K==10)&(wf.cost_bp==25)].pivot(index="T",columns="H",values="ret_pct")
print(srf.to_string(float_format=lambda v:f"{v:+.3f}"))
res["surface_wf"]=srf.to_dict()
# multiple testing
M=len(C); thr=np.sqrt(2*np.log(M))
best=wf.iloc[0]
lo,hi=mb_ci(None) if False else (None,None)
print(f"\nmultiple testing: M = {M} cells; sqrt(2 ln M) = {thr:.2f} s.e.; Bonferroni two-sided z = {abs(round(float(__import__('scipy.stats',fromlist=['norm']).norm.ppf(0.025/M)),2))}")
print(f"best walk-forward cell t = {best.t:+.2f}  -> {'SURVIVES' if abs(best.t)>thr else 'does NOT survive'} the deflation threshold")
res["multiple_testing"]={"M":int(M),"sqrt2lnM":float(thr),"best_cell":best.to_dict(),
                         "best_t":float(best.t),"survives":bool(abs(best.t)>thr)}
# CI for the few positive cells with the largest t
pos=wf[(wf.ret_pct>0)].sort_values("t",ascending=False).head(5)
res["positive_cells_ci"]=[]
for _,r in pos.iterrows():
    x=d[(d.daily==0)&d.fyear.between(2016,2025)&(d.log_dv20>=np.log(r.floor_m*1e6))]
    if r["filter"] in ("gapveto","both"): x=x[~x.veto]
    if r["filter"] in ("regime","both"): x=x[x.ew_r_63d>0]
    x=x.assign(rk=x.groupby("fdate").p_logit_rank.rank(ascending=False,method="first"))
    col=f"plan_ret_p{int(r['T'])}_h{int(r['H'])}"
    s=x[x.rk<=r.K].dropna(subset=[col]).groupby("fdate")[col].mean()+0.0025-r.cost_bp/1e4
    lo,hi=mb_ci(s)
    res["positive_cells_ci"].append({**{k:r[k] for k in ("floor_m","filter","K","T","H","cost_bp","ret_pct","t")},
                                     "ci_pct":[lo*100,hi*100],"ci_excludes_zero":bool(lo>0)})
    print(f"  positive cell floor{int(r.floor_m)}M {r['filter']:8s} K{int(r.K)} p{int(r['T'])}h{int(r['H'])} {int(r.cost_bp)}bp: "
          f"{r.ret_pct:+.3f}% CI [{lo*100:+.3f}, {hi*100:+.3f}] {'EXCLUDES 0' if lo>0 else 'spans 0'}")
json.dump(res,open(os.path.join(SCR,"v_robust.json"),"w"),indent=1,default=str)
print("\nwrote v_robust.json")
