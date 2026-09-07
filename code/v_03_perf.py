#!/usr/bin/env python3
"""LANE V lane 4 - out-of-time / segment performance and the decisive paired tests:
does logit_rank add anything over the ATR rank?"""
import os, json, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
FLOOR=np.log(1e7); K=10
d=pd.read_parquet(os.path.join(SCR,"vbase.parquet"))
oos=d[(d.matured_14==1)&(d.daily==0)&(d.fyear.between(2016,2025))&d.p_logit_rank.notna()].copy()
acc=d[(d.matured_14==1)&(d.daily==1)&(d.fdate>="2025-09-01")&(d.fdate<="2026-08-14")&d.p_logit_rank.notna()].copy()
res={}

def daily_top(x,scol,K=10,y="y_p5_h10",r="plan_ret_p5_h10"):
    x=x[x.log_dv20>=FLOOR]
    if x.empty: return None
    rk=x.groupby("fdate")[scol].rank(ascending=False,method="first")
    t=x[rk<=K]
    return t.groupby("fdate").agg(prec=(y,"mean"),ret=(r,"mean"),n=(y,"size")), x.groupby("fdate")[y].mean()

def mb_boot(series,nb=4000,seed=11):
    mo=series.index.to_period("M"); grp=[series[mo==m].values for m in mo.unique()]
    rng=np.random.RandomState(seed); out=np.empty(nb)
    for b in range(nb):
        pick=rng.randint(0,len(grp),len(grp)); out[b]=np.concatenate([grp[i] for i in pick]).mean()
    return float(np.percentile(out,2.5)),float(np.percentile(out,97.5)),float(out.mean())

# ---- 1. PAIRED month-block bootstrap of the daily difference logit - bench_atr (and - random)
print("=== paired difference tests (daily top-10 net plan return, floored) ===")
pair={}
for era,x in (("wf",oos),("accept",acc)):
    L,_=daily_top(x,"p_logit_rank"); A,_=daily_top(x,"p_bench_atr"); R,_=daily_top(x,"p_bench_random")
    for nm,B in (("bench_atr",A),("bench_random",R)):
        dif=(L.ret-B.ret).dropna()
        lo,hi,mu=mb_boot(dif)
        pair[f"{era}_vs_{nm}"]={"mean_diff_pp":float(dif.mean()*100),"ci_pp":[lo*100,hi*100],"days":int(len(dif)),
                                "p_gt0_share":float((dif>0).mean())}
        print(f"  {era:6s} logit - {nm:12s}: {dif.mean()*100:+.3f}pp  95% CI [{lo*100:+.3f}, {hi*100:+.3f}]  days {len(dif)}")
    dp=(L.prec-A.prec).dropna(); lo,hi,_=mb_boot(dp)
    pair[f"{era}_prec_vs_bench_atr"]={"mean_diff":float(dp.mean()),"ci":[lo,hi]}
    print(f"  {era:6s} logit - bench_atr PRECISION: {dp.mean():+.4f} 95% CI [{lo:+.4f}, {hi:+.4f}]")
res["paired"]=pair

# ---- 2. per-year table (already replicated) + regime / ATR tercile / sector / price / earnings segments
def seg_table(x,by,label):
    rows=[]
    for g,sub in x.groupby(by,observed=True):
        L=daily_top(sub,"p_logit_rank"); A=daily_top(sub,"p_bench_atr")
        if L is None or A is None: continue
        Lt,base=L; At,_=A
        if len(Lt)<20: continue
        rows.append({"segment":str(g),"days":int(len(Lt)),"base":float(base.mean()),
                     "logit_prec":float(Lt.prec.mean()),"atr_prec":float(At.prec.mean()),
                     "logit_ret_pct":float(Lt.ret.mean()*100),"atr_ret_pct":float(At.ret.mean()*100),
                     "diff_pp":float((Lt.ret.mean()-At.ret.mean())*100)})
    print(f"\n--- {label} ---")
    print(f"{'segment':22s} {'days':>5s} {'base':>6s} {'prec_L':>7s} {'prec_ATR':>8s} {'ret_L%':>7s} {'ret_ATR%':>8s} {'diff pp':>8s}")
    for r in rows: print(f"{r['segment']:22s} {r['days']:5d} {r['base']:6.3f} {r['logit_prec']:7.3f} {r['atr_prec']:8.3f} {r['logit_ret_pct']:+7.2f} {r['atr_ret_pct']:+8.2f} {r['diff_pp']:+8.2f}")
    return rows

oos["regime"]=np.where(oos.ew_r_63d>0,"EW63d up","EW63d down")
vv=oos.loc[oos.vix.notna(),"vix"]
q1,q2=vv.quantile([1/3,2/3]) if len(vv) else (np.nan,np.nan)
oos["vix_t"]=np.where(oos.vix.isna(),"vix n/a",np.where(oos.vix<=q1,"VIX low",np.where(oos.vix<=q2,"VIX mid","VIX high")))
oos["price_b"]=pd.cut(np.exp(oos.log_price),[0,10,25,50,100,1e9],labels=["<$10","$10-25","$25-50","$50-100",">$100"])
oos["earn_f"]=np.where(oos.earn_window==1,"earnings in window",np.where(oos.earn_window==0,"no earnings","earn unknown"))
# ATR tercile within date
oos["atr_rk"]=oos.groupby("fdate").atr_pct14.rank(pct=True)
oos["atr_t"]=pd.cut(oos.atr_rk,[0,1/3,2/3,1.0],labels=["ATR low","ATR mid","ATR high"])
res["seg_year"]=seg_table(oos,"fyear","by OOS year")
res["seg_regime"]=seg_table(oos,"regime","by regime (EW 63d)")
res["seg_vix"]=seg_table(oos,"vix_t","by VIX tercile")
res["seg_atr"]=seg_table(oos,"atr_t","by ATR tercile (top-10 chosen INSIDE the tercile)")
res["seg_sector"]=seg_table(oos,"sector","by sector")
res["seg_price"]=seg_table(oos,"price_b","by price bucket")
res["seg_earn"]=seg_table(oos,"earn_f","by earnings-window flag")

# ---- 3. how much of the champion score is the ATR rank?
sub=oos.sample(min(400000,len(oos)),random_state=3)
from scipy.stats import spearmanr
sp=sub.groupby("fdate").apply(lambda g: spearmanr(g.p_logit_rank,g.atr_pct14).correlation if len(g)>30 else np.nan).dropna()
res["score_vs_atr_rankcorr"]={"mean":float(sp.mean()),"median":float(sp.median()),"p10":float(sp.quantile(.1)),"p90":float(sp.quantile(.9))}
print(f"\nper-date Spearman(score, atr_pct14): mean {sp.mean():.3f} median {sp.median():.3f} [p10 {sp.quantile(.1):.3f}, p90 {sp.quantile(.9):.3f}]")
# overlap of the two top-10 lists
def ov(x):
    x=x[x.log_dv20>=FLOOR]
    a=x.assign(rl=x.groupby("fdate").p_logit_rank.rank(ascending=False,method="first"),
               ra=x.groupby("fdate").p_bench_atr.rank(ascending=False,method="first"))
    return float(((a.rl<=10)&(a.ra<=10)).groupby(a.fdate).sum().mean())
res["top10_overlap_names"]={"wf":ov(oos),"accept":ov(acc)}
print(f"mean overlap of the champion top-10 with the ATR top-10: wf {res['top10_overlap_names']['wf']:.2f}/10  accept {res['top10_overlap_names']['accept']:.2f}/10")

# ---- 4. cadence trap: acceptance window daily vs every-4th-day sub-sample
accd=np.sort(acc.fdate.unique())
sub4=acc[acc.fdate.isin(set(accd[::4]))]
L1,b1=daily_top(acc,"p_logit_rank"); L4,b4=daily_top(sub4,"p_logit_rank")
res["cadence_accept"]={"all_days":{"days":int(len(L1)),"prec":float(L1.prec.mean()),"ret_pct":float(L1.ret.mean()*100)},
                       "every4th":{"days":int(len(L4)),"prec":float(L4.prec.mean()),"ret_pct":float(L4.ret.mean()*100)}}
print(f"\ncadence (acceptance window): all {len(L1)} days ret {L1.ret.mean()*100:+.3f}% prec {L1.prec.mean():.3f} | "
      f"every-4th {len(L4)} days ret {L4.ret.mean()*100:+.3f}% prec {L4.prec.mean():.3f}")
json.dump(res,open(os.path.join(SCR,"v_perf.json"),"w"),indent=1,default=str)
print("\nwrote v_perf.json")
