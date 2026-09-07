#!/usr/bin/env python3
"""LANE V lane 2 - data integrity: hand-recompute features+labels for random rows straight from
data/panel.parquet with independent code; survivorship; cadence trap; PIT checks."""
import os, json, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
rng=np.random.RandomState(20260908)
COST=0.0025
res={}

# --- pick 3 random (fdate,symbol) matured rows from the dataset
cols=["fdate","symbol","r_21d","atr_pct14","px_52wh","log_dv20","y_p5_h10","plan_ret_p5_h10",
      "exit_k_p5_h10","entry_open","stop_pct_atr","matured_14","log_price","mfe_10","n_fwd_bars"]
ds=pd.read_parquet(os.path.join(ROOT,"data","dataset_swing.parquet"),columns=cols)
m=ds[(ds.matured_14==1)&ds.y_p5_h10.notna()]
pick=m.iloc[rng.choice(len(m),3,replace=False)].copy()
print("picked:\n",pick[["fdate","symbol","y_p5_h10","plan_ret_p5_h10","exit_k_p5_h10"]].to_string(index=False))

pan=pd.read_parquet(os.path.join(ROOT,"data","panel.parquet"))
pan["date"]=pd.to_datetime(pan.date)
checks=[]
for _,r in pick.iterrows():
    s=r.symbol; f=pd.Timestamp(r.fdate)
    g=pan[pan.symbol==s].sort_values("date").reset_index(drop=True)
    i=g.index[g.date==f]
    if len(i)==0: checks.append({"symbol":s,"fdate":str(f.date()),"error":"formation date not in panel"}); continue
    i=int(i[0]); C=g.close.values; H=g.high.values; L=g.low.values; O=g.open.values; V=g.volume.values
    # r_21d
    r21=C[i]/C[i-21]-1
    # ATR14 Wilder EWM alpha=1/14 adjust=False, from the start of the series
    prevC=np.concatenate([[np.nan],C[:-1]])
    TR=np.maximum(H-L,np.maximum(np.abs(H-prevC),np.abs(L-prevC)))
    a=1/14.0; atr=np.full(len(TR),np.nan); acc=None; n=0
    for k in range(len(TR)):
        v=TR[k]
        if np.isnan(v): continue
        acc=v if acc is None else acc+a*(v-acc); n+=1
        if n>=10: atr[k]=acc
    atrp=atr[i]/C[i]
    # px_52wh : close / rolling-252 max of HIGH (min 126) - 1
    w=H[max(0,i-251):i+1]; h52=np.nanmax(w) if np.sum(~np.isnan(w))>=126 else np.nan
    px52=C[i]/h52-1
    # log_dv20 : log of the 20-day rolling median of close*volume (min 15)
    dv=C*V; dvw=dv[max(0,i-19):i+1]; dv20=np.nanmedian(dvw) if np.sum(~np.isnan(dvw))>=15 else np.nan
    ldv=np.log(max(dv20,1.0))
    # label: entry next open, target +5%, stop 1.5*ATR% below entry, 10 sessions, stop first on double touch
    E=O[i+1]; stop_pct=1.5*atrp; tgt=E*1.05; stp=E*(1-stop_pct)
    y=np.nan; ret=np.nan; ek=np.nan
    for k in range(1,11):
        j=i+k
        if j>=len(C): break
        if L[j]<=stp: y=0; ret=min(stp,O[j])/E-1-COST; ek=k; break
        if H[j]>=tgt: y=1; ret=max(tgt,O[j])/E-1-COST; ek=k; break
    if np.isnan(y):
        j=i+10
        if j<len(C): y=0; ret=C[j]/E-1-COST; ek=10
    mfe=np.nanmax(H[i+1:i+11])/E-1
    row={"symbol":s,"fdate":str(f.date()),
      "r_21d":[float(r.r_21d),float(r21)],"atr_pct14":[float(r.atr_pct14),float(atrp)],
      "px_52wh":[float(r.px_52wh),float(px52)],"log_dv20":[float(r.log_dv20),float(ldv)],
      "entry_open":[float(r.entry_open),float(E)],"stop_pct_atr":[float(r.stop_pct_atr),float(stop_pct)],
      "y_p5_h10":[float(r.y_p5_h10),float(y)],"plan_ret_p5_h10":[float(r.plan_ret_p5_h10),float(ret)],
      "exit_k_p5_h10":[float(r.exit_k_p5_h10),float(ek)],"mfe_10":[float(r.mfe_10),float(mfe)]}
    row["max_rel_err"]=max(abs(v[0]-v[1])/max(abs(v[0]),1e-6) for k,v in row.items() if isinstance(v,list))
    checks.append(row)
    print(f"\n{s} {f.date()}")
    for k,v in row.items():
        if isinstance(v,list): print(f"   {k:16s} dataset {v[0]:+.8f}  validator {v[1]:+.8f}  diff {v[0]-v[1]:+.2e}")
res["hand_traces"]=checks

# --- survivorship: names whose panel ends before 2026-06
last=pan.groupby("symbol").date.max()
dead=set(last[last<pd.Timestamp("2026-06-01")].index)
ds["dead"]=ds.symbol.isin(dead)
mm=ds[(ds.matured_14==1)&ds.y_p5_h10.notna()]
sv={"n_symbols_panel":int(pan.symbol.nunique()),"n_dead":len(dead),
    "dead_row_share":float(mm.dead.mean()),
    "base_rate_dead":float(mm.loc[mm.dead,"y_p5_h10"].mean()),
    "base_rate_alive":float(mm.loc[~mm.dead,"y_p5_h10"].mean()),
    "planret_dead_pct":float(mm.loc[mm.dead,"plan_ret_p5_h10"].mean()*100),
    "planret_alive_pct":float(mm.loc[~mm.dead,"plan_ret_p5_h10"].mean()*100),
    "dead_row_share_2016_2025":float(mm[(mm.fdate>="2016-01-01")&(mm.fdate<"2026-01-01")].dead.mean())}
res["survivorship"]=sv
print("\nsurvivorship:",json.dumps(sv,indent=1))

# --- cadence: rows by era, and whether daily-era rows are over-represented
ds["era"]=np.where(ds.fdate>=pd.Timestamp("2025-09-01"),"daily","sampled")
cad={"rows_sampled":int((ds.era=="sampled").sum()),"rows_daily":int((ds.era=="daily").sum()),
     "daily_share_of_all_rows":float((ds.era=="daily").mean()),
     "cohorts_sampled":int(ds.loc[ds.era=="sampled","fdate"].nunique()),
     "cohorts_daily":int(ds.loc[ds.era=="daily","fdate"].nunique()),
     "span_years_sampled":27.7,"span_years_daily":1.0}
res["cadence"]=cad
print("cadence:",json.dumps(cad,indent=1))
json.dump(res,open(os.path.join(SCR,"v_data.json"),"w"),indent=1,default=str)
print("wrote v_data.json")
