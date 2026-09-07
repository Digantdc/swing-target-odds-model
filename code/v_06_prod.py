#!/usr/bin/env python3
"""LANE V lane 3b - score the production path independently: reload models/final_y_p5_h10.joblib,
rebuild the rank inputs for the last formation date with my own code, re-score 200 random names and
compare with results/scores_today.csv; then missing-input and boundary tests. Writes nothing in the repo."""
import os, json, bisect, numpy as np, pandas as pd, joblib
from scipy.stats import spearmanr
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
DS=os.path.join(ROOT,"data","dataset_swing.parquet")
art=joblib.load(os.path.join(ROOT,"models","final_y_p5_h10.joblib"))
feats=art["feats"]; mdl=art["model"]
print("artifact:",art["kind"],art["label"],"train_through",art["train_through"],"n_train",art["n_train"],"fitted",art["fitted"])
sc=pd.read_csv(os.path.join(ROOT,"results","scores_today.csv"))
meta=json.load(open(os.path.join(ROOT,"results","scores_meta.json"))); last=pd.Timestamp(meta["as_of"])
# cohort-level (date-constant) features -> expanding percentile of prior dates
cand=["ew_r_5d","ew_r_21d","ew_r_63d","ew_vol_21","ew_dd_252","breadth_50","breadth_200","disp_21",
      "share_up_1d","newhigh_share","spy_r_5d","spy_r_21d","vix","vix_pct_252","vix_missing","dow","month"]
coh=[c for c in cand if c in feats]
dd=pd.read_parquet(DS,columns=["fdate"]+coh)
first=dd.groupby("fdate")[coh].first().sort_index(); del dd
pct_last={}
for f in coh:
    vals=first[f].values.astype("float64"); seen=[]; p=np.nan
    for i,v in enumerate(vals):
        if len(seen)>=30 and not np.isnan(v): p=bisect.bisect_left(seen,v)/len(seen)
        if not np.isnan(v): bisect.insort(seen,v)
    pct_last[f]=p            # value after the final iteration = the last date's expanding percentile
cs=[f for f in feats if f not in coh]
row=pd.read_parquet(DS,columns=["fdate","symbol"]+cs,filters=[("fdate","==",last)])
print("rows at",last.date(),len(row),"(scores_today rows",len(sc),")")
X=pd.DataFrame(index=row.index)
X[cs]=row[cs].rank(pct=True).astype("float32")
for f in coh: X[f]=np.float32(pct_last[f])
X=X[feats]
med=X.median().fillna(0.5)                       # production imputes with the TRAIN median (not saved in the artifact)
pred=mdl.predict_proba(X.fillna(med).fillna(0.5))[:,1]
out=pd.DataFrame({"symbol":row.symbol.values,"v_score":pred}).merge(sc[["symbol","score","rank"]],on="symbol",how="inner")
rng=np.random.RandomState(5); s200=out.iloc[rng.choice(len(out),min(200,len(out)),replace=False)]
rho=spearmanr(s200.v_score,s200.score).correlation
res={"n_matched":int(len(out)),"n_sample":int(len(s200)),
     "spearman_200":float(rho),"pearson_200":float(np.corrcoef(s200.v_score,s200.score)[0,1]),
     "max_abs_diff_200":float((s200.v_score-s200.score).abs().max()),
     "median_abs_diff_200":float((s200.v_score-s200.score).abs().median()),
     "spearman_all":float(spearmanr(out.v_score,out.score).correlation),
     "top10_symbol_match":int(len(set(out.nlargest(10,"v_score").symbol)&set(sc.nsmallest(10,"rank").symbol)))}
print("\n=== production re-score (200 random names of the last formation date) ===")
print(json.dumps(res,indent=1))
print("\nmy top-10:",list(out.nlargest(10,"v_score").symbol))
print("csv top-10:",list(sc.nsmallest(10,"rank").symbol))

# --- missing-input behaviour on the persisted artifact (no imputer inside it)
tests={}
Xn=X.iloc[:5].copy(); Xn.iloc[:, :] = np.nan
try: mdl.predict_proba(Xn); tests["all_nan_raw"]="no error (unexpected)"
except Exception as e: tests["all_nan_raw"]=f"{type(e).__name__}: {str(e)[:90]}"
Xh=X.iloc[:200].copy(); Xh.iloc[:,:10]=np.nan
try:
    p=mdl.predict_proba(Xh.fillna(0.5))[:,1]; p0=mdl.predict_proba(X.iloc[:200])[:,1]
    tests["10_feats_nan_filled_0.5"]={"mean_abs_score_shift":float(np.abs(p-p0).mean()),"max_shift":float(np.abs(p-p0).max()),
                                      "rank_corr_vs_clean":float(spearmanr(p,p0).correlation)}
except Exception as e: tests["10_feats_nan_filled_0.5"]=str(e)[:120]
for name,val in (("all_zeros",0.0),("all_ones",1.0),("all_half",0.5)):
    Xb=pd.DataFrame(np.full((1,len(feats)),val,dtype="float32"),columns=feats)
    tests[name]=float(mdl.predict_proba(Xb)[0,1])
Xo=pd.DataFrame(np.full((2,len(feats)),0.5,dtype="float32"),columns=feats); Xo.iloc[0]=-5.0; Xo.iloc[1]=5.0
tests["out_of_range_rank_-5"]=float(mdl.predict_proba(Xo)[0,1]); tests["out_of_range_rank_+5"]=float(mdl.predict_proba(Xo)[1,1])
tests["score_range_live"]=[float(pred.min()),float(pred.max())]
tests["artifact_has_imputer"]=any("impute" in s.lower() for s in [type(st).__name__ for _,st in mdl.steps])
tests["artifact_saved_train_medians"]="med" in art or "medians" in art
print("\n=== missing-input / boundary tests ===")
print(json.dumps(tests,indent=1))
res["boundary"]=tests
# --- published stop/target vs the model's own plan definition (entry = NEXT open, not today's close)
res["stop_target_basis"]={"csv_target_px_formula":"close*1.05","model_label_basis":"next_open*1.05",
  "example":sc[["symbol","close","target_px","stop_px","atr_pct14"]].head(3).to_dict("records")}
json.dump(res,open(os.path.join(SCR,"v_prod.json"),"w"),indent=1,default=str)
print("\nwrote v_prod.json")
