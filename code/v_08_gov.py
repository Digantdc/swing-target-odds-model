#!/usr/bin/env python3
"""LANE V lane 7 - governance: MODEL_CARD spot-checks vs the results files; doc completeness; screen behaviour."""
import os, json, re, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR="/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
card=json.load(open(os.path.join(ROOT,"MODEL_CARD.json")))
wf=json.load(open(os.path.join(ROOT,"results","walkforward_swing.json")))
pbo=json.load(open(os.path.join(ROOT,"results","pbo_swing.json")))
meta=json.load(open(os.path.join(ROOT,"results","dataset_meta.json")))
P=wf["logit_rank"]["pooled"]["floored"]["top10"]; A=wf["logit_rank"]["folds"]["accept"]["floored"]["top10"]
chk=[]
def c(name,card_v,src_v,src,ok=None):
    ok=(abs(float(card_v)-float(src_v))<1e-6) if ok is None else ok
    chk.append({"item":name,"card":card_v,"source":src_v,"from":src,"match":bool(ok)}); 
    print(f"{'OK ' if ok else 'XX '} {name:38s} card {card_v}  source {src_v}  ({src})")
c("pooled prec@10",0.7102141976356506,P["prec"],"walkforward_swing.json")
c("pooled ret@10",-0.0024666516110301018,P["ret_mean"],"walkforward_swing.json")
c("pooled AUC",0.6920176646586016,wf["logit_rank"]["pooled"]["screen"]["auc"],"walkforward_swing.json")
c("GB CI low",-0.006957112974487245,P["ret_ci"][0],"walkforward_swing.json")
c("accept ret@10 (-0.65%)",-0.0065,round(A["ret_mean"],4),"walkforward_swing.json")
c("dataset rows",3161755,meta["rows"],"dataset_meta.json")
c("n symbols (card 3,271)",3271,meta["symbols"],"dataset_meta.json")
c("PBO 0.31",0.31,round(pbo["pbo"],2),"pbo_swing.json")
c("bench ATR ret@10 (-0.46%)",-0.0046,round(wf["bench_atr"]["pooled"]["floored"]["top10"]["ret_mean"],4),"walkforward_swing.json")
c("card n_feats 89",89,len(json.load(open(os.path.join(ROOT,"results","champion.json")))["feats"]),"champion.json")
# card claims vs reality
print()
sc=pd.read_csv(os.path.join(ROOT,"results","scores_today.csv"))
row=pd.read_parquet(os.path.join(ROOT,"data","dataset_swing.parquet"),columns=["fdate","symbol","earn_covered","earn_window"],
                    filters=[("fdate","==",pd.Timestamp(json.load(open(os.path.join(ROOT,"results","scores_meta.json")))["as_of"]))])
m=sc.merge(row,on="symbol",how="left")
sp=m[m.screen==True]
gov={"screen_pass":int(len(sp)),"screen_pass_without_earnings_coverage":int((sp.earn_covered==0).sum()),
     "share_screened_no_earn_coverage":float((sp.earn_covered==0).mean()),
     "top10_no_earn_coverage":int((m.nsmallest(10,'rank').earn_covered==0).sum()),
     "universe_earn_coverage":float(row.earn_covered.mean())}
print("earnings-screen coverage:",json.dumps(gov,indent=1))
# card summary.universe claims >=$5 and ~2,300 names
gov["scored"]=int(len(sc)); gov["floored"]=int(sc.floored.sum())
gov["card_universe_text"]=card["summary"]["universe"]
# doc completeness vs the 18-section standard
dev=open(os.path.join(ROOT,"docs","DEV_M-021_v1.md")).read()
secs=sorted(int(x) for x in re.findall(r"^## (\d+)\.",dev,flags=re.M))
gov["dev_sections_present"]=secs; gov["dev_sections_missing"]=[i for i in range(1,19) if i not in secs]
print("\nDEV doc sections present:",secs,"missing:",gov["dev_sections_missing"])
# artifact/code coherence
import os.path as op
gov["dataset_mtime"]=time_ds=os.path.getmtime(op.join(ROOT,"data","dataset_swing.parquet"))
gov["builder_mtime"]=time_bd=os.path.getmtime(op.join(ROOT,"code","build_dataset.py"))
gov["builder_newer_than_dataset"]=bool(time_bd>time_ds)
cols=set(pd.read_parquet(op.join(ROOT,"data","dataset_swing.parquet"),columns=["fdate"]).columns)
import pyarrow.parquet as pq
allcols=set(pq.ParquetFile(op.join(ROOT,"data","dataset_swing.parquet")).schema_arrow.names)
gov["builder_writes_entry_gap"]="entry_gap" in open(op.join(ROOT,"code","build_dataset.py")).read()
gov["dataset_has_entry_gap"]="entry_gap" in allcols
print(f"\nbuilder newer than the dataset it supposedly produced: {gov['builder_newer_than_dataset']}; "
      f"builder writes entry_gap {gov['builder_writes_entry_gap']} / dataset has it {gov['dataset_has_entry_gap']}")
json.dump({"spot_checks":chk,"governance":gov},open(os.path.join(SCR,"v_gov.json"),"w"),indent=1,default=str)
print("\nwrote v_gov.json")
