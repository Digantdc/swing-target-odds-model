#!/usr/bin/env python3
"""LANE F step 1 — univariate strength & stability, year-chunked and exact.
Per formation date: Spearman rank-IC of every feature vs plan_ret_p5_h10 (the economic target) and vs
r_o1_c10 (pure direction, no barriers). Per year: Mann-Whitney AUC of the within-date rank vs y_p5_h10
(exact, via 1000-bin rank histograms) — pooled AUC is accumulated over the same histograms so it stays
level-free (a pooled AUC on raw levels would just measure cross-year level drift).
Outputs SCRATCH/f1.npz (+ f1_summary.json). Non-daily matured rows only; daily rows are the untouched
acceptance window."""
import os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f_common import (FEATS, LABEL, RET, DIRRET, FLOOR, YEARS, SCRATCH, audit_frame, wd_rank, DATE_LEVEL,
                      date_codes, per_date_corr, rank_hist, auc_from_hist, jdump)

NB = 1000
nf = len(FEATS)
DL = [f for f in FEATS if f in DATE_LEVEL]      # constant within a date: no cross-sectional IC exists
dl_vals, dl_ret, dl_base, dl_dates = [], [], [], []
ic_rows, icd_rows, icf_rows, icdf_rows = [], [], [], []   # per-date IC: plan/dir x all/floored
dates_all, dates_flr, n_all, n_flr = [], [], [], []
pos_all = np.zeros((nf, NB)); neg_all = np.zeros((nf, NB))
pos_flr = np.zeros((nf, NB)); neg_flr = np.zeros((nf, NB))
cov = np.zeros((len(YEARS), nf)); rows_y = np.zeros(len(YEARS))
auc_year = np.full((len(YEARS), nf), np.nan)
base_year = np.zeros(len(YEARS)); ret_year = np.zeros(len(YEARS))

t0 = time.time()
for yi, Y in enumerate(YEARS):
    df = audit_frame(Y)
    if df.empty:
        continue
    rows_y[yi] = len(df)
    base_year[yi] = float(df[LABEL].mean()); ret_year[yi] = float(df[RET].mean())
    cov[yi] = df[FEATS].notna().mean().values
    for tag in ("all", "flr"):
        d = df if tag == "all" else df[df.log_dv20 >= FLOOR].reset_index(drop=True)
        if len(d) < 5000:
            continue
        codes, uniq = date_codes(d.fdate)
        nd = len(uniq)
        R = wd_rank(d, FEATS).values
        ry = d.groupby("fdate")[RET].rank(pct=True).values.astype("float32")
        rd = d.groupby("fdate")[DIRRET].rank(pct=True).values.astype("float32")
        yv = d[LABEL].values.astype("float32")
        icm = np.full((nd, nf), np.nan, dtype="float32")
        icd = np.full((nd, nf), np.nan, dtype="float32")
        py = np.zeros((nf, NB)); ny = np.zeros((nf, NB))
        for j in range(nf):
            x = R[:, j]
            icm[:, j] = per_date_corr(x, ry, codes, nd)[0]
            icd[:, j] = per_date_corr(x, rd, codes, nd)[0]
            p, n = rank_hist(x, yv)
            py[j] += p; ny[j] += n
        nper = np.bincount(codes, minlength=nd)
        if tag == "all":
            ic_rows.append(icm); icd_rows.append(icd); dates_all.append(uniq); n_all.append(nper)
            pos_all += py; neg_all += ny
            auc_year[yi] = [auc_from_hist(py[j], ny[j]) for j in range(nf)]
        else:
            icf_rows.append(icm); icdf_rows.append(icd); dates_flr.append(uniq); n_flr.append(nper)
            pos_flr += py; neg_flr += ny
            # date-level (regime) features: the honest univariate test is a TIME-SERIES one --
            # does the regime value on the formation date predict that day's mean plan return / base rate?
            g = d.groupby("fdate")
            dl_vals.append(g[DL].first().reindex(uniq).values.astype("float32"))
            dl_ret.append(g[RET].mean().reindex(uniq).values.astype("float32"))
            dl_base.append(g[LABEL].mean().reindex(uniq).values.astype("float32"))
            dl_dates.append(uniq)
    print(f"{Y}: rows {len(df):,} base {base_year[yi]:.3f} planret {ret_year[yi]*100:+.2f}% "
          f"({time.time()-t0:.0f}s)", flush=True)

IC = np.vstack(ic_rows); ICD = np.vstack(icd_rows); ICF = np.vstack(icf_rows); ICDF = np.vstack(icdf_rows)
DA = pd.DatetimeIndex(np.concatenate([d.values for d in dates_all]))
DF_ = pd.DatetimeIndex(np.concatenate([d.values for d in dates_flr]))
np.savez_compressed(os.path.join(SCRATCH, "f1.npz"), IC=IC, ICD=ICD, ICF=ICF, ICDF=ICDF,
                    dates_all=DA.values.astype("datetime64[D]"), dates_flr=DF_.values.astype("datetime64[D]"),
                    n_all=np.concatenate(n_all), n_flr=np.concatenate(n_flr),
                    pos_all=pos_all, neg_all=neg_all, pos_flr=pos_flr, neg_flr=neg_flr,
                    cov=cov, rows_y=rows_y, auc_year=auc_year, base_year=base_year, ret_year=ret_year,
                    feats=np.array(FEATS), years=np.array(YEARS), dl_feats=np.array(DL),
                    dl_vals=np.vstack(dl_vals), dl_ret=np.concatenate(dl_ret), dl_base=np.concatenate(dl_base))
jdump({"n_dates_all": len(DA), "n_dates_flr": len(DF_), "rows": float(rows_y.sum()),
       "base_by_year": dict(zip(map(str, YEARS), base_year.tolist())),
       "planret_by_year": dict(zip(map(str, YEARS), ret_year.tolist()))},
      os.path.join(SCRATCH, "f1_summary.json"))
print(f"done {time.time()-t0:.0f}s dates {len(DA)}/{len(DF_)}", flush=True)
