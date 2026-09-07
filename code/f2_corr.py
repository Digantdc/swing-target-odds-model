#!/usr/bin/env python3
"""LANE F step 2 — correlation structure, clusters, representatives, VIF, mutual information.
Ranks are computed on the FULL cross-section of each date and only then row-sampled, so the sampled
matrix still carries the model's actual inputs (wf_swing ranks=True convention).
Outputs SCRATCH/f2.json (+ SCRATCH/f2_sample.parquet reused by later steps)."""
import os, sys, time, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f_common import (FEATS, LABEL, RET, FLOOR, YEARS, SCRATCH, audit_frame, model_inputs, FEAT_BLOCK,
                      DATE_LEVEL, jdump)
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

N_SAMPLE = int(os.environ.get("LF_NSAMP", 300_000))
SEED = 7
SAMP = os.path.join(SCRATCH, "f2_sample.parquet")

# economic-meaning preference for picking a cluster representative (higher = prefer to keep).
# canonical, directly interpretable, cheap-to-compute quantities beat derived/duplicated ones.
ECON = {
  "atr_pct14": 5, "log_dv20": 5, "px_52wh": 5, "r_21d": 4, "r_63d": 4, "r_126d": 4, "r_5d": 4, "r_1d": 4,
  "r_252d": 3, "r_12_1": 4, "gap_1d": 4, "clv_1d": 4, "streak": 3, "px_sma50": 4, "px_sma200": 4,
  "px_sma20": 3, "rng52w_pos": 4, "px_20dh": 3, "days_since_52wh": 3, "rvol_21": 3, "rvol_63": 3,
  "rvol_252": 2, "rvol_10": 2, "park_vol_21": 2, "bbw_pct": 3, "vol_ratio_10_63": 3, "vol_ratio_21_252": 2,
  "max_ret_21": 4, "min_ret_21": 3, "skew_63": 3, "kurt_63": 2, "volvol_63": 2, "beta_63": 3,
  "idio_vol_63": 2, "gap_vol_21": 2, "range_pct_1d": 3, "up_share_21": 3, "up_share_10": 2,
  "rvol5": 4, "dv_ratio_5_60": 3, "updown_vol_20": 3, "obv_slope_20": 3, "amihud_21": 2,
  "n_3sig_vol_21": 2, "vol_z_1d": 3, "days_since_maxvol_63": 2, "log_price": 4,
  "sec_r_21d": 3, "sec_rs_21d": 3, "sec_r_5d": 2, "sec_breadth_50": 2,
  "days_since_earn": 3, "exp_days_to_earn": 1, "earn_window": 4, "earn_recent": 3, "earn_covered": 1,
  "ins_net_90": 3, "ins_nbuy_90": 2,
  "ew_r_21d": 3, "ew_r_63d": 3, "ew_r_5d": 2, "ew_vol_21": 3, "ew_dd_252": 3, "breadth_50": 3,
  "breadth_200": 2, "disp_21": 3, "share_up_1d": 2, "newhigh_share": 2, "spy_r_21d": 2, "spy_r_5d": 1,
  "vix": 3, "vix_pct_252": 2, "vix_missing": 1, "dow": 2, "month": 2,
  # derived duplicates of a raw feature under the within-date rank convention
  "rs_1w": 1, "rs_1m": 2, "rs_3m": 1, "rs_6m": 1, "mom_score": 2, "accel": 3,
  "cs_atr_rank": 1, "cs_dv_rank": 1, "px_ath": 2, "px_52wl": 2, "sma50_slope": 3, "sma200_slope": 3,
  "r_2d": 2, "r_10d": 3,
}


def build_sample():
    """streaming, one year in memory at a time; quota proportional to the year's share of the panel."""
    if os.path.exists(SAMP):
        return pd.read_parquet(SAMP)
    from f_common import META
    w = {Y: META["rows_by_year"].get(str(Y), 0) for Y in YEARS}
    tot = sum(w.values())
    out = []
    rng = np.random.RandomState(SEED)
    for Y in YEARS:
        df = audit_frame(Y)
        k = max(2000, int(round(N_SAMPLE * w[Y] / tot)))
        R = model_inputs(df, FEATS)                  # exactly what the champion consumes,
                                                     # computed on the FULL cross-section first
        keep = ["fdate", "symbol", "sector", LABEL, RET, "log_dv20", "atr_pct14", "log_price"]
        both = pd.concat([df[keep].reset_index(drop=True),
                          R.add_suffix("__r").reset_index(drop=True),
                          df[FEATS].add_suffix("__l").reset_index(drop=True)], axis=1)
        idx = rng.choice(len(both), min(k, len(both)), replace=False)
        out.append(both.iloc[np.sort(idx)])
        print(f"  sample {Y}: {len(idx):,}/{len(df):,}", flush=True)
    s = pd.concat(out, ignore_index=True)
    s.to_parquet(SAMP, index=False)
    return s


def main():
    t0 = time.time()
    s = build_sample()
    print(f"sample {len(s):,} rows ({time.time()-t0:.0f}s)", flush=True)
    Rcols = [f + "__r" for f in FEATS]
    R = s[Rcols].astype("float32")
    R.columns = FEATS
    # Spearman on the model inputs (ranks) and, for reference, on raw levels
    degenerate = []
    def spear(X, note=False):
        sd = X.std(ddof=0)
        dead = list(sd[(sd.isna()) | (sd < 1e-9)].index)      # zero-variance AFTER the model transform
        if note:
            degenerate.extend(dead)
        Q = X.rank().astype("float32")
        Q = (Q - Q.mean()) / Q.std(ddof=0).replace(0, np.nan)
        Q = Q.fillna(0.0)
        M = np.corrcoef(Q.values.T)
        M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(M, 1.0)
        return pd.DataFrame(M, index=X.columns, columns=X.columns)
    C = spear(R, note=True)
    L = s[[f + "__l" for f in FEATS]].astype("float32"); L.columns = FEATS
    CL = spear(L)
    ic = {}
    f1 = os.path.join(SCRATCH, "f1.npz")
    if os.path.exists(f1):
        z = np.load(f1, allow_pickle=True)
        fe = list(z["feats"]); ICF = z["ICF"]
        with np.errstate(invalid="ignore"):
            ic = {f: float(np.nanmean(ICF[:, fe.index(f)])) for f in FEATS if f in fe}
        ic = {f: v for f, v in ic.items() if np.isfinite(v)}   # date-level feats have no cross-sectional IC
    covr = {f: float(s[f + "__l"].notna().mean()) for f in FEATS}
    # ---- clusters at |rho| >= 0.8 (average linkage on 1-|rho|)
    D = 1.0 - C.abs().values
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="average")
    lab = fcluster(Z, t=0.2, criterion="distance")
    clusters = {}
    for f, c in zip(FEATS, lab):
        clusters.setdefault(int(c), []).append(f)
    reps, dropped, cl_out = [], {}, []
    for c, members in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
        def key(f):
            return (ECON.get(f, 2), abs(ic.get(f, 0.0)) * 100, covr.get(f, 0))
        rep = sorted(members, key=key, reverse=True)[0]
        reps.append(rep)
        for m in members:
            if m != rep:
                rho = float(C.loc[rep, m])
                dropped[m] = {"kept": rep, "rho_rank": round(rho, 3), "rho_level": round(float(CL.loc[rep, m]), 3),
                              "block": FEAT_BLOCK.get(m), "ic_dropped": round(ic.get(m, float("nan")), 5),
                              "ic_kept": round(ic.get(rep, float("nan")), 5),
                              "reason": ("exact duplicate under within-date ranks" if abs(rho) > 0.995
                                         else f"|rho|>=0.8 with {rep}")}
        cl_out.append({"cluster": int(c), "n": len(members), "rep": rep, "members": members,
                       "min_abs_rho": round(float(C.loc[members, members].abs().values.min()), 3),
                       "blocks": sorted({FEAT_BLOCK.get(m) for m in members})})
    reps = sorted(set(reps), key=lambda f: -abs(ic.get(f, 0)))
    # ---- VIF on the representative set (rank inputs, median-filled)
    def vif(cols):
        X = R[cols].copy()
        X = X.fillna(X.median())
        X = X.loc[:, X.std() > 1e-9]
        M = np.corrcoef(X.values.T)
        inv = np.linalg.pinv(M)
        return {c: float(inv[i, i]) for i, c in enumerate(X.columns)}
    v = vif(reps)
    # iteratively drop the worst VIF above 10
    keep = list(reps); vif_drop = {}
    while True:
        vv = vif(keep)
        worst = max(vv, key=vv.get)
        if vv[worst] <= 10 or len(keep) <= 5:
            break
        vif_drop[worst] = {"vif": round(vv[worst], 1), "reason": "VIF>10 on the representative set"}
        keep.remove(worst)
    vfin = vif(keep)
    # ---- mutual information (non-linear cross-check) on the top 30 by |IC|
    top30 = sorted([f for f in FEATS if f in ic], key=lambda f: -abs(ic[f]))[:30]
    from sklearn.feature_selection import mutual_info_classif
    n_mi = min(200_000, len(s))
    rng = np.random.RandomState(SEED)
    mi_idx = np.sort(rng.choice(len(s), n_mi, replace=False))
    Xmi = R.iloc[mi_idx][top30]
    Xmi = Xmi.fillna(Xmi.median())
    ymi = s[LABEL].values[mi_idx]
    t1 = time.time()
    mi = mutual_info_classif(Xmi.values, ymi, discrete_features=False, n_neighbors=3, random_state=SEED)
    print(f"MI on {n_mi:,} rows x {len(top30)} feats: {time.time()-t1:.0f}s", flush=True)
    mid = {f: float(m) for f, m in zip(top30, mi)}
    out = {"n_sample": int(len(s)), "threshold_abs_rho": 0.8, "n_clusters": len(cl_out),
           "degenerate_after_transform": sorted(set(degenerate)),
           "clusters": cl_out, "representatives": reps, "dropped": dropped,
           "vif_initial": {k: round(v[k], 2) for k in sorted(v, key=v.get, reverse=True)[:15]},
           "vif_dropped": vif_drop, "vif_final": {k: round(vv, 2) for k, vv in sorted(vfin.items(), key=lambda kv: -kv[1])},
           "vif_max_final": round(max(vfin.values()), 2), "rep_set_after_vif": keep,
           "mi_top30": {k: round(mid[k], 5) for k in sorted(mid, key=mid.get, reverse=True)},
           "ic_used": {f: round(ic.get(f, float('nan')), 5) for f in FEATS},
           "pairs_ge_09_rank": [[a, b, round(float(C.loc[a, b]), 3)] for i, a in enumerate(FEATS)
                                for b in FEATS[i+1:] if abs(C.loc[a, b]) >= 0.9]}
    jdump(out, os.path.join(SCRATCH, "f2.json"))
    C.to_parquet(os.path.join(SCRATCH, "f2_corr_rank.parquet"))
    CL.to_parquet(os.path.join(SCRATCH, "f2_corr_level.parquet"))
    print(f"clusters {len(cl_out)} reps {len(reps)} after-VIF {len(keep)} maxVIF {out['vif_max_final']} "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
