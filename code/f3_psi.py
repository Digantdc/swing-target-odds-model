#!/usr/bin/env python3
"""LANE F step 3 — distribution drift. PSI per feature on raw LEVELS and on WITHIN-DATE RANKS
(the model's actual inputs), for 1998-2015 -> 2016-2025 and 2016-2022 -> 2023-2026.
All rows are used (daily acceptance-window rows included: drift is a property of the inputs, not the
labels); each year contributes an equal quota so a 500k-row daily year cannot dominate a window.
Outputs SCRATCH/f3.json."""
import os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f_common import FEATS, SCRATCH, DS, model_inputs, psi, jdump, FEAT_BLOCK, DATE_LEVEL

PER_YEAR = int(os.environ.get("LF_PSI_N", 15_000))
MAX_DATES = 80
SEED = 7
WIN = {"A_1998_2015": range(1998, 2016), "B_2016_2025": range(2016, 2026),
       "C_2016_2022": range(2016, 2023), "D_2023_2026": range(2023, 2027)}


def year_sample(Y, rng):
    cols = ["fdate", "log_dv20"] + [f for f in FEATS if f != "log_dv20"]
    df = pd.read_parquet(DS, columns=cols,
                         filters=[("fdate", ">=", pd.Timestamp(f"{Y}-01-01")),
                                  ("fdate", "<", pd.Timestamp(f"{Y+1}-01-01"))])
    if df.empty:
        return None
    d = df.fdate.unique()
    if len(d) > MAX_DATES:
        keep = set(pd.Series(d).sample(MAX_DATES, random_state=SEED).tolist())
        df = df[df.fdate.isin(keep)]
    df = df.reset_index(drop=True)
    R = model_inputs(df, FEATS)
    idx = np.sort(rng.choice(len(df), min(PER_YEAR, len(df)), replace=False))
    return df[FEATS].iloc[idx].reset_index(drop=True), R.iloc[idx].reset_index(drop=True)


def main():
    t0 = time.time()
    rng = np.random.RandomState(SEED)
    LV, RK = {}, {}
    for Y in range(1998, 2027):
        r = year_sample(Y, rng)
        if r is None:
            continue
        LV[Y], RK[Y] = r
        print(f"  {Y}: {len(r[0]):,} ({time.time()-t0:.0f}s)", flush=True)
    def cat(store, yrs):
        parts = [store[y] for y in yrs if y in store]
        return pd.concat(parts, ignore_index=True) if parts else None
    out = {"per_year_rows": {str(k): int(len(v)) for k, v in LV.items()}, "levels": {}, "ranks": {},
           "coverage": {}}
    for name, (a, b) in {"1998_2015_vs_2016_2025": ("A_1998_2015", "B_2016_2025"),
                         "2016_2022_vs_2023_2026": ("C_2016_2022", "D_2023_2026")}.items():
        la, lb = cat(LV, WIN[a]), cat(LV, WIN[b])
        ra, rb = cat(RK, WIN[a]), cat(RK, WIN[b])
        lv = {f: psi(la[f].values, lb[f].values) for f in FEATS}
        # rank PSI is measured against the THEORETICAL uniform (fixed decile edges), not the reference's
        # empirical quantiles: a within-date percentile is uniform by construction, and reference-quantile
        # binning turns razor-thin tie masses (binary flags, zero-inflated features, date-level constants
        # whose tie rank is 0.5 + 1/2n) into nonsense PSI in the hundreds.
        edges = np.linspace(0, 1, 11)
        rv = {f: psi(ra[f].values, rb[f].values, edges=edges) for f in FEATS}
        tie = {f: [round(float(ra[f].value_counts(normalize=True).max()), 3),
                   round(float(rb[f].value_counts(normalize=True).max()), 3)] for f in FEATS}
        out.setdefault("rank_tie_share", {})[name] = {f: v for f, v in tie.items() if max(v) > 0.05}
        out["levels"][name] = {f: {"psi": round(v[0], 4), "psi_shape": round(v[1], 4)} for f, v in lv.items()}
        out["ranks"][name] = {f: {"psi": round(v[0], 4), "psi_shape": round(v[1], 4),
                                  "date_level": f in DATE_LEVEL} for f, v in rv.items()}
        out["coverage"][name] = {f: {"na_ref": round(v[2], 4), "na_cur": round(v[3], 4)}
                                 for f, v in lv.items() if max(v[2], v[3]) > 0.005}
        out.setdefault("n", {})[name] = [int(len(la)), int(len(lb))]
    for k in ("levels", "ranks"):
        for name, d in out[k].items():
            bad = {f: v["psi_shape"] for f, v in sorted(d.items(), key=lambda kv: -(kv[1]["psi_shape"] or 0))
                   if np.isfinite(v["psi_shape"]) and v["psi_shape"] > 0.25 and not v.get("date_level")}
            cov_bad = {f: v["psi"] for f, v in d.items() if np.isfinite(v["psi"]) and v["psi"] > 0.25
                       and f not in bad}
            out.setdefault("unstable", {}).setdefault(k, {})[name] = {
                f: {"psi_shape": v, "block": FEAT_BLOCK.get(f)} for f, v in bad.items()}
            out.setdefault("coverage_driven", {}).setdefault(k, {})[name] = cov_bad
            fin = [v["psi_shape"] for v in d.values() if np.isfinite(v["psi_shape"])]
            print(f"{k} {name}: shape-PSI>0.25 for {len(bad)} feats (+{len(cov_bad)} coverage-driven); "
                  f"max {max(fin):.3f} median {np.median(fin):.3f}", flush=True)
    jdump(out, os.path.join(SCRATCH, "f3.json"))
    print(f"done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
