#!/usr/bin/env python3
"""Production scorer for M-021. Fits the champion configuration (results/champion.json) on every matured row of
data/dataset_swing.parquet (the every-session rows from 2025-09 are thinned to every 4th session so recent
months are not 4x over-weighted), scores the last formation date (last settled US session), and writes
results/scores_today.csv (+ results/scores_meta.json, models/final_<label>.joblib). Screen = production floor
($10M/day) AND no expected earnings inside the window AND close >= $5. Thesis text is plain English per pick.
Env: QUICK=1 fits a small model for a pipeline test."""
import json, os, sys, time
import numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wf_swing as W
ROOT = W.ROOT; TV = os.path.dirname(ROOT)
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
CH_PATH = os.path.join(ROOT, "results", "champion.json")
champ = json.load(open(CH_PATH)) if os.path.exists(CH_PATH) else {"config": "xgb_rank", "kind": "xgb", "ranks": True, "feats": None, "label": "y_p5_h10", "ret": "plan_ret_p5_h10", "train_from": "1998-01-01"}
ds = W.load_dataset(); feats = champ.get("feats") or W.all_feats(ds)
label, ret = champ.get("label", "y_p5_h10"), champ.get("ret", "plan_ret_p5_h10")
last = ds.fdate.max()
# training rows: matured, thin the daily era to every 4th date
dd = np.sort(ds.loc[ds.daily == 1, "fdate"].unique()); keep_daily = set(dd[::4])
tr = (ds.matured_14 == 1) & ds[label].notna() & (ds.fdate >= pd.Timestamp(champ.get("train_from", "1900-01-01"))) & ((ds.daily == 0) | ds.fdate.isin(keep_daily))
sc = ds.fdate == last
X = W.rank_transform(ds, feats) if champ.get("ranks", True) else ds[feats].astype("float32")
itr = np.where(tr)[0]; isc = np.where(sc)[0]
cap = champ.get("train_cap"); 
if cap and len(itr) > cap: itr = np.sort(np.random.RandomState(W.SEED).choice(itr, cap, replace=False))
log(f"champion {champ['config']} ({champ.get('kind')}, ranks={champ.get('ranks', True)}), {len(feats)} feats; train rows {len(itr):,} through {ds.fdate.iloc[itr].max().date()}; scoring {len(isc):,} names at {last.date()}")
kind = champ.get("kind", "xgb")
if os.environ.get("QUICK"):
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=60, max_depth=4, learning_rate=0.1, tree_method="hist", n_jobs=4, random_state=W.SEED); m.fit(X.iloc[itr], ds[label].values[itr]); pred = m.predict_proba(X.iloc[isc])[:, 1]
else:
    if kind in ("xgb", "xgb_reg"):
        m = W.make_model(kind, n_jobs=champ.get("n_jobs", 8))
        y = ds[label].values[itr] if kind == "xgb" else np.clip(ds[ret].values[itr], -0.3, 0.3)
        m.fit(X.iloc[itr], y); pred = m.predict_proba(X.iloc[isc])[:, 1] if kind == "xgb" else m.predict(X.iloc[isc])
    elif kind in ("rf", "logit"):
        med = X.iloc[itr].median().fillna(0.5); m = W.make_model(kind); m.fit(X.iloc[itr].fillna(med).fillna(0.5), ds[label].values[itr]); pred = m.predict_proba(X.iloc[isc].fillna(med).fillna(0.5))[:, 1]
        m.impute_medians_ = med.to_dict()      # C5: the artefact carries its own imputation
    elif kind == "xgbrank":
        pred = W.fit_predict(kind, X.iloc[itr], ds[label].values[itr], ds[ret].values[itr], ds.fdate.iloc[itr], X.iloc[isc], champ); m = None
    else: raise SystemExit(f"unknown kind {kind}")
ins = {}
try:
    from sklearn.metrics import roc_auc_score
    ii = itr[::5]
    if kind == "xgb": ptr = m.predict_proba(X.iloc[ii])[:, 1]
    elif kind in ("rf", "logit"): ptr = m.predict_proba(X.iloc[ii].fillna(med).fillna(0.5))[:, 1]
    elif kind == "xgb_reg": ptr = m.predict(X.iloc[ii])
    else: ptr = None
    if ptr is not None:
        yy = ds[label].values[ii]; ins = {"auc": float(roc_auc_score(yy, ptr)), "n": int(len(ii)), "note": "in-sample (training rows, every 5th) — compare with the walk-forward OOS AUC"}
except Exception as e: ins = {"error": str(e)}
if m is not None:
    joblib.dump({"model": m, "feats": feats, "ranks": champ.get("ranks", True), "label": label, "kind": kind, "impute_medians": getattr(m, "impute_medians_", None), "train_through": str(ds.fdate.iloc[itr].max().date()),
                 "n_train": int(len(itr)), "seed": W.SEED, "fitted": time.strftime("%Y-%m-%d %H:%M"), "champion": champ}, os.path.join(ROOT, "models", f"final_{label}.joblib"))
out = ds.iloc[isc][["symbol", "sector", "atr_pct14", "rs_1m", "rs_3m", "rs_6m", "accel", "mom_score", "px_52wh", "px_sma50", "px_sma200", "log_dv20", "log_price", "exp_days_to_earn", "earn_window", "earn_covered", "gap_1d", "rvol_21", "r_5d", "r_21d", "ew_r_63d", "breadth_200", "vix"]].copy()
out["score"] = pred.astype("float32"); out["rank"] = out.score.rank(ascending=False, method="first").astype(int); out = out.sort_values("rank")
out["rank_pct"] = out["rank"] / len(out)
out["close"] = np.exp(out.log_price); out["dvol_m"] = np.exp(out.log_dv20) / 1e6
out["floored"] = out.log_dv20 >= W.FLOOR_LOGDV
out["stop_px"] = out.close * (1 - 1.5 * out.atr_pct14); out["target_px"] = out.close * 1.05
out["earnings_check"] = np.where(out.earn_covered != 1, "unknown", np.where(out.earn_window.fillna(0) == 1, "fail", "pass"))   # C8: unknown is not a pass
out["screen"] = out.floored & (out.earnings_check != "fail") & (out.close >= 5)
out["target_pct"] = 5.0; out["stop_pct"] = 1.5 * out.atr_pct14 * 100                                                      # C6: levels are percentages from YOUR fill, not from the last close
uni = pd.read_csv(os.path.join(TV, "sp500-dashboard", "data", "universe.csv")); out["name"] = out.symbol.map(dict(zip(uni.symbol, uni.name))).fillna(out.symbol)
# lift bands from the walk-forward champion (rank-bin -> realised precision / plan return), if available
bands = champ.get("lift_bands")
def band(rp):
    if not bands: return None
    for b in bands:
        if rp <= b["upto"]: return b["label"]
    return bands[-1]["label"]
out["lift_band"] = out.rank_pct.map(band)
def thesis(r):
    bits = [f"ATR {r.atr_pct14*100:.1f}%/day (stop {1.5*r.atr_pct14*100:.1f}% below = ${r.stop_px:.2f}, target ${r.target_px:.2f})",
            f"RS 1m {r.rs_1m*100:.0f} / 3m {r.rs_3m*100:.0f}, Accel {r.accel:+.0f}",
            f"{abs(r.px_52wh)*100:.0f}% below the 52w high", "above" if r.px_sma200 > 0 else "below"]
    s = f"NO MEASURED EDGE (rank ≈ ATR%; validation NOT FIT) — {bits[0]}; {bits[1]}; {bits[2]}, {bits[3]} the 200-DMA; ${r.dvol_m:.0f}M/day."
    if r.earnings_check == "unknown": s += " Earnings timing UNKNOWN (no EDGAR coverage)."
    if r.earn_window == 1: s += " EARNINGS expected inside the window."
    elif r.earn_covered == 1 and pd.notna(r.exp_days_to_earn): s += f" Next earnings expected in ~{int(r.exp_days_to_earn)}d."
    if r.gap_1d > 0.03: s += f" Gapped up {r.gap_1d*100:.1f}% on the signal day (gap-ups fade: prefer a pullback entry)."
    return s
out["thesis"] = out.apply(thesis, axis=1)
cols = ["symbol", "name", "sector", "rank", "rank_pct", "score", "lift_band", "screen", "earnings_check", "floored", "close", "target_pct", "stop_pct", "target_px", "stop_px", "atr_pct14", "rs_1m", "rs_3m", "rs_6m", "accel", "mom_score", "px_52wh", "px_sma50", "px_sma200", "dvol_m", "exp_days_to_earn", "earn_window", "gap_1d", "r_5d", "r_21d", "rvol_21", "thesis"]
out[cols].to_csv(os.path.join(ROOT, "results", "scores_today.csv"), index=False)
meta = {"as_of": str(last.date()), "scored": int(len(out)), "screen_pass": int(out.screen.sum()), "floored": int(out.floored.sum()), "champion": champ.get("config"), "kind": kind, "n_feats": len(feats),
        "train_rows": int(len(itr)), "train_through": str(ds.fdate.iloc[itr].max().date()), "regime": {"ew_r_63d": float(out.ew_r_63d.iloc[0]), "breadth_200": float(out.breadth_200.iloc[0]), "vix": float(out.vix.iloc[0]) if pd.notna(out.vix.iloc[0]) else None},
        "ts": time.strftime("%Y-%m-%d %H:%M"), "quick": bool(os.environ.get("QUICK")), "insample": ins}
json.dump(meta, open(os.path.join(ROOT, "results", "scores_meta.json"), "w"), indent=1)
log(f"wrote results/scores_today.csv: {len(out)} names, screen {int(out.screen.sum())}, top-5 {out.symbol.head(5).tolist()}")
