#!/usr/bin/env python3
"""P3 — walk-forward harness for M-021 (library + driver). Expanding-window, chronological, annual refits.
OOS year Y is scored by a model fitted on matured rows with fdate <= (Y-01-01 minus PURGE+EMBARGO days);
optional train_from limits the window (the 5/10/15/20-year question). Acceptance window (daily rows
2025-09-01 -> 2026-08-14) is scored once by the model fitted through 2025-07-12. Metrics per fold and pooled,
on ALL eligible rows and on the production-floored subset (>= $10M/day): AUC, PR-AUC (screening);
per-day top-K precision (target-first share), lift, mean/median net plan return, hit/stop/timeout shares,
NDCG@K graded by plan return, rank IC / ICIR, SPY-relative, MFE/MAE (decision). CIs by month-block bootstrap.
OOS predictions saved to validation/wf_preds/<config>.parquet. Driver: python3 wf_swing.py [configs...]
(env WF_OUT=results/walkforward_swing.json, DS=data/dataset_swing.parquet, FORCE=1 reruns)."""
import json, os, sys, time, hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS_PATH = os.environ.get("DS", os.path.join(ROOT, "data", "dataset_swing.parquet"))
OUT = os.environ.get("WF_OUT", os.path.join(ROOT, "results", "walkforward_swing.json"))
PRED_DIR = os.path.join(ROOT, "validation", "wf_preds"); os.makedirs(PRED_DIR, exist_ok=True)
LABEL = os.environ.get("LABEL", "y_p5_h10"); RET = os.environ.get("RET", "plan_ret_p5_h10")
OOS_YEARS = list(range(int(os.environ.get("OOS_FROM", 2016)), 2026))
ACCEPT_FROM, ACCEPT_TO = "2025-09-01", "2026-08-14"
PURGE_EMBARGO_DAYS = 50            # 14-session label + 21-session embargo, in calendar days
FLOOR_LOGDV = float(np.log(1e7))
K_LIST = (5, 10, 20)
SEED = 7
META_COLS = {"fdate", "symbol", "sector", "daily", "entry_open", "entry_gap", "matured_14", "censored", "n_fwd_bars", "stop_pct_atr", "dv20_med", "hist_days", "n_names"}
_DS = {}

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def load_dataset(path=DS_PATH):
    if path not in _DS:
        ds = pd.read_parquet(path)
        ds = ds.sort_values(["fdate", "symbol"]).reset_index(drop=True)
        ds["fyear"] = ds.fdate.dt.year
        _DS[path] = ds
    return _DS[path]

def feature_cols(ds):
    lab = [c for c in ds.columns if c.startswith(("y_", "plan_ret_", "exit_k_", "mfe_", "mae_", "r_o1_", "ew_ret_", "spy_ret_"))]
    return [c for c in ds.columns if c not in META_COLS and c not in lab and c != "fyear"]

BLOCKS = {
  "momentum": ["r_5d","r_10d","r_21d","r_63d","r_126d","r_252d","r_12_1","rs_1w","rs_1m","rs_3m","rs_6m","accel","mom_score","px_sma20","px_sma50","px_sma200","sma50_slope","sma200_slope","sec_r_5d","sec_r_21d","sec_rs_21d","sec_breadth_50"],
  "reversal": ["r_1d","r_2d","clv_1d","gap_1d","streak","up_share_10","up_share_21","px_20dh"],
  "volatility": ["atr_pct14","rvol_10","rvol_21","rvol_63","rvol_252","vol_ratio_10_63","vol_ratio_21_252","bbw_pct","park_vol_21","gap_vol_21","max_ret_21","min_ret_21","skew_63","kurt_63","volvol_63","idio_vol_63","beta_63","range_pct_1d","cs_atr_rank"],
  "position": ["px_52wh","px_52wl","rng52w_pos","px_ath","days_since_52wh"],
  "volume": ["log_dv20","rvol5","dv_ratio_5_60","updown_vol_20","obv_slope_20","amihud_21","n_3sig_vol_21","vol_z_1d","days_since_maxvol_63","cs_dv_rank","log_price"],
  "events": ["days_since_earn","exp_days_to_earn","earn_window","earn_recent","earn_covered","ins_net_90","ins_nbuy_90"],
  "regime": ["ew_r_5d","ew_r_21d","ew_r_63d","ew_vol_21","ew_dd_252","breadth_50","breadth_200","disp_21","share_up_1d","newhigh_share","spy_r_5d","spy_r_21d","vix","vix_pct_252","vix_missing","dow","month"],
}

def cohort_level(ds, feats):
    nun = ds.groupby("fdate")[feats].nunique().max()
    return [f for f in feats if nun[f] <= 1]

def rank_transform(ds, feats):
    """within-date percentile ranks for cross-sectional features; expanding percentile (prior dates only)
    for date-level features. Level-free (M-001 v4 convention)."""
    X = pd.DataFrame(index=ds.index)
    coh = set(cohort_level(ds, feats)); cs = [f for f in feats if f not in coh]
    if cs: X[cs] = ds.groupby("fdate")[cs].rank(pct=True).astype("float32")
    for f in coh:
        s = ds.groupby("fdate")[f].first().sort_index(); vals = s.values.astype("float64")
        pct = np.full(len(vals), np.nan, dtype="float32")
        order = np.argsort(np.arange(len(vals)))
        # expanding percentile via sorted insertion
        import bisect
        seen = []
        for i, v in enumerate(vals):
            if len(seen) >= 30 and not np.isnan(v):
                pct[i] = bisect.bisect_left(seen, v) / len(seen)
            if not np.isnan(v): bisect.insort(seen, v)
        X[f] = ds.fdate.map(pd.Series(pct, index=s.index)).astype("float32")
    return X[feats]

def make_model(kind, seed=SEED, n_jobs=8):
    if kind == "rf":
        return RandomForestClassifier(max_depth=6, min_samples_leaf=200, n_estimators=300, max_features=0.5, n_jobs=n_jobs, random_state=seed)
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6,
                             min_child_weight=200, reg_lambda=5.0, tree_method="hist", n_jobs=n_jobs, random_state=seed, eval_metric="aucpr")
    if kind == "xgb_reg":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6,
                            min_child_weight=200, reg_lambda=5.0, tree_method="hist", n_jobs=n_jobs, random_state=seed, objective="reg:pseudohubererror")
    if kind == "xgbrank":
        from xgboost import XGBRanker
        return XGBRanker(objective="rank:ndcg", lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=8, n_estimators=400, max_depth=4,
                         learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, min_child_weight=200, reg_lambda=5.0, tree_method="hist", n_jobs=n_jobs, random_state=seed)
    raise ValueError(kind)

def fit_predict(kind, Xtr, ytr, rtr, gtr, Xte, cfg):
    if kind == "bench":
        f = cfg["bench_feature"]; sgn = cfg.get("bench_sign", 1.0)
        return sgn * Xte[f].values.astype("float64")
    if kind == "random":
        return np.random.RandomState(cfg.get("seed", SEED)).rand(len(Xte))
    if kind == "rule":
        return cfg["rule"](Xte)
    if kind == "logit":
        med = Xtr.median().fillna(0.5); m = make_model(kind); m.fit(Xtr.fillna(med).fillna(0.5), ytr); return m.predict_proba(Xte.fillna(med).fillna(0.5))[:, 1]
    if kind == "rf":
        med = Xtr.median().fillna(0.5); m = make_model(kind, n_jobs=cfg.get("n_jobs", 8)); m.fit(Xtr.fillna(med).fillna(0.5), ytr); return m.predict_proba(Xte.fillna(med).fillna(0.5))[:, 1]
    if kind == "xgb":
        m = make_model(kind, n_jobs=cfg.get("n_jobs", 8)); m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
    if kind == "xgb_reg":
        m = make_model(kind, n_jobs=cfg.get("n_jobs", 8)); m.fit(Xtr, np.clip(rtr, -0.3, 0.3)); return m.predict(Xte)
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        med = Xtr.median().fillna(0.5); m = make_pipeline(StandardScaler(), Ridge(alpha=cfg.get("alpha", 1.0)))
        m.fit(Xtr.fillna(med).fillna(0.5), np.clip(rtr, -0.3, 0.3)); return m.predict(Xte.fillna(med).fillna(0.5))
    if kind == "xgb3":
        from xgboost import XGBClassifier
        y3 = cfg["_y3"][cfg["_idx_tr"]]
        m = XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6, min_child_weight=200,
                          reg_lambda=5.0, tree_method="hist", n_jobs=cfg.get("n_jobs", 8), random_state=SEED, objective="multi:softprob", num_class=3)
        m.fit(Xtr, y3); P = m.predict_proba(Xte); return P[:, 1] - P[:, 2]
    if kind == "xgbrank":
        # graded relevance from plan return quantile bins within date (0..4)
        rel = pd.Series(rtr).groupby(gtr.values).rank(pct=True).values
        rel = np.clip((rel * 5).astype(int), 0, 4)
        order = np.argsort(gtr.values, kind="stable")
        Xs, rs, gs = Xtr.iloc[order], rel[order], gtr.values[order]
        _, sizes = np.unique(gs, return_counts=True)
        m = make_model(kind, n_jobs=cfg.get("n_jobs", 8)); m.fit(Xs, rs, group=sizes); return m.predict(Xte)
    raise ValueError(kind)

# ---------------------------------------------------------------- metrics
def topk_metrics(df, score, K, floor=False):
    """per-day top-K decision metrics; df has fdate, y, ret, hit-type columns, spy-relative."""
    d = df if not floor else df[df.log_dv20 >= FLOOR_LOGDV]
    if d.empty: return {}
    d = d.assign(score=score[d.index] if isinstance(score, pd.Series) else score[d.index.values] if len(score) == len(df) else score)
    d = d.assign(rk=d.groupby("fdate")["score"].rank(ascending=False, method="first"))
    top = d[d.rk <= K]
    per_day = top.groupby("fdate").agg(prec=("y", "mean"), ret=("ret", "mean"), stop=("stopped", "mean"), n=("y", "size"),
                                        mfe=("mfe", "median"), mae=("mae", "median"), rel=("rel", "mean"))
    base = d.groupby("fdate")["y"].mean().reindex(per_day.index); base_ret = d.groupby("fdate")["ret"].mean().reindex(per_day.index)
    out = {"days": int(len(per_day)), "prec": float(per_day.prec.mean()), "base": float(base.mean()), "lift": float(per_day.prec.mean() / max(base.mean(), 1e-9)),
           "ret_mean": float(per_day.ret.mean()), "ret_median": float(top.ret.median()), "base_ret": float(base_ret.mean()),
           "stopped": float(per_day.stop.mean()), "mfe_med": float(per_day.mfe.median()), "mae_med": float(per_day.mae.median()),
           "rel_mean": float(per_day.rel.mean()) if per_day.rel.notna().any() else None,
           "neg_share": float((top.ret < 0).mean())}
    # month-block bootstrap CI on the daily mean plan return and precision
    mo = per_day.index.to_period("M"); groups = [per_day[mo == m] for m in mo.unique()]
    rng = np.random.RandomState(SEED); nb = 300; rets = np.empty(nb); precs = np.empty(nb)
    for b in range(nb):
        pick = rng.randint(0, len(groups), len(groups)); s = pd.concat([groups[i] for i in pick])
        rets[b] = s.ret.mean(); precs[b] = s.prec.mean()
    out["ret_ci"] = [float(np.percentile(rets, 2.5)), float(np.percentile(rets, 97.5))]
    out["prec_ci"] = [float(np.percentile(precs, 2.5)), float(np.percentile(precs, 97.5))]
    return out

def ndcg_at_k(df, score, K=10, floor=False):
    d = df if not floor else df[df.log_dv20 >= FLOOR_LOGDV]
    if d.empty: return None
    d = d.assign(score=score[d.index.values] if len(score) == len(df) else score)
    gain = (d.ret.clip(-0.3, 0.3) + 0.3)            # non-negative graded gain
    d = d.assign(gain=gain)
    d = d.assign(rk=d.groupby("fdate")["score"].rank(ascending=False, method="first"),
                 irk=d.groupby("fdate")["gain"].rank(ascending=False, method="first"))
    disc = lambda r: 1.0 / np.log2(r + 1)
    dcg = d[d.rk <= K].assign(w=lambda x: x.gain * disc(x.rk)).groupby("fdate").w.sum()
    idcg = d[d.irk <= K].assign(w=lambda x: x.gain * disc(x.irk)).groupby("fdate").w.sum()
    return float((dcg / idcg).mean())

def rank_ic(df, score, floor=False):
    d = df if not floor else df[df.log_dv20 >= FLOOR_LOGDV]
    d = d.assign(score=score[d.index.values] if len(score) == len(df) else score)
    ics = d.groupby("fdate")[["score", "ret"]].apply(lambda g: spearmanr(g.score, g.ret).correlation if len(g) > 30 else np.nan).dropna()
    return {"ic_mean": float(ics.mean()), "ic_std": float(ics.std()), "icir": float(ics.mean() / max(ics.std(), 1e-9)), "ic_pos_share": float((ics > 0).mean())}

def screening(df, score):
    y = df.y.values; s = score
    ok = ~np.isnan(s)
    if ok.sum() < 100 or len(np.unique(y[ok])) < 2: return {}
    return {"auc": float(roc_auc_score(y[ok], s[ok])), "pr_auc": float(average_precision_score(y[ok], s[ok])), "n": int(ok.sum())}

def evaluate(df, score):
    res = {"screen": screening(df, score)}
    for floor in (False, True):
        tag = "floored" if floor else "all"
        res[tag] = {f"top{K}": topk_metrics(df, score, K, floor) for K in K_LIST}
        res[tag]["ndcg10"] = ndcg_at_k(df, score, 10, floor)
        res[tag]["ic"] = rank_ic(df, score, floor)
    return res

# ---------------------------------------------------------------- walk-forward
def run_config(name, cfg, log=log):
    ds = load_dataset(cfg.get("dataset", DS_PATH))
    feats = cfg["feats"]; kind = cfg["kind"]
    label = cfg.get("label", LABEL); ret = cfg.get("ret", RET)
    X = rank_transform(ds, feats) if cfg.get("ranks") else ds[feats].astype("float32")
    if cfg.get("miss_ind"):
        for f in feats:
            if ds[f].isna().mean() > 0.02: X[f + "_na"] = ds[f].isna().astype("float32")
    ev_cols = pd.DataFrame({"fdate": ds.fdate, "y": ds[label].astype("float32"), "ret": ds[ret].astype("float32"),
                            "stopped": ((ds[label] == 0) & (ds["exit_k_" + label[2:]] < int(label.split("_h")[1]))).astype("float32"),
                            "mfe": ds["mfe_" + label.split("_h")[1]], "mae": ds["mae_" + label.split("_h")[1]],
                            "rel": ds["r_o1_c10"] - ds["spy_ret_10"], "log_dv20": ds.log_dv20})
    matured = (ds.matured_14 == 1) & ds[label].notna()
    train_from = pd.Timestamp(cfg.get("train_from", "1900-01-01"))
    preds = pd.Series(np.nan, index=ds.index, dtype="float64")
    folds = {}
    def fit_fold(test_mask, cutoff, tag):
        tr = matured & (ds.fdate <= cutoff) & (ds.fdate >= train_from) & (ds.daily == 0)
        if cfg.get("train_floor"): tr &= ds.log_dv20 >= FLOOR_LOGDV
        idx_tr = np.where(tr)[0]
        cap = cfg.get("train_cap", 2_000_000 if kind == "rf" else None)
        if cap and len(idx_tr) > cap: idx_tr = np.sort(np.random.RandomState(SEED).choice(idx_tr, cap, replace=False))
        idx_te = np.where(test_mask)[0]
        if len(idx_te) == 0: return
        t1 = time.time()
        if kind == "xgb3":
            hh = int(label.split("_h")[1]); ek = ds["exit_k_" + label[2:]].values
            cfg["_y3"] = np.where(ev_cols.y.values == 1, 1, np.where((ev_cols.y.values == 0) & (ek < hh), 2, 0)).astype(int); cfg["_idx_tr"] = idx_tr
        p = fit_predict(kind, X.iloc[idx_tr], ev_cols.y.values[idx_tr], ev_cols.ret.values[idx_tr], ds.fdate.iloc[idx_tr], X.iloc[idx_te], cfg)
        preds.iloc[idx_te] = p
        sub = ev_cols.iloc[idx_te]
        m = evaluate(sub.reset_index(drop=True), np.asarray(p, dtype="float64"))
        m["n_train"] = int(len(idx_tr)); m["n_test"] = int(len(idx_te)); m["cutoff"] = str(cutoff.date()); m["secs"] = round(time.time() - t1, 1)
        folds[tag] = m
        f10 = m["floored"]["top10"]
        log(f"  {name} {tag}: n_tr {len(idx_tr):,} n_te {len(idx_te):,} auc {m['screen'].get('auc', float('nan')):.3f} "
            f"floored prec@10 {f10.get('prec', float('nan')):.3f} (base {f10.get('base', float('nan')):.3f}) ret@10 {f10.get('ret_mean', float('nan'))*100:+.2f}% ({m['secs']}s)")
    for Y in OOS_YEARS:
        test = matured & (ds.fyear == Y) & (ds.daily == 0)
        cutoff = pd.Timestamp(f"{Y}-01-01") - pd.Timedelta(days=PURGE_EMBARGO_DAYS)
        fit_fold(test, cutoff, str(Y))
    # acceptance window: daily rows, model fitted through the embargoed cutoff
    acc = matured & (ds.fdate >= ACCEPT_FROM) & (ds.fdate <= ACCEPT_TO) & (ds.daily == 1)
    fit_fold(acc, pd.Timestamp(ACCEPT_FROM) - pd.Timedelta(days=PURGE_EMBARGO_DAYS), "accept")
    # pooled OOS (walk-forward years)
    oos = matured & ds.fyear.isin(OOS_YEARS) & (ds.daily == 0) & preds.notna()
    pooled = evaluate(ev_cols[oos].reset_index(drop=True), preds[oos].values)
    # gates (pre-registered in SPEC §0)
    yrs = [str(y) for y in OOS_YEARS if str(y) in folds]
    ga = sum(folds[y]["floored"]["top10"].get("lift", 0) >= 1.3 for y in yrs)
    gb_ci = pooled["floored"]["top10"].get("ret_ci", [np.nan, np.nan])
    gates = {"GA_years_lift>=1.3": ga, "GA_pass": ga >= 8, "GB_pooled_ret_ci": gb_ci, "GB_pass": bool(gb_ci[0] > 0)}
    out = {"config": {k: v for k, v in cfg.items() if k not in ("feats", "rule")}, "n_feats": len(feats), "label": label, "ret": ret,
           "folds": folds, "pooled": pooled, "gates": gates, "ts": time.strftime("%Y-%m-%d %H:%M"),
           "feats_hash": hashlib.md5(",".join(feats).encode()).hexdigest()[:8]}
    pd.DataFrame({"fdate": ds.fdate[preds.notna()], "symbol": ds.symbol[preds.notna()], "pred": preds[preds.notna()].astype("float32")}).to_parquet(os.path.join(PRED_DIR, f"{name}.parquet"), index=False)
    return out

def append_ledger(entry):
    entry["ts"] = time.strftime("%Y-%m-%d %H:%M")
    with open(os.path.join(ROOT, "results", "trial_ledger.jsonl"), "a") as f: f.write(json.dumps(entry, default=str) + "\n")

# ---------------------------------------------------------------- configurations
def all_feats(ds):
    return [f for f in feature_cols(ds) if f not in ("dv20_med", "hist_days", "n_names")]
def block(ds, names): return [f for f in all_feats(ds) if any(f in BLOCKS[b] for b in names)]
def rule_m011(X):
    ok = (X["px_52wh"] >= -0.08) & (X["atr_pct14"] >= 0.05) & (X["px_sma50"] > 0)
    return np.where(ok, X["rs_1m"].values, -1.0)

def configs(ds):
    F = all_feats(ds); NOMOM = [f for f in F if f not in BLOCKS["momentum"]]
    NOVOL = [f for f in F if f not in BLOCKS["volatility"]]
    CORE8 = ["atr_pct14", "range_pct_1d", "min_ret_21", "max_ret_21", "beta_63", "gap_vol_21", "px_ath", "px_52wl"]
    try:
        _fa = json.load(open(os.path.join(ROOT, "results", "feature_audit.json"))); CORE30 = [x["feature"] if isinstance(x, dict) else x for x in _fa["core_features"]]
    except Exception: CORE30 = CORE8
    C = {
      "bench_random":    dict(kind="random", feats=["atr_pct14"]),
      "bench_atr":       dict(kind="bench", feats=["atr_pct14"], bench_feature="atr_pct14"),
      "bench_rvol21":    dict(kind="bench", feats=["rvol_21"], bench_feature="rvol_21"),
      "bench_accel":     dict(kind="bench", feats=["accel"], bench_feature="accel"),
      "bench_rs1m":      dict(kind="bench", feats=["rs_1m"], bench_feature="rs_1m"),
      "bench_mom_score": dict(kind="bench", feats=["mom_score"], bench_feature="mom_score"),
      "bench_r5d_rev":   dict(kind="bench", feats=["r_5d"], bench_feature="r_5d", bench_sign=-1.0),
      "rule_m011_mom":   dict(kind="rule", feats=["px_52wh", "atr_pct14", "px_sma50", "rs_1m"], rule=rule_m011),
      "logit_rank":      dict(kind="logit", feats=F, ranks=True),
      "rf_rank":         dict(kind="rf", feats=F, ranks=True, train_cap=400_000),   # cap cut 1.5M->400k on 2026-09-08 02:30: 1,835 s per fold at 1.5M; RF is a challenger judged on precision +2pp
      "xgb_raw":         dict(kind="xgb", feats=F),
      "xgb_rank":        dict(kind="xgb", feats=F, ranks=True),
      "xgb_reg_rank":    dict(kind="xgb_reg", feats=F, ranks=True),
      "xgbrank_ndcg":    dict(kind="xgbrank", feats=F, ranks=True),
      "xgb_rank_nomom":  dict(kind="xgb", feats=NOMOM, ranks=True),
      "xgb_rank_novol":  dict(kind="xgb", feats=NOVOL, ranks=True),
      "xgb_rank_from2003": dict(kind="xgb", feats=F, ranks=True, train_from="2003-01-01"),
      "xgb_rank_from2009": dict(kind="xgb", feats=F, ranks=True, train_from="2009-01-01"),
      "xgb_rank_from2016": dict(kind="xgb", feats=F, ranks=True, train_from="2016-01-01"),
      "xgb_rank_from2021": dict(kind="xgb", feats=F, ranks=True, train_from="2021-01-01"),
      "xgb_rank_floor":  dict(kind="xgb", feats=F, ranks=True, train_floor=True),
      "xgb_rank_p3h5":   dict(kind="xgb", feats=F, ranks=True, label="y_p3_h5", ret="plan_ret_p3_h5"),
      "xgb_rank_p10h14": dict(kind="xgb", feats=F, ranks=True, label="y_p10_h14", ret="plan_ret_p10_h14"),
      "xgb_rank_fix5":   dict(kind="xgb", feats=F, ranks=True, label="y_p5_h10_fix5", ret="plan_ret_p5_h10_fix5"),
      # ---- chain 2 (economic objective variants; appended 2026-09-07 19:10 before any chain-2 result existed)
      "xgb3_rank":          dict(kind="xgb3", feats=F, ranks=True),
      "xgb_reg_rank_novol": dict(kind="xgb_reg", feats=NOVOL, ranks=True),
      "xgb_reg_rank_nomom": dict(kind="xgb_reg", feats=NOMOM, ranks=True),
      "xgb_reg_rank_from2009": dict(kind="xgb_reg", feats=F, ranks=True, train_from="2009-01-01"),
      "xgb_reg_rank_from2016": dict(kind="xgb_reg", feats=F, ranks=True, train_from="2016-01-01"),
      "xgb_reg_rank_p3h5":  dict(kind="xgb_reg", feats=F, ranks=True, label="y_p3_h5", ret="plan_ret_p3_h5"),
      "xgb_reg_rank_p10h14": dict(kind="xgb_reg", feats=F, ranks=True, label="y_p10_h14", ret="plan_ret_p10_h14"),
      "xgb_reg_rank_floor": dict(kind="xgb_reg", feats=F, ranks=True, train_floor=True),
      # ---- chain 4 (parsimony challengers; appended 2026-09-07 20:10 after xgb_reg_rank showed pooled IC 0.005 while
      #      Lane F's 8-feature linear score had OOS IC 0.030 -> test whether a small linear model ranks the plan return better)
      "ridge_rank_core8":   dict(kind="ridge", feats=CORE8, ranks=True),
      "ridge_rank_core30":  dict(kind="ridge", feats=CORE30, ranks=True),
      "ridge_rank_all":     dict(kind="ridge", feats=F, ranks=True),
      "xgb_reg_rank_core30": dict(kind="xgb_reg", feats=CORE30, ranks=True),
      "ridge_rank_core8_p10h14": dict(kind="ridge", feats=CORE8, ranks=True, label="y_p10_h14", ret="plan_ret_p10_h14"),
      "ridge_rank_core30_p10h14": dict(kind="ridge", feats=CORE30, ranks=True, label="y_p10_h14", ret="plan_ret_p10_h14"),
    }
    return C

def main():
    ds = load_dataset(); C = configs(ds)
    names = sys.argv[1:] or list(C)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for n in names:
        if n in res and not os.environ.get("FORCE"): log(f"skip {n} (done)"); continue
        log(f"=== {n} ===")
        try: r = run_config(n, C[n])
        except Exception as e:
            import traceback; log(f"FAILED {n}: {e}\n{traceback.format_exc()[-1500:]}"); continue
        res[n] = r; json.dump(res, open(OUT, "w"), indent=1, default=str)
        append_ledger({"config": n, "cfg": r["config"], "n_feats": r["n_feats"], "label": r["label"], "protocol": f"walk-forward expanding {OOS_YEARS[0]}-{OOS_YEARS[-1]} + accept, purge/embargo {PURGE_EMBARGO_DAYS}d",
                       "pooled_auc": r["pooled"]["screen"].get("auc"), "floored_prec10": r["pooled"]["floored"]["top10"].get("prec"), "floored_ret10": r["pooled"]["floored"]["top10"].get("ret_mean"), "gates": r["gates"]})
        p = r["pooled"]["floored"]["top10"]
        log(f"{n}: pooled auc {r['pooled']['screen'].get('auc')} floored prec@10 {p.get('prec')} base {p.get('base')} ret@10 {p.get('ret_mean')} ci {p.get('ret_ci')} gates {r['gates']}")
    open(os.path.join(ROOT, "state", os.environ.get("DONE_MARK", "WF_RUN_DONE")), "w").write(time.strftime("%Y-%m-%d %H:%M"))
    log("all done")

if __name__ == "__main__": main()
