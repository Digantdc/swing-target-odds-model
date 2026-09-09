#!/usr/bin/env python3
"""M-022 feasibility probe (pre-registered 2026-09-09): how much 21-session EXCESS-RETURN signal does the local
point-in-time data hold, and how much does an events/fundamentals block add?
Label: within-date demeaned 21-session return from the next open (rank-equivalent to excess over the equal-weight
universe); reported also vs SPY (2016->). Cohorts: the existing every-4th-session rows (daily era thinned to every
4th date). Features: A = M-021's 89 price/volume/regime features; E = events block built here (earnings-announcement
reaction EAR, abnormal volume, days since; XBRL SUE and revenue growth by filing date; FINRA short interest by
availability date). Learners on within-date ranks: XGB regressor (A, A+E, E), ridge (A+E). Walk-forward 2016-2025,
60-day purge/embargo, + acceptance 2025-09->2026-07. Metrics: per-date rank IC, decile spread, floored top-10 mean
excess return per entry (month-block CI), naive 21-session book vs SPY. Output probe/m022_probe.json + PROBE.md."""
import json, os, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TV = os.path.dirname(ROOT); GM = os.path.join(TV, "growth-model", "data"); DASH = os.path.join(TV, "sp500-dashboard", "data")
sys.path.insert(0, os.path.join(ROOT, "code")); import wf_swing as W
t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
H = 21; FLOOR = float(np.log(1e7)); SEED = 7
ds = pd.read_parquet(os.path.join(ROOT, "data", "dataset_swing.parquet"))
dd = np.sort(ds.loc[ds.daily == 1, "fdate"].unique()); keep = (ds.daily == 0) | ds.fdate.isin(set(dd[::4]))
ds = ds[keep & (ds.fdate >= "2003-01-01")].sort_values(["fdate", "symbol"]).reset_index(drop=True)
feats_A = [f for f in W.all_feats(ds) if f in ds.columns]
log(f"rows {len(ds):,} dates {ds.fdate.nunique()} feats_A {len(feats_A)}")
# ---------------- panel matrices for labels and event features
px = pd.read_parquet(os.path.join(ROOT, "data", "panel.parquet")); px = px[px.symbol.isin(ds.symbol.unique())]
C = px.pivot(index="date", columns="symbol", values="close").astype("float32"); O = px.pivot(index="date", columns="symbol", values="open").astype("float32"); V = px.pivot(index="date", columns="symbol", values="volume").astype("float32")
del px; idx = C.index; syms = C.columns
R = C.pct_change(fill_method=None); EWR = R.clip(-0.5, 0.5).mean(axis=1); EWR[R.notna().sum(axis=1) < 50] = np.nan; EWI = (1 + EWR.fillna(0)).cumprod()
fd = pd.DatetimeIndex(np.sort(ds.fdate.unique()))
O1 = O.shift(-1).reindex(fd); C21 = C.shift(-H).reindex(fd); C10 = C.shift(-10).reindex(fd); C5 = C.shift(-5).reindex(fd)
r21 = (C21 / O1 - 1); r10 = (C10 / O1 - 1); r5 = (C5 / O1 - 1)
ew21 = (EWI.shift(-H) / EWI.shift(-1) - 1).reindex(fd)
bm = pd.read_parquet(os.path.join(DASH, "benchmarks.parquet")); spy = bm[bm.symbol == "SPY"].set_index("date").close.reindex(idx); spy21 = (spy.shift(-H) / spy.shift(-1) - 1).reindex(fd)
def take(M, name):
    ds[name] = M.stack(future_stack=True).reindex(pd.MultiIndex.from_arrays([ds.fdate, ds.symbol])).values.astype("float32")
take(r21, "r21"); take(r10, "r10"); take(r5, "r5")
ds["ew21"] = ds.fdate.map(ew21).astype("float32"); ds["spy21"] = ds.fdate.map(spy21).astype("float32")
ds["y21"] = ds.r21 - ds.groupby("fdate").r21.transform("mean")            # within-date demeaned = excess over the EW cohort
ds["y21_spy"] = ds.r21 - ds.spy21
log("labels done")
# ---------------- events block E (point-in-time)
ev = pd.read_parquet(os.path.join(GM, "edgar_8k_events.parquet")); ev = ev[ev.form.str.startswith("8-K") & ev["items"].astype(str).str.contains("2.02") & ev.symbol.isin(syms)]
acc = pd.to_datetime(ev.accepted, utc=True).dt.tz_convert("America/New_York"); ev["day"] = acc.dt.normalize().dt.tz_localize(None); ev["after_open"] = (acc.dt.hour * 60 + acc.dt.minute) >= 9 * 60 + 30
pos = pd.Series(np.arange(len(idx)), index=idx)
def react_day(d, after):   # trading day on which the market reacts
    i = idx.searchsorted(d); i = i + 1 if (after and i < len(idx) and idx[i] == d) else i
    return i
ev["ri"] = [react_day(d, a) for d, a in zip(ev.day, ev.after_open)]; ev = ev[(ev.ri >= 1) & (ev.ri < len(idx) - 1)]
Cv = C.values; Vv = V.values; EWIv = EWI.values; colpos = {s: j for j, s in enumerate(syms)}
ev["j"] = ev.symbol.map(colpos); ri = ev.ri.values; j = ev.j.values
with np.errstate(all="ignore"):
    ev["ear"] = (Cv[ri + 1, j] / Cv[ri - 1, j] - 1) - (EWIv[ri + 1] / EWIv[ri - 1] - 1)
    v60 = np.array([np.nanmean(Vv[max(0, i - 60):i, jj]) for i, jj in zip(ri, j)]); ev["abn_vol"] = Vv[ri, j] / v60
ev["avail"] = idx[np.minimum(ri + 1, len(idx) - 1)]        # known after the reaction day's close
ev = ev.sort_values(["symbol", "avail"]).dropna(subset=["ear"])
E = pd.DataFrame(index=ds.index); fdv = ds.fdate.values; symv = ds.symbol.values
ear = np.full(len(ds), np.nan, "float32"); abv = np.full(len(ds), np.nan, "float32"); dse = np.full(len(ds), np.nan, "float32")
for s, g in ev.groupby("symbol"):
    m = np.where(symv == s)[0]
    if len(m) == 0: continue
    av = g.avail.values.astype("datetime64[ns]"); k = np.searchsorted(av, fdv[m], side="right") - 1; ok = k >= 0
    mm = m[ok]; kk = k[ok]; gap = (fdv[mm] - av[kk]).astype("timedelta64[D]").astype(float)
    good = gap <= 120; ear[mm[good]] = g.ear.values[kk[good]]; abv[mm[good]] = g.abn_vol.values[kk[good]]; dse[mm[good]] = gap[good]
E["ear"] = ear; E["abn_vol_ear"] = abv; E["days_since_ear"] = dse; E["ear_recent"] = ((dse <= 10) & ~np.isnan(dse)).astype("float32")
log(f"EAR coverage {np.isfinite(ear).mean():.2f}")
# XBRL SUE + revenue growth, PIT by filed
w = pd.read_parquet(os.path.join(GM, "sec_facts_wide.parquet"), columns=["symbol", "tag", "start", "end", "val", "filed", "form"])
w = w[w.symbol.isin(syms) & w.tag.isin(["EarningsPerShareDiluted", "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "NetIncomeLoss"])]
w["start"] = pd.to_datetime(w.start); w["end"] = pd.to_datetime(w.end); w["filed"] = pd.to_datetime(w.filed); w["dur"] = (w.end - w.start).dt.days
q = w[(w.dur >= 80) & (w.dur <= 100)].sort_values("filed").drop_duplicates(["symbol", "tag", "end"], keep="first")
def pit_series(tag, fn):
    out = np.full(len(ds), np.nan, "float32")
    for s, g in q[q.tag == tag].groupby("symbol"):
        g = g.sort_values("end"); vals = g.val.values.astype(float); ends = g.end.values; filed = g.filed.values.astype("datetime64[ns]")
        feat = fn(vals); m = np.where(symv == s)[0]
        if len(m) == 0 or len(feat) == 0: continue
        order = np.argsort(filed); filed_s = filed[order]; feat_s = feat[order]
        k = np.searchsorted(filed_s, fdv[m], side="right") - 1; ok = k >= 0
        out[m[ok]] = feat_s[k[ok]]
    return out
def sue(v):
    d = v - np.roll(v, 4); d[:4] = np.nan; sd = pd.Series(d).rolling(8, min_periods=4).std().shift(1).values
    return d / np.where(sd > 1e-9, sd, np.nan)
def yoy(v):
    prev = np.roll(v, 4); prev[:4] = np.nan; return (v - prev) / np.abs(np.where(prev != 0, prev, np.nan))
E["sue"] = pit_series("EarningsPerShareDiluted", sue)
rv = pit_series("Revenues", yoy); rv2 = pit_series("RevenueFromContractWithCustomerExcludingAssessedTax", yoy); E["rev_yoy_q"] = np.where(np.isnan(rv), rv2, rv)
E["ni_sue"] = pit_series("NetIncomeLoss", lambda v: sue(v))
log(f"SUE coverage {np.isfinite(E.sue.values).mean():.2f}, rev {np.isfinite(E.rev_yoy_q.values).mean():.2f}")
# FINRA short interest (2020->), available ~12 calendar days after settlement
try:
    si = pd.read_parquet(os.path.join(DASH, "short_interest.parquet")); log(f"short interest cols {list(si.columns)[:10]}")
    dcol = next(c for c in si.columns if "settle" in c.lower() or "date" in c.lower()); scol = next(c for c in si.columns if "symbol" in c.lower() or "ticker" in c.lower())
    dtc = next((c for c in si.columns if "cover" in c.lower()), None); sic = next((c for c in si.columns if "short" in c.lower() and "interest" in c.lower() and "pct" not in c.lower()), None)
    si["avail"] = pd.to_datetime(si[dcol]) + pd.Timedelta(days=12); si = si.sort_values([scol, "avail"])
    si["si_chg"] = si.groupby(scol)[sic].pct_change() if sic else np.nan
    dtcv = np.full(len(ds), np.nan, "float32"); chgv = np.full(len(ds), np.nan, "float32")
    for s, g in si.groupby(scol):
        m = np.where(symv == s)[0]
        if len(m) == 0: continue
        av = g.avail.values.astype("datetime64[ns]"); k = np.searchsorted(av, fdv[m], side="right") - 1; ok = k >= 0
        if dtc: dtcv[m[ok]] = g[dtc].values[k[ok]]
        chgv[m[ok]] = g.si_chg.values[k[ok]]
    E["si_dtc"] = dtcv; E["si_chg"] = chgv
except Exception as e: log(f"short interest skipped: {e}")
feats_E = list(E.columns); ds = pd.concat([ds, E], axis=1); log(f"feats_E {feats_E}")
ds["fyear"] = ds.fdate.dt.year
# ---------------- walk-forward
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr
X_all = W.rank_transform(ds, feats_A + feats_E)
def fit_predict(kind, feats, itr, ite):
    Xtr, Xte = X_all[feats].iloc[itr], X_all[feats].iloc[ite]; y = np.clip(ds.y21.values[itr], -0.5, 0.5)
    if kind == "xgb":
        m = XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6, min_child_weight=200, reg_lambda=5.0, tree_method="hist", n_jobs=8, random_state=SEED, objective="reg:pseudohubererror")
        m.fit(Xtr, y); return m.predict(Xte)
    med = Xtr.median().fillna(0.5); m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)); m.fit(Xtr.fillna(med).fillna(0.5), y); return m.predict(Xte.fillna(med).fillna(0.5))
def metrics(sub, pred):
    d = sub.assign(pred=pred); d = d[d.y21.notna()]
    fl = d[d.log_dv20 >= FLOOR].copy()
    ic = fl.groupby("fdate")[["pred", "y21"]].apply(lambda g: spearmanr(g.pred, g.y21).correlation if len(g) > 30 else np.nan).dropna()
    fl["rk"] = fl.groupby("fdate").pred.rank(ascending=False, method="first"); fl["dec"] = fl.groupby("fdate").pred.transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    top = fl[fl.rk <= 10].groupby("fdate").agg(ex=("y21", "mean"), raw=("r21", "mean"), spy=("spy21", "first"), ew=("ew21", "first"))
    dec = fl.groupby("dec").y21.mean()
    return {"ic_mean": float(ic.mean()), "ic_std": float(ic.std()), "icir": float(ic.mean() / max(ic.std(), 1e-9)), "ic_pos_share": float((ic > 0).mean()), "n_dates": int(len(ic)),
            "top10_excess_ew_pct": float(top.ex.mean() * 100), "top10_raw_pct": float(top.raw.mean() * 100), "top10_vs_spy_pct": float((top.raw - top.spy).mean() * 100) if top.spy.notna().any() else None,
            "spy21_pct": float(top.spy.mean() * 100) if top.spy.notna().any() else None, "d10_minus_d1_pct": float((dec.iloc[-1] - dec.iloc[0]) * 100)}, top
CONFIGS = {"xgb_A": ("xgb", feats_A), "xgb_AE": ("xgb", feats_A + feats_E), "xgb_E": ("xgb", feats_E), "ridge_AE": ("ridge", feats_A + feats_E), "ridge_E": ("ridge", feats_E)}
if os.environ.get("CONFIGS"): CONFIGS = {k: v for k, v in CONFIGS.items() if k in os.environ["CONFIGS"].split(",")}
OUT_JSON = os.path.join(ROOT, "probe", os.environ.get("OUT", "m022_probe.json"))
res = {}; tops = {}
for name, (kind, feats) in CONFIGS.items():
    res[name] = {"per_year": {}}; allpred = pd.Series(np.nan, index=ds.index); log(f"=== {name} ({len(feats)} feats)")
    for Y in list(range(2016, 2026)) + ["accept"]:
        if Y == "accept": te = ds.fdate >= "2025-09-01"; cutoff = pd.Timestamp("2025-09-01") - pd.Timedelta(days=60)
        else: te = (ds.fyear == Y) & (ds.fdate < "2025-09-01"); cutoff = pd.Timestamp(f"{Y}-01-01") - pd.Timedelta(days=60)
        tr = (ds.fdate <= cutoff) & ds.y21.notna(); itr = np.where(tr)[0]; ite = np.where(te & ds.y21.notna())[0]
        if len(ite) == 0: continue
        p = fit_predict(kind, feats, itr, ite); allpred.iloc[ite] = p
        m, _ = metrics(ds.iloc[ite], p); res[name]["per_year"][str(Y)] = m
        log(f"  {name} {Y}: IC {m['ic_mean']:+.4f} (pos {m['ic_pos_share']:.2f}) top10 ex {m['top10_excess_ew_pct']:+.2f}% vs SPY {m['top10_vs_spy_pct']} d10-d1 {m['d10_minus_d1_pct']:+.2f}%")
    oos = allpred.notna() & (ds.fdate < "2025-09-01"); mp, top = metrics(ds[oos], allpred[oos].values); res[name]["pooled"] = mp
    mo = top.index.to_period("M"); g = [top[mo == m_].ex.values for m_ in mo.unique()]; rng = np.random.RandomState(SEED); b = []
    for _ in range(500):
        pick = rng.randint(0, len(g), len(g)); b.append(np.concatenate([g[i] for i in pick]).mean())
    res[name]["pooled"]["top10_excess_ci_pct"] = [float(np.percentile(b, 2.5) * 100), float(np.percentile(b, 97.5) * 100)]
    ics = []
    for Y, m in res[name]["per_year"].items():
        if Y != "accept": ics.append(m["ic_mean"])
    res[name]["pooled"]["ic_years_pos"] = int(sum(i > 0 for i in ics)); tops[name] = top
    keep_pred = allpred.notna()
    pd.DataFrame({"fdate": ds.fdate[keep_pred], "symbol": ds.symbol[keep_pred], "pred": allpred[keep_pred].astype("float32"), "y21": ds.y21[keep_pred], "r21": ds.r21[keep_pred], "r10": ds.r10[keep_pred], "r5": ds.r5[keep_pred],
                  "spy21": ds.spy21[keep_pred], "ew21": ds.ew21[keep_pred], "atr_pct14": ds.atr_pct14[keep_pred], "log_dv20": ds.log_dv20[keep_pred], "sector": ds.sector[keep_pred], "beta_63": ds.beta_63[keep_pred], "px_52wh": ds.px_52wh[keep_pred], "daily": ds.daily[keep_pred]}).to_parquet(os.path.join(ROOT, "probe", f"preds_{name}.parquet"), index=False)
    log(f"{name} POOLED: IC {mp['ic_mean']:+.4f} ICIR {mp['icir']:.2f} years>0 {res[name]['pooled']['ic_years_pos']}/10 top10 excess {mp['top10_excess_ew_pct']:+.2f}% CI {res[name]['pooled']['top10_excess_ci_pct']} vs SPY {mp['top10_vs_spy_pct']}")
    json.dump(res, open(OUT_JSON, "w"), indent=1)
# feature-level IC for the E block (univariate, floored)
fl = ds[(ds.log_dv20 >= FLOOR) & ds.y21.notna() & (ds.fyear >= 2005)]
uni = {}
for f in feats_E:
    ic = fl.groupby("fdate")[[f, "y21"]].apply(lambda g: spearmanr(g[f], g.y21, nan_policy="omit").correlation if g[f].notna().sum() > 30 else np.nan).dropna()
    uni[f] = {"ic": float(ic.mean()), "icir": float(ic.mean() / max(ic.std(), 1e-9)), "coverage": float(fl[f].notna().mean()), "dates": int(len(ic))}
res["_univariate_E"] = uni; res["_meta"] = {"rows": int(len(ds)), "feats_A": len(feats_A), "feats_E": feats_E, "label": "21-session return from next open, within-date demeaned (EW-excess); vs SPY reported", "ts": time.strftime("%Y-%m-%d %H:%M")}
json.dump(res, open(OUT_JSON, "w"), indent=1)
with open(os.path.join(ROOT, "probe", os.environ.get("MD", "PROBE.md")), "w") as f:
    f.write("# M-022 feasibility probe — 21-session excess return, walk-forward 2016–2025 (floored ≥$10M/day)\n\n| config | feats | pooled IC | ICIR | IC years>0 | top-10 excess vs EW (per entry) | 95% CI | top-10 vs SPY | d10−d1 | accept IC | accept top-10 vs SPY |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    for n, r in res.items():
        if n.startswith("_"): continue
        p = r["pooled"]; a = r["per_year"].get("accept", {})
        f.write(f"| {n} | {len(CONFIGS[n][1])} | {p['ic_mean']:+.4f} | {p['icir']:.2f} | {p['ic_years_pos']}/10 | {p['top10_excess_ew_pct']:+.2f}% | [{p['top10_excess_ci_pct'][0]:+.2f}, {p['top10_excess_ci_pct'][1]:+.2f}] | {p['top10_vs_spy_pct']:+.2f}% | {p['d10_minus_d1_pct']:+.2f}% | {a.get('ic_mean', float('nan')):+.4f} | {a.get('top10_vs_spy_pct', float('nan')):+.2f}% |\n")
    f.write("\n## Events block, univariate (per-date rank IC vs the 21-session excess return, 2005→)\n\n| feature | IC | ICIR | coverage |\n|---|---|---|---|\n")
    for k, v in uni.items(): f.write(f"| {k} | {v['ic']:+.4f} | {v['icir']:.2f} | {v['coverage']:.2f} |\n")
log("done"); open(os.path.join(ROOT, "state", os.environ.get("MARK", "PROBE_DONE")), "w").write(time.strftime("%Y-%m-%d %H:%M"))
