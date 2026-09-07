#!/usr/bin/env python3
"""Lane C — calibration, lift bands, CSCV probability of backtest overfitting, deflated Sharpe.
Inputs: validation/wf_preds/<config>.parquet (OOS predictions), data/dataset_swing.parquet, results/walkforward_swing.json.
Outputs: results/calibration_swing.json, results/lift_bands_<config>.json, results/pbo_swing.json, results/CALIBRATION.md."""
import json, os, sys, itertools, time
import numpy as np, pandas as pd
from scipy.stats import norm, skew, kurtosis
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "validation", "wf_preds"); RES = os.path.join(ROOT, "results")
FLOOR = float(np.log(1e7))
LABEL, RET = "y_p5_h10", "plan_ret_p5_h10"
BINS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 1.0]
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
ds = pd.read_parquet(os.path.join(ROOT, "data", "dataset_swing.parquet"), columns=["fdate", "symbol", LABEL, RET, "log_dv20", "daily", "matured_14", "y_p3_h5", "plan_ret_p3_h5", "y_p10_h14", "plan_ret_p10_h14"])
ds = ds[ds.matured_14 == 1]; ds["fyear"] = ds.fdate.dt.year
wf = json.load(open(os.path.join(RES, "walkforward_swing.json")))
configs = [c for c in wf if os.path.exists(os.path.join(PRED, f"{c}.parquet"))]
calib = {}; series = {}; bands_all = {}
def ece(p, y, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1); e = 0.0
    for k in range(nb):
        m = b == k
        if m.sum(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)
for c in configs:
    pr = pd.read_parquet(os.path.join(PRED, f"{c}.parquet")); d = ds.merge(pr, on=["fdate", "symbol"], how="inner")
    lab = wf[c].get("label", LABEL); ret = wf[c].get("ret", RET)
    d = d[d[lab].notna()]
    fl = d[d.log_dv20 >= FLOOR].copy()
    # daily top-10 plan-return series on floored rows (walk-forward years, sampled days only) for PBO/DSR
    s = fl[fl.daily == 0].copy(); s["rk"] = s.groupby("fdate")["pred"].rank(ascending=False, method="first")
    series[c] = s[s.rk <= 10].groupby("fdate")[ret].mean()
    # lift bands: rank-pct bins within date -> realised precision & plan return, per year (min/median) + acceptance
    fl["rp"] = fl.groupby("fdate")["pred"].rank(ascending=False, method="first") / fl.groupby("fdate")["pred"].transform("size")
    fl["bin"] = pd.cut(fl.rp, [0] + BINS, labels=[f"top{b*100:g}%" if b < 1 else "rest" for b in BINS])
    per = fl[fl.daily == 0].groupby(["fyear", "bin"], observed=True).agg(prec=(lab, "mean"), ret=(ret, "mean"), n=(lab, "size")).reset_index()
    base = fl[fl.daily == 0].groupby("fyear")[lab].mean()
    per["lift"] = per.prec / per.fyear.map(base)
    acc = fl[fl.daily == 1].groupby("bin", observed=True).agg(prec=(lab, "mean"), ret=(ret, "mean"), n=(lab, "size"))
    acc_base = fl[fl.daily == 1][lab].mean()
    bands = []
    for b, lbl in zip([0] + BINS[:-1], per.bin.cat.categories):
        g = per[per.bin == lbl]
        bands.append({"label": lbl, "upto": BINS[list(per.bin.cat.categories).index(lbl)], "lift_median": float(g.lift.median()), "lift_min": float(g.lift.min()), "prec_median": float(g.prec.median()),
                      "ret_median_pct": float(g.ret.median() * 100), "ret_min_pct": float(g.ret.min() * 100), "years_ret_pos": int((g.ret > 0).sum()), "years": int(len(g)),
                      "accept_prec": float(acc.loc[lbl, "prec"]) if lbl in acc.index else None, "accept_lift": float(acc.loc[lbl, "prec"] / acc_base) if lbl in acc.index else None,
                      "accept_ret_pct": float(acc.loc[lbl, "ret"] * 100) if lbl in acc.index else None})
    bands_all[c] = bands; json.dump({"config": c, "label": lab, "bands": bands, "per_year": per.to_dict("records")}, open(os.path.join(RES, f"lift_bands_{c}.json"), "w"), indent=1, default=str)
    # calibration (classifiers: pred in [0,1])
    p = d.pred.values.astype("float64"); y = d[lab].values.astype("float64")
    if np.nanmin(p) >= 0 and np.nanmax(p) <= 1 and wf[c]["config"].get("kind") in ("xgb", "rf", "logit"):
        out = {"kind": "classifier", "years": {}}
        for yr, g in d.groupby("fyear"):
            pp, yy = g.pred.values.astype("float64"), g[lab].values.astype("float64")
            if len(g) < 500: continue
            br = float(np.mean((pp - yy) ** 2)); br0 = float(np.mean((yy.mean() - yy) ** 2))
            dec = pd.qcut(pp, 10, labels=False, duplicates="drop"); rel = pd.DataFrame({"p": pp, "y": yy, "d": dec}).groupby("d").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
            top = rel.iloc[-1]
            z = np.log(np.clip(pp, 1e-6, 1 - 1e-6) / (1 - np.clip(pp, 1e-6, 1 - 1e-6)))
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), yy)
            out["years"][str(yr)] = {"n": int(len(g)), "base": float(yy.mean()), "pred_mean": float(pp.mean()), "brier": br, "brier_skill": float(1 - br / br0), "ece": ece(pp, yy),
                                     "slope": float(lr.coef_[0][0]), "intercept": float(lr.intercept_[0]), "top_decile_pred": float(top.p), "top_decile_real": float(top.y), "top_decile_ratio": float(top.p / max(top.y, 1e-9)),
                                     "reliability": rel.round(4).to_dict("records")}
        yrs = out["years"]; out["summary"] = {"ece_median": float(np.median([v["ece"] for v in yrs.values()])), "brier_skill_median": float(np.median([v["brier_skill"] for v in yrs.values()])),
                                              "slope_median": float(np.median([v["slope"] for v in yrs.values()])), "top_decile_ratio_range": [float(min(v["top_decile_ratio"] for v in yrs.values())), float(max(v["top_decile_ratio"] for v in yrs.values()))],
                                              "level_valid": bool(np.median([v["ece"] for v in yrs.values()]) <= 0.03 and all(0.8 <= v["top_decile_ratio"] <= 1.25 for v in yrs.values()))}
    else:
        out = {"kind": "score", "years": {}}
        for yr, g in d.groupby("fyear"):
            dec = pd.qcut(g.pred.rank(method="first"), 10, labels=False); rel = g.assign(d=dec).groupby("d").agg(pred=("pred", "mean"), ret=(ret, "mean"), hit=(lab, "mean"), n=(lab, "size"))
            out["years"][str(yr)] = {"n": int(len(g)), "decile_table": rel.round(4).to_dict("records"), "monotone_ret": bool(rel.ret.is_monotonic_increasing), "top_minus_bottom_ret_pct": float((rel.ret.iloc[-1] - rel.ret.iloc[0]) * 100)}
    calib[c] = out; log(f"{c}: bands top1% lift med {bands[1]['lift_median']:.2f} ret med {bands[1]['ret_median_pct']:+.2f}% | {out.get('summary', {}).get('ece_median', 'score')}")
json.dump(calib, open(os.path.join(RES, "calibration_swing.json"), "w"), indent=1, default=str)
# ---- CSCV / PBO on the daily top-10 series across configurations (Bailey et al.), 8 blocks, combos of 4
S = pd.DataFrame(series).dropna(how="all")
S = S.loc[:, S.notna().mean() > 0.95].dropna()
cfgs = list(S.columns); n = len(S); nb = 8; blocks = np.array_split(np.arange(n), nb)
ranks_oos = []; logits = []
for comb in itertools.combinations(range(nb), nb // 2):
    isx = np.concatenate([blocks[i] for i in comb]); oos = np.concatenate([blocks[i] for i in range(nb) if i not in comb])
    mi = S.iloc[isx].mean(); mo = S.iloc[oos].mean()
    best = mi.idxmax(); r = (mo.rank(ascending=True) / (len(cfgs) + 1))[best]
    ranks_oos.append(float(r)); logits.append(float(np.log(r / (1 - r))))
pbo = float(np.mean(np.array(logits) < 0))
# deflated Sharpe (per-observation series; each observation = one entry day's top-10 mean plan return)
def dsr(x, n_trials):
    x = np.asarray(x, dtype="float64"); T = len(x); sr = x.mean() / x.std(ddof=1)
    sk, ku = skew(x), kurtosis(x, fisher=False)
    # expected max SR under n_trials of zero-skill (Bailey & Lopez de Prado approximation), variance from the trial SR spread
    v = np.var([S[c].mean() / S[c].std(ddof=1) for c in cfgs]) if len(cfgs) > 1 else 1.0 / T
    sr0 = np.sqrt(v) * ((1 - np.euler_gamma) * norm.ppf(1 - 1 / n_trials) + np.euler_gamma * norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    return {"sr_per_obs": float(sr), "sr0_expected_max": float(sr0), "T": int(T), "n_trials": int(n_trials), "dsr_prob": float(norm.cdf(z)), "skew": float(sk), "kurt": float(ku)}
ledger_n = sum(1 for _ in open(os.path.join(RES, "trial_ledger.jsonl"))) if os.path.exists(os.path.join(RES, "trial_ledger.jsonl")) else len(cfgs)
best_cfg = S.mean().idxmax()
pbo_out = {"configs": cfgs, "n_obs": int(n), "blocks": nb, "combos": len(ranks_oos), "pbo": pbo, "is_best_oos_rank_median": float(np.median(ranks_oos)),
           "mean_series": S.mean().round(5).to_dict(), "best_by_mean": best_cfg, "dsr_best": dsr(S[best_cfg].values, max(ledger_n, len(cfgs))),
           "dsr_by_config": {c: dsr(S[c].values, max(ledger_n, len(cfgs)))["dsr_prob"] for c in cfgs}}
json.dump(pbo_out, open(os.path.join(RES, "pbo_swing.json"), "w"), indent=1, default=str)
with open(os.path.join(RES, "CALIBRATION.md"), "w") as f:
    f.write(f"# Calibration, lift bands, PBO — M-021 ({time.strftime('%Y-%m-%d %H:%M')})\n\n")
    f.write(f"**PBO (CSCV, {nb} blocks, {len(ranks_oos)} combinations, {len(cfgs)} configurations, floored daily top-10 plan return):** {pbo:.2f}; in-sample best = `{best_cfg}`, deflated-Sharpe probability {pbo_out['dsr_best']['dsr_prob']:.2f} (trials counted = {max(ledger_n, len(cfgs))}).\n\n")
    f.write("| config | kind | ECE (median yr) | Brier skill | slope | top-decile pred/real | level-valid | top1% lift med/min | top1% ret med/min | top5% lift med/min | top5% ret med/min |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    for c in configs:
        o = calib[c]; s = o.get("summary", {}); b = {x["label"]: x for x in bands_all[c]}
        f.write(f"| {c} | {o['kind']} | {s.get('ece_median', float('nan')):.3f} | {s.get('brier_skill_median', float('nan')):.3f} | {s.get('slope_median', float('nan')):.2f} | {s.get('top_decile_ratio_range', [float('nan')]*2)[0]:.2f}–{s.get('top_decile_ratio_range', [float('nan')]*2)[1]:.2f} | {s.get('level_valid', 'n/a')} | {b['top1%']['lift_median']:.2f}/{b['top1%']['lift_min']:.2f} | {b['top1%']['ret_median_pct']:+.2f}/{b['top1%']['ret_min_pct']:+.2f} | {b['top5%']['lift_median']:.2f}/{b['top5%']['lift_min']:.2f} | {b['top5%']['ret_median_pct']:+.2f}/{b['top5%']['ret_min_pct']:+.2f} |\n")
    f.write("\nReading: lift = realised precision in the bin / that year's base rate; ret = mean net plan return in the bin (%); med/min across the walk-forward years 2016–2025. A bin whose min-year return is negative is not a bin to concentrate in.\n")
open(os.path.join(ROOT, "state", "CALIB_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M")); log("done")
