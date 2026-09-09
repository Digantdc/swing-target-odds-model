#!/usr/bin/env python3
"""Audit of the M-022 probe signal before any build decision: tails/medians, volatility tilt, IC inside ATR terciles,
liquidity floors, beta adjustment, sector concentration, tranche-level book vs SPY net of costs, IC bootstrap CI.
Reads probe/preds_<config>.parquet; writes probe/AUDIT.md + probe/audit.json."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PR = os.path.join(ROOT, "probe")
cfgs = sys.argv[1:] or ["xgb_AE", "xgb_A"]; SEED = 7; COST = 0.0025
def bootstrap(per_date, nb=500):
    mo = per_date.index.to_period("M"); g = [per_date[mo == m].values for m in mo.unique()]; rng = np.random.RandomState(SEED); b = []
    for _ in range(nb):
        pick = rng.randint(0, len(g), len(g)); b.append(np.concatenate([g[i] for i in pick]).mean())
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
out = {}; md = ["# M-022 probe audit\n"]
for c in cfgs:
    d = pd.read_parquet(os.path.join(PR, f"preds_{c}.parquet")); d = d[d.y21.notna()].copy(); d["fyear"] = d.fdate.dt.year
    wf = d[(d.daily == 0) & (d.fyear <= 2025) & (d.fdate < "2025-09-01")].copy(); acc = d[d.fdate >= "2025-09-01"].copy()
    res = {}
    for tag, floor in (("floor10M", np.log(1e7)), ("floor50M", np.log(5e7)), ("floor100M", np.log(1e8))):
        f = wf[wf.log_dv20 >= floor].copy(); f["rk"] = f.groupby("fdate").pred.rank(ascending=False, method="first")
        top = f[f.rk <= 10].copy(); top["ex_w"] = top.y21.clip(-1, 1); top["vs_spy"] = top.r21 - top.spy21; top["vs_spy_beta"] = top.r21 - top.beta_63.clip(0, 3).fillna(1) * top.spy21
        pdm = top.groupby("fdate").agg(ex=("y21", "mean"), ex_med=("y21", "median"), ex_w=("ex_w", "mean"), vs_spy=("vs_spy", "mean"), vs_spy_beta=("vs_spy_beta", "mean"), raw=("r21", "mean"), spy=("spy21", "first"), atr=("atr_pct14", "median"), beta=("beta_63", "mean"))
        uni_atr = f.groupby("fdate").atr_pct14.median()
        ic = f.groupby("fdate")[["pred", "y21"]].apply(lambda g: spearmanr(g.pred, g.y21).correlation if len(g) > 30 else np.nan).dropna()
        # IC inside ATR terciles
        f["atr_t"] = f.groupby("fdate").atr_pct14.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
        ic_t = {int(t): float(f[f.atr_t == t].groupby("fdate")[["pred", "y21"]].apply(lambda g: spearmanr(g.pred, g.y21).correlation if len(g) > 30 else np.nan).dropna().mean()) for t in (0, 1, 2)}
        top_t = top.groupby("fdate").apply(lambda g: (g.atr_pct14 > uni_atr.loc[g.name]).mean()).mean()
        # sector concentration + one-per-sector cap
        conc = top.groupby("fdate").sector.apply(lambda s: s.value_counts().iloc[0] / len(s)).mean()
        capped = f.sort_values(["fdate", "rk"]).groupby("fdate").apply(lambda g: g.drop_duplicates("sector").head(10)).reset_index(drop=True)
        cap_ex = capped.groupby("fdate").y21.mean().mean(); cap_spy = (capped.r21 - capped.spy21).groupby(capped.fdate).mean().mean()
        # tranche-level book: every entry date is a tranche held 21 sessions; annualise x12; net of cost
        tr_net = pdm.raw - COST; spy_tr = pdm.spy
        ann_book = float(tr_net.mean() * 12 * 100); ann_spy = float(spy_tr.mean() * 12 * 100)
        sharpe_book = float(tr_net.mean() / tr_net.std() * np.sqrt(12)); sharpe_spy = float(spy_tr.mean() / spy_tr.std() * np.sqrt(12))
        yrs = pdm.groupby(pdm.index.year).agg(ex=("ex", "mean"), vs_spy=("vs_spy", "mean"), ex_med=("ex_med", "mean"))
        res[tag] = {"dates": int(len(pdm)), "ic_mean": float(ic.mean()), "ic_ci": bootstrap(ic), "icir": float(ic.mean() / ic.std()), "ic_by_atr_tercile": ic_t,
                    "top10_excess_mean_pct": float(pdm.ex.mean() * 100), "top10_excess_ci_pct": [x * 100 for x in bootstrap(pdm.ex)], "top10_excess_winsor_pct": float(pdm.ex_w.mean() * 100),
                    "top10_excess_median_of_daily_medians_pct": float(pdm.ex_med.median() * 100), "top10_share_neg": float((top.y21 < 0).mean()), "top10_p05_pct": float(top.y21.quantile(0.05) * 100), "top10_p95_pct": float(top.y21.quantile(0.95) * 100), "top10_worst_pct": float(top.y21.min() * 100),
                    "top10_vs_spy_pct": float(pdm.vs_spy.mean() * 100), "top10_vs_spy_ci_pct": [x * 100 for x in bootstrap(pdm.vs_spy.dropna())] if pdm.vs_spy.notna().sum() > 50 else None, "top10_vs_spy_beta_adj_pct": float(pdm.vs_spy_beta.mean() * 100),
                    "top10_mean_beta": float(pdm.beta.mean()), "top10_median_atr_pct": float(pdm.atr.median() * 100), "universe_median_atr_pct": float(uni_atr.median() * 100), "top10_share_above_median_atr": float(top_t),
                    "top_sector_share": float(conc), "one_per_sector_excess_pct": float(cap_ex * 100), "one_per_sector_vs_spy_pct": float(cap_spy * 100),
                    "book_ann_net_pct": ann_book, "spy_ann_pct": ann_spy, "book_sharpe_tranche": sharpe_book, "spy_sharpe_tranche": sharpe_spy,
                    "ex2020_top10_excess_pct": float(pdm[pdm.index.year != 2020].ex.mean() * 100), "ex2020_vs_spy_pct": float(pdm[pdm.index.year != 2020].vs_spy.mean() * 100),
                    "years_vs_spy_pos": int((yrs.vs_spy > 0).sum()), "per_year": yrs.round(4).to_dict("index")}
    a = acc[acc.log_dv20 >= np.log(1e7)].copy(); a["rk"] = a.groupby("fdate").pred.rank(ascending=False, method="first"); at = a[a.rk <= 10]
    res["accept"] = {"dates": int(at.fdate.nunique()), "top10_excess_pct": float(at.groupby("fdate").y21.mean().mean() * 100), "top10_median_pct": float(at.y21.median() * 100), "vs_spy_pct": float((at.r21 - at.spy21).groupby(at.fdate).mean().mean() * 100), "share_neg": float((at.y21 < 0).mean())}
    out[c] = res
    r = res["floor10M"]
    md.append(f"## {c}\n\n| view | value |\n|---|---|\n| IC (pooled, ≥$10M) | {r['ic_mean']:+.4f} CI [{r['ic_ci'][0]:+.4f}, {r['ic_ci'][1]:+.4f}] ICIR {r['icir']:.2f} |\n| IC inside ATR terciles (low/mid/high) | {r['ic_by_atr_tercile'][0]:+.4f} / {r['ic_by_atr_tercile'][1]:+.4f} / {r['ic_by_atr_tercile'][2]:+.4f} |\n| top-10 excess vs EW, mean / winsorised / median-of-medians | {r['top10_excess_mean_pct']:+.2f}% CI [{r['top10_excess_ci_pct'][0]:+.2f}, {r['top10_excess_ci_pct'][1]:+.2f}] / {r['top10_excess_winsor_pct']:+.2f}% / {r['top10_excess_median_of_daily_medians_pct']:+.2f}% |\n| top-10 share negative / 5th pct / 95th pct / worst | {r['top10_share_neg']:.2f} / {r['top10_p05_pct']:+.1f}% / {r['top10_p95_pct']:+.1f}% / {r['top10_worst_pct']:+.1f}% |\n| top-10 vs SPY, raw / beta-adjusted | {r['top10_vs_spy_pct']:+.2f}% CI {r['top10_vs_spy_ci_pct']} / {r['top10_vs_spy_beta_adj_pct']:+.2f}% (mean beta {r['top10_mean_beta']:.2f}) |\n| volatility tilt: top-10 median ATR vs universe; share above median | {r['top10_median_atr_pct']:.1f}% vs {r['universe_median_atr_pct']:.1f}%; {r['top10_share_above_median_atr']:.2f} |\n| ex-2020: top-10 excess / vs SPY | {r['ex2020_top10_excess_pct']:+.2f}% / {r['ex2020_vs_spy_pct']:+.2f}% |\n| sector: top sector share / one-per-sector excess / vs SPY | {r['top_sector_share']:.2f} / {r['one_per_sector_excess_pct']:+.2f}% / {r['one_per_sector_vs_spy_pct']:+.2f}% |\n| tranche book net (×12) vs SPY; Sharpe | {r['book_ann_net_pct']:+.1f}% vs {r['spy_ann_pct']:+.1f}%; {r['book_sharpe_tranche']:.2f} vs {r['spy_sharpe_tranche']:.2f} |\n| years vs SPY > 0 | {r['years_vs_spy_pos']}/10 |\n| ≥$50M floor: IC / top-10 excess / vs SPY | {res['floor50M']['ic_mean']:+.4f} / {res['floor50M']['top10_excess_mean_pct']:+.2f}% / {res['floor50M']['top10_vs_spy_pct']:+.2f}% |\n| ≥$100M floor: IC / top-10 excess / vs SPY | {res['floor100M']['ic_mean']:+.4f} / {res['floor100M']['top10_excess_mean_pct']:+.2f}% / {res['floor100M']['top10_vs_spy_pct']:+.2f}% |\n| acceptance 2025-09→: top-10 excess / median / vs SPY / share neg | {res['accept']['top10_excess_pct']:+.2f}% / {res['accept']['top10_median_pct']:+.2f}% / {res['accept']['vs_spy_pct']:+.2f}% / {res['accept']['share_neg']:.2f} |\n")
    md.append("| year | top-10 excess | vs SPY | daily-median excess |\n|---|---|---|---|\n" + "\n".join(f"| {y} | {v['ex']*100:+.2f}% | {v['vs_spy']*100:+.2f}% | {v['ex_med']*100:+.2f}% |" for y, v in r["per_year"].items()) + "\n")
json.dump(out, open(os.path.join(PR, "audit.json"), "w"), indent=1); open(os.path.join(PR, "AUDIT.md"), "w").write("\n".join(md)); print("\n".join(md))
