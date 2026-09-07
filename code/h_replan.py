#!/usr/bin/env python3
"""Re-plan: evaluate every configuration's OOS predictions under every exit plan the dataset carries
(T x H triple barrier with 1.5xATR stop, fixed-5% stop, time-exit-only, same-day) without refitting.
Answers "which plan should the ranked list be traded with" per config. Floored (>= $10M/day), walk-forward
years (daily==0) pooled + per year; acceptance window separately. Output results/replan_swing.json + REPLAN.md."""
import json, os, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(ROOT, "results"); PRED = os.path.join(ROOT, "validation", "wf_preds")
FLOOR = float(np.log(1e7)); K = int(os.environ.get("K", 10))
PLANS = {f"p{t}_h{h}": (f"y_p{t}_h{h}", f"plan_ret_p{t}_h{h}") for t in (3, 5, 10) for h in (5, 10, 14)}
PLANS["p5_h10_fix5"] = ("y_p5_h10_fix5", "plan_ret_p5_h10_fix5")
TIME = {"time_c5": "r_o1_c5", "time_c10": "r_o1_c10", "time_c14": "r_o1_c14", "sameday_c1": "r_o1_c1"}
cols = ["fdate", "symbol", "log_dv20", "daily", "matured_14", "spy_ret_10"] + sorted({c for v in PLANS.values() for c in v}) + list(TIME.values())
ds = pd.read_parquet(os.path.join(ROOT, "data", "dataset_swing.parquet"), columns=cols)
ds = ds[(ds.matured_14 == 1) & (ds.log_dv20 >= FLOOR)]; ds["fyear"] = ds.fdate.dt.year
names = sys.argv[1:] or [f[:-8] for f in sorted(os.listdir(PRED)) if f.endswith(".parquet")]
out = json.load(open(os.path.join(RES, "replan_swing.json"))) if os.path.exists(os.path.join(RES, "replan_swing.json")) else {}
def ci(per_day):
    mo = per_day.index.to_period("M"); g = [per_day[mo == m].values for m in mo.unique()]; rng = np.random.RandomState(7); b = []
    for _ in range(300):
        pick = rng.randint(0, len(g), len(g)); b.append(np.concatenate([g[i] for i in pick]).mean())
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
for n in names:
    pr = pd.read_parquet(os.path.join(PRED, f"{n}.parquet")); d = ds.merge(pr, on=["fdate", "symbol"], how="inner")
    d["rk"] = d.groupby("fdate")["pred"].rank(ascending=False, method="first"); top = d[d.rk <= K]
    res = {}
    for era, sub in (("wf", top[top.daily == 0]), ("accept", top[top.daily == 1])):
        if sub.empty: continue
        r = {}
        for pname, (yc, rc) in PLANS.items():
            pd_ = sub.groupby("fdate").agg(ret=(rc, "mean"), hit=(yc, "mean")); base = d[d.daily == (0 if era == "wf" else 1)].groupby("fdate")[yc].mean().reindex(pd_.index)
            r[pname] = {"ret_pct": float(pd_.ret.mean() * 100), "ret_ci_pct": [x * 100 for x in ci(pd_.ret.dropna())] if era == "wf" else None, "hit": float(pd_.hit.mean()), "lift": float(pd_.hit.mean() / max(base.mean(), 1e-9)),
                        "years_pos": int((sub.groupby("fyear")[rc].mean() > 0).sum()) if era == "wf" else None, "n_years": int(sub.fyear.nunique()) if era == "wf" else None}
        for pname, rc in TIME.items():
            pd_ = sub.groupby("fdate")[rc].mean(); rel = (sub.groupby("fdate")["r_o1_c10"].mean() - sub.groupby("fdate")["spy_ret_10"].mean()) if pname == "time_c10" else None
            r[pname] = {"ret_pct": float(pd_.mean() * 100 - 0.25), "ret_ci_pct": [x * 100 - 0.25 for x in ci(pd_.dropna())] if era == "wf" else None, "years_pos": int((sub.groupby("fyear")[rc].mean() > 0.0025).sum()) if era == "wf" else None,
                        "spy_rel_pct": float(rel.mean() * 100) if rel is not None and rel.notna().any() else None}
        res[era] = r
    out[n] = res; best = max(res["wf"], key=lambda k: res["wf"][k]["ret_pct"]); print(f"{n:22s} best wf plan {best:12s} {res['wf'][best]['ret_pct']:+.2f}% ci {res['wf'][best].get('ret_ci_pct')}  | p5_h10 {res['wf']['p5_h10']['ret_pct']:+.2f}%  p10_h14 {res['wf']['p10_h14']['ret_pct']:+.2f}%  time_c14 {res['wf']['time_c14']['ret_pct']:+.2f}%")
json.dump(out, open(os.path.join(RES, "replan_swing.json"), "w"), indent=1)
with open(os.path.join(RES, "REPLAN.md"), "w") as f:
    f.write(f"# Re-plan table — floored top-{K}/day, walk-forward 2016–2025 (mean net return per trade, %, month-block CI) — {time.strftime('%Y-%m-%d %H:%M')}\n\n| config | " + " | ".join(list(PLANS) + list(TIME)) + " | accept p5_h10 | accept p10_h14 |\n|---|" + "---|" * (len(PLANS) + len(TIME) + 2) + "\n")
    for n, res in out.items():
        w = res["wf"]; a = res.get("accept", {})
        f.write(f"| {n} | " + " | ".join(f"{w[p]['ret_pct']:+.2f}" for p in list(PLANS) + list(TIME)) + f" | {a.get('p5_h10', {}).get('ret_pct', float('nan')):+.2f} | {a.get('p10_h14', {}).get('ret_pct', float('nan')):+.2f} |\n")
    f.write("\nReading: a configuration is only useful if some plan column is positive with a CI above zero in the walk-forward era AND positive in the acceptance window. Time-exit columns include the 0.25% cost.\n")
