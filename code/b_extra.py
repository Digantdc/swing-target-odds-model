#!/usr/bin/env python3
"""LANE B — supplementary evidence that the ten-dimension grid does not cover.

(1) Universe-level plan surface: mean net return of every (target, horizon, stop) plan over ALL
    production-floored matured rows 2016+, i.e. what the plan is worth before any ranking at all.
(2) Plan return by within-day ATR rank bucket — where the ATR tail turns toxic.
(3) An ATR ceiling swept as a post-ranking veto (rank first, then skip anything above the cap), which
    is the rule the first two tables imply and which the main grid has no dimension for.

    python3 code/b_extra.py <config> [<config> ...]

Merges "supplementary" into results/backtest_swing_<config>.json.
"""
import os, sys, json, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_common as B
import b_grid as G

ATR_CAPS = [None, 0.14, 0.12, 0.10, 0.08, 0.06, 0.04]


def universe_tables():
    tags = [(t, h) for t in (3, 5, 10) for h in (5, 10, 14)]
    cols = ["fdate", "log_dv20", "matured_14", "atr_pct14", "plan_ret_p5_h10_fix5", "y_p5_h10_fix5"]
    cols += [f"plan_ret_p{t}_h{h}" for t, h in tags] + [f"y_p{t}_h{h}" for t, h in tags] + \
            [f"exit_k_p{t}_h{h}" for t, h in tags]
    ds = pd.read_parquet(B.DS_PATH, columns=cols, filters=[("fdate", ">=", pd.Timestamp("2016-01-01"))])
    ds = ds[(ds.matured_14 == 1) & (ds.log_dv20 >= B.FLOOR10)]
    surf = {}
    for t, h in tags:
        r, y, k = ds[f"plan_ret_p{t}_h{h}"], ds[f"y_p{t}_h{h}"], ds[f"exit_k_p{t}_h{h}"]
        surf[f"T{t}_H{h}_atr1.5"] = {"mean": float(r.mean()), "median": float(r.median()),
                                     "hit": float(y.mean()), "stop": float(((y == 0) & (k < h)).mean()),
                                     "mean_hold": float(k.mean())}
    surf["T5_H10_fix5"] = {"mean": float(ds.plan_ret_p5_h10_fix5.mean()),
                           "median": float(ds.plan_ret_p5_h10_fix5.median()),
                           "hit": float(ds.y_p5_h10_fix5.mean()), "stop": None, "mean_hold": None}
    ds["rk"] = ds.groupby("fdate").atr_pct14.rank(ascending=False, method="first")
    lab = ["1-10", "11-25", "26-50", "51-100", "101-250", "251-500", "500+"]
    ds["b"] = pd.cut(ds.rk, [0, 10, 25, 50, 100, 250, 500, 1e9], labels=lab)
    g = ds.groupby("b", observed=True)
    tiers = {str(k): {"n": int(v), "atr_median": float(g.atr_pct14.median()[k]),
                      "T5_H10_atr1.5_mean": float(g.plan_ret_p5_h10.mean()[k]),
                      "T5_H10_hit": float(g.y_p5_h10.mean()[k]),
                      "T5_H10_fix5_mean": float(g.plan_ret_p5_h10_fix5.mean()[k]),
                      "T10_H14_atr1.5_mean": float(g.plan_ret_p10_h14.mean()[k]),
                      "T10_H14_hit": float(g.y_p10_h14.mean()[k])}
             for k, v in g.size().items()}
    return {"n_rows": int(len(ds)), "median_names_per_day": float(ds.groupby("fdate").size().median()),
            "plan_surface_floored_universe": surf, "by_atr_rank_bucket": tiers,
            "note": ("Universe means are per candidate row, net of the 0.25% round trip; they are what the "
                     "plan is worth with no ranking at all. Only T=10%/H=10-14 is positive, and only just.")}


def atr_cap_sweep(pool, bars, panel, cfg, base_params, label):
    out = []
    for cap in ATR_CAPS:
        p = dict(base_params)
        p["atr_max"] = cap
        row = {"variant": label, "atr_max": cap}
        for era in ("sampled", "accept"):
            s = G.cell_stats(pool, bars, panel, cfg, p, era)
            if s:
                row[era] = {k: v for k, v in s.items()
                            if k in ("trades", "ann_ret", "mean_trade", "sharpe", "max_dd", "win_rate",
                                     "exposure", "profit_factor", "ruin")}
        out.append(row)
    return out


def main():
    t0 = time.time()
    cfgs = sys.argv[1:] or ["bench_atr"]
    panel = B.Panel()
    ds = B.load_ds()
    pool, bars = B.build_pool(cfgs, panel, topn=40, ds=ds)
    B.log(f"pool {len(pool):,} ({time.time()-t0:.0f}s)")
    uni = universe_tables()
    B.log("universe tables done")
    for cfg in cfgs:
        p = os.path.join(B.ROOT, "results", f"backtest_swing_{cfg}.json")
        cur = json.load(open(p)) if os.path.exists(p) else {"config": cfg}
        variants = [("primary cell (T5 H10 1.5xATR K10 N7)", dict(B.DEFAULT)),
                    ("T10 H14 1.5xATR K10 N7", {**B.DEFAULT, "T": 10, "H": 14}),
                    ("T5 H10 1.5xATR K20 N7 no sector cap", {**B.DEFAULT, "K": 20, "sector_cap": False})]
        best = (cur.get("sensitivity", {}) or {}).get("best10")
        if best:
            c = best[0]["cell"]
            bp = {**B.DEFAULT, **{k: c[k] for k in ("K", "N", "T", "H", "stop", "regime", "sector_cap",
                                                    "gap_veto", "one_per_day")},
                  "floor": B.FLOOR10 if c["floor"] == "10M" else B.FLOOR50}
            variants.append(("best grid cell", bp))
        sweep = []
        for lab, bp in variants:
            sweep += atr_cap_sweep(pool, bars, panel, cfg, bp, lab)
        cur["supplementary"] = {"universe": uni, "atr_ceiling_sweep": sweep,
                                "atr_ceiling_note": ("The ATR ceiling is applied AFTER ranking, as a veto: "
                                                     "rank the day's floored names, then skip any candidate "
                                                     "whose ATR14 exceeds the cap. It is a live-executable "
                                                     "rule and the main grid has no dimension for it.")}
        json.dump(cur, open(p, "w"), indent=1, default=str)
        B.log(f"{cfg}: supplementary written ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
