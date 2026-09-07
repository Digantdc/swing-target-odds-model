#!/usr/bin/env python3
"""LANE B — sensitivity grid. Full factorial over the ten dimensions the owner can actually set:

    K considered/day (5/10/20) x slots N (5/7/10) x target T (3/5/10%) x horizon H (5/10/14 sessions)
    x stop (1.0/1.5/2.0 x ATR14, fixed 5%) x liquidity floor ($10M/$50M) x regime filter
    (none / ew_r_63d>0 / breadth_200>0.4) x sector cap (on/off) x gap veto (skip entry gapping >+3%)
    x one-name-per-day cap (on/off)   =  15,552 cells, run on both eras.

    python3 code/b_grid.py <config> [<config> ...]

Merges "sensitivity" into results/backtest_swing_<config>.json (the primary cell, the 10 best and 10
worst cells, and one-at-a-time marginal effects), and flags any cell whose annualised improvement over
the primary cell exceeds the primary cell's own bootstrap CI width as possible selection noise.
"""
import os, sys, json, time, itertools
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_common as B
import b_backtest as BT

DIMS = {
    "K": [5, 10, 20],
    "N": [5, 7, 10],
    "T": [3, 5, 10],
    "H": [5, 10, 14],
    "stop": ["atr1.0", "atr1.5", "atr2.0", "fix5"],
    "floor": [B.FLOOR10, B.FLOOR50],
    "regime": ["none", "ewr", "breadth"],
    "sector_cap": [True, False],
    "gap_veto": [False, True],
    "one_per_day": [False, True],
}
PRIMARY = dict(B.DEFAULT)
FLOOR_NAME = {B.FLOOR10: "10M", B.FLOOR50: "50M"}


def cell_stats(pool, bars, panel, cfg, params, era):
    bk = B.run_book(pool, bars, cfg, params, era)
    if bk is None:
        return None
    d, e = B.mtm_daily(bk, pool, bars, panel)
    cap = bk["N"] * B.SLOT_USD
    tr = bk["trades"]
    eq = d.cumsum()
    dd = (eq - eq.cummax()) / cap
    nsess = len(d)
    tot = tr.pnl.sum() / cap
    dr = d / cap
    return {"trades": int(len(tr)), "ann_ret": float(tot * 252.0 / max(nsess, 1)),
            "total_ret": float(tot), "mean_trade": float(tr.ret.mean()),
            "median_trade": float(tr.ret.median()),
            "sharpe": float(dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 0 else float("nan"),
            "max_dd": float(dd.min()), "win_rate": float((tr.ret > 0).mean()),
            "stop_share": float(((tr.y == 0) & (tr.ek < params.get("H", 10))).mean()),
            "mean_hold": float(tr.ek.mean()), "exposure": float(e.mean() / bk["N"]),
            "pnl_usd": float(tr.pnl.sum()), "book_usd": float(cap),
            "trades_per_week": float(len(tr) / max(nsess / 5.0, 1e-9)),
            "profit_factor": float(tr.pnl[tr.pnl > 0].sum() / abs(tr.pnl[tr.pnl < 0].sum())) if (tr.pnl < 0).any() else None,
            "ruin": bool((cap + eq).min() <= 0)}


def key(p):
    return {k: (FLOOR_NAME[p[k]] if k == "floor" else p[k]) for k in DIMS}


def run_grid(cfg, pool, bars, panel, min_trades=100):
    names = list(DIMS)
    combos = list(itertools.product(*[DIMS[n] for n in names]))
    B.log(f"{cfg}: {len(combos)} cells x 2 eras")
    rows = []
    t0 = time.time()
    for i, c in enumerate(combos):
        p = dict(PRIMARY)
        p.update(dict(zip(names, c)))
        r = {"cell": key(p)}
        for era in ("sampled", "accept"):
            s = cell_stats(pool, bars, panel, cfg, p, era)
            if s:
                r[era] = s
        rows.append(r)
        if (i + 1) % 1000 == 0:
            B.log(f"  {cfg} {i+1}/{len(combos)} ({time.time()-t0:.0f}s)")
    return rows


def summarise(rows, ci_hi, min_trades=100):
    """primary cell, 10 best / 10 worst by sampled-era annualised return, marginal effects."""
    pk = key(PRIMARY)
    prim = next((r for r in rows if r["cell"] == pk), None)
    ok = [r for r in rows if "sampled" in r and r["sampled"]["trades"] >= min_trades]
    ok.sort(key=lambda r: r["sampled"]["ann_ret"], reverse=True)
    base = prim["sampled"]["ann_ret"] if prim and "sampled" in prim else float("nan")

    def slim(r, rank=None):
        o = {"cell": r["cell"], "rank": rank}
        for era in ("sampled", "accept"):
            if era in r:
                o[era] = {k: round(v, 5) if isinstance(v, float) else v
                          for k, v in r[era].items()
                          if k in ("trades", "ann_ret", "mean_trade", "sharpe", "max_dd", "win_rate",
                                   "stop_share", "exposure", "trades_per_week", "profit_factor", "ruin")}
        o["delta_ann_vs_primary"] = round(r["sampled"]["ann_ret"] - base, 5) if "sampled" in r else None
        o["exceeds_primary_CI"] = bool(r["sampled"]["ann_ret"] > ci_hi) if ("sampled" in r and np.isfinite(ci_hi)) else None
        return o

    best = [slim(r, i + 1) for i, r in enumerate(ok[:10])]
    worst = [slim(r, len(ok) - i) for i, r in enumerate(ok[-10:][::-1])]
    # one-at-a-time marginals from the primary cell
    marg = {}
    for dim, levels in DIMS.items():
        marg[dim] = []
        for lv in levels:
            p = dict(PRIMARY)
            p[dim] = lv
            k = key(p)
            r = next((x for x in rows if x["cell"] == k), None)
            if not r or "sampled" not in r:
                continue
            e = {"level": FLOOR_NAME[lv] if dim == "floor" else lv,
                 "is_primary": k == pk}
            for era in ("sampled", "accept"):
                if era in r:
                    e[era] = {kk: round(vv, 5) for kk, vv in r[era].items()
                              if kk in ("trades", "ann_ret", "mean_trade", "sharpe", "max_dd", "win_rate", "exposure")}
            e["delta_ann_vs_primary"] = round(r["sampled"]["ann_ret"] - base, 5)
            e["exceeds_primary_CI"] = bool(r["sampled"]["ann_ret"] > ci_hi) if np.isfinite(ci_hi) else None
            marg[dim].append(e)
    return {"primary_cell": slim(prim) if prim else None, "primary_ann_ret_ci95_hi": ci_hi,
            "best10": best, "worst10": worst, "marginals": marg,
            "n_cells": len(rows), "n_cells_scored": len(ok), "min_trades_for_ranking": min_trades,
            "noise_note": ("A cell flagged exceeds_primary_CI=true beat the primary cell by more than the "
                           "primary cell's own 95% month-block bootstrap band; with 15,552 cells that is what "
                           "selection noise looks like, so treat it as a hypothesis, not a setting.")}


def main():
    t0 = time.time()
    cfgs = sys.argv[1:] or ["bench_atr"]
    panel = B.Panel()
    ds = B.load_ds()
    pool, bars = B.build_pool(cfgs, panel, topn=40, ds=ds)
    B.log(f"pool {len(pool):,} rows ({time.time()-t0:.0f}s)")
    for cfg in cfgs:
        p = os.path.join(B.ROOT, "results", f"backtest_swing_{cfg}.json")
        cur = json.load(open(p)) if os.path.exists(p) else {"config": cfg}
        ci_hi = cur.get("eras", {}).get("sampled", {}).get("stats", {}).get("ann_ret_ci95", [np.nan, np.nan])[1]
        rows = run_grid(cfg, pool, bars, panel)
        cur["sensitivity"] = summarise(rows, float(ci_hi))
        cur["sensitivity"]["dims"] = {k: ([FLOOR_NAME[x] for x in v] if k == "floor" else v) for k, v in DIMS.items()}
        json.dump(cur, open(p, "w"), indent=1, default=str)
        B.log(f"{cfg}: grid written ({time.time()-t0:.0f}s)")
        # compact full grid for the report writer (scratch, not a project output)
        pd.DataFrame([{**r["cell"], **{f"s_{k}": v for k, v in r.get("sampled", {}).items()},
                       **{f"a_{k}": v for k, v in r.get("accept", {}).items()}} for r in rows]).to_parquet(
            os.path.join(B.SCRATCH, f"grid_{cfg}.parquet"), index=False)
    B.log(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
