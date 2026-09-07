#!/usr/bin/env python3
"""LANE B driver — owner's-book backtest, scenarios, Monte Carlo, capacity, per config.

    python3 code/b_backtest.py [config ...]      # default: every config finished in the full WF run

Writes results/backtest_swing_<config>.json. The sensitivity grid lives in code/b_grid.py.
Only configs present as keys of results/walkforward_swing.json are used — the pred parquets left over
from the smoke run are stale and must not be read.
"""
import os, sys, json, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_common as B

ROOT = B.ROOT
WF = os.path.join(ROOT, "results", "walkforward_swing.json")
LEDGER = os.path.join(ROOT, "results", "trial_ledger.jsonl")
ALWAYS = ["bench_atr", "bench_random"]

SCENARIOS = [
    ("2016-17 melt-up", "2016-01-01", "2017-12-31", "sampled"),
    ("2018Q4 selloff", "2018-09-20", "2018-12-31", "sampled"),
    ("2020 crash+rebound", "2020-02-01", "2020-06-30", "sampled"),
    ("2021-22 speculative bust", "2021-02-01", "2022-01-31", "sampled"),
    ("2022 bear", "2022-01-01", "2022-12-31", "sampled"),
    ("2023-24 recovery", "2023-01-01", "2024-12-31", "sampled"),
    ("acceptance 2025-09>2026-08", "2025-09-01", "2026-08-31", "accept"),
]


def done_configs():
    if not os.path.exists(WF):
        return []
    try:
        res = json.load(open(WF))
    except Exception:
        return []
    have = set(B.have_configs())
    return [c for c in res if c in have]


def n_trials():
    if not os.path.exists(LEDGER):
        return 1
    return sum(1 for _ in open(LEDGER))


# ------------------------------------------------------------------ EW index & stress
def ew_index(panel):
    C = panel.C
    r = C[1:] / C[:-1] - 1.0
    with np.errstate(invalid="ignore"):
        m = np.nanmean(np.where(np.abs(r) > 0.5, np.nan, r), axis=1)
    s = pd.Series(np.r_[0.0, m], index=panel.sess).fillna(0.0)
    return s


def ew_bh_stats(ew, d0, d1, cap, label="EW panel index buy&hold"):
    r = ew[(ew.index >= d0) & (ew.index <= d1)]
    if len(r) < 5:
        return {"label": label, "note": "unavailable"}
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    tot = float(eq.iloc[-1] - 1)
    return {"label": label, "sessions": int(len(r)), "first": str(r.index[0].date()), "last": str(r.index[-1].date()),
            "total_ret": tot, "ann_ret": float(tot * 252.0 / len(r)),
            "cagr_compounded": float(eq.iloc[-1] ** (252.0 / len(r)) - 1),
            "sharpe_daily": float(r.mean() / r.std() * np.sqrt(252)), "max_dd": float(dd.min()),
            "pnl_usd": float(cap * tot)}


def stress_read(daily, ew, cap, k=10):
    """book P&L on the worst k EW sessions and over the 10 sessions after each."""
    ew2 = ew.reindex(daily.index).fillna(0.0)
    worst = ew2.nsmallest(k)
    rows = []
    idx = daily.index
    for d, v in worst.items():
        i = idx.get_loc(d)
        after = daily.iloc[i + 1:i + 11].sum()
        rows.append({"date": str(d.date()), "ew_ret": float(v), "book_pnl_that_day": float(daily.loc[d]),
                     "book_ret_that_day": float(daily.loc[d] / cap), "book_ret_next_10": float(after / cap)})
    return {"worst_sessions": rows,
            "mean_book_ret_on_worst_days": float(np.mean([r["book_ret_that_day"] for r in rows])),
            "mean_book_ret_next_10": float(np.mean([r["book_ret_next_10"] for r in rows]))}


# ------------------------------------------------------------------ Monte Carlo
def monthly_pnl(daily):
    return daily.groupby(daily.index.to_period("M")).sum()


def mc_months(daily, cap, nboot=1000, seed=7, horizon=12):
    mp = monthly_pnl(daily)
    mp = mp[mp.index.map(lambda p: True)]
    v = mp.values
    if len(v) < 6:
        return None
    rng = np.random.RandomState(seed)
    draws = v[rng.randint(0, len(v), (nboot, horizon))].sum(axis=1) / cap
    return {"n_month_blocks": int(len(v)), "draws": int(nboot),
            "median": float(np.median(draws)), "p05": float(np.percentile(draws, 5)),
            "p95": float(np.percentile(draws, 95)), "mean": float(draws.mean()),
            "P_lt_0": float((draws < 0).mean()), "P_lt_-10pct": float((draws < -0.10).mean()),
            "P_gt_+20pct": float((draws > 0.20).mean()),
            "mean_monthly_pnl_usd": float(v.mean()), "sd_monthly_pnl_usd": float(v.std())}


def mc_trades(trades, trades_per_month, nboot=1000, seed=7, horizon=12):
    """trade-level i.i.d. bootstrap of the 6-7 concurrent-trade plan at $8k a slot."""
    p = trades.pnl.values
    if len(p) < 30:
        return None
    rng = np.random.RandomState(seed)
    n = int(round(trades_per_month))
    mo = p[rng.randint(0, len(p), (nboot, n))].sum(axis=1)
    yr = p[rng.randint(0, len(p), (nboot, n * horizon))].sum(axis=1)
    return {"trades_per_month_assumed": n, "n_trades_sampled_from": int(len(p)),
            "monthly_pnl_usd": {"median": float(np.median(mo)), "p05": float(np.percentile(mo, 5)),
                                "p95": float(np.percentile(mo, 95)), "mean": float(mo.mean()),
                                "P_lt_0": float((mo < 0).mean())},
            "annual_pnl_usd": {"median": float(np.median(yr)), "p05": float(np.percentile(yr, 5)),
                               "p95": float(np.percentile(yr, 95)), "mean": float(yr.mean()),
                               "P_lt_0": float((yr < 0).mean())}}


# ------------------------------------------------------------------ per-config run
def run_config(cfg, pool, bars, panel, ew, params=None, nboot=500):
    out = {"config": cfg, "params": dict(B.DEFAULT if params is None else {**B.DEFAULT, **params}),
           "sizing": {"slots_N": 7, "usd_per_slot": B.SLOT_USD, "book_usd": 7 * B.SLOT_USD,
                      "whole_shares": True, "cost_roundtrip": B.COST},
           "ts": time.strftime("%Y-%m-%d %H:%M")}
    out["params"]["floor"] = "10M" if out["params"]["floor"] == B.FLOOR10 else "50M"
    eras = {}
    for era in ("sampled", "accept"):
        bk = B.run_book(pool, bars, cfg, params or {}, era)
        if bk is None:
            continue
        d, e = B.mtm_daily(bk, pool, bars, panel)
        cap = bk["N"] * B.SLOT_USD
        st = B.book_stats(bk, d, e, panel, label=f"{cfg} [{era}]")
        st["cadence"] = ("every 4th session entry days (training-era sampling) — rates are per entry day, "
                         "not per calendar day") if era == "sampled" else "every session (live cadence)"
        tr = bk["trades"]
        entry_dates = panel.sess[np.clip(tr.ti.values, 0, panel.n_sess - 1)]
        ci_tr, _ = B.month_block_bootstrap(tr.ret.values, entry_dates, nboot=nboot)
        mp = monthly_pnl(d)
        ci_mo, dr = B.month_block_bootstrap(mp.values, mp.index.to_timestamp(), nboot=nboot)
        st["mean_trade_ci95"] = ci_tr
        st["ann_ret_ci95"] = [float(ci_mo[0] * 12 / cap), float(ci_mo[1] * 12 / cap)]
        sr_obs = float(d.mean() / d.std()) if d.std() > 0 else float("nan")
        st["deflated_sharpe_p"] = B.deflated_sharpe(sr_obs, len(d), n_trials(),
                                                    skew=float(pd.Series(d).skew()),
                                                    kurt=float(pd.Series(d).kurt() + 3.0))
        st["n_trials_for_dsr"] = n_trials()
        eras[era] = {"stats": st, "per_year": B.per_year(bk, d, panel),
                     "stress": stress_read(d, ew, cap),
                     "mc_months": mc_months(d, cap),
                     "spy": B.buy_hold_stats(panel, d.index[0], d.index[-1], cap=cap),
                     "ew_bh": ew_bh_stats(ew, d.index[0], d.index[-1], cap=cap)}
        # scenarios
        sc = {}
        for name, a, b, want in SCENARIOS:
            if want != era:
                continue
            a, b = pd.Timestamp(a), pd.Timestamp(b)
            m = (entry_dates >= a) & (entry_dates <= b)
            g = tr[m]
            dd_ = d[(d.index >= a) & (d.index <= b)]
            eq = dd_.cumsum()
            sc[name] = {"trades": int(len(g)), "sessions": int(len(dd_)),
                        "win_rate": float((g.ret > 0).mean()) if len(g) else None,
                        "mean_trade": float(g.ret.mean()) if len(g) else None,
                        "book_ret": float(dd_.sum() / cap),
                        "book_pnl_usd": float(dd_.sum()),
                        "max_dd": float(((eq - eq.cummax()) / cap).min()) if len(dd_) else None,
                        "stop_share": float(((g.y == 0) & (g.ek < out["params"]["H"])).mean()) if len(g) else None,
                        "spy_ret": B.buy_hold_stats(panel, a, b, cap=cap).get("total_ret")}
        eras[era]["scenarios"] = sc
        # trade-level MC uses the live-cadence trade rate where available
        eras[era]["mc_trades"] = mc_trades(tr, st["trades_per_week"] * 52 / 12.0)
        # capacity
        dv = np.exp(pool.log_dv20.values[tr.row.values])
        share = float((B.SLOT_USD > 0.001 * dv).mean())
        eras[era]["capacity"] = {"share_slot_gt_10bp_of_dv20": share,
                                 "max_slot_bp_of_dv20": float(np.nanmax(B.SLOT_USD / dv * 1e4)),
                                 "median_slot_bp_of_dv20": float(np.nanmedian(B.SLOT_USD / dv * 1e4))}
        eras[era]["_daily"] = d
        eras[era]["_trades"] = tr
    out["eras"] = eras
    return out


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not k.startswith("_")}
    return o


def main():
    t0 = time.time()
    want = sys.argv[1:]
    avail = done_configs()
    cfgs = [c for c in (want or avail) if c in avail]
    if not cfgs:
        B.log(f"no finished configs yet (available: {avail})")
        return
    allc = sorted(set(cfgs) | set(c for c in ALWAYS if c in avail))
    B.log(f"configs {allc}")
    panel = B.Panel()
    ds = B.load_ds()
    pool, bars = B.build_pool(allc, panel, topn=30, ds=ds)
    B.log(f"pool {len(pool):,} rows / {pool.fdate.nunique()} dates  ({time.time()-t0:.0f}s)")
    chk = B.pool_check(pool)
    ew = ew_index(panel)
    np.save(os.path.join(B.SCRATCH, "ew_index.npy"), ew.values)
    for c in allc:
        r = run_config(c, pool, bars, panel, ew)
        r["label_replication_check"] = chk
        r["cadence_note"] = ("2016-2025 rows are every 4th session, so the sampled-era book only gets an entry "
                             "opportunity every 4th session: exposure, trades/week and turnover are LOWER than a "
                             "live daily book would deliver. The acceptance window (2025-09>2026-08) runs at the "
                             "true daily cadence and is the honest cadence read.")
        p = os.path.join(ROOT, "results", f"backtest_swing_{c}.json")
        json.dump(strip(r), open(p, "w"), indent=1, default=str)
        s = r["eras"].get("sampled", {}).get("stats", {})
        a = r["eras"].get("accept", {}).get("stats", {})
        B.log(f"{c}: sampled ann {s.get('ann_ret',float('nan')):+.1%} mt {s.get('mean_trade',0):+.3%} "
              f"sharpe {s.get('sharpe_daily',float('nan')):.2f} dd {s.get('max_dd',0):.1%} n {s.get('trades')} | "
              f"accept ret {a.get('total_ret',float('nan')):+.1%} mt {a.get('mean_trade',0):+.3%} n {a.get('trades')}")
    B.log(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
