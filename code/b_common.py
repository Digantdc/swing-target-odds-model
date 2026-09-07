#!/usr/bin/env python3
"""LANE B library — owner's-book simulator for M-021.

Simulates the actual book (N slots x $8,000, whole shares, entry at the next session open, plan exit)
rather than a portfolio abstraction. Everything that a sensitivity cell can vary is precomputed once
for a candidate pool (top-K/day of a config under each liquidity floor), so a full-factorial grid is cheap.

Conventions replicated EXACTLY from code/build_dataset.py plan(): stop-first on a same-session double
touch, gap-through stop fills at the open (min(stop, open)), target fills at max(target, open), a
truncated path (delisting) settles at the last available close, 0.25% round-trip cost.
"""
import os, json, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TV = os.path.dirname(ROOT)
PANEL = os.path.join(TV, "growth-model", "data", "ohlcv_repaired.parquet")
BENCH = os.path.join(TV, "sp500-dashboard", "data", "benchmarks.parquet")
DS_PATH = os.path.join(ROOT, "data", "dataset_swing.parquet")
PRED_DIR = os.path.join(ROOT, "validation", "wf_preds")
SCRATCH = "/private/tmp/claude-501/-Users-digant-Trading-View/e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad"
os.makedirs(SCRATCH, exist_ok=True)
CACHE = os.path.join(SCRATCH, "b_panel_2015.npz")

COST = 0.0025
HMAX = 14
SLOT_USD = 8000.0
FLOOR10, FLOOR50 = float(np.log(1e7)), float(np.log(5e7))
PANEL_FROM = "2015-06-01"
ACCEPT_FROM = "2025-09-01"
TARGETS = (0.03, 0.05, 0.10)
HORIZONS = (5, 10, 14)
STOPS = ("atr1.0", "atr1.5", "atr2.0", "fix5")
STOP_MULT = {"atr1.0": 1.0, "atr1.5": 1.5, "atr2.0": 2.0}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------ panel cache (2D session x symbol)
def build_panel_cache():
    if os.path.exists(CACHE):
        return
    log("building panel cache ...")
    import pyarrow.parquet as pq
    t = pq.read_table(PANEL, columns=["symbol", "date", "open", "high", "low", "close"],
                      filters=[("date", ">=", pd.Timestamp(PANEL_FROM))])
    df = t.to_pandas()
    del t
    sess = np.sort(df.date.unique())
    syms = np.sort(df.symbol.unique())
    si = pd.Index(sess).get_indexer(df.date.values)
    yi = pd.Index(syms).get_indexer(df.symbol.values)
    arrs = {}
    for c in ("open", "high", "low", "close"):
        a = np.full((len(sess), len(syms)), np.nan, dtype="float32")
        a[si, yi] = df[c].values.astype("float32")
        arrs[c] = a
    np.savez(CACHE, sess=sess.astype("datetime64[ns]").astype("int64"), syms=syms,
             O=arrs["open"], H=arrs["high"], L=arrs["low"], C=arrs["close"])
    log(f"panel cache: {len(sess)} sessions x {len(syms)} symbols")


class Panel:
    def __init__(self):
        build_panel_cache()
        z = np.load(CACHE, allow_pickle=True)
        self.sess = pd.DatetimeIndex(z["sess"].astype("datetime64[ns]"))
        self.syms = pd.Index(z["syms"])
        self.O, self.H, self.L, self.C = z["O"], z["H"], z["L"], z["C"]
        self.n_sess = len(self.sess)

    def ti(self, dates):
        return self.sess.get_indexer(pd.DatetimeIndex(dates))

    def sj(self, symbols):
        return self.syms.get_indexer(pd.Index(symbols))

    def fwd(self, ti, sj, h=HMAX):
        """forward bars k=1..h. returns dict of (n,h) float32 arrays."""
        idx = ti[:, None] + np.arange(1, h + 1)[None, :]
        ok = (idx >= 0) & (idx < self.n_sess) & (ti[:, None] >= 0) & (sj[:, None] >= 0)
        idxc = np.clip(idx, 0, self.n_sess - 1)
        sjc = np.clip(sj, 0, len(self.syms) - 1)[:, None]
        out = {}
        for k, A in (("o", self.O), ("h", self.H), ("l", self.L), ("c", self.C)):
            v = A[idxc, sjc].astype("float32")
            v[~ok] = np.nan
            out[k] = v
        return out


# ------------------------------------------------------------------ plan replication
def plan_recompute(E, bars, T, H, stop_pct):
    """Vectorised copy of build_dataset.plan() for a candidate set.
    E (n,) entry open; bars dict of (n,HMAX); stop_pct (n,) stop distance as a fraction.
    Returns y, ret (net of COST), exit_k."""
    n = len(E)
    o, h, l, c = bars["o"], bars["h"], bars["l"], bars["c"]
    avail = np.ones(n, dtype=bool)
    nav = np.zeros(n, dtype="int16")
    for k in range(HMAX):
        avail &= ~np.isnan(c[:, k])
        nav += avail
    tgt = E * (1 + T)
    stp = E * (1 - stop_pct)
    y = np.full(n, np.nan, dtype="float32")
    ret = np.full(n, np.nan, dtype="float32")
    ek = np.full(n, np.nan, dtype="float32")
    done = np.zeros(n, dtype=bool)
    valid = ~np.isnan(E) & ~np.isnan(stop_pct) & (nav >= 1)
    for k in range(H):
        hi, lo, op = h[:, k], l[:, k], o[:, k]
        has = ~np.isnan(hi) & valid & ~done
        s_hit = has & (lo <= stp)
        t_hit = has & (hi >= tgt)
        s_now = s_hit
        t_now = t_hit & ~s_hit
        fill_s = np.minimum(stp, op)
        fill_t = np.maximum(tgt, op)
        ret[s_now] = fill_s[s_now] / E[s_now] - 1 - COST
        y[s_now] = 0
        ek[s_now] = k + 1
        ret[t_now] = fill_t[t_now] / E[t_now] - 1 - COST
        y[t_now] = 1
        ek[t_now] = k + 1
        done |= s_now | t_now
        trunc = valid & ~done & (nav == k + 1) & (k + 1 < H)
        ret[trunc] = c[:, k][trunc] / E[trunc] - 1 - COST
        y[trunc] = 0
        ek[trunc] = k + 1
        done |= trunc
    to = valid & ~done & (nav >= H)
    ret[to] = c[:, H - 1][to] / E[to] - 1 - COST
    y[to] = 0
    ek[to] = H
    return y, ret, ek


# ------------------------------------------------------------------ dataset / preds
DS_COLS = ["fdate", "symbol", "sector", "entry_open", "log_price", "log_dv20", "atr_pct14",
           "ew_r_63d", "breadth_200", "vix", "daily", "matured_14", "spy_ret_10", "ew_ret_10",
           "plan_ret_p5_h10", "exit_k_p5_h10", "y_p5_h10", "mfe_10", "mae_10", "r_o1_c10"]
_DS = {}


def load_ds():
    if "ds" not in _DS:
        ds = pd.read_parquet(DS_PATH, columns=DS_COLS,
                             filters=[("fdate", ">=", pd.Timestamp("2016-01-01"))])
        ds = ds[(ds.matured_14 == 1) & ds.entry_open.notna() & (ds.entry_open > 0)]
        ds = ds.sort_values(["fdate", "symbol"]).reset_index(drop=True)
        _DS["ds"] = ds
    return _DS["ds"]


def have_configs():
    if not os.path.isdir(PRED_DIR):
        return []
    return sorted(f[:-8] for f in os.listdir(PRED_DIR) if f.endswith(".parquet"))


def load_pred(cfg):
    p = pd.read_parquet(os.path.join(PRED_DIR, f"{cfg}.parquet"))
    return p


# ------------------------------------------------------------------ candidate pool
def build_pool(cfgs, panel, topn=30, ds=None):
    """Union over configs of the top-`topn`/day rows under each floor. Adds per-config pred columns,
    all 36 (T,H,stop) plan outcomes recomputed from the panel, and the entry gap."""
    ds = load_ds() if ds is None else ds
    keep = []
    predmaps = {}
    for cfg in cfgs:
        p = load_pred(cfg)
        m = ds.merge(p, on=["fdate", "symbol"], how="inner")
        predmaps[cfg] = m[["fdate", "symbol", "pred"]]
        for fl in (FLOOR10, FLOOR50):
            s = m[m.log_dv20 >= fl]
            rk = s.groupby("fdate")["pred"].rank(ascending=False, method="first")
            keep.append(s.loc[rk <= topn, ["fdate", "symbol"]])
    pool = pd.concat(keep).drop_duplicates().merge(ds, on=["fdate", "symbol"], how="left")
    pool = pool.sort_values(["fdate", "symbol"]).reset_index(drop=True)
    for cfg in cfgs:
        pool = pool.merge(predmaps[cfg].rename(columns={"pred": f"pred__{cfg}"}), on=["fdate", "symbol"], how="left")
    pool["ti"] = panel.ti(pool.fdate)
    pool["sj"] = panel.sj(pool.symbol)
    pool["gap"] = pool.entry_open / np.exp(pool.log_price) - 1.0
    pool["sec_id"] = pd.factorize(pool.sector)[0]
    pool["shares"] = np.floor(SLOT_USD / pool.entry_open).astype("int64")
    bars = panel.fwd(pool.ti.values, pool.sj.values)
    E = pool.entry_open.values.astype("float64")
    atr = pool.atr_pct14.values.astype("float64")
    lab = {}
    for stop in STOPS:
        sp = np.full(len(pool), 0.05) if stop == "fix5" else STOP_MULT[stop] * atr
        for T in TARGETS:
            for H in HORIZONS:
                y, r, ek = plan_recompute(E, bars, T, H, sp)
                tag = f"{int(T*100)}_{H}_{stop}"
                lab["ret_" + tag] = r
                lab["ek_" + tag] = ek
                lab["y_" + tag] = y
    pool = pd.concat([pool, pd.DataFrame(lab, index=pool.index)], axis=1)
    pool["closes_row"] = np.arange(len(pool))
    return pool, bars


def pool_check(pool):
    """agreement of the recomputed 1.5xATR labels with the dataset's own."""
    a = pool["ret_5_10_atr1.5"].values
    b = pool["plan_ret_p5_h10"].values
    ok = ~np.isnan(a) & ~np.isnan(b)
    d = np.abs(a[ok] - b[ok])
    ka = pool["ek_5_10_atr1.5"].values[ok]
    kb = pool["exit_k_p5_h10"].values[ok]
    return {"n": int(ok.sum()), "max_abs_ret_diff": float(d.max()) if ok.sum() else None,
            "share_ret_diff_gt_1e-4": float((d > 1e-4).mean()) if ok.sum() else None,
            "exit_k_match": float((ka == kb).mean()) if ok.sum() else None}


# ------------------------------------------------------------------ book simulation
DEFAULT = dict(K=10, N=7, T=5, H=10, stop="atr1.5", floor=FLOOR10, regime="none",
               sector_cap=True, gap_veto=False, one_per_day=False, cooldown=10,
               atr_max=None)


def run_book(pool, bars, cfg, params, era):
    """era: 'sampled' (2016-2025, every-4th-session decision days) or 'accept' (daily).
    Returns dict with trade table and daily P&L series."""
    p = dict(DEFAULT)
    p.update(params)
    tag = f"{p['T']}_{p['H']}_{p['stop']}"
    predcol = f"pred__{cfg}"
    m = pool[predcol].notna() & pool[f"ret_{tag}"].notna()
    if era == "sampled":
        m &= (pool.daily == 0)
    else:
        m &= (pool.daily == 1)
    m &= pool.log_dv20 >= p["floor"]
    if p["gap_veto"]:
        m &= pool.gap <= 0.03
    if p["regime"] == "ewr":
        m &= pool.ew_r_63d > 0
    elif p["regime"] == "breadth":
        m &= pool.breadth_200 > 0.4
    if p.get("atr_max"):
        m &= pool.atr_pct14 <= p["atr_max"]
    m &= pool.shares >= 1
    d = pool[m]
    if d.empty:
        return None
    d = d.sort_values(["ti", predcol], ascending=[True, False])
    ti = d.ti.values
    sec = d.sec_id.values
    sym = d.symbol.values
    ret = d[f"ret_{tag}"].values.astype("float64")
    ek = d[f"ek_{tag}"].values.astype("int64")
    yv = d[f"y_{tag}"].values
    sh = d.shares.values.astype("float64")
    eo = d.entry_open.values.astype("float64")
    rowid = d.closes_row.values
    # day boundaries
    starts = np.flatnonzero(np.r_[True, ti[1:] != ti[:-1]])
    ends = np.r_[starts[1:], len(ti)]
    K, N, cd = p["K"], p["N"], p["cooldown"]
    free_until = {}       # symbol -> session index at which it may be re-entered
    slot_free = np.zeros(N, dtype="int64")   # session index at which slot is free for a NEW decision
    held_sec = [set() for _ in range(N)]
    open_pos = []         # (slot, symbol, sector, exit_ti)
    tr = []
    for a, b in zip(starts, ends):
        t = ti[a]
        # release positions whose exit session has passed (exit_ti <= t)
        still = []
        secs_now = set()
        for slot, s_, sc_, xti in open_pos:
            if xti <= t:
                free_until[s_] = xti + cd
            else:
                still.append((slot, s_, sc_, xti))
                secs_now.add(sc_)
        open_pos = still
        busy = {q[0] for q in open_pos}
        held = {q[1] for q in open_pos}
        nfree = N - len(busy)
        if nfree <= 0:
            continue
        free_slots = [i for i in range(N) if i not in busy]
        taken_today = 0
        for j in range(a, min(a + K, b)):
            if not free_slots:
                break
            if p["one_per_day"] and taken_today >= 1:
                break
            s_ = sym[j]
            if s_ in held:
                continue
            if free_until.get(s_, -1) > t:
                continue
            if p["sector_cap"] and sec[j] in secs_now:
                continue
            slot = free_slots.pop(0)
            xti = t + ek[j]
            open_pos.append((slot, s_, sec[j], xti))
            held.add(s_)
            secs_now.add(sec[j])
            taken_today += 1
            cost = sh[j] * eo[j]
            tr.append((t, xti, rowid[j], j, cost, ret[j], yv[j], ek[j], sec[j], sh[j], eo[j]))
    if not tr:
        return None
    T_ = np.array([x[:2] + x[2:4] for x in tr], dtype="int64")
    trades = pd.DataFrame({
        "ti": T_[:, 0], "exit_ti": T_[:, 1], "row": T_[:, 2], "j": T_[:, 3],
        "cost": [x[4] for x in tr], "ret": [x[5] for x in tr], "y": [x[6] for x in tr],
        "ek": [x[7] for x in tr], "sec": [x[8] for x in tr], "shares": [x[9] for x in tr],
        "entry_open": [x[10] for x in tr]})
    trades["symbol"] = [sym[x[3]] for x in tr]
    trades["pnl"] = trades.cost * trades.ret
    return dict(trades=trades, params=p, cfg=cfg, era=era, n_days=len(starts), K=K, N=N)


def mtm_daily(book, pool, bars, panel):
    """mark-to-market daily P&L on the panel closes (cash P&L, fixed $8k slots)."""
    tr = book["trades"]
    rows = tr.row.values
    c = bars["c"][rows]                     # (n,14) forward closes
    sh = tr.shares.values[:, None]
    E = tr.entry_open.values[:, None]
    ek = tr.ek.values.astype(int)
    fill = (tr.entry_open.values * (1 + tr.ret.values + COST))
    n, hm = c.shape
    prev = np.concatenate([E, c[:, :-1]], axis=1)
    path = sh * (c - prev)
    kidx = np.arange(hm)[None, :]
    inwin = kidx < ek[:, None]
    last = kidx == (ek[:, None] - 1)
    # replace the exit day with the actual fill and charge the round trip
    path = np.where(last, sh * (fill[:, None] - prev) - COST * tr.cost.values[:, None], path)
    path = np.where(inwin, np.nan_to_num(path), 0.0)
    tis = tr.ti.values[:, None] + np.arange(1, hm + 1)[None, :]
    flat_ti = tis[inwin]
    flat_p = path[inwin]
    daily = np.zeros(panel.n_sess)
    np.add.at(daily, np.clip(flat_ti, 0, panel.n_sess - 1), flat_p)
    lo, hi = tr.ti.min(), min(tr.exit_ti.max(), panel.n_sess - 1)
    s = pd.Series(daily[lo:hi + 1], index=panel.sess[lo:hi + 1])
    # exposure: slot-sessions used / (N * sessions)
    occ = np.zeros(panel.n_sess)
    np.add.at(occ, np.clip(tis[inwin], 0, panel.n_sess - 1), 1.0)
    expo = pd.Series(occ[lo:hi + 1], index=panel.sess[lo:hi + 1])
    return s, expo


# ------------------------------------------------------------------ metrics
def book_stats(book, daily, expo, panel, label=""):
    tr = book["trades"]
    N = book["N"]
    cap = N * SLOT_USD
    pnl = tr.pnl.sum()
    eq = daily.cumsum()
    peak = eq.cummax()
    dd = (eq - peak) / cap
    nsess = len(daily)
    tot = pnl / cap
    ann = tot * (252.0 / max(nsess, 1))
    equity = cap + eq
    cagr = float((equity.iloc[-1] / cap) ** (252.0 / max(nsess, 1)) - 1) if equity.iloc[-1] > 0 else float("nan")
    dr = daily / cap
    sharpe = float(dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 0 else float("nan")
    wins = tr.ret > 0
    pf = float(tr.pnl[tr.pnl > 0].sum() / abs(tr.pnl[tr.pnl < 0].sum())) if (tr.pnl < 0).any() else float("inf")
    years = nsess / 252.0
    weeks = nsess / 5.0
    stopped = float(((tr.y == 0) & (tr.ek < book["params"]["H"])).mean())
    return {
        "label": label, "trades": int(len(tr)), "sessions": int(nsess),
        "first": str(daily.index[0].date()), "last": str(daily.index[-1].date()),
        "pnl_usd": float(pnl), "book_usd": float(cap),
        "total_ret": float(tot), "ann_ret": float(ann), "cagr_compounded": cagr,
        "sharpe_daily": sharpe, "max_dd": float(dd.min()),
        "win_rate": float(wins.mean()), "target_hit_rate": float(tr.y.mean()),
        "mean_trade": float(tr.ret.mean()), "median_trade": float(tr.ret.median()),
        "mean_trade_usd": float(tr.pnl.mean()), "profit_factor": pf,
        "mean_hold_sessions": float(tr.ek.mean()), "stop_share": stopped,
        "timeout_share": float(((tr.y == 0) & (tr.ek >= book["params"]["H"])).mean()),
        "exposure": float(expo.mean() / N), "trades_per_week": float(len(tr) / max(weeks, 1e-9)),
        "turnover_x_per_yr": float(tr.cost.sum() / cap / max(years, 1e-9)),
        "ruin": bool((cap + eq).min() <= 0),
        "min_equity_usd": float((cap + eq).min()),
        "entry_days": int(book["n_days"]),
        "trades_per_entry_day": float(len(tr) / max(book["n_days"], 1)),
    }


def per_year(book, daily, panel):
    tr = book["trades"].copy()
    tr["year"] = panel.sess[np.clip(tr.ti.values, 0, panel.n_sess - 1)].year
    cap = book["N"] * SLOT_USD
    out = {}
    dy = daily.groupby(daily.index.year)
    for y, g in tr.groupby("year"):
        d = dy.get_group(y) if y in dy.groups else pd.Series(dtype=float)
        eq = d.cumsum()
        dd = (eq - eq.cummax()) / cap if len(d) else pd.Series([0.0])
        out[str(y)] = {"trades": int(len(g)), "pnl_usd": float(g.pnl.sum()),
                       "ret_on_book": float(d.sum() / cap) if len(d) else 0.0,
                       "win_rate": float((g.ret > 0).mean()), "mean_trade": float(g.ret.mean()),
                       "max_dd": float(dd.min()), "sessions": int(len(d))}
    return out


def month_block_bootstrap(values, dates, nboot=500, seed=7, agg="mean"):
    s = pd.Series(np.asarray(values, dtype="float64"), index=pd.DatetimeIndex(dates))
    mo = s.index.to_period("M")
    groups = [s[mo == m].values for m in mo.unique()]
    groups = [g for g in groups if len(g)]
    if len(groups) < 3:
        return [float("nan"), float("nan")]
    rng = np.random.RandomState(seed)
    out = np.empty(nboot)
    for b in range(nboot):
        pick = rng.randint(0, len(groups), len(groups))
        v = np.concatenate([groups[i] for i in pick])
        out[b] = v.mean() if agg == "mean" else v.sum()
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))], out


def deflated_sharpe(sr, n_obs, n_trials, skew=0.0, kurt=3.0):
    """Bailey & Lopez de Prado DSR. sr is the (non-annualised) per-observation Sharpe."""
    from scipy.stats import norm
    if n_trials < 2 or n_obs < 10:
        return None
    e = 0.5772156649
    z1 = norm.ppf(1 - 1.0 / n_trials)
    z2 = norm.ppf(1 - 1.0 / (n_trials * np.e))
    sr0 = (1 - e) * z1 + e * z2          # expected max Sharpe under the null, per observation units of 1
    num = (sr - sr0) * np.sqrt(n_obs - 1)
    den = np.sqrt(1 - skew * sr + (kurt - 1) / 4.0 * sr ** 2)
    return float(norm.cdf(num / den)) if den > 0 else None


def spy_series(panel, d0, d1, sym="SPY"):
    """SPY total-price series over the window; from the panel if present, else the dashboard benchmarks."""
    if sym in panel.syms:
        j = panel.syms.get_loc(sym)
        s = pd.Series(panel.C[:, j], index=panel.sess).dropna()
    else:
        b = pd.read_parquet(BENCH)
        b = b[b.symbol == sym]
        s = b.set_index("date").close.dropna()
        s.index = pd.DatetimeIndex(s.index)
    return s[(s.index >= d0) & (s.index <= d1)]


def buy_hold_stats(panel, d0, d1, cap=7 * SLOT_USD, label="SPY buy&hold", sym="SPY"):
    s = spy_series(panel, d0, d1, sym)
    if len(s) < 5:
        return {"label": label, "note": "unavailable"}
    r = s.pct_change().dropna()
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    nsess = len(r)
    tot = float(eq.iloc[-1] - 1)
    return {"label": label, "sessions": int(nsess), "first": str(s.index[0].date()), "last": str(s.index[-1].date()),
            "total_ret": tot, "ann_ret": float(tot * 252.0 / nsess),
            "cagr_compounded": float(eq.iloc[-1] ** (252.0 / nsess) - 1),
            "sharpe_daily": float(r.mean() / r.std() * np.sqrt(252)), "max_dd": float(dd.min()),
            "pnl_usd": float(cap * tot)}
