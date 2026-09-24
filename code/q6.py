"""Q6 — trade forensics (reference only, never force-fit): the owner's Aug/Sep 2026 IBKR fills."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_common import *

# (date, side, symbol, qty, price) — as supplied by the owner
TRADES = [
    ("2026-09-05", "BUY", "KEYS", 10, 325.00), ("2026-09-05", "BUY", "NFLX", 50, 79.00),
    ("2026-09-05", "BUY", "AVGO", 25, 355.21), ("2026-09-05", "BUY", "P", 25, 98.27),
    ("2026-09-05", "BUY", "LLY", 3, 1146.41), ("2026-09-05", "BUY", "INOD", 25, 54.92),
    ("2026-09-05", "BUY", "AAOI", 25, 105.84),
    ("2026-09-04", "BUY", "TSLA", 10, 352.27), ("2026-09-04", "BUY", "AAPL", 20, 318.995),
    ("2026-09-04", "SELL", "MRVL", 25, 218.50), ("2026-09-04", "SELL", "ORCL", 20, 158.87),
    ("2026-09-04", "SELL", "WDC", 10, 456.01), ("2026-09-04", "SELL", "AVGO", 20, 358.51),
    ("2026-09-04", "SELL", "NBIS", 25, 213.73), ("2026-09-04", "SELL", "STX", 20, 827.23),
    ("2026-09-03", "SELL", "DELL", 1, 517.40), ("2026-09-03", "SELL", "DOCU", 50, 67.38),
    ("2026-09-03", "SELL", "META", 100, 610.39), ("2026-09-03", "BUY", "AVGO", 20, 346.25),
    ("2026-09-03", "BUY", "ORCL", 20, 152.23), ("2026-09-03", "BUY", "META", 95, 611.00),
    ("2026-09-03", "BUY", "DOCU", 50, 65.00), ("2026-09-03", "BUY", "AMZN", 10, 254.60),
    ("2026-09-03", "BUY", "GOOG", 10, 334.18), ("2026-09-03", "SELL", "IREN", 150, 38.91),
    ("2026-09-02", "BUY", "STX", 10, 786.53), ("2026-09-02", "BUY", "CRDO", 50, 172.81),
    ("2026-09-02", "BUY", "RCAT", 100, 8.265), ("2026-09-02", "BUY", "NOK", 200, 9.80),
    ("2026-09-02", "SELL", "DELL", 15, 480.00), ("2026-09-02", "SELL", "DELL", 15, 474.00),
    ("2026-08-28", "SELL", "NVDA", 25, 227.00), ("2026-08-31", "BUY", "META", 5, 570.00),
]
FEATS = ["atr_pct14", "cs_atr_rank", "rs_1m", "rs_3m", "rs_6m", "accel", "px_52wh", "px_ath",
         "px_sma50", "px_sma200", "log_dv20", "gap_1d", "r_5d", "r_21d", "rvol_21", "mom_score",
         "days_since_earn", "earn_window"]
df = load(FEATS + LABEL_COLS + ["mfe_5", "r_o1_c1", "y_p5_h5"], matured=False, thin_daily=False)
note(f"rows(all, incl. unmatured) {len(df):,} last fdate {df.fdate.max().date()}")
LAST = df.fdate.max()

# ---------------------------------------------------------------- matched-cohort machinery (2016->)
hist = df[(df.fdate >= "2016-01-01") & (df.matured_14 == 1)].copy()
hist["mkey"] = (hist.fdate.dt.year * 12 + hist.fdate.dt.month).values
hist["dkey"] = pd.factorize(hist.fdate.values)[0]


def wh_bucket(v):
    return np.where(v >= -0.08, "near_high", np.where(v >= -0.20, "pullback",
                    np.where(v >= -0.40, "mid_dd", "deep_dd")))


def terc(pct):  # rs_1m / cs_atr_rank are already within-date percentiles
    return np.where(pct >= 2 / 3, 3, np.where(pct >= 1 / 3, 2, 1))


hist["whb"] = wh_bucket(hist.px_52wh.values)
hist["atr_t"] = terc(hist.cs_atr_rank.values)
hist["rs_t"] = terc(hist.rs_1m.values)
hist["floored"] = (hist.log_dv20.values >= FLOOR10)

OUT = {"panel_last_bar": str(LAST.date()), "note": "reference only; the model is not fitted to these trades"}

# ---------------------------------------------------------------- per-trade feature snapshot
prices = pd.read_parquet(PANEL, columns=["symbol", "date", "close"])
prices["date"] = pd.to_datetime(prices["date"])
px = prices[prices.symbol.isin({t[2] for t in TRADES})]
last_close = px[px.date == LAST].set_index("symbol")["close"].to_dict()

rows = []
for dt, side, sym, qty, prc in TRADES:
    d = pd.Timestamp(dt)
    s = df[(df.symbol == sym) & (df.fdate < d)]
    r = {"date": dt, "side": side, "symbol": sym, "qty": qty, "fill": prc}
    if len(s) == 0:
        r["status"] = "not in panel/universe"
        rows.append(r); continue
    f = s.sort_values("fdate").iloc[-1]
    r["signal_fdate"] = str(f.fdate.date())
    r["stale_days"] = int((d - f.fdate).days)
    for k in ["atr_pct14", "rs_1m", "rs_3m", "rs_6m", "accel", "px_52wh", "px_ath", "px_sma50",
              "px_sma200", "log_dv20", "gap_1d", "r_5d", "r_21d", "cs_atr_rank", "mom_score"]:
        v = f[k]
        r[k] = None if not np.isfinite(v) else round(float(v), 4)
    r["dv20_musd"] = None if not np.isfinite(f.log_dv20) else round(float(np.exp(f.log_dv20)) / 1e6, 1)
    r["entry_open"] = None if not np.isfinite(f.entry_open) else round(float(f.entry_open), 2)
    r["gap_at_entry_vs_fill"] = None
    r["whb"] = str(wh_bucket(np.array([f.px_52wh]))[0]) if np.isfinite(f.px_52wh) else None
    r["atr_t"] = int(terc(np.array([f.cs_atr_rank]))[0]) if np.isfinite(f.cs_atr_rank) else None
    r["rs_t"] = int(terc(np.array([f.rs_1m]))[0]) if np.isfinite(f.rs_1m) else None
    # realised mark to the last panel bar
    lc = last_close.get(sym)
    if lc is not None and np.isfinite(lc):
        r["close_2026_09_04"] = round(float(lc), 2)
        r["mark_vs_fill_pct"] = round(100 * (float(lc) / prc - 1), 2)
    if d > LAST:
        r["outcome"] = "not yet measurable (fill is after the panel's last bar 2026-09-04)"
    rows.append(r)
OUT["trades"] = rows

# ---------------------------------------------------------------- matched cohorts for each BUY
def cohort(whb, at, rt, floored=True):
    m = (hist.whb.values == whb) & (hist.atr_t.values == at) & (hist.rs_t.values == rt)
    if floored:
        m &= hist.floored.values
    g = hist[m]
    if len(g) < 300:
        return None
    o = outcomes(g)
    o["cell"] = f"{whb}|atr_t{at}|rs_t{rt}"
    return o


cache = {}
for r in rows:
    if r.get("side") != "BUY" or r.get("whb") is None:
        continue
    key = (r["whb"], r["atr_t"], r["rs_t"])
    if key not in cache:
        cache[key] = cohort(*key)
    r["matched_cohort"] = cache[key]
    if cache[key]:
        c = cache[key]
        note(f"  {r['symbol']:5s} {r['whb']:10s} atr_t{r['atr_t']} rs_t{r['rs_t']}: "
             f"n={c['n']:,} P3/5={c['p3_h5']['est']}% P5/10={c['p5_h10']['est']}% "
             f"ret={c['ret_p5_h10']['est']}pp stop={c['stop_share_p5_h10']['est']}%")
OUT["matched_cohorts"] = {f"{k[0]}|atr_t{k[1]}|rs_t{k[2]}": v for k, v in cache.items() if v}

# ---------------------------------------------------------------- style profile
buys = [r for r in rows if r.get("side") == "BUY" and r.get("atr_pct14") is not None]
prof = {"n_buys_matched": len(buys),
        "median_atr_pct": round(float(np.median([b["atr_pct14"] for b in buys]) * 100), 2),
        "median_atr_cs_rank": round(float(np.median([b["cs_atr_rank"] for b in buys])), 3),
        "median_dv20_musd": round(float(np.median([b["dv20_musd"] for b in buys])), 1),
        "median_px_52wh_pct": round(float(np.median([b["px_52wh"] for b in buys]) * 100), 2),
        "median_rs_1m": round(float(np.median([b["rs_1m"] for b in buys])), 3),
        "median_accel": round(float(np.median([b["accel"] for b in buys])), 2),
        "share_above_sma200": round(float(np.mean([b["px_sma200"] > 0 for b in buys])), 3),
        "share_near_high": round(float(np.mean([b["whb"] == "near_high" for b in buys])), 3)}
OUT["style_profile"] = prof
note(f"  style: {prof}")

# the closest historical cohort to his *style* (mega-liquid, low-ATR, near-high, strong 1m RS)
sm = hist.floored.values & (hist.log_dv20.values >= np.log(5e8)) & (hist.px_52wh.values >= -0.20) & \
     (hist.px_sma200.values > 0) & (hist.rs_1m.values >= 0.5)
style_cell = outcomes(hist[sm])
style_cell["definition"] = "log_dv20>=$500M/day, within 20% of the 52w high, above the 200-DMA, rs_1m>=0.5, 2016->"
OUT["style_cohort"] = style_cell
# and the same cohort's SHORT-horizon read (his real hold is 1-3 days)
g = hist[sm]; m = g["mkey"].values
OUT["style_cohort_short_horizon"] = {
    "p3_h5_pct": boot_mean(g["y_p3_h5"].values, m, scale=100),
    "r_o1_c1_pp": boot_mean(g["r_o1_c1"].values, m, scale=100) if "r_o1_c1" in g else None,
    "mfe_5_pp": boot_mean(g["mfe_5"].values, m, scale=100) if "mfe_5" in g else None}
# split stability of the style cohort
for split in ["TRAIN", "TEST"]:
    gg = g[g.split == split]
    if len(gg) > 2000:
        OUT[f"style_cohort_{split}"] = outcomes(gg, extra=False)

write_part("q6", OUT)
