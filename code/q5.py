"""Q5 — entry timing: next open vs signal-day close, the same-day leg, and the gap-up-at-entry veto."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_common import *

df = load(["r_o1_c1", "r_o1_c5", "r_o1_c10", "gap_1d", "px_52wh", "px_sma200", "rs_1m",
           "y_p5_h5", "plan_ret_p5_h5"] + LABEL_COLS)
note(f"rows {len(df):,}")
OUT = {"universe": {"rows": int(len(df)), "span": f"{df.fdate.min().date()}..{df.fdate.max().date()}"}}

# ---------------------------------------------------------------- entry gap = O1 / close_t - 1
note("loading panel closes for the entry gap ...")
pan = pd.read_parquet(PANEL, columns=["symbol", "date", "open", "high", "low", "close"])
pan["date"] = pd.to_datetime(pan["date"])
cl = pan[["symbol", "date", "close"]].rename(columns={"date": "fdate", "close": "close_t"})
df = df.merge(cl, on=["symbol", "fdate"], how="left")
df["entry_gap"] = df["entry_open"].values / df["close_t"].values - 1
note(f"entry_gap available on {np.isfinite(df.entry_gap).mean()*100:.1f}% of rows")

for fname, fmask in floors(df):
    tag = "floor10" if "10M" in fname else "all2M"
    sub = df[fmask].copy()
    m = sub["mkey"].values
    blk = {"label": fname, "n": int(len(sub))}
    # (ii) same-day leg O1->C1
    blk["same_day_leg"] = {
        "mean_r_o1_c1_pp": boot_mean(sub["r_o1_c1"].values, m, scale=100),
        "median_r_o1_c1_pp": boot_median(sub["r_o1_c1"].values, m, scale=100),
        "p_up_pct": boot_mean((sub["r_o1_c1"].values > 0).astype(float), m, scale=100),
        "p_ge_3pct": boot_mean((sub["r_o1_c1"].values >= 0.03).astype(float), m, scale=100),
        "p_le_m3pct": boot_mean((sub["r_o1_c1"].values <= -0.03).astype(float), m, scale=100),
        "TRAIN": boot_mean(sub.loc[sub.split == "TRAIN", "r_o1_c1"].values,
                           sub.loc[sub.split == "TRAIN", "mkey"].values, scale=100),
        "TEST": boot_mean(sub.loc[sub.split == "TEST", "r_o1_c1"].values,
                          sub.loc[sub.split == "TEST", "mkey"].values, scale=100)}
    # (iv) entry gap buckets, raw and ATR-normalised
    g = sub["entry_gap"].values
    edges = [(-np.inf, -0.03, "gap<=-3%"), (-0.03, -0.01, "-3..-1%"), (-0.01, 0.01, "-1..+1%"),
             (0.01, 0.03, "+1..+3%"), (0.03, 0.06, "+3..+6%"), (0.06, np.inf, "gap>+6%")]
    gb = {}
    for lo, hi, nm in edges:
        gg = sub[(g > lo) & (g <= hi)]
        if len(gg) < 500:
            continue
        e = {"ALL": outcomes(gg)}
        e["ALL"]["share_pct"] = round(100 * len(gg) / len(sub), 2)
        for split in ["TRAIN", "TEST"]:
            s2 = gg[gg.split == split]
            if len(s2) > 1000:
                e[split] = {k: outcomes(s2, extra=False)[k] for k in ["n", "p5_h10", "ret_p5_h10"]}
        gb[nm] = e
        note(f"  [{tag}] {nm}: n={len(gg):,} P5/10={e['ALL']['p5_h10']['est']}% ret={e['ALL']['ret_p5_h10']['est']}pp")
    blk["entry_gap_buckets"] = gb
    # ATR-normalised gap (gap / ATR%) to separate "big gap" from "volatile name"
    gn = g / np.maximum(sub["atr_pct14"].values, 1e-6)
    gnb = {}
    for lo, hi, nm in [(-np.inf, -1, "gap<=-1 ATR"), (-1, -0.25, "-1..-0.25 ATR"), (-0.25, 0.25, "flat"),
                       (0.25, 1, "+0.25..+1 ATR"), (1, 2, "+1..+2 ATR"), (2, np.inf, "gap>+2 ATR")]:
        gg = sub[(gn > lo) & (gn <= hi)]
        if len(gg) < 500:
            continue
        o = outcomes(gg, extra=False)
        o["share_pct"] = round(100 * len(gg) / len(sub), 2)
        o["stop_share_p5_h10"] = boot_mean(exit_kind(gg)[1].astype(float), gg["mkey"].values, scale=100)
        gnb[nm] = o
    blk["entry_gap_atr_buckets"] = gnb
    # gap veto simulated on the owner-style cohort (leaders in an uptrend)
    lead = sub[(sub.px_52wh.values >= -0.20) & (sub.px_sma200.values > 0)]
    blk["gap_veto_on_leaders"] = {
        "all_leaders": outcomes(lead, extra=False),
        "leaders_gap_le_3pct": outcomes(lead[lead.entry_gap.values <= 0.03], extra=False),
        "leaders_gap_gt_3pct": outcomes(lead[lead.entry_gap.values > 0.03], extra=False),
        "leaders_gap_le_1atr": outcomes(lead[(lead.entry_gap.values /
                                              np.maximum(lead.atr_pct14.values, 1e-6)) <= 1.0], extra=False)}
    OUT[tag] = blk

# ---------------------------------------------------------------- (iii) close-entry variant, 300 names 2016->
note("close-entry variant ...")
rng = np.random.default_rng(SEED)
d16 = df[(df.fdate >= "2016-01-01")]
syms = np.sort(d16.symbol.unique())
pick = set(rng.choice(syms, size=min(300, len(syms)), replace=False).tolist())
d16 = d16[d16.symbol.isin(pick)].copy()
p = pan[pan.symbol.isin(pick)].sort_values(["symbol", "date"])
C = p.pivot(index="date", columns="symbol", values="close").sort_index()
H = p.pivot(index="date", columns="symbol", values="high").reindex(C.index)[C.columns]
L = p.pivot(index="date", columns="symbol", values="low").reindex(C.index)[C.columns]
O = p.pivot(index="date", columns="symbol", values="open").reindex(C.index)[C.columns]
di = {d: i for i, d in enumerate(C.index)}
si = {s: j for j, s in enumerate(C.columns)}
ri = d16.fdate.map(di).values
rj = d16.symbol.map(si).values
ok = np.isfinite(ri.astype(float)) & np.isfinite(rj.astype(float))
d16 = d16[ok]; ri = ri[ok].astype(int); rj = rj[ok].astype(int)
Hv, Lv, Cv, Ov = H.values, L.values, C.values, O.values
n = len(d16)
atr = d16.atr_pct14.values
COST = 0.0025


def walk(entry, ri, rj, atr, Hh=10, T=0.05, mult=1.5):
    tgt = entry * (1 + T); stp = entry * (1 - mult * atr)
    y = np.zeros(n); ret = np.full(n, np.nan); ek = np.full(n, np.nan); done = np.zeros(n, bool)
    for k in range(1, Hh + 1):
        idx = ri + k
        good = (idx < Hv.shape[0]) & ~done
        hi = np.where(good, Hv[np.minimum(idx, Hv.shape[0] - 1), rj], np.nan)
        lo = np.where(good, Lv[np.minimum(idx, Hv.shape[0] - 1), rj], np.nan)
        op = np.where(good, Ov[np.minimum(idx, Hv.shape[0] - 1), rj], np.nan)
        has = good & np.isfinite(hi)
        s_hit = has & (lo <= stp); t_hit = has & (hi >= tgt) & ~s_hit
        ret[s_hit] = np.minimum(stp, op)[s_hit] / entry[s_hit] - 1 - COST; y[s_hit] = 0; ek[s_hit] = k
        ret[t_hit] = np.maximum(tgt, op)[t_hit] / entry[t_hit] - 1 - COST; y[t_hit] = 1; ek[t_hit] = k
        done |= s_hit | t_hit
    idx = np.minimum(ri + Hh, Hv.shape[0] - 1)
    last = Cv[idx, rj]
    to = ~done & np.isfinite(last) & ((ri + Hh) < Hv.shape[0])
    ret[to] = last[to] / entry[to] - 1 - COST; y[to] = 0; ek[to] = Hh
    y[~(done | to)] = np.nan
    return y, ret, ek


close_t = Cv[ri, rj]
open_1 = np.where(ri + 1 < Hv.shape[0], Ov[np.minimum(ri + 1, Hv.shape[0] - 1), rj], np.nan)
y_c, r_c, k_c = walk(close_t, ri, rj, atr)
y_o, r_o, k_o = walk(open_1, ri, rj, atr)
mm = d16["mkey"].values
agree = np.nanmean((y_o == d16.y_p5_h10.values).astype(float))
res = {"n_rows": int(n), "n_names": int(d16.symbol.nunique()),
       "self_check_open_entry_vs_dataset_label_agreement": round(float(agree), 4),
       "self_check_ret_corr": round(float(pd.Series(r_o).corr(pd.Series(d16.plan_ret_p5_h10.values))), 4)}
for nm, y, r, k, ent in [("entry_next_open", y_o, r_o, k_o, open_1), ("entry_signal_close", y_c, r_c, k_c, close_t)]:
    res[nm] = {"hit_pct": boot_mean(y, mm, scale=100), "ret_pp": boot_mean(r, mm, scale=100),
               "mean_days": round(float(np.nanmean(k)), 2)}
    for split in ["TRAIN", "TEST"]:
        s = (d16.split.values == split)
        if s.sum() > 2000:
            res[nm][split] = {"hit_pct": boot_mean(y[s], mm[s], scale=100),
                              "ret_pp": boot_mean(r[s], mm[s], scale=100)}
d_ret = r_c - r_o
res["close_minus_open_ret_pp"] = boot_mean(d_ret, mm, scale=100)
res["close_minus_open_hit_pp"] = boot_mean(y_c - y_o, mm, scale=100)
# floored view
fl = (d16.log_dv20.values >= FLOOR10)
res["floored_close_minus_open_ret_pp"] = boot_mean(d_ret[fl], mm[fl], scale=100)
res["floored_entry_next_open_ret_pp"] = boot_mean(r_o[fl], mm[fl], scale=100)
res["floored_entry_signal_close_ret_pp"] = boot_mean(r_c[fl], mm[fl], scale=100)
res["caveat"] = ("close entry requires the signal to be computed before the close on the signal day "
                 "(look-ahead-free only if features are cut at the prior close or intraday); it is an upper bound")
OUT["close_entry_variant"] = res
note(f"  close-vs-open ret {res['close_minus_open_ret_pp']['est']}pp, agreement {agree:.3f}")

write_part("q5", OUT)
