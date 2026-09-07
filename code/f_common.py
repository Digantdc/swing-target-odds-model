#!/usr/bin/env python3
"""LANE F common helpers — year-chunked loaders, within-date ranks, per-date IC, rank-AUC histograms.
Memory-light by construction: nothing loads the whole 3.16M-row panel at once (a walk-forward XGBoost
run owns most of the box while this audit runs). Scratch artefacts land in SCRATCH, never in the repo."""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "data", "dataset_swing.parquet")
SCRATCH = os.environ.get("LF_SCRATCH", "/private/tmp/claude-501/-Users-digant-Trading-View/"
                         "e3e4da9c-ffdd-494d-888f-484543babb4d/scratchpad/lf")
os.makedirs(SCRATCH, exist_ok=True)
META = json.load(open(os.path.join(ROOT, "results", "dataset_meta.json")))
DICT = json.load(open(os.path.join(ROOT, "results", "feature_dictionary.json")))
# harness convention (wf_swing.all_feats): hist_days / n_names / dv20_med are not model features
NON_MODEL = {"hist_days", "n_names", "dv20_med"}
FEATS = [f for f in META["features"] if f not in NON_MODEL]
LABEL, RET, DIRRET = "y_p5_h10", "plan_ret_p5_h10", "r_o1_c10"
FLOOR = float(np.log(1e7))
YEARS = list(range(1998, 2026))
BLOCKS = {
  "momentum": ["r_5d","r_10d","r_21d","r_63d","r_126d","r_252d","r_12_1","rs_1w","rs_1m","rs_3m","rs_6m","accel","mom_score","px_sma20","px_sma50","px_sma200","sma50_slope","sma200_slope","sec_r_5d","sec_r_21d","sec_rs_21d","sec_breadth_50"],
  "reversal": ["r_1d","r_2d","clv_1d","gap_1d","streak","up_share_10","up_share_21","px_20dh"],
  "volatility": ["atr_pct14","rvol_10","rvol_21","rvol_63","rvol_252","vol_ratio_10_63","vol_ratio_21_252","bbw_pct","park_vol_21","gap_vol_21","max_ret_21","min_ret_21","skew_63","kurt_63","volvol_63","idio_vol_63","beta_63","range_pct_1d","cs_atr_rank"],
  "position": ["px_52wh","px_52wl","rng52w_pos","px_ath","days_since_52wh"],
  "volume": ["log_dv20","rvol5","dv_ratio_5_60","updown_vol_20","obv_slope_20","amihud_21","n_3sig_vol_21","vol_z_1d","days_since_maxvol_63","cs_dv_rank","log_price"],
  "events": ["days_since_earn","exp_days_to_earn","earn_window","earn_recent","earn_covered","ins_net_90","ins_nbuy_90"],
  "regime": ["ew_r_5d","ew_r_21d","ew_r_63d","ew_vol_21","ew_dd_252","breadth_50","breadth_200","disp_21","share_up_1d","newhigh_share","spy_r_5d","spy_r_21d","vix","vix_pct_252","vix_missing","dow","month"],
}
FEAT_BLOCK = {f: b for b, fs in BLOCKS.items() for f in fs}
DATE_LEVEL = set(BLOCKS["regime"])  # constant within a date


def exp_sign(f):
    s = (DICT.get(f, {}) or {}).get("expected_sign", "?")
    return s


def load_year(year, cols=None, daily=None, matured=True):
    """One formation year, only the columns asked for."""
    cols = list(cols) if cols else None
    df = pd.read_parquet(DS, columns=cols,
                         filters=[("fdate", ">=", pd.Timestamp(f"{year}-01-01")),
                                  ("fdate", "<", pd.Timestamp(f"{year+1}-01-01"))])
    if daily is not None and "daily" in df.columns:
        df = df[df.daily == daily]
    if matured and "matured_14" in df.columns:
        df = df[df.matured_14 == 1]
    return df.reset_index(drop=True)


AUDIT_COLS = ["fdate", "symbol", "sector", "daily", "matured_14", LABEL, RET, DIRRET]


def audit_frame(year, feats=None):
    feats = list(feats or FEATS)
    need = AUDIT_COLS + [f for f in feats if f not in AUDIT_COLS]
    if "log_dv20" not in need:
        need.append("log_dv20")
    df = load_year(year, cols=need, daily=0, matured=True)
    df = df[df[LABEL].notna() & df[RET].notna()].reset_index(drop=True)
    return df


def wd_rank(df, cols, key="fdate"):
    """within-date percentile ranks (wf_swing.rank_transform convention for cross-sectional features)."""
    return df.groupby(key)[list(cols)].rank(pct=True).astype("float32")


def date_codes(s):
    codes, uniq = pd.factorize(s, sort=True)
    return codes.astype("int32"), pd.DatetimeIndex(uniq)


def per_date_corr(x, y, codes, nd):
    """Pearson corr of x,y within each date code, NaN-safe (pairwise complete). x,y float arrays."""
    ok = np.isfinite(x) & np.isfinite(y)
    c = codes[ok]; xv = x[ok].astype("float64"); yv = y[ok].astype("float64")
    n = np.bincount(c, minlength=nd).astype("float64")
    sx = np.bincount(c, weights=xv, minlength=nd)
    sy = np.bincount(c, weights=yv, minlength=nd)
    sxx = np.bincount(c, weights=xv * xv, minlength=nd)
    syy = np.bincount(c, weights=yv * yv, minlength=nd)
    sxy = np.bincount(c, weights=xv * yv, minlength=nd)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / n
        vx = sxx - sx * sx / n
        vy = syy - sy * sy / n
        r = cov / np.sqrt(vx * vy)
    # degenerate dates get NaN, never a ratio of two rounding errors: a within-date rank has variance
    # ~n/12, so anything below n*1e-6 is a constant column that day (a date-level feature, or a binary
    # flag that happened to be all-0). Absolute thresholds are not safe here -- float32 ranks summed over
    # ~1,000 names leave cancellation residues around 1e-8.
    r[(n < 30) | (vx <= n * 1e-6) | (vy <= n * 1e-6) | ~np.isfinite(r)] = np.nan
    return r, n


NBIN = 1000


def rank_hist(rank_vals, y, nbin=NBIN):
    """counts of positives/negatives per percentile-rank bin (exact Mann-Whitney AUC with ties)."""
    ok = np.isfinite(rank_vals) & np.isfinite(y)
    b = np.clip((rank_vals[ok] * nbin).astype("int32"), 0, nbin - 1)
    yy = y[ok] > 0.5
    pos = np.bincount(b[yy], minlength=nbin).astype("float64")
    neg = np.bincount(b[~yy], minlength=nbin).astype("float64")
    return pos, neg


def auc_from_hist(pos, neg):
    npos, nneg = pos.sum(), neg.sum()
    if npos < 50 or nneg < 50:
        return np.nan
    below = np.concatenate([[0.0], np.cumsum(neg)[:-1]])
    u = float(((below + 0.5 * neg) * pos).sum())
    return u / (npos * nneg)


def month_block_boot(vals, dates, nb=300, seed=7, stat=np.nanmean):
    """month-block bootstrap CI on a per-date series."""
    v = np.asarray(vals, dtype="float64")
    ok = np.isfinite(v)
    if ok.sum() < 24:
        return [float("nan"), float("nan")]
    v, d = v[ok], pd.DatetimeIndex(dates)[ok]
    key = d.year * 12 + d.month
    uk, inv = np.unique(key, return_inverse=True)
    groups = [v[inv == i] for i in range(len(uk))]
    rng = np.random.RandomState(seed)
    out = np.empty(nb)
    for b in range(nb):
        pick = rng.randint(0, len(groups), len(groups))
        out[b] = stat(np.concatenate([groups[i] for i in pick]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def psi(ref, cur, bins=10, edges=None):
    """PSI on reference deciles. Returns (total, shape, na_ref, na_cur): `shape` is computed on the
    non-missing part only, `total` adds a missing-value bucket — a feature that simply did not exist in
    the reference window (VIX before 2016) shows up as coverage drift, not as a changed distribution."""
    ref = np.asarray(ref, dtype="float64"); cur = np.asarray(cur, dtype="float64")
    rn, cn = np.isfinite(ref), np.isfinite(cur)
    r_na, c_na = float((~rn).mean()), float((~cn).mean())
    if rn.sum() < 500 or cn.sum() < 500:
        return float("nan"), float("nan"), r_na, c_na
    qs = (np.array(edges, dtype="float64") if edges is not None
          else np.unique(np.nanquantile(ref[rn], np.linspace(0, 1, bins + 1))))
    if len(qs) < 3:                       # degenerate (constant / binary-with-one-value) reference
        p = float(abs(np.nanmean(cur[cn]) - np.nanmean(ref[rn])))
        return p, p, r_na, c_na
    qs[0], qs[-1] = -np.inf, np.inf
    r = np.histogram(ref[rn], bins=qs)[0].astype("float64")
    c = np.histogram(cur[cn], bins=qs)[0].astype("float64")
    eps = 1e-6
    rs = np.clip(r / max(r.sum(), 1), eps, None); cs = np.clip(c / max(c.sum(), 1), eps, None)
    shape = float(((cs - rs) * np.log(cs / rs)).sum())
    rt = np.clip(np.append(rs * (1 - r_na), r_na), eps, None)
    ct = np.clip(np.append(cs * (1 - c_na), c_na), eps, None)
    total = float(((ct - rt) * np.log(ct / rt)).sum())
    return total, shape, r_na, c_na


def jdump(obj, path):
    def cast(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return str(o.date())
        return str(o)
    json.dump(obj, open(path, "w"), indent=1, default=cast)


_DLP = {}


def date_level_pct(path=DS):
    """wf_swing.rank_transform's OTHER branch: date-level (regime) features are turned into an EXPANDING
    percentile over prior dates, not a within-date rank. Reproducing it matters — a within-date rank of a
    date-level constant is 0.5+1/2n, which makes all 17 regime features look perfectly correlated with each
    other and with the day's name count. Cached to SCRATCH/dlpct.parquet."""
    import bisect
    if path in _DLP:
        return _DLP[path]
    cache = os.path.join(SCRATCH, "dlpct.parquet")
    if os.path.exists(cache):
        _DLP[path] = pd.read_parquet(cache)
        return _DLP[path]
    dl = [f for f in FEATS if f in DATE_LEVEL]
    df = pd.read_parquet(path, columns=["fdate"] + dl)
    s = df.groupby("fdate")[dl].first().sort_index()
    out = pd.DataFrame(index=s.index, columns=dl, dtype="float32")
    for f in dl:
        vals = s[f].values.astype("float64")
        pct = np.full(len(vals), np.nan)
        seen = []
        for i, v in enumerate(vals):
            if len(seen) >= 30 and not np.isnan(v):
                pct[i] = bisect.bisect_left(seen, v) / len(seen)
            if not np.isnan(v):
                bisect.insort(seen, v)
        out[f] = pct.astype("float32")
    out.to_parquet(cache)
    _DLP[path] = out
    return out


def model_inputs(df, cols):
    """the transform the champion actually consumes: within-date percentile for cross-sectional features,
    expanding percentile for date-level ones."""
    cols = list(cols)
    cs = [c for c in cols if c not in DATE_LEVEL]
    dl = [c for c in cols if c in DATE_LEVEL]
    X = pd.DataFrame(index=df.index, columns=cols, dtype="float32")
    if cs:
        X[cs] = wd_rank(df, cs)
    if dl:
        P = date_level_pct()
        for c in dl:
            X[c] = df.fdate.map(P[c]).astype("float32").values
    return X[cols]
