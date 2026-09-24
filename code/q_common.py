"""q_common.py — LANE Q shared helpers (M-021 swing-odds-model).

Method rules enforced here:
  (1) month-block bootstrap CIs (resample calendar months of fdate, 500 draws) for EVERY estimate;
  (2) chronological split TRAIN 1998-2019 / TEST 2020-2026 (+ 2-year blocks);
  (3) production floor log_dv20 >= ln(1e7) headline, >=$2M (all eligible rows) beside it;
  (4) effect sizes in percentage points with n and effective n (distinct fdates / months).
"""
import json, os, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TV = os.path.dirname(ROOT)
SMOKE = f"{ROOT}/data/dataset_swing_smoke.parquet"
FULL = f"{ROOT}/data/dataset_swing.parquet"
PANEL = os.path.join(TV, "growth-model", "data", "ohlcv_repaired.parquet")
SCRATCH = os.environ.get("LF_SCRATCH", os.path.join(ROOT, "state", "scratch"))
FLOOR10 = float(np.log(1e7))
FLOOR2 = float(np.log(2e6))
DRAWS = 500
SEED = 7

BASE_COLS = ["fdate", "symbol", "matured_14", "daily", "log_dv20", "atr_pct14", "cs_atr_rank",
             "stop_pct_atr", "entry_open"]
LABEL_COLS = ["y_p3_h5", "y_p5_h10", "y_p10_h14", "plan_ret_p5_h10", "plan_ret_p10_h14",
              "exit_k_p5_h10", "mfe_10", "mae_10", "r_o1_c10"]


def data_path():
    """Full dataset once built, else the smoke file."""
    if os.path.exists(f"{ROOT}/state/DATASET_DONE") and os.path.exists(FULL):
        return FULL
    return FULL if os.path.exists(FULL) and os.path.getsize(FULL) > 1e8 else SMOKE


def load(cols, path=None, matured=True, thin_daily=True):
    """Load the needed columns only. thin_daily keeps the sampling cadence uniform:
    the 2025-09-> era is sampled EVERY session while history is every 4th session, so
    without thinning the last year would carry ~4x its share of a pooled estimate."""
    path = path or data_path()
    need = sorted(set(list(cols) + BASE_COLS))
    have = set(pd.read_parquet(path, columns=None, engine="pyarrow").columns) if False else None
    import pyarrow.parquet as pq
    avail = set(pq.ParquetFile(path).schema_arrow.names)
    need = [c for c in need if c in avail]
    df = pd.read_parquet(path, columns=need)
    if matured:
        df = df[df.matured_14 == 1]
    if thin_daily and "daily" in df.columns and (df.daily == 1).any():
        d = np.sort(df.loc[df.daily == 1, "fdate"].unique())
        keep = set(pd.Series(d).iloc[::4])
        df = df[(df.daily == 0) | (df.fdate.isin(keep))]
    df = df.reset_index(drop=True)
    df["year"] = df.fdate.dt.year.values
    df["mkey"] = (df.fdate.dt.year * 12 + df.fdate.dt.month).values
    df["dkey"] = pd.factorize(df.fdate.values)[0]
    df["split"] = np.where(df.year <= 2019, "TRAIN", "TEST")
    return df


def blocks(df):
    """Four recent 2-year blocks for the stability read."""
    y = df.year.values
    b = np.full(len(df), "", dtype=object)
    for lo, hi, name in [(2019, 2020, "2019-20"), (2021, 2022, "2021-22"),
                         (2023, 2024, "2023-24"), (2025, 2026, "2025-26")]:
        b[(y >= lo) & (y <= hi)] = name
    return b


def floors(df):
    """(name, mask) pairs: production floor headline, >=$2M beside it."""
    return [(">=$10M/day", (df.log_dv20 >= FLOOR10).values), (">=$2M/day (all)", np.ones(len(df), bool))]


# ---------------------------------------------------------------- month-block bootstrap
def _month_agg(x, mkey):
    """Per-month (sum, count) of a finite series."""
    ok = np.isfinite(x)
    x = x[ok]; m = mkey[ok]
    u, inv = np.unique(m, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(u))
    n = np.bincount(inv, minlength=len(u)).astype(float)
    return s, n


def boot_mean(x, mkey, draws=DRAWS, seed=SEED, scale=1.0):
    """Mean of x with a month-block bootstrap CI. Returns dict (values * scale)."""
    x = np.asarray(x, float); mkey = np.asarray(mkey)
    s, n = _month_agg(x, mkey)
    if len(s) == 0 or n.sum() == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0, "n_months": 0}
    est = s.sum() / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(draws, len(s)))
    bs = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1e-9)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"est": round(float(est * scale), 4), "lo": round(float(lo * scale), 4),
            "hi": round(float(hi * scale), 4), "n": int(n.sum()), "n_months": int(len(s))}


def boot_median(x, mkey, draws=200, seed=SEED, scale=1.0, cap=400000):
    """Median with a month-block bootstrap CI (rows resampled by month; subsampled above cap)."""
    x = np.asarray(x, float); mkey = np.asarray(mkey)
    ok = np.isfinite(x); x = x[ok]; m = mkey[ok]
    if len(x) == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0}
    est = float(np.median(x))
    rng = np.random.default_rng(seed)
    if len(x) > cap:
        sel = rng.choice(len(x), cap, replace=False); x = x[sel]; m = m[sel]
    order = np.argsort(m, kind="stable"); x = x[order]; m = m[order]
    u, start = np.unique(m, return_index=True)
    ends = np.append(start[1:], len(x))
    grp = [x[a:b] for a, b in zip(start, ends)]
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(grp), len(grp))
        out.append(np.median(np.concatenate([grp[i] for i in pick])))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"est": round(est * scale, 4), "lo": round(float(lo * scale), 4),
            "hi": round(float(hi * scale), 4), "n": int(ok.sum())}


def pp(d):
    """Format a boot dict already scaled to percentage points."""
    if d is None or d.get("est") is None:
        return "—"
    return f"{d['est']:.2f} [{d['lo']:.2f},{d['hi']:.2f}]"


# ---------------------------------------------------------------- within-date ranks / IC
def date_pct_rank(v, dkey):
    """Within-date percentile rank (0..1) of v, NaN-safe."""
    v = np.asarray(v, float)
    df = pd.DataFrame({"d": dkey, "v": v})
    return df.groupby("d")["v"].rank(pct=True, method="average").values


def date_decile(v, dkey, q=10):
    r = date_pct_rank(v, dkey)
    d = np.floor(np.clip(r, 0, 0.999999) * q) + 1
    d[~np.isfinite(r)] = np.nan
    return d


def per_date_ic(x, y, dkey, mkey, min_n=20):
    """Spearman IC per fdate (corr of within-date ranks), then a month-block bootstrap of the mean."""
    ok = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x)[ok]; y = np.asarray(y)[ok]; d = np.asarray(dkey)[ok]; m = np.asarray(mkey)[ok]
    if len(x) == 0:
        return {"est": None, "lo": None, "hi": None, "n_dates": 0}
    rx = date_pct_rank(x, d); ry = date_pct_rank(y, d)
    u, inv = np.unique(d, return_inverse=True)
    n = np.bincount(inv).astype(float)
    sx = np.bincount(inv, weights=rx); sy = np.bincount(inv, weights=ry)
    sxx = np.bincount(inv, weights=rx * rx); syy = np.bincount(inv, weights=ry * ry)
    sxy = np.bincount(inv, weights=rx * ry)
    cov = sxy / n - (sx / n) * (sy / n)
    vx = np.maximum(sxx / n - (sx / n) ** 2, 0); vy = np.maximum(syy / n - (sy / n) ** 2, 0)
    ic = cov / np.sqrt(np.maximum(vx * vy, 1e-12))
    dm = np.bincount(inv, weights=m) / n          # month of each date
    keep = (n >= min_n) & np.isfinite(ic)
    r = boot_mean(ic[keep], dm[keep].astype(int))
    r["n_dates"] = int(keep.sum())
    return r


# ---------------------------------------------------------------- outcome block
def exit_kind(sub, tag="p5_h10"):
    """target / stop / timeout shares for a plan."""
    y = sub[f"y_{tag}"].values
    ret = sub[f"plan_ret_{tag}"].values
    thr = -(sub["stop_pct_atr"].values + 0.0025) + 1e-6
    stop = (y == 0) & (ret <= thr)
    tout = (y == 0) & ~stop
    return y == 1, stop, tout


def outcomes(sub, extra=True):
    """Standard outcome block for a cell. Percentages/pp already scaled."""
    m = sub["mkey"].values
    o = {"n": int(len(sub)), "n_dates": int(sub["dkey"].nunique()),
         "n_months": int(sub["mkey"].nunique()), "n_names": int(sub["symbol"].nunique())}
    o["p3_h5"] = boot_mean(sub["y_p3_h5"].values, m, scale=100)
    o["p5_h10"] = boot_mean(sub["y_p5_h10"].values, m, scale=100)
    o["p10_h14"] = boot_mean(sub["y_p10_h14"].values, m, scale=100)
    o["ret_p5_h10"] = boot_mean(sub["plan_ret_p5_h10"].values, m, scale=100)
    o["ret_p10_h14"] = boot_mean(sub["plan_ret_p10_h14"].values, m, scale=100)
    if extra:
        hit, stop, tout = exit_kind(sub)
        o["stop_share_p5_h10"] = boot_mean(stop.astype(float), m, scale=100)
        o["timeout_share_p5_h10"] = boot_mean(tout.astype(float), m, scale=100)
        o["mfe_10"] = boot_mean(sub["mfe_10"].values, m, scale=100)
        o["mae_10"] = boot_mean(sub["mae_10"].values, m, scale=100)
        o["med_mfe_10"] = boot_median(sub["mfe_10"].values, m, scale=100)
        o["med_mae_10"] = boot_median(sub["mae_10"].values, m, scale=100)
        if "r_o1_c10" in sub.columns:
            o["r_o1_c10"] = boot_mean(sub["r_o1_c10"].values, m, scale=100)
        o["atr_pct14"] = round(float(np.nanmedian(sub["atr_pct14"].values) * 100), 2)
    return o


def write_part(name, obj):
    os.makedirs(SCRATCH, exist_ok=True)
    with open(f"{SCRATCH}/{name}.json", "w") as f:
        json.dump(obj, f, default=str)
    print(f"[wrote] {SCRATCH}/{name}.json")


def note(msg):
    print(msg, flush=True)
