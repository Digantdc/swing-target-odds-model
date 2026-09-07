#!/usr/bin/env python3
"""LANE F step 7 — assemble results/feature_audit.json and results/FEATURE_AUDIT.md from the step
fragments in SCRATCH (f1.npz, f2/f3/f4/f5.json) plus the walk-forward / knock-out result files.
Re-runnable: rerun it after the detached knock-out job finishes to fold section 6 in."""
import json, os, re, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f_common import (FEATS, SCRATCH, ROOT, FEAT_BLOCK, DATE_LEVEL, exp_sign, month_block_boot, jdump)
from scipy.stats import spearmanr

AUD = os.path.join(ROOT, "results", "feature_audit.json")
MD = os.path.join(ROOT, "results", "FEATURE_AUDIT.md")
WF = os.path.join(ROOT, "results", "walkforward_swing.json")
KO = os.path.join(ROOT, "results", "knockout_swing.json")
SIGN_YEARS = list(range(2005, 2026))


def parse_expected(s, on="ret"):
    """dictionary expected-sign string -> +1 / -1 / 0 (unknown). Some entries give a different sign for
    the hit rate and for the plan return ('+ for hit rate, - for plan return')."""
    s = (s or "?").strip()
    if "hit" in s and "return" in s:
        m = re.search(r"([+-])\s*(?:for\s+)?(?:plan\s+)?return", s)
        h = re.search(r"([+-])\s*(?:for\s+)?hit", s)
        pick = m if on == "ret" else h
        if pick:
            return 1 if pick.group(1) == "+" else -1
    if s.startswith("?") or s.startswith("+/-"):
        return 0
    if s.startswith("+"):
        return 1
    if s.startswith("-"):
        return -1
    return 0


def univariate():
    z = np.load(os.path.join(SCRATCH, "f1.npz"), allow_pickle=True)
    fe = list(z["feats"]); years = list(z["years"])
    DA = pd.DatetimeIndex(z["dates_all"]); DF = pd.DatetimeIndex(z["dates_flr"])
    IC, ICD, ICF, ICDF = z["IC"], z["ICD"], z["ICF"], z["ICDF"]
    auc_all = np.array([np.nan] * len(fe)); auc_flr = np.array([np.nan] * len(fe))
    from f_common import auc_from_hist
    for j in range(len(fe)):
        auc_all[j] = auc_from_hist(z["pos_all"][j], z["neg_all"][j])
        auc_flr[j] = auc_from_hist(z["pos_flr"][j], z["neg_flr"][j])
    cov = z["cov"]; rows_y = z["rows_y"]; auc_year = z["auc_year"]
    w = rows_y / max(rows_y.sum(), 1)
    yf = pd.Series(DF.year, index=range(len(DF)))
    feats_out = {}
    with np.errstate(invalid="ignore"):
        for j, f in enumerate(fe):
            icf = ICF[:, j].astype("float64")
            m = float(np.nanmean(icf)) if np.isfinite(icf).any() else float("nan")
            by_year = {}
            for Y in years:
                v = icf[(yf == Y).values]
                by_year[int(Y)] = round(float(np.nanmean(v)), 5) if np.isfinite(v).any() else None
            sc = [by_year[Y] for Y in SIGN_YEARS if by_year.get(Y) is not None]
            cons = round(float(np.mean([np.sign(x) == np.sign(m) for x in sc])), 3) if sc and np.isfinite(m) else None
            es_ret, es_hit = parse_expected(exp_sign(f), "ret"), parse_expected(exp_sign(f), "hit")
            ci = [round(x, 5) for x in month_block_boot(icf, DF)] if np.isfinite(m) else [None, None]
            feats_out[f] = {
                "block": FEAT_BLOCK.get(f), "date_level": f in DATE_LEVEL,
                "ic_plan_floored": round(m, 5) if np.isfinite(m) else None,
                "ic_plan_all": round(float(np.nanmean(IC[:, j])), 5) if np.isfinite(IC[:, j]).any() else None,
                "ic_plan_ci": ci,
                "ic_dir_floored": round(float(np.nanmean(ICDF[:, j])), 5) if np.isfinite(ICDF[:, j]).any() else None,
                "ic_dir_all": round(float(np.nanmean(ICD[:, j])), 5) if np.isfinite(ICD[:, j]).any() else None,
                "icir_plan_floored": round(float(np.nanmean(icf) / max(np.nanstd(icf), 1e-9)), 3) if np.isfinite(m) else None,
                "auc_y_all": round(float(auc_all[j]), 4) if np.isfinite(auc_all[j]) else None,
                "auc_y_floored": round(float(auc_flr[j]), 4) if np.isfinite(auc_flr[j]) else None,
                "auc_by_year": {int(Y): (round(float(auc_year[i, j]), 4) if np.isfinite(auc_year[i, j]) else None)
                                for i, Y in enumerate(years)},
                "ic_by_year": by_year, "sign_consistency_2005_2025": cons,
                "coverage": round(float((cov[:, j] * w).sum()), 4),
                "expected_sign_ret": es_ret, "expected_sign_hit": es_hit,
                "expected_sign_raw": exp_sign(f),
                "sign_disagrees": bool(es_ret != 0 and np.isfinite(m) and np.sign(m) != es_ret),
                "ci_excludes_zero": bool(np.isfinite(m) and ci[0] is not None and ci[0] * ci[1] > 0),
            }
    # date-level features: time-series relation instead of a (non-existent) cross-sectional IC
    dl = list(z["dl_feats"]); V = z["dl_vals"]; R = z["dl_ret"]; B = z["dl_base"]
    dly = pd.DatetimeIndex(z["dates_flr"]).year
    ts = {}
    for j, f in enumerate(dl):
        x = V[:, j].astype("float64")
        ok = np.isfinite(x) & np.isfinite(R)
        if ok.sum() < 100:
            continue
        rr = spearmanr(x[ok], R[ok]).correlation
        bb = spearmanr(x[ok], B[ok]).correlation
        yrs = sorted({int(y) for y in dly[ok]})
        sg = [np.sign(spearmanr(x[ok & (dly == Y)], R[ok & (dly == Y)]).correlation) for Y in yrs
              if (ok & (dly == Y)).sum() > 25]
        ts[f] = {"ts_spearman_vs_day_mean_planret": round(float(rr), 4),
                 "ts_spearman_vs_day_base_rate": round(float(bb), 4),
                 "n_dates": int(ok.sum()), "sign_consistency_years": round(float(np.mean([s == np.sign(rr) for s in sg])), 3) if sg else None}
    prof = {"n_dates_floored": int(len(DF)), "n_dates_all": int(len(DA)),
            "rows_by_year": {int(Y): int(rows_y[i]) for i, Y in enumerate(years)},
            "base_by_year": {int(Y): round(float(z["base_year"][i]), 4) for i, Y in enumerate(years)},
            "planret_by_year_pct": {int(Y): round(float(z["ret_year"][i]) * 100, 4) for i, Y in enumerate(years)}}
    return feats_out, ts, prof


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def knockout_section(u):
    wf = load(WF) or {}
    out = {"main_chain_protocol": "walk-forward OOS 2016-2025 + accept (results/walkforward_swing.json)",
           "detached_protocol": "OOS_FROM=2020, xgb on ranks, n_jobs=6 (results/knockout_swing.json)",
           "main_chain": {}, "detached": {}, "ranking": [], "status": {}}
    def top10(r):
        p = r["pooled"]["floored"]["top10"]
        return {"prec": round(p.get("prec"), 4), "ret10_pct": round(p.get("ret_mean") * 100, 4),
                "base": round(p.get("base"), 4), "lift": round(p.get("lift"), 3),
                "ret_ci_pct": [round(x * 100, 4) for x in p.get("ret_ci", [float("nan")] * 2)],
                "auc": round(r["pooled"]["screen"].get("auc", float("nan")), 4)}
    rows = []
    if "xgb_rank" in wf:
        b = top10(wf["xgb_rank"]); out["main_chain"]["xgb_rank"] = b
        for n, blk in (("xgb_rank_nomom", "momentum"), ("xgb_rank_novol", "volatility")):
            if n in wf:
                t = top10(wf[n]); out["main_chain"][n] = t
                rows.append({"block": blk, "source": n, "baseline": "xgb_rank (2016-2025)",
                             "d_ret10_pp": round(t["ret10_pct"] - b["ret10_pct"], 4),
                             "d_prec10": round(t["prec"] - b["prec"], 5),
                             "d_auc": round(t["auc"] - b["auc"], 4)})
            else:
                out["status"][n] = "pending in the main walk-forward chain"
    else:
        out["status"]["xgb_rank"] = "pending in the main walk-forward chain"
    ko = load(KO) or {}
    if "ko_base" in ko:
        b = top10(ko["ko_base"]); out["detached"]["ko_base"] = b
        for n, r in ko.items():
            if not n.startswith("ko_no_"):
                continue
            t = top10(r); out["detached"][n] = t
            rows.append({"block": n.replace("ko_no_", ""), "source": n, "baseline": "ko_base (2020-2025)",
                         "d_ret10_pp": round(t["ret10_pct"] - b["ret10_pct"], 4),
                         "d_prec10": round(t["prec"] - b["prec"], 5),
                         "d_auc": round(t["auc"] - b["auc"], 4)})
        if "xgb_rank_core" in ko:
            out["detached"]["xgb_rank_core"] = top10(ko["xgb_rank_core"])
            out["core_vs_all_features"] = {"d_ret10_pp": round(out["detached"]["xgb_rank_core"]["ret10_pct"] - b["ret10_pct"], 4),
                                           "d_prec10": round(out["detached"]["xgb_rank_core"]["prec"] - b["prec"], 5)}
    else:
        out["status"]["detached_job"] = ("not finished — state/KNOCKOUT_DONE absent; job code/f_knockout.py "
                                         "waits for state/WF_RUN_DONE, log state/knockout.log")
    rows.sort(key=lambda r: r["d_ret10_pp"])
    out["ranking"] = rows
    out["data_criticality"] = [r["block"] for r in rows]
    return out


def build_core(u, f2, f3, f4, f5, ts):
    """<=30 representatives: cluster reps that survive VIF, ranked on evidence, kept block-diverse."""
    dead = set(f2.get("degenerate_after_transform", []))
    reps = [f for f in f2["rep_set_after_vif"] if f not in dead]
    terc = (f4 or {}).get("atr_tercile_ic", {})
    psi_r = (f3 or {}).get("ranks", {}).get("2016_2022_vs_2023_2026", {})
    psi_l = (f3 or {}).get("levels", {}).get("1998_2015_vs_2016_2025", {})
    def score(f):
        d = u.get(f, {})
        ic = abs(d.get("ic_plan_floored") or 0)
        s = ic * 100
        if d.get("date_level"):        # no cross-sectional IC exists; score them on the time-series relation
            t = ts.get(f, {})
            s = abs(t.get("ts_spearman_vs_day_mean_planret") or 0) * 8 + 0.5 * (t.get("sign_consistency_years") or 0)
        s += 1.0 if d.get("ci_excludes_zero") else 0
        s += 0.5 * (d.get("sign_consistency_2005_2025") or 0)
        s += 0.7 if terc.get(f, {}).get("survives_atr_control") else 0
        s += 0.3 * min((d.get("coverage") or 0), 1)
        return s
    ranked = sorted(reps, key=score, reverse=True)
    core, per_block = [], {}
    for f in ranked:
        b = FEAT_BLOCK.get(f, "other")
        if len(core) >= 30:
            break
        if per_block.get(b, 0) >= (3 if b == "regime" else 8):   # no block may swamp the core
            continue
        core.append(f); per_block[b] = per_block.get(b, 0) + 1
    # make sure every block keeps at least one carrier (monitoring needs the axis represented)
    for b in ["momentum", "reversal", "volatility", "position", "volume", "events", "regime"]:
        if per_block.get(b, 0) == 0:
            cand = [f for f in ranked if FEAT_BLOCK.get(f) == b]
            if cand:
                if len(core) >= 30:
                    core.pop()
                core.append(cand[0]); per_block[b] = 1
    reasons = {}
    for f in core:
        d = u.get(f, {})
        ic = d.get("ic_plan_floored")
        bits = [f"{FEAT_BLOCK.get(f)} axis"]
        if ic is not None:
            bits.append(f"IC {ic:+.4f}{' (CI excl 0)' if d.get('ci_excludes_zero') else ' (CI spans 0)'}")
        if d.get("date_level"):
            t = ts.get(f, {})
            bits = [f"{FEAT_BLOCK.get(f)} axis (date-level: no cross-sectional IC exists)",
                    f"time-series rho {t.get('ts_spearman_vs_day_mean_planret')} vs the day's mean plan return",
                    "lets the model condition on the regime (section 5 shows the score reverses in high VIX)"]
        if terc.get(f, {}).get("survives_atr_control"):
            bits.append("survives the ATR-tercile control")
        pr = (psi_r.get(f) or {}).get("psi_shape")
        if pr is not None and np.isfinite(pr):
            bits.append(f"rank-PSI {pr:.2f}")
        cv = d.get("coverage")
        if cv is not None and cv < 0.9:
            bits.append(f"coverage {cv:.2f} — needs a missing-indicator")
        reasons[f] = "; ".join(bits)
    drop = {}
    for f, info in f2["dropped"].items():
        drop[f] = (f"cluster duplicate of {info['kept']} (rho {info['rho_rank']:+.2f} on ranks): {info['reason']}")
    for f, info in f2.get("vif_dropped", {}).items():
        drop[f] = f"collinear with the kept representatives (VIF {info['vif']})"
    for f in f2.get("degenerate_after_transform", []):
        drop[f] = ("constant after the harness transform (its expanding percentile has zero variance) — "
                   "carries no information at all in the ranks=True champion")
    for f in FEATS:
        if f in core or f in drop:
            continue
        d = u.get(f, {})
        ic = d.get("ic_plan_floored")
        if d.get("date_level"):
            drop[f] = "date-level regime feature outside the core set (kept in the full model, not in the core-30)"
        elif ic is None:
            drop[f] = "no usable cross-sectional IC (degenerate within date)"
        elif not d.get("ci_excludes_zero"):
            drop[f] = f"IC {ic:+.4f} with a month-block CI spanning zero"
        else:
            drop[f] = (f"IC {ic:+.4f} but a weaker representative of the {FEAT_BLOCK.get(f)} axis than the "
                       f"core carriers (rank {ranked.index(f)+1 if f in ranked else 'n/a'} of {len(ranked)})")
    return core, reasons, drop


def verdicts(u, ts, f2, f3, f4, f5, ko):
    """the numbers, turned into the four sentences a reader actually needs."""
    vol = [f for f in u if u[f]["block"] == "volatility" and u[f]["ic_plan_floored"] is not None]
    vol_ic = np.mean([u[f]["ic_plan_floored"] for f in vol])
    vol_dir = np.mean([u[f]["ic_dir_floored"] for f in vol])
    vol_auc = np.mean([u[f]["auc_y_floored"] for f in vol])
    a = u["accel"]; rs = u["rs_1m"]
    t = f4["atr_tercile_ic"]
    seg = f5["segments"]
    flags = [(s_, k) for s_, d in seg.items() for k, v in d.items() if v["flag"] != "ok"]
    n_bad_rank = sum(1 for f, v in f3["ranks"]["2016_2022_vs_2023_2026"].items()
                     if not v.get("date_level") and v["psi_shape"] is not None
                     and np.isfinite(v["psi_shape"]) and v["psi_shape"] > 0.25)
    n_bad_lev = sum(1 for f, v in f3["levels"]["1998_2015_vs_2016_2025"].items()
                    if v["psi_shape"] is not None and np.isfinite(v["psi_shape"]) and v["psi_shape"] > 0.25)
    return {
      "capability_not_direction": (
        f"The volatility block is the only strong univariate signal and it is a *capability* signal: mean AUC "
        f"{vol_auc:.3f} against 'touches +5% first', mean IC {vol_ic:+.4f} against the net plan return and "
        f"{vol_dir:+.4f} against the plain 10-session direction. High-ATR names reach the target more often and "
        f"still lose money net of the 1.5xATR stop. Nothing in this panel is a direction signal."),
      "accel": (
        f"`accel` (the owner's Accel column) is noise: IC {a['ic_plan_floored']:+.5f} with a month-block CI "
        f"[{a['ic_plan_ci'][0]:+.4f}, {a['ic_plan_ci'][1]:+.4f}], AUC {a['auc_y_floored']}, sign-consistency "
        f"{a['sign_consistency_2005_2025']} of years (a coin flip), and inside ATR terciles "
        f"{[t['accel'].get('terc%d' % i, {}).get('ic') for i in (1,2,3)]} — it flips sign between terciles. "
        f"`rs_1m` is the same story with a mild negative tilt: IC {rs['ic_plan_floored']:+.5f} "
        f"(CI [{rs['ic_plan_ci'][0]:+.4f}, {rs['ic_plan_ci'][1]:+.4f}]), terciles "
        f"{[t['rs_1m'].get('terc%d' % i, {}).get('ic') for i in (1,2,3)]}. Neither survives the ATR control."),
      "drift": (
        f"Levels drift, ranks do not: {n_bad_lev} features have shape-PSI > 0.25 on levels across "
        f"1998-2015 -> 2016-2025 but only {n_bad_rank} do on within-date ranks across 2016-2022 -> 2023-2026. "
        f"The `ranks=True` convention is doing its job. The exception is the date-level regime block, whose "
        f"harness transform is an EXPANDING percentile and is not stationary by construction "
        f"(`ew_vol_21` rank-PSI {f3['ranks']['2016_2022_vs_2023_2026']['ew_vol_21']['psi_shape']}) — monitor it."),
      "segmentation": (
        f"One pooled model is defensible but not everywhere: the pooled score's IC is {f5['pooled_ic']:+.4f} and "
        f"it " + ("; ".join(f"{s_}={k}" for s_, k in flags) if flags else "holds in every segment") +
        f" break the rule (halved or sign-reversed). The high-VIX tercile is the sign reversal — the model needs "
        f"the regime block in it, or a regime gate on top of it."),
      "core": (
        f"A {len(f2['rep_set_after_vif'])}-feature representative set carries the whole signal; "
        f"{len(f2['dropped'])} features are redundant at |rho|>=0.8, "
        f"{len([k for k, v in f2['dropped'].items() if abs(v['rho_rank']) > 0.995])} of them exact duplicates "
        f"under the rank convention, and `vix_missing` is a constant after the transform."),
    }


def fmt(v, n=4, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v*100:+.{n}f}" if pct else f"{v:+.{n}f}"


def main():
    u, ts, prof = univariate()
    f2 = load(os.path.join(SCRATCH, "f2.json"))
    f3 = load(os.path.join(SCRATCH, "f3.json"))
    f4 = load(os.path.join(SCRATCH, "f4.json"))
    f5 = load(os.path.join(SCRATCH, "f5.json"))
    ko = knockout_section(u)
    core, reasons, drop = build_core(u, f2, f3, f4, f5, ts)
    verd = verdicts(u, ts, f2, f3, f4, f5, ko)
    ranked = sorted([f for f in u if u[f]["ic_plan_floored"] is not None and not u[f]["date_level"]],
                    key=lambda f: -abs(u[f]["ic_plan_floored"]))
    top25 = ranked[:25]
    audit = {
        "model": "M-021 swing target odds", "lane": "F (feature audit)", "built": time.strftime("%Y-%m-%d %H:%M"),
        "universe": {"label": "y_p5_h10", "graded": "plan_ret_p5_h10", "direction_check": "r_o1_c10",
                     "rows": "matured, non-daily formation rows 1998-2025; the daily acceptance window is untouched",
                     "floored": "log_dv20 >= ln(1e7) = production floor", **prof},
        "1_univariate": {"method": ("per-date Spearman IC (feature within-date rank vs the within-date rank of the "
                                    "target), averaged over dates; 95% CI by month-block bootstrap, 300 draws; "
                                    "AUC = Mann-Whitney on within-date ranks vs y_p5_h10 (level-free)"),
                         "features": u, "top25_by_abs_ic_vs_plan_return": top25,
                         "date_level_timeseries": ts,
                         "sign_disagreements": [f for f in u if u[f]["sign_disagrees"]]},
        "2_correlation": f2, "3_drift": f3, "4_nonlinearity": f4, "5_segmentation": f5, "6_knockout": ko,
        "core_features": {f: reasons[f] for f in core}, "drop": drop, "verdicts": verd,
    }
    jdump(audit, AUD)
    write_md(audit, u, ts, f2, f3, f4, f5, ko, core, reasons, drop, top25, verd)
    print(f"wrote {AUD} and {MD}; core {len(core)} drop {len(drop)}")


def write_md(a, u, ts, f2, f3, f4, f5, ko, core, reasons, drop, top25, verd):
    L = []
    P = L.append
    P("# M-021 SWING TARGET ODDS — FEATURE AUDIT (lane F)")
    P(f"_built {a['built']} · 89 model features · matured non-daily formation rows 1998-2025 "
      f"({a['universe']['n_dates_floored']} formation dates on the production-floored universe) · "
      f"numbers in `results/feature_audit.json`_")
    P("")
    P("**Read this first.** The label is `y_p5_h10` (+5% touched before a 1.5xATR stop within 10 sessions) and "
      "the economic target is `plan_ret_p5_h10` (that plan's net return). Those two are *not* the same question, "
      "and almost every feature in this panel answers only the first one. The volatility block predicts whether a "
      "name can travel far enough to touch +5% (AUC 0.65-0.72) while predicting the plan return with the opposite "
      "sign — high-ATR names touch the target more often and still lose money net of the stop. Any feature whose "
      "whole content is 'this name is volatile' is therefore worthless on top of the ATR benchmark; the audit below "
      "is built to separate those from the rest.")
    P("")
    P("## Verdict")
    P("")
    for k, v in verd.items():
        P(f"- **{k.replace('_', ' ')}** — {v}")
    P("")
    # ---------------- 1
    P("## 1. Univariate strength & stability")
    P("")
    P("Per formation date: Spearman IC of the feature's within-date rank against the within-date rank of the "
      "target; the reported IC is the mean over dates, the CI a month-block bootstrap (300 draws) over those "
      "per-date values. AUC is Mann-Whitney on the within-date ranks against `y_p5_h10`, so it is level-free "
      "(a pooled AUC on raw levels would mostly measure cross-year level drift). `IC dir` is the same IC against "
      "`r_o1_c10` (the plain open-to-close-10 return): it separates *can move* from *moves up net of the stop*.")
    P("")
    P("### Top 25 by |IC vs plan return| (production-floored)")
    P("")
    P("| # | feature | block | IC plan | 95% CI | IC dir | AUC(y) | sign-consist 2005-25 | cov | expected | flag |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for i, f in enumerate(top25, 1):
        d = u[f]
        es = {1: "+", -1: "-", 0: "?"}[d["expected_sign_ret"]]
        flag = "**SIGN DISAGREES**" if d["sign_disagrees"] else ("" if d["ci_excludes_zero"] else "CI spans 0")
        P(f"| {i} | `{f}` | {d['block']} | {fmt(d['ic_plan_floored'])} | "
          f"[{fmt(d['ic_plan_ci'][0])}, {fmt(d['ic_plan_ci'][1])}] | {fmt(d['ic_dir_floored'])} | "
          f"{d['auc_y_floored']} | {d['sign_consistency_2005_2025']} | {d['coverage']:.2f} | {es} | {flag} |")
    P("")
    dis = a["1_univariate"]["sign_disagreements"]
    P(f"**Expected-sign disagreements ({len(dis)}):** " + (", ".join(f"`{f}` (dict {u[f]['expected_sign_raw']}, "
      f"observed {fmt(u[f]['ic_plan_floored'])})" for f in dis) if dis else "none"))
    P("")
    P("### Date-level (regime) features — time-series, not cross-sectional")
    P("")
    P("These are constant within a date, so a cross-sectional IC does not exist for them. The honest univariate "
      "test is whether the regime value on the formation date predicts that day's mean plan return / base rate.")
    P("")
    P("| feature | Spearman vs day mean plan ret | vs day base rate | dates | sign-consistency |")
    P("|---|---|---|---|---|")
    for f, d in sorted(ts.items(), key=lambda kv: -abs(kv[1]["ts_spearman_vs_day_mean_planret"])):
        P(f"| `{f}` | {d['ts_spearman_vs_day_mean_planret']:+.3f} | {d['ts_spearman_vs_day_base_rate']:+.3f} | "
          f"{d['n_dates']} | {d['sign_consistency_years']} |")
    P("")
    # ---------------- 2
    P("## 2. Correlation structure, clusters, VIF")
    P("")
    P(f"Spearman matrix on a {f2['n_sample']:,}-row stratified sample (ranks computed on the full cross-section of "
      f"each date *before* sampling, so the matrix is the one the model sees). Hierarchical clustering, average "
      f"linkage on 1-|rho|, cut at |rho| >= 0.8: **{f2['n_clusters']} clusters** over 89 features.")
    P("")
    dupes = [d for d in f2["clusters"] if d["n"] > 1]
    P(f"{len(dupes)} clusters have more than one member; {len(f2['dropped'])} features are dropped as redundant.")
    P("")
    P("| cluster | n | representative | members dropped | min |rho| |")
    P("|---|---|---|---|---|")
    for c in dupes:
        P(f"| {c['cluster']} | {c['n']} | `{c['rep']}` | " +
          ", ".join(f"`{m}`" for m in c["members"] if m != c["rep"]) + f" | {c['min_abs_rho']:.2f} |")
    P("")
    exact = {k: v for k, v in f2["dropped"].items() if abs(v["rho_rank"]) > 0.995}
    if exact:
        P(f"**Exact duplicates under the rank convention ({len(exact)}).** `wf_swing.rank_transform` replaces each "
          "cross-sectional feature by its within-date percentile, and several dashboard features *are* that "
          "percentile already, so they collapse onto their raw parent with |rho| = 1.00: " +
          ", ".join(f"`{k}`->`{v['kept']}`" for k, v in exact.items()) +
          ". They cost trees and SHAP attention and add nothing.")
        P("")
    P(f"VIF on the representative set: max {f2['vif_max_final']} (target < 10); "
      f"{len(f2['vif_dropped'])} dropped for VIF > 10" +
      (": " + ", ".join(f"`{k}` ({v['vif']})" for k, v in f2["vif_dropped"].items()) if f2["vif_dropped"] else "") + ".")
    P("")
    mi = f2["mi_top30"]
    P("**Mutual information (non-linear cross-check, 200k rows, top-30 by |IC|).** Ranking by MI against "
      "`y_p5_h10`: " + ", ".join(f"`{k}` {v:.4f}" for k, v in list(mi.items())[:10]) + ".")
    P("")
    # ---------------- 3
    P("## 3. Drift (PSI)")
    P("")
    for name in ("1998_2015_vs_2016_2025", "2016_2022_vs_2023_2026"):
        for kind in ("levels", "ranks"):
            d = f3[kind][name]
            bad = {f: v["psi_shape"] for f, v in d.items() if v["psi_shape"] is not None
                   and np.isfinite(v["psi_shape"]) and v["psi_shape"] > 0.25}
            covd = f3.get("coverage_driven", {}).get(kind, {}).get(name, {})
            fin = [v["psi_shape"] for v in d.values() if v["psi_shape"] is not None and np.isfinite(v["psi_shape"])]
            P(f"- **{kind}, {name.replace('_vs_', ' -> ').replace('_', '-')}**: median shape-PSI "
              f"{np.median(fin):.3f}, {len(bad)} features above 0.25" +
              (": " + ", ".join(f"`{k}` {v:.2f}" for k, v in sorted(bad.items(), key=lambda kv: -kv[1])[:12]) if bad else "") +
              (f"; plus {len(covd)} coverage-driven (the feature did not exist in the reference window)" if covd else "") + ".")
    P("")
    P("Ranks are ~0 by construction — that is the point of the `ranks=True` convention and it is confirmed above: "
      "the level distributions of the volatility and volume blocks move a lot across eras, the within-date ranks do not.")
    P("")
    # ---------------- 4
    P("## 4. Non-linearity and the ATR control")
    P("")
    P(f"Decile tables (10 bins of the within-date rank, production-floored rows {f4['years'][0]}-{f4['years'][1]}), "
      "mean net plan return in % and P(target first):")
    P("")
    P("| feature | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 | d10 | d10-d1 | shape |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f, d in f4["deciles"].items():
        r = d["mean_plan_ret_pct"]
        shape = "monotone" if abs(d["monotone_ret"]) > 0.9 else ("mostly monotone" if abs(d["monotone_ret"]) > 0.7 else "non-monotone")
        P(f"| `{f}` ret% | " + " | ".join(f"{x:+.2f}" for x in r) + f" | {d['spread_d10_d1_pct']:+.2f} | {shape} |")
        P(f"| `{f}` P(y) | " + " | ".join(f"{x:.2f}" for x in d["p_hit"]) + f" | {d['p_hit_spread']:+.2f} | |")
    P("")
    if f4.get("flag_groups"):
        P("Binary flags (deciles are meaningless for them):")
        P("")
        P("| flag | value | mean plan ret % | P(y) | n |")
        P("|---|---|---|---|---|")
        for f, g in f4["flag_groups"].items():
            for k, v in g.items():
                P(f"| `{f}` | {k} | {v['mean_plan_ret_pct']:+.3f} | {v['p_hit']:.3f} | {v['n']:,} |")
        P("")
    P("### IC inside ATR terciles (the honest control)")
    P("")
    P("| feature | pooled IC | T1 (low ATR) | T2 | T3 (high ATR) | survives? |")
    P("|---|---|---|---|---|---|")
    for f, d in f4["atr_tercile_ic"].items():
        cells = [d.get(f"terc{i}", {}).get("ic") for i in (1, 2, 3)]
        P(f"| `{f}` | {fmt(d['ic_pooled_floored'])} | " + " | ".join(fmt(c) for c in cells) +
          f" | {'yes' if d['survives_atr_control'] else 'NO'} |")
    P("")
    # ---------------- 5
    if f5:
        P("## 5. Segmentation — is one pooled model right?")
        P("")
        P(f"A deliberately simple pooled linear score (OLS of the within-date rank of the plan return on the "
          f"within-date ranks of {len(f5['score_features'])} cluster representatives: "
          + ", ".join(f"`{x}`" for x in f5["score_features"]) +
          f"), fitted on {f5['train_years'][0]}-{f5['train_years'][1]} and measured out of sample on "
          f"{f5['oos_years'][0]}-{f5['oos_years'][1]} production-floored rows. Pooled IC "
          f"**{f5['pooled_ic']:+.4f}**.")
        P("")
        P("| segment | slice | IC | 95% CI | vs pooled | dates | flag |")
        P("|---|---|---|---|---|---|---|")
        for seg, d in f5["segments"].items():
            for k, v in d.items():
                P(f"| {seg} | {k} | {v['ic']:+.4f} | [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | {v['vs_pooled']} | "
                  f"{v['n_dates']} | {v['flag']} |")
        P("")
    # ---------------- 6
    P("## 6. Block knock-out (data criticality)")
    P("")
    P(f"- main chain: {ko['main_chain_protocol']}")
    P(f"- detached job: {ko['detached_protocol']} — `code/f_knockout.py`, log `state/knockout.log`, "
      f"marker `state/KNOCKOUT_DONE`")
    P("")
    if ko["ranking"]:
        P("| block removed | baseline | d net plan ret@10 (pp) | d precision@10 | d AUC |")
        P("|---|---|---|---|---|")
        for r in ko["ranking"]:
            P(f"| {r['block']} | {r['baseline']} | {r['d_ret10_pp']:+.3f} | {r['d_prec10']:+.4f} | {r['d_auc']:+.4f} |")
        P("")
        P("Most damaging first: " + " > ".join(ko["data_criticality"]) + ".")
    for k, v in ko.get("status", {}).items():
        P(f"- _{k}: {v}_")
    P("")
    # ---------------- 7
    P("## 7. Recommendation")
    P("")
    P(f"**Core set ({len(core)} features).** One representative per correlated cluster, VIF < 10, ranked on "
      "IC-with-CI, sign consistency, survival of the ATR-tercile control and coverage, kept block-diverse so "
      "monitoring still covers every data axis.")
    P("")
    P("| # | feature | block | reason |")
    P("|---|---|---|---|")
    for i, f in enumerate(core, 1):
        P(f"| {i} | `{f}` | {FEAT_BLOCK.get(f)} | {reasons[f]} |")
    P("")
    P(f"**Dropped ({len(drop)}).** Full reasons in `results/feature_audit.json[\"drop\"]`; the categories are: "
      "cluster duplicates (including the exact within-date-rank duplicates), VIF casualties, features whose IC "
      "CI spans zero, and weaker carriers of an axis already represented.")
    P("")
    open(MD, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
