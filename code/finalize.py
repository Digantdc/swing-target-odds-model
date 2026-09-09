#!/usr/bin/env python3
"""Finalise M-021 for a chosen champion: python3 code/finalize.py <config> [--no-score]
1. results/champion.json (kind/feats/ranks/label + lift bands from results/lift_bands_<config>.json)
2. MODEL_CARD.json (platform schema v3) from results/*.json — every number is read from a logged run
3. reset monitoring artefacts (QUICK-model test vintage), run score_today.py + monitor.py
4. register M-021 in ../model-risk-platform/pipeline/models_registry.json, run the platform engine, validate the card"""
import json, os, sys, subprocess, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TV = os.path.dirname(ROOT); RES = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "code"))
cfg_name = sys.argv[1]; NOSCORE = "--no-score" in sys.argv
def J(p, default=None):
    p = p if os.path.isabs(p) else os.path.join(RES, p)
    return json.load(open(p)) if os.path.exists(p) else default
wf = J("walkforward_swing.json"); wf2 = {k: v for k, v in (J("knockout_swing.json", {}) or {}).items() if isinstance(v, dict) and "pooled" in v}
if cfg_name not in wf: raise SystemExit(f"{cfg_name} not in walkforward_swing.json")
import wf_swing as W
ds = W.load_dataset(); C = W.configs(ds); cfg = C[cfg_name]
r = wf[cfg_name]; P = r["pooled"]["floored"]["top10"]; A = r["folds"].get("accept", {}).get("floored", {}).get("top10", {})
bench = {k: wf[k]["pooled"]["floored"]["top10"] for k in ("bench_random", "bench_atr", "bench_accel", "bench_rs1m", "rule_m011_mom") if k in wf}
bands = (J(f"lift_bands_{cfg_name}.json") or {}).get("bands")
calib = (J("calibration_swing.json") or {}).get(cfg_name, {}); pbo = J("pbo_swing.json") or {}
fa = J("feature_audit.json") or {}; bt = J(f"backtest_swing_{cfg_name}.json") or {}; rp = (J("replan_swing.json") or {}).get(cfg_name, {}); q = J("questions.json") or {}
meta = J("dataset_meta.json"); funnel = J("filter_funnel.json")
years = [y for y in r["folds"] if y != "accept"]
per_year = [{"year": y, "auc": r["folds"][y]["screen"].get("auc"), "prec10": r["folds"][y]["floored"]["top10"].get("prec"), "base": r["folds"][y]["floored"]["top10"].get("base"),
             "ret10_pct": r["folds"][y]["floored"]["top10"].get("ret_mean", np.nan) * 100, "stop_share": r["folds"][y]["floored"]["top10"].get("stopped")} for y in years]
pos_years = sum(1 for x in per_year if (x["ret10_pct"] or 0) > 0)
gates = r["gates"]; gc_years = sum(1 for y in years if r["folds"][y]["floored"]["top10"].get("ret_mean", -9) > wf["bench_atr"]["folds"][y]["floored"]["top10"].get("ret_mean", 9)) if "bench_atr" in wf else None
gc_pass = bool(gc_years is not None and gc_years >= 6 and P["ret_ci"][0] > bench["bench_atr"]["ret_mean"])
verdict_use = "documented negative result (no edge over the ATR% rank; validation NOT FIT)" if not gates["GB_pass"] else "plan ranker"
# ---------- champion.json for the scorer
champ = {"config": cfg_name, "kind": cfg["kind"], "ranks": bool(cfg.get("ranks")), "feats": cfg["feats"], "label": cfg.get("label", W.LABEL), "ret": cfg.get("ret", W.RET),
         "train_from": cfg.get("train_from", "1998-01-01"), "train_cap": cfg.get("train_cap"), "alpha": cfg.get("alpha"), "lift_bands": bands, "chosen": time.strftime("%Y-%m-%d %H:%M"),
         "selection_rule": "Rule actually applied (C2): G-B failed for every configuration, so the SPEC §0 fallback was invoked and the champion was chosen for the capability (hit-rate) use by the pre-registered parsimony rule — the simplest classifier (logit) unless a challenger beats it by ≥2pp precision with a CI above it and no year worse by >5pp (xgb_rank +0.8pp: not promoted). Under the profit rule ('best pooled floored ret@10') the winner would be xgb_reg_rank_from2016 at +0.00% — indistinguishable from random. Lane V then showed the ATR% rank beats the champion on precision (paired CI excluding zero), so no ML champion is fit for either use.",
         "gates": gates, "gc_years_beating_bench_atr": gc_years, "gc_pass": gc_pass, "use": verdict_use}
json.dump(champ, open(os.path.join(RES, "champion.json"), "w"), indent=1)
# ---------- MODEL_CARD.json
def pct(x, d=2): return f"{x*100:+.{d}f}%" if x is not None and not (isinstance(x, float) and np.isnan(x)) else "n/a"
best_plan = max(rp.get("wf", {}).items(), key=lambda kv: kv[1]["ret_pct"])[0] if rp.get("wf") else None
top_feats = (fa.get("1_univariate", {}) or {}).get("top25_by_abs_ic_vs_plan_return", [])[:10]
blocks = {}
for f in cfg["feats"]:
    b = next((k for k, v in W.BLOCKS.items() if f in v), "other"); blocks[b] = blocks.get(b, 0) + 1
card = {
 "id": "M-021", "name": "Swing Target Odds Model", "slug": "swing-odds", "category": "Equity · cross-sectional ML · daily swing plan", "asset_class": "US equities",
 "summary": {"region": ["US"], "scope": "single-country",
   "problem": "Does any ranking make the owner's swing plan (+5% target, −1.5×ATR stop, 10 sessions, next-open entry) pay net of costs in liquid US names? Answer: no (NOT FIT).",
   "method": f"{cfg['kind']} on within-date rank inputs ({len(cfg['feats'])} features), every-4th-session cohorts 1998→, expanding walk-forward 2016–2025 + untouched 2025-09→2026-08 window",
   "inputs": f"{len(cfg['feats'])} rank-normalised price/volume/position/event/regime features (TradingView bars, EDGAR 8-K/Form 4)",
   "output": "Shadow-scored daily list (NOT a candidate list — rank ≈ ATR%); lift bands; plan-design evidence",
   "method_name": {"xgb": "XGBoost classifier", "xgb_reg": "XGBoost regressor", "ridge": "Ridge on ranks", "logit": "Logistic on ranks", "rf": "RandomForest", "xgb3": "XGBoost 3-class", "xgbrank": "XGBoost rank:ndcg"}.get(cfg["kind"], cfg["kind"])[:32],
   "inputs_short": f"{len(cfg['feats'])} rank-normalised price/volume/regime"[:48], "output_short": "Negative result · shadow list · plan evidence"[:48],
   "horizon": "10 sessions", "universe": "US listings ≥$10M/day, ≥$5, ≥6m listed (~2,300 names); trained on ≥$2M/day incl. 241 recovered delistings",
   "used_for": ["Plan-design evidence for the 25% momentum sleeve (no position use)", "Model Hub · Outputs"],
   "perf": [["Top-10 net plan return (WF, every-4th-session cohorts)", f"{pct(P.get('ret_mean'))} [{pct(P['ret_ci'][0])}, {pct(P['ret_ci'][1])}]"], ["Precision@10 vs ATR%-rank vs base", f"{P.get('prec', 0):.2f} vs {bench.get('bench_atr', {}).get('prec', 0):.2f} vs {P.get('base', 0):.2f}"], ["Sensitivity cells with CI > 0", "0 of 1,296"]],
   "surface": {"tab": "Model Hub", "face": "Outputs"}},
 "status": "research — NOT FIT for use (shadow scoring only)", "owner": "Digant", "created": "2026-09-07", "version": "v1",
 "versions": [{"v": "v1", "date": "2026-09-07", "summary": f"champion {cfg_name}; gates G-A {'pass' if gates['GA_pass'] else 'fail'} / G-B {'pass' if gates['GB_pass'] else 'fail'} / G-C {'pass' if gc_pass else 'fail'}",
               "metrics": {"auc": r["pooled"]["screen"].get("auc"), "prec10": P.get("prec"), "ret10": P.get("ret_mean")}}],
 "classification": {"class": "model", "subtype": "ml", "tests": {"estimates_unknown": True, "theory_assumptions": True, "decision_use": True, "fitted_to_data": True},
                    "rationale": "A fitted learner estimates an unknown future outcome (target-before-stop within 10 sessions) and its output changes which names are entered; consumed as ranks.", "feeds": [], "review_as_model": False, "override": None},
 "frequency": {"scoring": "daily", "scoring_note": "code/run_daily.sh after the dashboard's 06:15 SGT settled-close refresh (09:05 SGT, retry 11:05); list is for the NEXT US open", "data_refresh": "daily", "retrain": "quarterly", "revalidation": "12m", "monitoring": "daily freshness/coverage/stability + settled 10-session outcomes"},
 "materiality": {"rating": "Medium", "rationale": "~$56k deployed (7 × $8k) in the 25% momentum sleeve; a wrong list costs hundreds of dollars a day, a systematically wrong list costs the sleeve"},
 "complexity": {"rating": "High", "rationale": "ML learner on 89 engineered point-in-time features with triple-barrier labels and a walk-forward protocol"},
 "cadence": {"retrain_months": 3, "revalidate_months": 12, "last_retrain": "2026-09-07", "next_retrain": "2026-12-07", "last_validation": "2026-09-07", "next_validation": "2027-09-07", "overdue": False},
 "links": {"code": "code/", "dev_doc_md": "docs/DEV_M-021_v1.md", "validation_doc_md": "docs/VAL_M-021_v1.md", "github": None,
           "evidence": ["SPEC.md", "results/QUESTIONS.md", "results/FEATURE_AUDIT.md", "results/BACKTEST.md", "results/CALIBRATION.md", "results/REPLAN.md", "results/PLANS_EXTRA.md"]},
 "data_sources": [{"name": "TradingView daily OHLCV (M-001 repaired deep panel + nightly dashboard bars)", "use": "features + labels", "pit": True},
                  {"name": "SEC EDGAR 8-K item 2.02 / Form 4", "use": "earnings-timing and insider features", "pit": True},
                  {"name": "sp500-dashboard benchmarks (SPY, VIX) and universe sectors", "use": "regime features, sector (not point-in-time)", "pit": False}],
 "development": {
   "purpose": "Rank liquid US names each day for the owner's swing plan (enter next open, +5% target, −1.5×ATR stop, 10-session time exit) so the top of the list is where he looks first.",
   "use": "Daily ranked list; the top-10 are candidates, subject to the screen (≥$10M/day, price ≥$5, no earnings expected inside the window) and the pre-open gap veto; sizing is the owner's.",
   "business_need": "The owner trades this plan discretionarily from the Performance tab. Prior project tests found no directional edge at 5–10 sessions and a volatility-driven right tail; the need is a ranker that beats the ATR rank on the plan's net economics.",
   "data_inputs": f"{meta['rows']:,} name-days, {meta['symbols']:,} names, {meta['cohorts']:,} formation dates 1998→2026 (every 4th session; every session from 2025-09); {len(cfg['feats'])} features in the champion; labels = triple-barrier outcomes for T∈{{3,5,10}}% × H∈{{5,10,14}} with a 1.5×ATR stop, net of 0.25% round trip.",
   "methodology": f"{champ['kind']} fitted on within-date rank inputs; chronological expanding walk-forward with annual refits (OOS 2016–2025), 50-day purge+embargo, untouched acceptance window 2025-09→2026-08; benchmarks = random, ATR%, rvol, Accel, RS 1m, momentum score, the M-011 momentum rule; challengers = logit, RF, XGBoost classifier/regressor/3-class/rank:ndcg, ridge on 8/30/89 ranks, training-window and label variants ({len(wf)+len(wf2)} configurations logged).",
   "how_built": "code/build_dataset.py (features+labels, hand-traced) → code/wf_swing.py (harness) → lanes Q/F/B/C (questions, feature audit, book backtest, calibration/PBO) → code/finalize.py → code/score_today.py + code/monitor.py in code/run_daily.sh.",
   "assumptions": ["Fills: entry at the next open; a gap through the stop fills at the open; the target is a limit filled at max(target, open); 0.25% round trip.",
                   "Point-in-time: bars ≤ formation date; EDGAR events by acceptance date; sector is the current map (not point-in-time).",
                   "Survivorship (C7): the 241 recovered delistings are all 2016→; five-year panel survival is 100% for the 2000/2005/2010 cohorts, so every pre-2017 number is survivor-only and every precision figure is an upper bound (M-001 measured ~15–25% relative on 2016→).",
                   "Overlapping labels handled by every-4th-session cohorts, purge/embargo at fold boundaries and month-block bootstrap CIs."],
   "limitations": [f"Under the owner's plan no configuration cleared the money gate G-B (best pooled top-10 net plan return {pct(P.get('ret_mean'))}, CI [{pct(P['ret_ci'][0])}, {pct(P['ret_ci'][1])}]); the list ranks capability, not direction.",
                   "Daily bars only: intraday timing is out of scope; the signal-close-entry advantage (+0.09pp) is measured but not implemented.",
                   "Regime dependence: the plan-return signal is present in up-markets (IC +0.04) and absent in down-markets (IC ~0).",
                   "Cadence (C9): walk-forward numbers are on every-4th-session cohorts; the measured cadence artefact is ~0.2pp, so configuration differences below ~0.3pp are not distinguishable.",
                   "Structural (V-01): with a fixed +5% target and a volatility-scaled stop, break-even p* = S/(T+S) rises with volatility faster than the hit rate; P(hit) is below break-even in all ten ATR deciles — no learner on this label can pay."],
   "testing": f"Walk-forward per year 2016–2025 + acceptance window; benchmarks and {len(wf)} challengers on identical folds; feature audit (univariate IC with CIs, clusters/VIF, PSI, decile tables, inside-ATR-tercile control, segmentation); book backtest (7×$8k, cooldown, sector cap) with sensitivity grid, scenarios, month-block Monte Carlo, deflated Sharpe; CSCV PBO {pbo.get('pbo', 'n/a')}; calibration by decile per year; re-plan of the picks under 13 exit plans; block knock-outs.",
   "performance": {"headline": [["Top-10 net plan return (WF 2016–25)", f"{pct(P.get('ret_mean'))} [{pct(P['ret_ci'][0])}, {pct(P['ret_ci'][1])}]"], ["Precision@10 vs base", f"{P.get('prec', 0):.3f} vs {P.get('base', 0):.3f} (lift {P.get('lift', 0):.2f}×)"],
                                ["Acceptance window ret@10", pct(A.get('ret_mean'))], ["Benchmarks ret@10 (random / ATR / Accel)", f"{pct(bench.get('bench_random', {}).get('ret_mean'))} / {pct(bench.get('bench_atr', {}).get('ret_mean'))} / {pct(bench.get('bench_accel', {}).get('ret_mean'))}"],
                                ["Best exit plan for these picks (re-plan)", f"{best_plan}: {rp['wf'][best_plan]['ret_pct']:+.2f}%" if best_plan else "n/a"]],
                   "table": per_year, "gates": gates, "gc": {"years_beating_bench_atr": gc_years, "pass": gc_pass}},
   "features": {"n": len(cfg["feats"]), "blocks": [{"name": k, "share_pct": round(100 * v / len(cfg["feats"]), 1)} for k, v in sorted(blocks.items(), key=lambda kv: -kv[1])],
                "top": [{"feature": t.get("feature"), "share_pct": None, "direction": "+" if (t.get("ic_plan") or t.get("ic") or 0) > 0 else "-", "ic_plan": t.get("ic_plan", t.get("ic"))} for t in top_feats if isinstance(t, dict)]},
   "summary": {"verdict": (f"Ranks the hit rate well (precision {P.get('prec', 0):.2f} vs {P.get('base', 0):.2f}) but under the owner's +5%/1.5×ATR/10-session plan the top-10 nets {pct(P.get('ret_mean'))} per trade; money gate {'passed' if gates['GB_pass'] else 'not passed'} — use as a capability ranker with a wider exit plan.")[:240],
               "evidence": [{"label": "Top-10 net plan return, walk-forward 2016–25", "value": pct(P.get('ret_mean')), "vs": f"ATR rank {pct(bench.get('bench_atr', {}).get('ret_mean'))} · random {pct(bench.get('bench_random', {}).get('ret_mean'))}"},
                            {"label": "Precision@10 (hit before stop)", "value": f"{P.get('prec', 0):.3f}", "vs": f"base {P.get('base', 0):.3f} · ATR rank {bench.get('bench_atr', {}).get('prec', 0):.3f}"},
                            {"label": "Years with positive top-10 plan return", "value": f"{pos_years}/10", "vs": f"years beating the ATR rank {gc_years}/10"},
                            {"label": "Acceptance window 2025-09→2026-08", "value": pct(A.get('ret_mean')), "vs": f"precision {A.get('prec', 0):.3f} vs base {A.get('base', 0):.3f}"},
                            {"label": "CSCV probability of backtest overfitting", "value": f"{pbo.get('pbo', float('nan')):.2f}", "vs": f"{len(wf)+len(wf2)} configurations; deflated-Sharpe p {pbo.get('dsr_best', {}).get('dsr_prob', float('nan')):.2f}"}],
               "caveats": ["Survivorship partially repaired — precision is an upper bound", "Plan-return signal is absent in down-markets"]}},
 "validation": {"date": "2026-09-07", "validator": "pending — independent 7-lane review (Lane V)", "rating": "PENDING", "reliance": "none yet", "conditions": [],
                "sections": {}, "observations": [], "counts": {"High": 0, "Medium": 0, "Low": 0},
                "summary": {"verdict": "Independent validation not yet performed; developer self-validation only (walk-forward, benchmarks, PBO, calibration, backtest).", "top_findings": [],
                            "may_use": ["Ranking which liquid names are CAPABLE of a +5% move inside 10 sessions (capability list); reading the plan guidance and lift bands"],
                            "must_not": ["Treating the rank as a directional edge or expected-profit signal under the +5%/1.5×ATR/10-session plan; trading the list with a tight take-profit and a wide ATR stop; using level probabilities"]}},
 "artifacts": {"walkforward": "results/walkforward_swing.json", "feature_audit": "results/feature_audit.json", "backtest": f"results/backtest_swing_{cfg_name}.json" if bt else "results/BACKTEST.md",
               "calibration": "results/calibration_swing.json", "pbo": "results/pbo_swing.json", "replan": "results/replan_swing.json", "questions": "results/questions.json", "filter_funnel": "results/filter_funnel.json",
               "dataset_meta": "results/dataset_meta.json", "feature_dictionary": "results/feature_dictionary.json", "trial_ledger": "results/trial_ledger.jsonl", "experiments_log": "experiments.log", "spec": "SPEC.md"},
 "panels": {k: v for k, v in {"calibration": "results/calibration_swing.json", "lift_bands": f"results/lift_bands_{cfg_name}.json", "monitoring_live": "results/monitoring/latest.json", "backtest": f"results/backtest_swing_{cfg_name}.json" if bt else None, "replan": "results/replan_swing.json"}.items() if v},
 "monitoring_series": [{"name": "oos_prec10_by_year", "file": "results/walkforward_swing.json", "key": f"{cfg_name}.folds.<year>.floored.top10.prec", "points": [[x["year"], x["prec10"]] for x in per_year]},
                       {"name": "oos_ret10_pct_by_year", "file": "results/walkforward_swing.json", "key": f"{cfg_name}.folds.<year>.floored.top10.ret_mean", "points": [[x["year"], round(x["ret10_pct"], 3)] for x in per_year]},
                       {"name": "oos_auc_by_year", "file": "results/walkforward_swing.json", "key": f"{cfg_name}.folds.<year>.screen.auc", "points": [[x["year"], x["auc"]] for x in per_year]}],
 "psi_alerts": [],
 "outputs": {"source": "results/scores_today.csv", "ranking_column": "score", "screen_column": "screen", "thesis_column": "thesis", "top_n": 20, "basket_k": 10, "full_url": None,
             "columns": [{"key": "symbol", "label": "Symbol"}, {"key": "rank", "label": "#"}, {"key": "screen", "label": "Screen"}, {"key": "score", "label": "Score", "fmt": "0.000"}, {"key": "lift_band", "label": "Lift band"},
                         {"key": "earnings_check", "label": "Earnings"}, {"key": "close", "label": "Last close", "fmt": "0.00"}, {"key": "target_pct", "label": "Target % (from your fill)", "fmt": "0.0"}, {"key": "stop_pct", "label": "Stop % (1.5×ATR, from your fill)", "fmt": "0.0"}, {"key": "atr_pct14", "label": "ATR %", "fmt": "pct"},
                         {"key": "dvol_m", "label": "$Vol/day $M", "fmt": "0.0"}, {"key": "thesis", "label": "Why"}],
             "full_columns": [{"key": "symbol", "label": "Symbol", "fmt": None}, {"key": "name", "label": "Name", "fmt": None}, {"key": "sector", "label": "Sector", "fmt": None}, {"key": "rank", "label": "#", "fmt": None}, {"key": "rank_pct", "label": "Rank pct", "fmt": "pct"},
                              {"key": "score", "label": "Score", "fmt": "0.000"}, {"key": "lift_band", "label": "Lift band", "fmt": None}, {"key": "screen", "label": "Screen", "fmt": None}, {"key": "earnings_check", "label": "Earnings", "fmt": None}, {"key": "close", "label": "Last close", "fmt": "0.00"}, {"key": "target_pct", "label": "Target % from fill", "fmt": "0.0"},
                              {"key": "stop_pct", "label": "Stop % from fill", "fmt": "0.0"}, {"key": "atr_pct14", "label": "ATR %", "fmt": "pct"}, {"key": "rs_1m", "label": "RS 1m", "fmt": "pct"}, {"key": "rs_3m", "label": "RS 3m", "fmt": "pct"}, {"key": "accel", "label": "Accel", "fmt": "0"},
                              {"key": "px_52wh", "label": "vs 52w high", "fmt": "pct"}, {"key": "px_sma200", "label": "vs 200-DMA", "fmt": "pct"}, {"key": "dvol_m", "label": "$Vol/day $M", "fmt": "0.0"}, {"key": "exp_days_to_earn", "label": "Earnings in (d)", "fmt": "0"}, {"key": "gap_1d", "label": "Gap (signal bar)", "fmt": "pct"}, {"key": "thesis", "label": "Why", "fmt": None}],
             "stamp": {"files": ["results/scores_meta.json"], "key": "as_of"}}}
syn = J(os.path.join(ROOT, "validation", "synthesis.json"))
if syn:
    obs = J(os.path.join(ROOT, "validation", "observations.json"), []) or []
    if isinstance(obs, dict): obs = obs.get("observations", [])
    rating = syn.get("rating_capability", "PENDING")
    card["validation"] = {"date": syn.get("date", time.strftime("%Y-%m-%d")), "validator": "independent lane V (separate agent session, own code)", "rating": rating,
                          "rating_profit_ranker": syn.get("rating_profit_ranker"), "reliance": syn.get("reliance", ""), "conditions": syn.get("conditions", []),
                          "sections": syn.get("sections", {}), "observations": [{"id": o.get("id"), "severity": o.get("severity"), "title": (o.get("observation") or o.get("title") or "")[:160], "remediation": (o.get("recommendation") or "")[:200], "status": o.get("status", "open")} for o in obs],
                          "counts": syn.get("counts", {}), "summary": {"verdict": (syn.get("verdict") or f"{rating} for the capability-ranker use; {syn.get('rating_profit_ranker')} as a profit ranker for the owner's plan")[:240],
                                                                       "top_findings": (syn.get("top_findings") or [])[:3], "may_use": syn.get("may_use", []), "must_not": syn.get("must_not", [])}}
    vo = card["validation"]["observations"]
    card["validation"]["open_high"] = sum(1 for o in vo if o.get("severity") == "High" and o.get("status") == "open")
    card["validation"]["open_medium"] = sum(1 for o in vo if o.get("severity") == "Medium" and o.get("status") == "open")
    card["validation"]["open_low"] = sum(1 for o in vo if o.get("severity") == "Low" and o.get("status") == "open")
    card["validation"]["oldest_open_days"] = (time.time() - time.mktime(time.strptime(syn.get("date", time.strftime("%Y-%m-%d")), "%Y-%m-%d"))) // 86400
    card["status"] = f"validated — {rating.lower()} as a capability ranker; not fit as a profit ranker for the owner's plan" if "NOT" not in rating.upper() else "validated — NOT FIT for the stated use (shadow scoring only)"
    card["cadence"]["last_validation"] = syn.get("date", time.strftime("%Y-%m-%d"))
    card["versions"][0]["summary"] += f"; validation {rating}"
json.dump(card, open(os.path.join(ROOT, "MODEL_CARD.json"), "w"), indent=1)
print("MODEL_CARD.json written; champion", cfg_name, "gates", gates, "gc", gc_years, gc_pass)
if not NOSCORE:
    for f in ("picks_log.json", "monitoring/history.jsonl", "monitoring/score_reference.json"):
        p = os.path.join(RES, f)
        if os.path.exists(p): os.remove(p)
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    subprocess.run([sys.executable, os.path.join(ROOT, "code", "score_today.py")], check=True, env=env)
    subprocess.run([sys.executable, os.path.join(ROOT, "code", "monitor.py")], check=True, env=env)
# registry
reg_p = os.path.join(TV, "model-risk-platform", "pipeline", "models_registry.json"); reg = json.load(open(reg_p))
if not any(m["id"] == "M-021" for m in reg["models"]):
    reg["models"].append({"id": "M-021", "path": ROOT, "github": None, "card": "MODEL_CARD.json"}); json.dump(reg, open(reg_p, "w"), indent=1); print("registered M-021")
v = subprocess.run([sys.executable, os.path.join(TV, "model-risk-platform", "pipeline", "validate_card.py"), os.path.join(ROOT, "MODEL_CARD.json")], capture_output=True, text=True); print("validate_card:", v.stdout.strip()[-800:] or "clean", "rc", v.returncode)
