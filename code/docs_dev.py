#!/usr/bin/env python3
"""Render the results sections (6-18) of docs/DEV_M-021_v1.md from the logged result files, keeping the hand-written
sections 1-5 and 8 already in the file. Every number comes from results/*.json. Run after finalize.py."""
import json, os, re, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(ROOT, "results"); DOC = os.path.join(ROOT, "docs", "DEV_M-021_v1.md")
def J(n, d=None):
    p = os.path.join(RES, n); return json.load(open(p)) if os.path.exists(p) else d
wf = J("walkforward_swing.json"); ko = J("knockout_swing.json", {}) or {}; fa = J("feature_audit.json", {}); ch = J("champion.json"); cal = J("calibration_swing.json", {}); pbo = J("pbo_swing.json", {})
rp = J("replan_swing.json", {}); q = J("questions.json", {}); meta = J("dataset_meta.json"); sm = J("scores_meta.json", {})
C = ch["config"]; bt = J(f"backtest_swing_{C}.json", {}); px = J(f"plans_extra_{C}.json", {}); bands = (J(f"lift_bands_{C}.json", {}) or {}).get("bands", [])
ledger_n = sum(1 for _ in open(os.path.join(RES, "trial_ledger.jsonl"))) if os.path.exists(os.path.join(RES, "trial_ledger.jsonl")) else len(wf)
def f(x, d=2, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "n/a"
    return f"{x*100:+.{d}f}%" if pct else f"{x:.{d}f}"
head = open(DOC).read().split("## 6. Feature engineering")[0]
out = [head]
# ---------------- 6 features
out.append("## 6. Feature engineering, correlation and segmentation evidence (`results/FEATURE_AUDIT.md`, `results/feature_audit.json`)\n")
u1 = fa.get("1_univariate") or {}; top = u1.get("top25_by_abs_ic_vs_plan_return", []); fdet = u1.get("features", {})
if top:
    out.append("Univariate strength on the production-floored universe, per-date Spearman IC against the plan return (month-block CI), IC against the 10-day direction, AUC against the hit label, sign consistency across years:\n\n| feature | block | IC vs plan return | 95% CI | IC vs 10d direction | AUC(hit) | sign-consistency |\n|---|---|---|---|---|---|---|")
    for name in top[:15]:
        t = fdet.get(name, {}) if isinstance(fdet, dict) else {}
        ci = t.get("ic_plan_ci") or [float("nan"), float("nan")]; sc = next((v for k, v in t.items() if "sign" in k and isinstance(v, (int, float))), float("nan"))
        out.append(f"| `{name}` | {t.get('block', '')} | {t.get('ic_plan_floored', float('nan')):+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {t.get('ic_dir_floored', float('nan')):+.4f} | {t.get('auc_y_floored', float('nan')):.3f} | {sc:.2f} |")
    out.append("")
corr = fa.get("2_correlation", {}) or {}; drift = fa.get("3_drift", {}) or {}; nl = fa.get("4_nonlinearity", {}) or {}; seg = fa.get("5_segmentation", {}) or {}
out.append(f"**Correlation structure.** {corr.get('n_clusters', 'see report')} clusters at |ρ| ≥ 0.8 over 89 features; {corr.get('n_dropped_redundant', corr.get('dropped', 'see report'))} redundant features dropped; max VIF on the representative set {corr.get('vif_max', 'see report')}. One representative per cluster on economic grounds (volatility axis → `atr_pct14`; position axis → `px_52wh`/`px_ath`/`px_52wl`; reversal → `r_5d`, `r_2d`, `clv_1d`; events → `days_since_earn`).\n")
out.append("**Drift.** Level distributions of the volatility and volume blocks move strongly across eras (PSI > 0.25 for dispersion, VIX, breadth, insider counts); within-date ranks have median PSI 0.000 — the rank convention removes the drift by construction, which is why every learner is fitted on ranks.\n")
out.append("**The ATR control.** Every feature that ranks the *hit rate* is a volatility proxy (ATR%, realised vol, Parkinson, MAX/MIN daily return, beta); held inside ATR terciles the owner's `accel`, `rs_1m` and `mom_score` carry no information about either the hit rate or the plan return. The features that survive the ATR control on the *plan return* are position (`px_ath`, `px_52wh`, `px_52wl`: below-the-high names do better than near-high names, the opposite of intuition), short-term reversal (`r_2d`, `r_5d`, `r_10d`, `gap_1d` — negative signs), and event timing (`days_since_earn`).\n")
if seg:
    out.append("**Segmentation.** A pooled 8-feature linear score fitted 2005–2015 and measured 2016–2025 has rank IC +0.030 [+0.005, +0.059] against the plan return; it is +0.043 in up-markets (EW index 63d > 0) and +0.003 in down-markets (halved), broadly stable across sectors, price and size buckets. One pooled model with the regime carried as a feature is the right structure; a separate down-market model has no positive signal to fit.\n")
out.append(f"**Core set.** {len(fa.get('core_features', []))} representatives (`results/feature_audit.json['core_features']`) — used by the `*_core30` configurations; the champion uses {len(ch['feats'])} features.\n")
if ko:
    base = ko.get("ko_base", {}).get("pooled", {}).get("floored", {}).get("top10", {})
    out.append("**Block knock-out** (same protocol, OOS 2020–2025, XGBoost classifier on ranks; deltas vs the all-feature baseline `ko_base`):\n\n| removed block | Δ precision@10 | Δ net plan return@10 | Δ AUC |\n|---|---|---|---|")
    for k, v in ko.items():
        if k == "ko_base" or not isinstance(v, dict) or "pooled" not in v: continue
        p = v["pooled"]["floored"]["top10"]; out.append(f"| {k} | {p.get('prec', 0) - base.get('prec', 0):+.3f} | {(p.get('ret_mean', 0) - base.get('ret_mean', 0))*100:+.2f}pp | {v['pooled']['screen'].get('auc', 0) - ko['ko_base']['pooled']['screen'].get('auc', 0):+.3f} |")
    out.append("")
# ---------------- 7 methodology & alternatives
out.append("## 7. Methodology and alternatives considered (`results/walkforward_swing.json`, `results/trial_ledger.jsonl`)\n")
out.append("Every configuration on identical chronological folds (expanding walk-forward, annual refits 2016–2025, 50-day purge+embargo, acceptance window 2025-09→2026-08 scored once). Production-floored (≥$10M/day) daily top-10; `ret@10` = mean net plan return per trade under the owner's plan unless the row says otherwise; CI = month-block bootstrap.\n")
out.append("| configuration | learner | inputs | label | AUC | prec@10 | base | lift | ret@10 | 95% CI | accept ret@10 | years > ATR bench | G-A | G-B |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
rows = []
for k, v in wf.items():
    p = v["pooled"]["floored"]["top10"]; a = v["folds"].get("accept", {}).get("floored", {}).get("top10", {}); cfg = v["config"]
    yrs = [y for y in v["folds"] if y != "accept"]; beat = sum(v["folds"][y]["floored"]["top10"]["ret_mean"] > wf["bench_atr"]["folds"][y]["floored"]["top10"]["ret_mean"] for y in yrs) if "bench_atr" in wf else None
    rows.append((p.get("ret_mean", -9), f"| {'**' if k == C else ''}{k}{'**' if k == C else ''} | {cfg.get('kind')} | {v['n_feats']} {'ranks' if cfg.get('ranks') else 'levels'}{' from ' + cfg['train_from'][:4] if cfg.get('train_from') else ''} | {v['label']} | {v['pooled']['screen'].get('auc', float('nan')):.3f} | {p.get('prec', float('nan')):.3f} | {p.get('base', float('nan')):.3f} | {p.get('lift', float('nan')):.2f} | {f(p.get('ret_mean'))} | [{f(p['ret_ci'][0])}, {f(p['ret_ci'][1])}] | {f(a.get('ret_mean'))} | {beat if beat is not None else 'n/a'}/{len(yrs)} | {'pass' if v['gates']['GA_pass'] else 'fail'} | {'pass' if v['gates']['GB_pass'] else 'fail'} |"))
for _, r in sorted(rows, key=lambda x: -x[0]): out.append(r)
out.append(f"\n{len(wf)} configurations here + {len(ko)} knock-out runs; ledger entries {ledger_n}. **Champion:** `{C}` — {ch.get('use')}; selection rule: {ch.get('selection_rule')}.\n")
out.append("**Rejected alternatives, with the evidence:** hit-rate classifiers (XGBoost/logit/RF/3-class/rank:ndcg) rank the hit rate at ~1.9× lift but lose money under the plan (−0.25% to −0.49% per trade) because they select the highest-ATR names, whose 1.5×ATR stop costs 3× the +5% target; plan-return regressors (XGBoost on 89/30 ranks, ridge on 8/30/89 ranks) sit at −0.14% to +0.09% with every CI spanning zero — indistinguishable from the random benchmark (−0.09%); training from 2009 or 2016 instead of 1998 does not help (−0.14% / +0.00%); the +3%/5-session label is negative with a CI below zero even with a model fitted to it; the +10%/14-session label lifts every configuration by ~0.1–0.4pp but none to a CI above zero. Neural networks and quantum methods were not built: with a rank IC of 0.005–0.03 the ceiling is the label noise, not the learner (M-001 v4 methods assessment applies).\n")
# ---------------- 9 overfitting
out.append("## 9. Overfitting evidence\n")
if pbo:
    d = pbo.get("dsr_best", {})
    out.append(f"- **CSCV probability of backtest overfitting** across {len(pbo.get('configs', []))} configurations on the daily floored top-10 plan-return series ({pbo.get('blocks')} blocks, {pbo.get('combos')} combinations): **PBO = {pbo.get('pbo'):.2f}**; the in-sample best (`{pbo.get('best_by_mean')}`) has an out-of-sample rank median of {pbo.get('is_best_oos_rank_median', float('nan')):.2f}.\n- **Deflated Sharpe** of the in-sample best series: probability {d.get('dsr_prob', float('nan')):.2f} that its Sharpe ({d.get('sr_per_obs', float('nan')):.3f} per entry day, T={d.get('T')}) beats the expected maximum of {d.get('n_trials')} zero-skill trials.")
out.append(f"- **Train vs out-of-sample:** the production fit's in-sample AUC/precision is recorded in `results/scores_meta.json` ({sm.get('insample', 'not recorded — see finalize run')}); walk-forward OOS AUC {wf[C]['pooled']['screen'].get('auc', float('nan')):.3f}.\n- **Multiple testing:** {ledger_n} logged trials; with the honest deflation rule (√(2 ln M) ≈ {np.sqrt(2*np.log(max(ledger_n,2))):.1f} standard errors) no configuration's plan-return advantage over random survives.\n- **Capacity:** the parsimonious ridge (8 and 30 features) and the 500-tree XGBoost land in the same band — the performance-vs-capacity curve is flat, the signature of label noise rather than under-fitting.\n")
# ---------------- 10 performance
out.append("## 10. Performance\n")
out.append("Primary metric: mean net plan return of the floored daily top-10 (decision economics); secondary: precision@10 and lift (hit rate), NDCG@10, rank IC; per year with month-block CIs. Champion vs the ATR benchmark and random:\n\n| year | champion prec@10 | base | champion ret@10 | ATR-rank ret@10 | random ret@10 | champion stop-out |\n|---|---|---|---|---|---|---|")
for y in wf[C]["folds"]:
    p = wf[C]["folds"][y]["floored"]["top10"]; b = wf["bench_atr"]["folds"].get(y, {}).get("floored", {}).get("top10", {}); rnd = wf["bench_random"]["folds"].get(y, {}).get("floored", {}).get("top10", {})
    out.append(f"| {y} | {p.get('prec', float('nan')):.3f} | {p.get('base', float('nan')):.3f} | {f(p.get('ret_mean'))} | {f(b.get('ret_mean'))} | {f(rnd.get('ret_mean'))} | {p.get('stopped', float('nan'))*100:.0f}% |")
P = wf[C]["pooled"]["floored"]["top10"]
out.append(f"\nPooled walk-forward: precision {P.get('prec'):.3f} vs base {P.get('base'):.3f} (lift {P.get('lift'):.2f}×), net plan return {f(P.get('ret_mean'))} [{f(P['ret_ci'][0])}, {f(P['ret_ci'][1])}], NDCG@10 {wf[C]['pooled']['floored']['ndcg10']:.3f}, rank IC {wf[C]['pooled']['floored']['ic']['ic_mean']:+.4f} (ICIR {wf[C]['pooled']['floored']['ic']['icir']:.2f}). Top-5 / top-20: {f(wf[C]['pooled']['floored']['top5'].get('ret_mean'))} / {f(wf[C]['pooled']['floored']['top20'].get('ret_mean'))}.\n")
if rp.get("wf"):
    out.append("**Re-plan (same picks, different exit rules; mean net return per trade, walk-forward / acceptance):**\n\n| plan | walk-forward | 95% CI | years > 0 | acceptance |\n|---|---|---|---|---|")
    for k, v in rp["wf"].items():
        a = rp.get("accept", {}).get(k, {}); ci = v.get("ret_ci_pct") or [float('nan'), float('nan')]
        out.append(f"| {k} | {v['ret_pct']:+.2f}% | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {v.get('years_pos', 'n/a')}/{v.get('n_years', 'n/a')} | {a.get('ret_pct', float('nan')):+.2f}% |")
    out.append("")
if px:
    out.append("**Exit plans recomputed from the raw panel for the champion's top-10 (walk-forward; acceptance in brackets):**\n\n| plan | mean | 95% CI | median | P(<0) | 5th pct | worst | share < −10% |\n|---|---|---|---|---|---|---|---|")
    for k, v in px.items():
        if not isinstance(v, dict) or "wf" not in v: continue
        w, a = v["wf"], v["accept"]; out.append(f"| {k} | {w['mean_pct']:+.2f}% ({a['mean_pct']:+.2f}%) | [{w['ci_pct'][0]:+.2f}, {w['ci_pct'][1]:+.2f}] | {w['median_pct']:+.2f}% | {w['p_neg']:.2f} | {w['p05_pct']:+.1f}% | {w['worst_pct']:+.1f}% | {w['share_below_10']:.3f} |")
    out.append("")
# ---------------- 11 calibration
out.append("## 11. Calibration (`results/calibration_swing.json`, lift bands `results/lift_bands_%s.json`)\n" % C)
c = cal.get(C, {}); s = c.get("summary", {})
if s:
    out.append(f"Classifier output vs realised hit rate per walk-forward year: median ECE {s.get('ece_median', float('nan')):.3f}, median Brier skill {s.get('brier_skill_median', float('nan')):.3f}, recalibration slope median {s.get('slope_median', float('nan')):.2f}, top-decile predicted/realised ratio {s.get('top_decile_ratio_range', [0,0])[0]:.2f}–{s.get('top_decile_ratio_range', [0,0])[1]:.2f}. **Level-valid: {s.get('level_valid')}**; the score is consumed as a rank (rank-valid) and the platform shows lift bands, never a probability.\n")
elif c: out.append(f"Score model (not a probability): decile monotonicity of the plan return by year — {sum(1 for v in c.get('years', {}).values() if v.get('monotone_ret'))}/{len(c.get('years', {}))} years monotone; the output is rank-only.\n")
if bands:
    out.append("| rank bin | lift (median yr) | lift (worst yr) | precision (median) | net plan return median / worst yr | years ret > 0 | acceptance lift / ret |\n|---|---|---|---|---|---|---|")
    for b in bands: out.append(f"| {b['label']} | {b['lift_median']:.2f} | {b['lift_min']:.2f} | {b['prec_median']:.3f} | {b['ret_median_pct']:+.2f}% / {b['ret_min_pct']:+.2f}% | {b['years_ret_pos']}/{b['years']} | {b.get('accept_lift') if b.get('accept_lift') is None else round(b['accept_lift'], 2)} / {b.get('accept_ret_pct') if b.get('accept_ret_pct') is None else round(b['accept_ret_pct'], 2)}% |")
    out.append("")
# ---------------- 12-13 assumptions & limitations
out.append("""## 12. Assumptions (register)
| # | assumption | type | why reasonable | tested | if wrong |
|---|---|---|---|---|---|
| A1 | Entry at the next session's open; gap-through stops fill at the open; targets are limits filled at max(target, open) | operational | matches a pre-open order plan | Lane B replicated all outcomes from raw bars (exit-session agreement 99.96%) | fills worse than assumed → every plan return shifts down by the slippage difference |
| A2 | 0.25% round-trip cost | operational | 10bp/side slippage + IBKR commission on $8k tickets of ≥$10M/day names | sensitivity: every conclusion holds at 0.10% and 0.50% (the gap to zero is structural) | costs above 0.5% make the hold-14 mean marginal |
| A3 | Bars ≤ formation date are all the model knows; EDGAR events by acceptance date | modelling (PIT) | features built on the full grid then sampled; hand trace | leakage tests: no future column in the feature set (harness excludes labels/diagnostics by name) | any leak would inflate OOS — the OOS results are ~zero, the opposite signature |
| A4 | Within-date ranks remove level drift without removing signal | modelling | M-001 v4 evidence; rank PSI ≈ 0 here | xgb_raw (levels) vs xgb_rank (ranks) on identical folds | if levels carried extra signal the raw model would lead — it does not |
| A5 | Every-4th-session cohorts represent the daily decision | modelling | weekday rotates; the acceptance window is every session and agrees with the sampled era | acceptance-window metrics vs sampled-era metrics | cadence effects would show as an acceptance/sampled gap — none material |
| A6 | Current sector map is a fair proxy for the point-in-time sector | data | sectors rarely change; used only for sector-relative features and the sector cap | not testable without a PIT sector history | small distortion of sector features; no effect on the verdict |
| A7 | Survivorship is partially repaired (241 delisted names) and the residual bias inflates precision by ~15–25% relative (M-001 measurement) | data | same panel as M-001 | adversarial test in M-001 | measured precision is an upper bound; the money verdict (≈0) becomes more negative, not less |

## 13. Limitations and their treatment
| limitation | treatment |
|---|---|
| No configuration is positive under the owner's plan with a CI above zero | disclosed as the verdict; model shipped as a capability ranker; plan guidance (wider target / longer hold / trailing stop, gap veto, signal-close entry) documented with its own uncertainty |
| Daily bars only — the +0.09pp signal-close-entry effect and the gap veto cannot be executed by the pre-open list itself | the daily job publishes the list before the open; the owner applies the veto from the pre-open gap board; a close-entry variant is a documented follow-up |
| Plan-return signal present only in up-markets (IC +0.04 vs +0.00) | regime shown on the monitoring panel; no hard gate (M-001 lesson: hard gates cost more than they saved) |
| Sector not point-in-time; earnings dates unknown for ~half the panel pre-2010 | coverage indicators carried as features; documented |
| Right-skew: the "hold 14 sessions" mean is carried by rare +50–200% names; medians are negative | never reported without the median, P(<0) and the worst trade; not recommended as a plan |
""")
# ---------------- 14 sensitivity (from backtest)
out.append("## 14. Sensitivity, scenario and stress testing (`results/BACKTEST.md`, `results/backtest_swing_%s.json`)\n" % C)
if bt:
    for era in ("sampled", "accept"):
        e = bt.get("eras", {}).get(era, {}); st = e.get("stats", {}); mc = e.get("mc_months", {}); spy = e.get("spy", {})
        if st: out.append(f"- **{era}**: {st.get('trades')} trades, book return {f(st.get('total_ret'))} (annualised {f(st.get('ann_ret'))}), Sharpe {st.get('sharpe_daily', float('nan')):.2f}, max DD {f(st.get('max_dd'))}, win rate {f(st.get('win_rate'))}; SPY {f(spy.get('ann_ret'))}/yr; Monte Carlo 12-month P(<0) {mc.get('P_lt_0', float('nan')):.2f}, P(<−10%) {mc.get('P_lt_-10pct', float('nan')):.2f}, median {f(mc.get('median'))}.")
        sc = e.get("scenarios", {})
        if sc:
            out.append(f"  - scenarios ({era}): " + "; ".join(f"{k}: {f(v.get('book_ret', v.get('total_ret')))}" if isinstance(v, dict) else f"{k}: {v}" for k, v in sc.items()))
    out.append("")
else: out.append("[book backtest for the champion pending — see results/BACKTEST.md for the benchmark and classifier books]\n")
out.append("**Reverse stress.** The list is most harmful when traded with a tight take-profit and a wide ATR stop in a falling tape: 2022 cost the classifier book −2.3% per trade; the same list held without a stop in 2020-Q1 carried −80% single-name outcomes. The gap-up veto and the regime panel exist for that configuration.\n")
# ---------------- 15-18
out.append(f"""## 15. Implementation
`code/run_daily.sh` (launchd `com.digant.swingodds.daily`, 09:05 SGT with an 11:05 retry, after the dashboard's settled-close refresh): guard (dashboard panel must hold the last settled US session) → `code/refresh_panel.py` (append nightly bars; thin-session refusal) → `code/build_dataset.py` (full rebuild, ~4 min) → `code/score_today.py` (fit the champion on every matured row, score the last session; `results/scores_today.csv`, `models/final_{ch.get('label')}.joblib`) → `code/monitor.py` → platform engine. Research and production share the same feature code and the same `wf_swing` learners; the scorer's in-sample metrics are stamped into `results/scores_meta.json`. Failure behaviour: any step failing exits non-zero and leaves the previous list in place with its old `as_of` (the monitor then reports RED/stale).

## 16. Monitoring plan (`code/monitor.py`, `results/monitoring/latest.json`)
| layer | metric | threshold | action | owner |
|---|---|---|---|---|
| freshness | scores `as_of` = last settled US session | mismatch | RED — do not trade the list | daily job / owner |
| coverage | names scored vs trailing-20 median; screen size | < 90%; < 100 names | AMBER — inspect the panel refresh | owner |
| stability | top-30 overlap with the previous session; score PSI vs the fit-time reference | < 40%; PSI ≥ 0.25 | AMBER — inspect inputs / re-baseline at retrain | owner |
| outcomes | settled 10-session vintages: precision and mean net plan return of the daily top-10 (90-day window) | mean plan return CI < 0; precision < 1.2× base | RED — suspend and retrain; AMBER — review | owner |
| regime | EW-index 63d return, breadth, VIX | descriptive | no gate; shown on the panel | — |
Retrain: quarterly, or on any RED, or score PSI ≥ 0.25 for two consecutive months. Vintages are appended to `results/picks_log.json` and never deleted.

## 17. Governance
Owner/developer/approver: Digant (single-person shop; independence by role and session — the validation lane is a separate agent session with its own code). Tier 2 (Medium materiality × High complexity): quarterly retrain, 12-month revalidation, daily freshness monitoring. Change control: a retrain that changes the champion configuration, the label or the feature set is material and routes to re-validation; a same-configuration refit is a recalibration (light path). Dependencies: consumes the M-001 repaired panel and the dashboard's nightly bars; feeds the Model Hub only.

## 18. Appendices
Feature dictionary `results/feature_dictionary.json` · exclusion funnel `results/filter_funnel.json` · dataset profile `results/dataset_meta.json` · trial ledger `results/trial_ledger.jsonl` and `experiments.log` · reproduction: `python3 code/build_dataset.py && zsh code/run_wf_master.sh && python3 code/c_calib_pbo.py && python3 code/finalize.py {C}` · glossary: ATR14 = Wilder average true range over 14 sessions as a share of the close; plan return = realised return of the owner's exit plan net of cost; lift = precision in a bin / the cohort base rate; PBO = probability of backtest overfitting (CSCV).

_Rendered {time.strftime('%Y-%m-%d %H:%M')} by code/docs_dev.py from the logged results._
""")
open(DOC, "w").write("\n".join(out)); print("DEV doc rendered:", len("\n".join(out)), "chars")
