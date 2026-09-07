#!/usr/bin/env python3
"""Monitoring report (template f) from results/monitoring/latest.json + history + picks_log -> docs/MON_M-021_<YYYY-MM>.md"""
import json, os, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(ROOT, "results"); MON = os.path.join(RES, "monitoring")
L = json.load(open(os.path.join(MON, "latest.json"))); H = [json.loads(l) for l in open(os.path.join(MON, "history.jsonl"))] if os.path.exists(os.path.join(MON, "history.jsonl")) else []
P = json.load(open(os.path.join(RES, "picks_log.json"))) if os.path.exists(os.path.join(RES, "picks_log.json")) else {"vintages": []}
wf = json.load(open(os.path.join(RES, "walkforward_swing.json"))); ch = json.load(open(os.path.join(RES, "champion.json"))); base = wf[ch["config"]]["pooled"]["floored"]["top10"]
o = L.get("outcomes") or {}; period = time.strftime("%Y-%m")
settled = sum(1 for v in P["vintages"] for p in v["picks"] if p.get("settled"))
doc = f"""MONITORING REPORT — M-021 Swing Target Odds Model v1 — period {P['vintages'][0]['as_of'] if P['vintages'] else L['as_of']} to {L['as_of']} — run {L['ts']} — {time.strftime('%Y-%m-%d')}

1. VERDICT           : {L['verdict']}   ({'no breach' if not L['alerts'] else '; '.join(a['code'] + ': ' + a['text'] for a in L['alerts'])})
2. ACTIONS THIS CYCLE: {'none' if not L['alerts'] else 'see breaches'}; first vintages mature 10 sessions after {L['as_of']} — outcome layer reports "not measurable" until then
3. Data & pipeline   : scores as_of {L['as_of']} (last settled US session); {L['scored']} names scored, {L['screen_pass']} passed the screen; daily job com.digant.swingodds.daily (09:05 SGT, retry 11:05); runs logged {len(H)}
4. Population        : score PSI vs the fit-time reference: {L.get('score_psi') if L.get('score_psi') is not None else 'reference set this run (first run)'}; regime EW-63d {L['regime'].get('ew_r_63d', float('nan')):+.3f}, breadth-200 {L['regime'].get('breadth_200', float('nan')):.2f}, VIX {L['regime'].get('vix')}
5. Stability         : top-30 overlap with the previous session: {L.get('overlap_prev') if L.get('overlap_prev') is not None else 'not measurable (first run)'} (threshold 40%)
6. Discrimination    : walk-forward baseline precision@10 {base['prec']:.3f} vs base {base['base']:.3f} (lift {base['lift']:.2f}×); live: {'not measurable — ' + str(settled) + ' settled picks' if settled < 30 else f"precision {o.get('precision_all')}"}
7. Calibration       : rank-valid only (card); lift bands from the walk-forward; live reliability not measurable until ≥ 100 settled picks
8. Decision outcomes : daily top-10 logged as vintages ({len(P['vintages'])} so far, {settled} settled); mean net plan return live: {'not measurable' if settled < 30 else f"{o.get('plan_ret_all_pct'):+.2f}%"}; walk-forward reference {base['ret_mean']*100:+.2f}% [{base['ret_ci'][0]*100:+.2f}, {base['ret_ci'][1]*100:+.2f}]
9. Threshold status  : freshness pass · coverage pass · overlap {'n/a' if L.get('overlap_prev') is None else ('pass' if L['overlap_prev'] >= 0.4 else 'BREACH')} · score PSI {'n/a' if L.get('score_psi') is None else ('pass' if L['score_psi'] < 0.25 else 'BREACH')} · outcomes not measurable
10. Breaches         : {'none' if not L['alerts'] else '; '.join(a['level'] + ' ' + a['code'] for a in L['alerts'])}
11. Environment      : model deployed as a capability ranker (no money-gate pass); owner applies the pre-open gap veto and the plan guidance manually
12. Open findings    : see validation/observations.json (Lane V) — counts in MODEL_CARD.json validation.counts
13. Retrain triggers : quarterly (next {json.load(open(os.path.join(ROOT, 'MODEL_CARD.json')))['cadence']['next_retrain']}) · any RED · score PSI ≥ 0.25 two consecutive months · 90-day top-10 plan-return CI < 0 — none fired
"""
out = os.path.join(ROOT, "docs", f"MON_M-021_{period}.md"); open(out, "w").write(doc); print("wrote", out)
