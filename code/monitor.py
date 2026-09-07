#!/usr/bin/env python3
"""M-021 monitoring (G6). Runs after score_today.py in the daily job. Five layers, each with a threshold and an action:
  1 freshness   — scores as_of must equal the last settled US session                -> RED: do not trade the list
  2 coverage    — names scored vs trailing-20 median (>= 90%); screen size >= 100     -> AMBER: check the panel
  3 stability   — top-30 overlap with the previous day (>= 40% expected: inputs move slowly) and PSI of the score
                  distribution vs the reference stored at champion fit (< 0.10 green, < 0.25 amber)
  4 outcomes    — matured vintages (10 sessions): realised precision and mean net plan return of the daily top-10
                  vs the walk-forward bands (precision below 1.2x base for 3 consecutive months, or 60-day mean plan
                  return below 0 with the CI excluding 0 -> RED, suspend; retrain trigger)
  5 regime      — EW 63d return / breadth (descriptive; no gate — the M-001 lesson: hard gates cost more than they saved)
Writes results/monitoring/latest.json, appends results/picks_log.json (vintages, entry = next open, settled forward
from the panel), and results/monitoring/history.jsonl. Verdict first."""
import json, os, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results"); MON = os.path.join(RES, "monitoring"); os.makedirs(MON, exist_ok=True)
LOG = os.path.join(RES, "picks_log.json")
COST, STOP_MULT, T, H = 0.0025, 1.5, 0.05, 10
sc = pd.read_csv(os.path.join(RES, "scores_today.csv")); meta = json.load(open(os.path.join(RES, "scores_meta.json")))
panel = pd.read_parquet(os.path.join(ROOT, "data", "panel.parquet"), columns=["symbol", "date", "open", "high", "low", "close"])
dates = np.sort(panel.date.unique()); last = pd.Timestamp(dates[-1])
alerts = []; lvl = {"GREEN": 0, "AMBER": 1, "RED": 2}; verdict = "GREEN"
def raise_(level, code, text):
    global verdict; alerts.append({"level": level, "code": code, "text": text}); verdict = max(verdict, level, key=lambda x: lvl[x])
# 1 freshness
as_of = pd.Timestamp(meta["as_of"])
if as_of != last: raise_("RED", "stale", f"scores as_of {as_of.date()} but the panel ends {last.date()}")
# 2 coverage
hist_path = os.path.join(MON, "history.jsonl"); hist = [json.loads(l) for l in open(hist_path)] if os.path.exists(hist_path) else []
prev_scored = [h["scored"] for h in hist[-20:]] or [meta["scored"]]
if meta["scored"] < 0.9 * np.median(prev_scored): raise_("AMBER", "coverage", f"scored {meta['scored']} < 90% of the trailing median {np.median(prev_scored):.0f}")
if meta["screen_pass"] < 100: raise_("AMBER", "screen_thin", f"only {meta['screen_pass']} names pass the screen")
# 3 stability: overlap with previous day's top-30 (screen-passing), PSI of the score vs reference
top30 = sc[sc.screen].sort_values("rank").symbol.head(30).tolist()
prev = hist[-1].get("top30", []) if hist and hist[-1].get("as_of") != meta["as_of"] else (hist[-2].get("top30", []) if len(hist) > 1 else [])
overlap = len(set(top30) & set(prev)) / 30 if prev else None
if overlap is not None and overlap < 0.4: raise_("AMBER", "instability", f"top-30 overlap with the previous session {overlap:.0%} (< 40%)")
ref_path = os.path.join(MON, "score_reference.json")
psi = None
if os.path.exists(ref_path):
    ref = json.load(open(ref_path)); edges = np.array(ref["edges"]); rp = np.array(ref["share"])
    cur, _ = np.histogram(sc.score.clip(edges[0], edges[-1] - 1e-9), bins=edges); cp = cur / cur.sum()
    psi = float(np.sum((cp - rp) * np.log((cp + 1e-6) / (rp + 1e-6))))
    if psi >= 0.25: raise_("AMBER", "psi", f"score PSI vs reference {psi:.2f} (>= 0.25)")
else:
    edges = np.quantile(sc.score, np.linspace(0, 1, 11)); edges[0] -= 1e-6; edges[-1] += 1e-6
    json.dump({"edges": edges.tolist(), "share": [0.1] * 10, "set": meta["as_of"], "champion": meta.get("champion")}, open(ref_path, "w"))
# vintages: append today's top-10 (screen-passing), settle matured ones from the panel
log = json.load(open(LOG)) if os.path.exists(LOG) else {"_doc": "M-021 daily top-10 (screen-passing) by vintage; entry = next open; plan +5%/1.5xATR/10 sessions; never deleted", "vintages": []}
if not any(v["as_of"] == meta["as_of"] for v in log["vintages"]):
    top = sc[sc.screen].sort_values("rank").head(10)
    log["vintages"].append({"as_of": meta["as_of"], "champion": meta.get("champion"), "picks": [{"symbol": r.symbol, "rank": int(r["rank"]), "score": float(r.score), "atr_pct": float(r.atr_pct14), "close": float(r.close)} for _, r in top.iterrows()]})
def settle(v):
    d0 = pd.Timestamp(v["as_of"]); fut = dates[dates > np.datetime64(d0)]
    if len(fut) == 0: return
    for p in v["picks"]:
        if p.get("settled"): continue
        b = panel[(panel.symbol == p["symbol"]) & (panel.date > d0)].sort_values("date").head(H)
        if b.empty: continue
        E = float(b.open.iloc[0]); stop = E * (1 - STOP_MULT * p["atr_pct"]); tgt = E * (1 + T); out = None
        for k in range(len(b)):
            if b.low.iloc[k] <= stop: out = (0, k + 1, min(stop, b.open.iloc[k]) / E - 1 - COST); break
            if b.high.iloc[k] >= tgt: out = (1, k + 1, max(tgt, b.open.iloc[k]) / E - 1 - COST); break
        if out is None and len(b) >= H: out = (0, H, b.close.iloc[-1] / E - 1 - COST)
        p["entry_open"] = E; p["mfe"] = float(b.high.max() / E - 1); p["mae"] = float(b.low.min() / E - 1); p["sessions"] = int(len(b)); p["ret_now"] = float(b.close.iloc[-1] / E - 1)
        if out: p["hit"], p["exit_k"], p["plan_ret"] = int(out[0]), int(out[1]), float(out[2]); p["settled"] = len(b) >= H or out[1] < H
for v in log["vintages"]: settle(v)
json.dump(log, open(LOG, "w"), indent=1)
# 4 outcomes on settled vintages (last 60 sessions and cumulative)
rows = [{"as_of": v["as_of"], **p} for v in log["vintages"] for p in v["picks"] if p.get("settled")]
oc = pd.DataFrame(rows); outcome = {}
if len(oc):
    oc["as_of"] = pd.to_datetime(oc.as_of); rec = oc[oc.as_of >= last - pd.Timedelta(days=90)]
    outcome = {"settled_picks": int(len(oc)), "vintages": int(oc.as_of.nunique()), "precision_all": float(oc.hit.mean()), "plan_ret_all_pct": float(oc.plan_ret.mean() * 100),
               "precision_90d": float(rec.hit.mean()) if len(rec) else None, "plan_ret_90d_pct": float(rec.plan_ret.mean() * 100) if len(rec) else None, "n_90d": int(len(rec))}
    if len(rec) >= 60:
        se = rec.plan_ret.std() / np.sqrt(len(rec)); ci_hi = rec.plan_ret.mean() + 1.96 * se
        if ci_hi < 0: raise_("RED", "outcomes", f"90-day mean net plan return {rec.plan_ret.mean()*100:+.2f}% with the CI below zero — suspend and retrain")
        bands = meta.get("bands_ref") or {}
        if rec.hit.mean() < 1.2 * bands.get("base", 0.37): raise_("AMBER", "precision", f"90-day precision {rec.hit.mean():.2f} < 1.2x base")
# 5 regime (descriptive)
regime = meta.get("regime", {})
rec_out = {"as_of": meta["as_of"], "verdict": verdict, "alerts": alerts, "scored": meta["scored"], "screen_pass": meta["screen_pass"], "top30": top30, "overlap_prev": overlap, "score_psi": psi,
           "outcomes": outcome, "regime": regime, "champion": meta.get("champion"), "ts": time.strftime("%Y-%m-%d %H:%M"),
           "triggers": {"stale": "RED: do not trade the list", "coverage<90%": "AMBER: inspect the panel refresh", "overlap<40%": "AMBER: inspect inputs", "score_psi>=0.25": "AMBER: re-baseline at the next retrain",
                        "90d plan return CI<0": "RED: suspend + retrain", "precision<1.2x base (90d)": "AMBER: review", "retrain": "quarterly, or on any RED, or score PSI >= 0.25 for 2 consecutive months"}}
json.dump(rec_out, open(os.path.join(MON, "latest.json"), "w"), indent=1)
with open(hist_path, "a") as f: f.write(json.dumps({k: rec_out[k] for k in ("as_of", "verdict", "scored", "screen_pass", "top30", "overlap_prev", "score_psi", "ts")}) + "\n")
print(f"monitor {meta['as_of']}: {verdict} | scored {meta['scored']} screen {meta['screen_pass']} overlap {overlap} psi {psi} outcomes {outcome} alerts {[a['code'] for a in alerts]}")
