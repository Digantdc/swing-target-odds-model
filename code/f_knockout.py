#!/usr/bin/env python3
"""LANE F step 6 — block knock-out (detached). Waits for state/WF_RUN_DONE (the main walk-forward chain
owns the CPU until then) and for results/feature_audit.json (supplies the core feature list), then refits
the champion form (xgb on within-date ranks) with one feature block removed at a time.

OOS_FROM=2020 keeps compute bounded, so these runs are NOT comparable to the 2016-2025 chain: a same-
protocol baseline `ko_base` (all features) is run first and every block is scored as a delta against it.
The momentum and volatility knock-outs are already in the main chain (xgb_rank_nomom / xgb_rank_novol) and
are read from results/walkforward_swing.json as deltas against `xgb_rank` there — never rerun here.

Launch: nohup python3 code/f_knockout.py > state/knockout.log 2>&1 &   marker: state/KNOCKOUT_DONE
"""
import json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["OOS_FROM"] = "2020"
os.environ.setdefault("WF_OUT", os.path.join(ROOT, "results", "knockout_swing.json"))
os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.path.insert(0, os.path.join(ROOT, "code"))
OUT = os.environ["WF_OUT"]
AUDIT = os.path.join(ROOT, "results", "feature_audit.json")
N_JOBS = int(os.environ.get("LF_NJOBS", 6))
BLOCKS_KO = ["reversal", "position", "volume", "events", "regime"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def wait_for(path, what, timeout_h=24):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout_h * 3600:
            log(f"TIMEOUT waiting for {what}"); sys.exit(1)
        time.sleep(60)
    log(f"{what} present ({(time.time()-t0)/60:.0f} min waited)")


def main():
    wait_for(os.path.join(ROOT, "state", "WF_RUN_DONE"), "state/WF_RUN_DONE")
    wait_for(AUDIT, "results/feature_audit.json")
    time.sleep(30)
    import wf_swing as W
    ds = W.load_dataset()
    F = W.all_feats(ds)
    core = [f for f in json.load(open(AUDIT)).get("core_features", {}) if f in F]
    cfgs = {"ko_base": dict(kind="xgb", feats=F, ranks=True, n_jobs=N_JOBS)}
    for b in BLOCKS_KO:
        cfgs[f"ko_no_{b}"] = dict(kind="xgb", feats=[f for f in F if f not in W.BLOCKS[b]], ranks=True, n_jobs=N_JOBS)
    if core:
        cfgs["xgb_rank_core"] = dict(kind="xgb", feats=core, ranks=True, n_jobs=N_JOBS)
    log(f"OOS years {W.OOS_YEARS}; configs {list(cfgs)}; core {len(core)} feats")
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for n, cfg in cfgs.items():
        if n in res and not os.environ.get("FORCE"):
            log(f"skip {n} (done)"); continue
        log(f"=== {n} ({len(cfg['feats'])} feats) ===")
        try:
            r = W.run_config(n, cfg, log=log)
        except Exception as e:
            import traceback
            log(f"FAILED {n}: {e}\n{traceback.format_exc()[-1200:]}"); continue
        r["knockout_block"] = n.replace("ko_no_", "") if n.startswith("ko_no_") else None
        res[n] = r
        json.dump(res, open(OUT, "w"), indent=1, default=str)
        p = r["pooled"]["floored"]["top10"]
        log(f"{n}: prec@10 {p.get('prec'):.4f} base {p.get('base'):.4f} ret@10 {p.get('ret_mean')*100:+.3f}% "
            f"ci {[round(x*100,3) for x in p.get('ret_ci',[float('nan')]*2)]} auc {r['pooled']['screen'].get('auc'):.4f}")
    if "ko_base" in res:
        b = res["ko_base"]["pooled"]["floored"]["top10"]
        rows = []
        for n, r in res.items():
            if not n.startswith("ko_no_"):
                continue
            p = r["pooled"]["floored"]["top10"]
            rows.append((n.replace("ko_no_", ""), (p["ret_mean"] - b["ret_mean"]) * 100, p["prec"] - b["prec"]))
        rows.sort(key=lambda x: x[1])
        log("block criticality (loss when removed, most damaging first):")
        for b_, dr, dp in rows:
            log(f"  {b_:11s} d_ret@10 {dr:+.3f}pp  d_prec@10 {dp:+.4f}")
        res["_ranking_vs_ko_base"] = [{"block": b_, "d_ret10_pp": round(dr, 4), "d_prec10": round(dp, 5)}
                                      for b_, dr, dp in rows]
        json.dump(res, open(OUT, "w"), indent=1, default=str)
    open(os.path.join(ROOT, "state", "KNOCKOUT_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M"))
    try:                       # fold section 6 into the audit deliverables
        import subprocess
        subprocess.run([sys.executable, os.path.join(ROOT, "code", "f6_report.py")], check=False, timeout=1800)
        log("re-ran f6_report.py (feature_audit.json / FEATURE_AUDIT.md refreshed with the knock-out)")
    except Exception as e:
        log(f"f6_report refresh failed: {e}")
    log("KNOCKOUT_DONE")


if __name__ == "__main__":
    main()
