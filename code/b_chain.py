#!/usr/bin/env python3
"""LANE B — detached chain. Waits for the ML configurations to land in results/walkforward_swing.json,
picks the champion on the PRE-REGISTERED walk-forward metric (pooled floored top-10 mean net plan return),
backtests it, waits for any running sensitivity grid to finish, runs the champion's grid, and refreshes
results/BACKTEST.md.

    nohup python3 code/b_chain.py xgb_rank xgb_reg_rank xgbrank_ndcg rf_rank &   # log: state/lane_b_chain.log
"""
import os, sys, time, json, glob, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WF = os.path.join(ROOT, "results", "walkforward_swing.json")
DONE = os.path.join(ROOT, "state", "WF_RUN_DONE")
DEADLINE_MIN = int(os.environ.get("DEADLINE_MIN", 90))
PY = sys.executable


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def wf():
    try:
        return json.load(open(WF))
    except Exception:
        return {}


def preds():
    return {os.path.basename(p)[:-8] for p in glob.glob(os.path.join(ROOT, "validation", "wf_preds", "*.parquet"))}


def grid_running():
    r = subprocess.run(["pgrep", "-f", "b_grid.py"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def main():
    wanted = sys.argv[1:] or ["xgb_rank", "xgb_reg_rank", "xgbrank_ndcg", "rf_rank"]
    t0 = time.time()
    while True:
        res = wf()
        have = [c for c in wanted if c in res and c in preds()]
        if len(have) == len(wanted) or os.path.exists(DONE):
            break
        if (time.time() - t0) / 60 > DEADLINE_MIN:
            log(f"deadline reached with {have}")
            break
        time.sleep(120)
    res = wf()
    have = [c for c in wanted if c in res and c in preds()]
    if not have:
        log("no ML config finished — nothing to do")
        return
    champ = max(have, key=lambda c: res[c]["pooled"]["floored"]["top10"].get("ret_mean", -9))
    log(f"finished: {have}; champion on the pre-registered metric = {champ} "
        f"(pooled floored ret@10 {res[champ]['pooled']['floored']['top10'].get('ret_mean'):+.5f})")
    todo = [c for c in have if not os.path.exists(os.path.join(ROOT, "results", f"backtest_swing_{c}.json"))]
    if todo:
        subprocess.run([PY, os.path.join(HERE, "b_backtest.py")] + todo, cwd=ROOT)
    while grid_running():
        log("waiting for the running grid ...")
        time.sleep(120)
    subprocess.run([PY, os.path.join(HERE, "b_grid.py"), champ], cwd=ROOT)
    subprocess.run([PY, os.path.join(HERE, "b_report.py"), champ], cwd=ROOT)
    open(os.path.join(ROOT, "state", "B_CHAMP"), "w").write(champ)
    log(f"chain done, champion {champ}")


if __name__ == "__main__":
    main()
