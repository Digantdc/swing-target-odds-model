#!/usr/bin/env python3
"""LANE B — poller. Every 5 minutes, backtests any config the walk-forward chain has finished but that
has no results/backtest_swing_<config>.json yet, then refreshes results/BACKTEST.md. Exits once
state/WF_RUN_DONE exists and every finished config has been backtested (or after MAXMIN minutes).

    nohup python3 code/b_watch.py &          # log: state/lane_b.log
"""
import os, sys, time, json, glob, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
WF = os.path.join(ROOT, "results", "walkforward_swing.json")
DONE = os.path.join(ROOT, "state", "WF_RUN_DONE")
INTERVAL = int(os.environ.get("INTERVAL", 300))
MAXMIN = int(os.environ.get("MAXMIN", 300))


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def finished():
    try:
        res = json.load(open(WF))
    except Exception:
        return []
    have = {os.path.basename(p)[:-8] for p in glob.glob(os.path.join(ROOT, "validation", "wf_preds", "*.parquet"))}
    return [c for c in res if c in have]


def backtested():
    return {os.path.basename(p)[len("backtest_swing_"):-5]
            for p in glob.glob(os.path.join(ROOT, "results", "backtest_swing_*.json"))}


def main():
    t0 = time.time()
    while True:
        todo = [c for c in finished() if c not in backtested()]
        if todo:
            for i in range(0, len(todo), 4):
                batch = todo[i:i + 4]
                log(f"backtesting {batch}")
                subprocess.run([sys.executable, os.path.join(HERE, "b_backtest.py")] + batch, cwd=ROOT)
            subprocess.run([sys.executable, os.path.join(HERE, "b_report.py")], cwd=ROOT)
        if os.path.exists(DONE) and not [c for c in finished() if c not in backtested()]:
            log("WF_RUN_DONE and everything backtested — poller exits")
            break
        if (time.time() - t0) / 60 > MAXMIN:
            log("max wall time — poller exits")
            break
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
