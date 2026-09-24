#!/bin/zsh
# Remaining compute after the 2026-09-08 02:00 restart: resume the master chain (RF, knock-outs, ablations), then
# calibration/PBO refresh, Lane F block knock-outs, Lane B backtests of the finished configs. Sequential; each step
# is checkpointed. Submitted to launchd so it survives the orchestrator process. Log: state/rest.log
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore HOME="${HOME:-/Users/$(id -un)}" PATH=/Library/Frameworks/Python.framework/Versions/3.13/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin
zsh code/run_wf_master.sh >> state/wf_master.log 2>&1
python3 code/c_calib_pbo.py >> state/calib.log 2>&1
python3 code/f_knockout.py >> state/knockout.log 2>&1
MAXMIN=30 python3 code/b_watch.py >> state/lane_b.log 2>&1
touch state/REST_DONE
