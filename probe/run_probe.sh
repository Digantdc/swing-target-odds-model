#!/bin/zsh
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore HOME="${HOME:-/Users/$(id -un)}" PATH=/Library/Frameworks/Python.framework/Versions/3.13/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin
CONFIGS=xgb_AE,xgb_A OUT=m022_probe_preds.json MD=PROBE_preds.md MARK=PROBE2_DONE python3 probe/m022_probe.py
