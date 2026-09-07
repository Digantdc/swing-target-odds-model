#!/bin/zsh
cd "$(dirname "$0")/.."
while [ ! -f state/WF_RUN_DONE ]; do sleep 120; done
export PYTHONWARNINGS=ignore
python3 code/c_calib_pbo.py
