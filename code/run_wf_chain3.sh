#!/bin/zsh
cd "$(dirname "$0")/.."
while [ ! -f state/WF_RUN2_DONE ]; do sleep 120; done
export PYTHONWARNINGS=ignore DONE_MARK=WF_RUN3_DONE FORCE=1
python3 code/wf_swing.py logit_rank rf_rank
