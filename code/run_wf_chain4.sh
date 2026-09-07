#!/bin/zsh
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore DONE_MARK=WF_RUN4_DONE
python3 code/wf_swing.py ridge_rank_core8 ridge_rank_core30 ridge_rank_all ridge_rank_core8_p10h14 ridge_rank_core30_p10h14 xgb_reg_rank_core30
