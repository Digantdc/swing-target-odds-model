#!/bin/zsh
cd "$(dirname "$0")/.."
while [ ! -f state/WF_RUN_DONE ]; do sleep 120; done
export PYTHONWARNINGS=ignore DONE_MARK=WF_RUN2_DONE
python3 code/wf_swing.py xgb3_rank xgb_reg_rank_novol xgb_reg_rank_nomom xgb_reg_rank_from2009 xgb_reg_rank_from2016 xgb_reg_rank_p3h5 xgb_reg_rank_p10h14 xgb_reg_rank_floor
