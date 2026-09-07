#!/bin/zsh
# Priority order after the 20:30 evidence: economic-objective challengers first (they decide the champion),
# then RF/knock-outs, marker WF_RUN_DONE (releases calib/knockout/backtest waiters), then the classifier ablations.
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
DONE_MARK=WF_RUN_DONE python3 code/wf_swing.py xgb3_rank xgb_reg_rank_p10h14 xgb_reg_rank_novol xgb_reg_rank_nomom xgb_reg_rank_from2009 xgb_reg_rank_from2016 xgb_reg_rank_p3h5 xgb_reg_rank_floor rf_rank xgb_rank_novol xgb_rank_nomom
DONE_MARK=WF_RUN_ABL_DONE python3 code/wf_swing.py xgb_raw xgb_rank_from2003 xgb_rank_from2009 xgb_rank_from2016 xgb_rank_from2021 xgb_rank_floor xgb_rank_p3h5 xgb_rank_p10h14 xgb_rank_fix5
touch state/WF_RUN2_DONE state/WF_RUN3_DONE
