#!/bin/zsh
# Waits for the dataset marker, then runs the walk-forward configurations in priority order (each config is
# checkpointed by wf_swing.py; rerun-safe). Log: state/wf.log. Done marker: state/WF_RUN_DONE.
cd "$(dirname "$0")/.."
while [ ! -f state/DATASET_DONE ]; do sleep 60; done
export PYTHONWARNINGS=ignore
python3 code/wf_swing.py bench_random bench_atr bench_rvol21 bench_accel bench_rs1m bench_mom_score bench_r5d_rev rule_m011_mom \
  logit_rank xgb_rank xgb_reg_rank xgbrank_ndcg xgb_raw xgb_rank_nomom xgb_rank_novol rf_rank \
  xgb_rank_from2003 xgb_rank_from2009 xgb_rank_from2016 xgb_rank_from2021 xgb_rank_floor xgb_rank_p3h5 xgb_rank_p10h14 xgb_rank_fix5
