# LANE V — independent validation of M-021 (separate session)

Working files: code/v_00_base.py … v_09_decomp.py · validation/observations.json · validation/synthesis.json ·
docs/VAL_M-021_v1.md. Nothing else in the repo was modified. Scratch: v_replication/v_data/v_perf/v_calib/
v_robust/v_prod/v_control/v_gov/v_decomp.json.

## Progress
- [x] Lane 1 Conceptual — objective/decision mismatch proved arithmetically (P(hit) < break-even in all 10 ATR deciles).
- [x] Lane 2 Data — 3 hand traces from panel.parquet match to float32; leakage audit clean; survivorship measured (100% 5y survival pre-2017); cadence trap measured.
- [x] Lane 3 Implementation — metric replication EXACT (0.00000 / 0.0000pp); production re-score Spearman 0.999994, top-10 identical; NaN/boundary tests run.
- [x] Lane 4 Performance — year / regime / VIX / ATR-tercile / sector / price / earnings segments; paired month-block bootstrap vs bench_atr and bench_random.
- [x] Lane 5 Calibration — own decile reliability, Brier skill, ECE, slope, per year + acceptance; lift bands re-derived.
- [x] Lane 6 Robustness — 1,296-cell grid (cost × floor × K × T × H × filters × era); deflation threshold applied; reverse stress identified.
- [x] Lane 7 Governance — 10/10 card spot-checks tie; monitor/daily-job failure path traced; doc completeness checked.

## Verdict
- Capability ranker: **NOT FIT** · Profit ranker for the owner's plan: **NOT FIT** · Reliance: none.
- 5 High / 8 Medium / 6 Low; 10 conditions with owner + due dates.
- High: V-01 objective anti-selects on payoff · V-02 score is atr_pct14 (Spearman 0.971) and significantly worse
  on precision (paired −0.0166, CI [−0.029, −0.004]) · V-04 documented selection rule returns a different champion ·
  V-05 survivorship unrepaired pre-2017 · V-06 daily-job failure paths bypass the monitor.
- Replication: exact on every pooled / per-year / acceptance metric for logit_rank and bench_atr; 0 of 1,296
  sensitivity cells has a CI above zero (best t = 1.61 vs a 3.79 deflation threshold).

LANE_V DONE
