# LANE F — feature audit (M-021)
Scope: univariate strength/stability, correlation+clusters+VIF+MI, PSI drift, non-linearity/interactions,
segmentation, block knock-out (detached), core-feature recommendation.
Writes: code/f_*.py, results/feature_audit.json, results/FEATURE_AUDIT.md, results/knockout_swing.json, this file.
Scratch fragments (f1.npz, f2/f3/f4/f5.json) live in the session scratchpad, not in the repo.

## Progress
- [x] read SPEC §3-4, wf_swing.py (BLOCKS, rank_transform, run_config), dataset_meta (89 model feats), dictionary
- [x] S1 univariate: per-date Spearman IC vs plan return and vs r_o1_c10, rank-AUC vs y, by-year, month-block CI
- [x] S2 correlation: 300k sample, 62 clusters at |rho|>=0.8, 27 redundant dropped, VIF max 8.9, MI top-30
- [x] S3 PSI: levels vs within-date ranks, two window pairs; rank PSI measured against the theoretical uniform
- [x] S4 deciles (top-15) + IC inside ATR terciles (incl. accel / rs_1m / mom_score)
- [x] S5 segmentation: pooled 8-feature OLS score fitted 2005-2015, IC by ATR/sector/price/size/regime/VIX/earnings
- [x] S6 knock-out launched detached (code/f_knockout.py; waits for state/WF_RUN_DONE then
      results/feature_audit.json; log state/knockout.log; marker state/KNOCKOUT_DONE; out results/knockout_swing.json)
- [x] S7 results/feature_audit.json + results/FEATURE_AUDIT.md written (section 6 refills itself: the
      knock-out job re-runs code/f6_report.py when it finishes)

## Method notes that bit
- date-level regime features are NOT within-date-rankable (a constant's rank is 0.5+1/2n): the harness uses an
  expanding percentile, so f_common.model_inputs reproduces that. Without it all 17 regime features look
  perfectly correlated and the rank-PSI blows up to 12.
- `vix_missing` is CONSTANT after that transform -> zero information in the ranks=True champion.
- degenerate within-date variance needs a relative guard (n*1e-6), not an absolute one.
