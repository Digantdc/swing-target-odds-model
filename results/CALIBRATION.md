# Calibration, lift bands, PBO — M-021 (2026-09-07 22:26)

**PBO (CSCV, 8 blocks, 70 combinations, 20 configurations, floored daily top-10 plan return):** 0.31; in-sample best = `xgb_reg_rank_from2016`, deflated-Sharpe probability 0.05 (trials counted = 32).

| config | kind | ECE (median yr) | Brier skill | slope | top-decile pred/real | level-valid | top1% lift med/min | top1% ret med/min | top5% lift med/min | top5% ret med/min |
|---|---|---|---|---|---|---|---|---|---|---|
| bench_random | score | nan | nan | nan | nan–nan | n/a | 1.03/0.94 | -0.07/-0.54 | 1.01/0.99 | -0.01/-0.46 |
| bench_atr | score | nan | nan | nan | nan–nan | n/a | 1.92/1.48 | -0.22/-1.17 | 1.73/1.39 | -0.13/-1.15 |
| bench_rvol21 | score | nan | nan | nan | nan–nan | n/a | 1.79/1.45 | -0.38/-1.12 | 1.63/1.37 | -0.18/-1.13 |
| bench_accel | score | nan | nan | nan | nan–nan | n/a | 1.47/1.28 | -0.01/-0.63 | 1.18/1.09 | -0.09/-0.95 |
| bench_rs1m | score | nan | nan | nan | nan–nan | n/a | 1.54/1.29 | -0.33/-0.88 | 1.26/1.14 | -0.18/-0.83 |
| bench_mom_score | score | nan | nan | nan | nan–nan | n/a | 1.67/1.40 | -0.20/-0.88 | 1.28/1.16 | -0.05/-0.88 |
| bench_r5d_rev | score | nan | nan | nan | nan–nan | n/a | 1.60/1.30 | +0.23/-1.23 | 1.37/1.26 | +0.06/-0.87 |
| rule_m011_mom | score | nan | nan | nan | nan–nan | n/a | 1.21/1.04 | -0.03/-0.40 | 0.99/0.93 | +0.02/-0.42 |
| xgb_rank | classifier | 0.052 | 0.086 | 0.93 | 0.87–1.27 | False | 1.92/1.52 | -0.16/-1.64 | 1.75/1.39 | -0.09/-1.11 |
| logit_rank | classifier | 0.031 | 0.093 | 1.02 | 0.88–1.22 | False | 1.89/1.46 | -0.29/-1.73 | 1.72/1.40 | -0.09/-1.16 |
| xgb_reg_rank | score | nan | nan | nan | nan–nan | n/a | 0.89/0.69 | -0.11/-0.60 | 0.89/0.74 | -0.07/-0.47 |
| xgbrank_ndcg | score | nan | nan | nan | nan–nan | n/a | 1.96/1.51 | -0.11/-1.39 | 1.71/1.37 | -0.10/-1.22 |
| xgb3_rank | score | nan | nan | nan | nan–nan | n/a | 1.93/1.52 | -0.18/-1.36 | 1.72/1.38 | -0.15/-1.14 |
| xgb_reg_rank_p10h14 | score | nan | nan | nan | nan–nan | n/a | 1.21/0.82 | -0.11/-0.76 | 1.12/0.79 | +0.17/-0.85 |
| xgb_reg_rank_novol | score | nan | nan | nan | nan–nan | n/a | 0.92/0.80 | -0.05/-0.41 | 0.94/0.81 | -0.04/-0.40 |
| xgb_reg_rank_nomom | score | nan | nan | nan | nan–nan | n/a | 0.87/0.61 | -0.12/-0.62 | 0.89/0.71 | -0.10/-0.43 |
| xgb_reg_rank_from2009 | score | nan | nan | nan | nan–nan | n/a | 0.88/0.66 | +0.00/-0.42 | 0.88/0.76 | -0.09/-0.36 |
| xgb_reg_rank_from2016 | score | nan | nan | nan | nan–nan | n/a | 0.96/0.69 | -0.10/-0.84 | 0.94/0.78 | -0.03/-0.46 |
| xgb_reg_rank_p3h5 | score | nan | nan | nan | nan–nan | n/a | 0.83/0.56 | -0.18/-0.39 | 0.85/0.72 | -0.14/-0.31 |
| xgb_reg_rank_floor | score | nan | nan | nan | nan–nan | n/a | 0.90/0.63 | -0.14/-0.84 | 0.87/0.75 | -0.12/-0.49 |

Reading: lift = realised precision in the bin / that year's base rate; ret = mean net plan return in the bin (%); med/min across the walk-forward years 2016–2025. A bin whose min-year return is negative is not a bin to concentrate in.
