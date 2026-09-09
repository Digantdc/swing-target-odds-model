# M-022 feasibility probe — 21-session excess return, walk-forward 2016–2025 (floored ≥$10M/day)

| config | feats | pooled IC | ICIR | IC years>0 | top-10 excess vs EW (per entry) | 95% CI | top-10 vs SPY | d10−d1 | accept IC | accept top-10 vs SPY |
|---|---|---|---|---|---|---|---|---|---|---|
| xgb_A | 89 | +0.0261 | 0.20 | 9/10 | +2.39% | [+1.00, +3.95] | +1.83% | +0.92% | +0.0197 | +2.41% |
| xgb_AE | 98 | +0.0302 | 0.24 | 9/10 | +3.36% | [+1.74, +5.09] | +2.89% | +1.10% | +0.0161 | +2.58% |
| xgb_E | 9 | +0.0118 | 0.17 | 8/10 | +0.81% | [-0.16, +1.82] | +0.62% | +0.09% | -0.0050 | +4.58% |
| ridge_AE | 98 | +0.0186 | 0.19 | 9/10 | +1.94% | [+0.86, +3.15] | +1.63% | +1.14% | +0.0026 | +2.27% |
| ridge_E | 9 | +0.0119 | 0.16 | 6/10 | +0.26% | [-0.41, +1.00] | +0.06% | +0.18% | +0.0058 | +0.11% |

## Events block, univariate (per-date rank IC vs the 21-session excess return, 2005→)

| feature | IC | ICIR | coverage |
|---|---|---|---|
| ear | -0.0003 | -0.00 | 0.51 |
| abn_vol_ear | +0.0171 | 0.21 | 0.51 |
| days_since_ear | +0.0089 | 0.13 | 0.51 |
| ear_recent | -0.0007 | -0.02 | 1.00 |
| sue | +0.0088 | 0.12 | 0.62 |
| rev_yoy_q | +0.0135 | 0.13 | 0.54 |
| ni_sue | +0.0094 | 0.13 | 0.62 |
| si_dtc | +nan | nan | 0.00 |
| si_chg | +nan | nan | 0.00 |
