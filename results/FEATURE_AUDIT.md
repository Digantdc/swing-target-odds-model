# M-021 SWING TARGET ODDS — FEATURE AUDIT (lane F)
_built 2026-09-07 19:21 · 89 model features · matured non-daily formation rows 1998-2025 (1733 formation dates on the production-floored universe) · numbers in `results/feature_audit.json`_

**Read this first.** The label is `y_p5_h10` (+5% touched before a 1.5xATR stop within 10 sessions) and the economic target is `plan_ret_p5_h10` (that plan's net return). Those two are *not* the same question, and almost every feature in this panel answers only the first one. The volatility block predicts whether a name can travel far enough to touch +5% (AUC 0.65-0.72) while predicting the plan return with the opposite sign — high-ATR names touch the target more often and still lose money net of the stop. Any feature whose whole content is 'this name is volatile' is therefore worthless on top of the ATR benchmark; the audit below is built to separate those from the rest.

## 1. Univariate strength & stability

Per formation date: Spearman IC of the feature's within-date rank against the within-date rank of the target; the reported IC is the mean over dates, the CI a month-block bootstrap (300 draws) over those per-date values. AUC is Mann-Whitney on the within-date ranks against `y_p5_h10`, so it is level-free (a pooled AUC on raw levels would mostly measure cross-year level drift). `IC dir` is the same IC against `r_o1_c10` (the plain open-to-close-10 return): it separates *can move* from *moves up net of the stop*.

### Top 25 by |IC vs plan return| (production-floored)

| # | feature | block | IC plan | 95% CI | IC dir | AUC(y) | sign-consist 2005-25 | cov | expected | flag |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `atr_pct14` | volatility | -0.0474 | [-0.0635, -0.0290] | -0.0059 | 0.6592 | 0.905 | 1.00 | - |  |
| 2 | `cs_atr_rank` | volatility | -0.0474 | [-0.0635, -0.0290] | -0.0059 | 0.6592 | 0.905 | 1.00 | - |  |
| 3 | `park_vol_21` | volatility | -0.0473 | [-0.0626, -0.0299] | -0.0065 | 0.6523 | 0.952 | 1.00 | ? |  |
| 4 | `rvol_21` | volatility | -0.0409 | [-0.0552, -0.0240] | -0.0084 | 0.6414 | 0.905 | 1.00 | ? |  |
| 5 | `rvol_63` | volatility | -0.0404 | [-0.0553, -0.0232] | -0.0067 | 0.6517 | 0.905 | 1.00 | ? |  |
| 6 | `idio_vol_63` | volatility | -0.0396 | [-0.0529, -0.0243] | -0.0094 | 0.6422 | 0.905 | 1.00 | ? |  |
| 7 | `rvol_10` | volatility | -0.0373 | [-0.0512, -0.0217] | -0.0093 | 0.6301 | 0.905 | 1.00 | ? |  |
| 8 | `rvol_252` | volatility | -0.0372 | [-0.0550, -0.0216] | -0.0035 | 0.6531 | 0.905 | 0.99 | ? |  |
| 9 | `range_pct_1d` | volatility | -0.0331 | [-0.0442, -0.0203] | -0.0070 | 0.6222 | 0.905 | 1.00 | ? |  |
| 10 | `min_ret_21` | volatility | +0.0323 | [+0.0180, +0.0451] | +0.0084 | 0.3804 | 0.857 | 1.00 | ? |  |
| 11 | `max_ret_21` | volatility | -0.0300 | [-0.0428, -0.0164] | -0.0070 | 0.6159 | 0.952 | 1.00 | - |  |
| 12 | `beta_63` | volatility | -0.0284 | [-0.0438, -0.0104] | -0.0036 | 0.6115 | 0.857 | 1.00 | ? |  |
| 13 | `gap_vol_21` | volatility | -0.0225 | [-0.0346, -0.0084] | -0.0054 | 0.6095 | 0.81 | 1.00 | ? |  |
| 14 | `amihud_21` | volume | -0.0160 | [-0.0233, -0.0078] | -0.0021 | 0.5723 | 0.905 | 1.00 | ? |  |
| 15 | `px_ath` | position | +0.0152 | [+0.0044, +0.0249] | +0.0145 | 0.4168 | 0.857 | 1.00 | ? |  |
| 16 | `px_52wl` | position | -0.0151 | [-0.0231, -0.0063] | +0.0027 | 0.5595 | 0.714 | 1.00 | ? |  |
| 17 | `px_52wh` | position | +0.0141 | [+0.0010, +0.0261] | +0.0086 | 0.4026 | 0.81 | 1.00 | ? |  |
| 18 | `exp_days_to_earn` | events | -0.0136 | [-0.0187, -0.0086] | -0.0075 | 0.5081 | 0.857 | 0.45 | ? |  |
| 19 | `days_since_earn` | events | +0.0134 | [+0.0084, +0.0185] | +0.0068 | 0.4916 | 0.905 | 0.45 | ? |  |
| 20 | `r_10d` | momentum | -0.0115 | [-0.0182, -0.0047] | -0.0108 | 0.4826 | 0.762 | 1.00 | ? |  |
| 21 | `r_5d` | momentum | -0.0113 | [-0.0170, -0.0052] | -0.0122 | 0.4843 | 0.714 | 1.00 | ? |  |
| 22 | `rs_1w` | momentum | -0.0113 | [-0.0170, -0.0052] | -0.0122 | 0.4843 | 0.714 | 1.00 | ? |  |
| 23 | `px_sma20` | momentum | -0.0109 | [-0.0178, -0.0044] | -0.0090 | 0.4796 | 0.762 | 1.00 | ? |  |
| 24 | `r_2d` | reversal | -0.0100 | [-0.0159, -0.0048] | -0.0117 | 0.4891 | 0.762 | 1.00 | ? |  |
| 25 | `px_20dh` | reversal | +0.0092 | [-0.0022, +0.0205] | -0.0036 | 0.4078 | 0.714 | 1.00 | ? | CI spans 0 |

**Expected-sign disagreements (14):** `px_sma50` (dict +, observed -0.0085), `px_sma200` (dict +, observed -0.0065), `sma50_slope` (dict +, observed -0.0081), `sma200_slope` (dict +, observed -0.0003), `skew_63` (dict -, observed +0.0005), `clv_1d` (dict +, observed -0.0051), `rvol5` (dict + (attention), observed -0.0038), `updown_vol_20` (dict +, observed -0.0035), `obv_slope_20` (dict +, observed -0.0035), `rs_3m` (dict +, observed -0.0078), `rs_6m` (dict +, observed -0.0049), `sec_r_21d` (dict +, observed -0.0034), `earn_window` (dict - (owner avoids earnings), observed +0.0086), `ins_net_90` (dict +, observed -0.0023)

### Date-level (regime) features — time-series, not cross-sectional

These are constant within a date, so a cross-sectional IC does not exist for them. The honest univariate test is whether the regime value on the formation date predicts that day's mean plan return / base rate.

| feature | Spearman vs day mean plan ret | vs day base rate | dates | sign-consistency |
|---|---|---|---|---|
| `ew_vol_21` | +0.127 | +0.359 | 1733 | 0.929 |
| `ew_dd_252` | -0.120 | -0.329 | 1733 | 0.929 |
| `vix` | +0.111 | +0.438 | 576 | 0.9 |
| `newhigh_share` | -0.100 | -0.384 | 1733 | 0.964 |
| `vix_pct_252` | +0.091 | +0.232 | 544 | 0.556 |
| `breadth_200` | -0.075 | -0.334 | 1733 | 0.893 |
| `ew_r_63d` | -0.070 | -0.171 | 1733 | 0.786 |
| `spy_r_21d` | -0.067 | -0.100 | 570 | 0.8 |
| `month` | +0.053 | +0.033 | 1733 | 0.571 |
| `spy_r_5d` | -0.040 | -0.085 | 574 | 0.8 |
| `breadth_50` | -0.039 | -0.210 | 1733 | 0.786 |
| `ew_r_5d` | -0.026 | -0.084 | 1733 | 0.643 |
| `disp_21` | +0.018 | +0.245 | 1733 | 0.393 |
| `ew_r_21d` | -0.013 | -0.091 | 1733 | 0.607 |
| `vix_missing` | -0.013 | -0.016 | 1733 | 0.0 |
| `dow` | -0.006 | -0.010 | 1733 | 0.536 |
| `share_up_1d` | +0.003 | -0.062 | 1733 | 0.607 |

## 2. Correlation structure, clusters, VIF

Spearman matrix on a 300,430-row stratified sample (ranks computed on the full cross-section of each date *before* sampling, so the matrix is the one the model sees). Hierarchical clustering, average linkage on 1-|rho|, cut at |rho| >= 0.8: **62 clusters** over 89 features.

14 clusters have more than one member; 27 features are dropped as redundant.

| cluster | n | representative | members dropped | min |rho| |
|---|---|---|---|---|
| 2 | 7 | `atr_pct14` | `rvol_21`, `rvol_63`, `rvol_252`, `park_vol_21`, `idio_vol_63`, `cs_atr_rank` | 0.80 |
| 27 | 4 | `px_sma50` | `r_21d`, `rs_1m`, `sec_rs_21d` | 0.80 |
| 23 | 4 | `px_sma200` | `r_126d`, `rs_6m`, `mom_score` | 0.87 |
| 21 | 3 | `r_63d` | `sma50_slope`, `rs_3m` | 0.90 |
| 19 | 3 | `r_12_1` | `r_252d`, `sma200_slope` | 0.86 |
| 29 | 3 | `up_share_21` | `updown_vol_20`, `obv_slope_20` | 0.82 |
| 1 | 3 | `log_dv20` | `amihud_21`, `cs_dv_rank` | 0.96 |
| 25 | 2 | `r_5d` | `rs_1w` | 1.00 |
| 26 | 2 | `r_10d` | `px_sma20` | 0.89 |
| 22 | 2 | `px_52wh` | `rng52w_pos` | 0.90 |
| 38 | 2 | `rvol5` | `dv_ratio_5_60` | 0.96 |
| 42 | 2 | `days_since_earn` | `exp_days_to_earn` | 0.99 |
| 47 | 2 | `ew_r_21d` | `breadth_50` | 0.83 |
| 49 | 2 | `ew_dd_252` | `breadth_200` | 0.81 |

**Exact duplicates under the rank convention (4).** `wf_swing.rank_transform` replaces each cross-sectional feature by its within-date percentile, and several dashboard features *are* that percentile already, so they collapse onto their raw parent with |rho| = 1.00: `cs_atr_rank`->`atr_pct14`, `rs_3m`->`r_63d`, `cs_dv_rank`->`log_dv20`, `rs_1w`->`r_5d`. They cost trees and SHAP attention and add nothing.

VIF on the representative set: max 8.89 (target < 10); 1 dropped for VIF > 10: `rvol_10` (11.8).

**Mutual information (non-linear cross-check, 200k rows, top-30 by |IC|).** Ranking by MI against `y_p5_h10`: `earn_window` 0.0471, `atr_pct14` 0.0391, `cs_atr_rank` 0.0389, `days_since_earn` 0.0377, `park_vol_21` 0.0362, `rvol_63` 0.0360, `exp_days_to_earn` 0.0358, `rvol_252` 0.0337, `rvol_21` 0.0307, `idio_vol_63` 0.0298.

## 3. Drift (PSI)

- **levels, 1998-2015 -> 2016-2025**: median shape-PSI 0.004, 6 features above 0.25: `disp_21` 1.51, `vix_missing` 0.95, `ins_net_90` 0.93, `ins_nbuy_90` 0.78, `log_price` 0.34, `breadth_200` 0.32.
- **ranks, 1998-2015 -> 2016-2025**: median shape-PSI 0.000, 7 features above 0.25: `ins_nbuy_90` 15.74, `ins_net_90` 5.08, `earn_covered` 4.96, `dow` 1.57, `disp_21` 1.39, `breadth_200` 0.70, `newhigh_share` 0.34; plus 4 coverage-driven (the feature did not exist in the reference window).
- **levels, 2016-2022 -> 2023-2026**: median shape-PSI 0.016, 8 features above 0.25: `disp_21` 2.08, `ew_vol_21` 2.06, `vix` 1.99, `breadth_200` 1.98, `ew_dd_252` 1.21, `ins_nbuy_90` 0.49, `newhigh_share` 0.45, `ew_r_63d` 0.41; plus 3 coverage-driven (the feature did not exist in the reference window).
- **ranks, 2016-2022 -> 2023-2026**: median shape-PSI 0.000, 9 features above 0.25: `ew_vol_21` 2.80, `vix` 2.50, `breadth_200` 1.52, `disp_21` 1.44, `ins_nbuy_90` 1.01, `ew_r_63d` 0.46, `ew_dd_252` 0.35, `newhigh_share` 0.35, `spy_r_21d` 0.28; plus 10 coverage-driven (the feature did not exist in the reference window).

Ranks are ~0 by construction — that is the point of the `ranks=True` convention and it is confirmed above: the level distributions of the volatility and volume blocks move a lot across eras, the within-date ranks do not.

## 4. Non-linearity and the ATR control

Decile tables (10 bins of the within-date rank, production-floored rows 2005-2025), mean net plan return in % and P(target first):

| feature | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 | d10 | d10-d1 | shape |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `atr_pct14` ret% | -0.08 | -0.07 | -0.10 | -0.09 | -0.10 | -0.12 | -0.16 | -0.19 | -0.21 | -0.36 | -0.28 | mostly monotone |
| `atr_pct14` P(y) | 0.16 | 0.22 | 0.26 | 0.29 | 0.33 | 0.37 | 0.40 | 0.45 | 0.50 | 0.59 | +0.44 | |
| `cs_atr_rank` ret% | -0.08 | -0.07 | -0.10 | -0.09 | -0.10 | -0.12 | -0.16 | -0.19 | -0.21 | -0.36 | -0.28 | mostly monotone |
| `cs_atr_rank` P(y) | 0.16 | 0.22 | 0.26 | 0.29 | 0.33 | 0.37 | 0.40 | 0.45 | 0.50 | 0.59 | +0.44 | |
| `park_vol_21` ret% | -0.08 | -0.09 | -0.09 | -0.09 | -0.10 | -0.13 | -0.16 | -0.18 | -0.21 | -0.36 | -0.27 | mostly monotone |
| `park_vol_21` P(y) | 0.17 | 0.22 | 0.26 | 0.30 | 0.33 | 0.37 | 0.40 | 0.44 | 0.50 | 0.59 | +0.42 | |
| `rvol_21` ret% | -0.09 | -0.09 | -0.09 | -0.09 | -0.10 | -0.12 | -0.17 | -0.18 | -0.22 | -0.34 | -0.25 | mostly monotone |
| `rvol_21` P(y) | 0.18 | 0.23 | 0.27 | 0.30 | 0.34 | 0.37 | 0.40 | 0.44 | 0.49 | 0.56 | +0.39 | |
| `rvol_63` ret% | -0.08 | -0.09 | -0.08 | -0.09 | -0.11 | -0.14 | -0.15 | -0.20 | -0.23 | -0.32 | -0.25 | monotone |
| `rvol_63` P(y) | 0.16 | 0.22 | 0.26 | 0.30 | 0.33 | 0.36 | 0.40 | 0.45 | 0.50 | 0.58 | +0.42 | |
| `idio_vol_63` ret% | -0.07 | -0.08 | -0.09 | -0.08 | -0.12 | -0.13 | -0.15 | -0.21 | -0.22 | -0.33 | -0.25 | monotone |
| `idio_vol_63` P(y) | 0.19 | 0.23 | 0.26 | 0.30 | 0.33 | 0.36 | 0.40 | 0.44 | 0.49 | 0.57 | +0.38 | |
| `rvol_10` ret% | -0.06 | -0.10 | -0.10 | -0.10 | -0.12 | -0.14 | -0.15 | -0.17 | -0.22 | -0.32 | -0.26 | monotone |
| `rvol_10` P(y) | 0.20 | 0.24 | 0.27 | 0.31 | 0.33 | 0.36 | 0.40 | 0.43 | 0.48 | 0.55 | +0.35 | |
| `rvol_252` ret% | -0.07 | -0.10 | -0.08 | -0.10 | -0.12 | -0.13 | -0.16 | -0.18 | -0.23 | -0.31 | -0.24 | monotone |
| `rvol_252` P(y) | 0.16 | 0.22 | 0.26 | 0.30 | 0.33 | 0.37 | 0.40 | 0.45 | 0.50 | 0.58 | +0.42 | |
| `range_pct_1d` ret% | -0.06 | -0.08 | -0.09 | -0.13 | -0.11 | -0.16 | -0.16 | -0.17 | -0.24 | -0.28 | -0.22 | monotone |
| `range_pct_1d` P(y) | 0.21 | 0.25 | 0.28 | 0.31 | 0.34 | 0.36 | 0.39 | 0.43 | 0.47 | 0.54 | +0.34 | |
| `min_ret_21` ret% | -0.29 | -0.24 | -0.20 | -0.13 | -0.13 | -0.12 | -0.10 | -0.09 | -0.08 | -0.11 | +0.18 | mostly monotone |
| `min_ret_21` P(y) | 0.52 | 0.47 | 0.43 | 0.40 | 0.37 | 0.34 | 0.31 | 0.28 | 0.25 | 0.20 | -0.32 | |
| `max_ret_21` ret% | -0.08 | -0.09 | -0.10 | -0.12 | -0.14 | -0.13 | -0.17 | -0.18 | -0.20 | -0.27 | -0.19 | monotone |
| `max_ret_21` P(y) | 0.21 | 0.25 | 0.28 | 0.31 | 0.34 | 0.37 | 0.40 | 0.43 | 0.47 | 0.52 | +0.31 | |
| `beta_63` ret% | -0.08 | -0.10 | -0.08 | -0.11 | -0.12 | -0.15 | -0.16 | -0.18 | -0.21 | -0.29 | -0.21 | monotone |
| `beta_63` P(y) | 0.25 | 0.25 | 0.28 | 0.30 | 0.33 | 0.35 | 0.38 | 0.42 | 0.46 | 0.55 | +0.30 | |
| `gap_vol_21` ret% | -0.10 | -0.08 | -0.11 | -0.11 | -0.12 | -0.16 | -0.15 | -0.17 | -0.21 | -0.28 | -0.18 | monotone |
| `gap_vol_21` P(y) | 0.20 | 0.26 | 0.29 | 0.32 | 0.35 | 0.37 | 0.40 | 0.42 | 0.45 | 0.50 | +0.30 | |
| `amihud_21` ret% | -0.09 | -0.10 | -0.11 | -0.10 | -0.12 | -0.15 | -0.16 | -0.18 | -0.20 | -0.27 | -0.17 | monotone |
| `amihud_21` P(y) | 0.27 | 0.30 | 0.31 | 0.33 | 0.34 | 0.36 | 0.37 | 0.38 | 0.41 | 0.50 | +0.23 | |
| `px_ath` ret% | -0.29 | -0.22 | -0.20 | -0.18 | -0.12 | -0.13 | -0.10 | -0.08 | -0.06 | -0.11 | +0.18 | monotone |
| `px_ath` P(y) | 0.49 | 0.43 | 0.41 | 0.38 | 0.36 | 0.34 | 0.32 | 0.30 | 0.28 | 0.27 | -0.22 | |

Binary flags (deciles are meaningless for them):

| flag | value | mean plan ret % | P(y) | n |
|---|---|---|---|---|
| `earn_window` | na | -0.165 | 0.367 | 739,721 |
| `earn_window` | 0.0 | -0.151 | 0.340 | 678,169 |
| `earn_window` | 1.0 | -0.025 | 0.401 | 109,651 |
| `earn_recent` | na | -0.165 | 0.367 | 739,721 |
| `earn_recent` | 0.0 | -0.134 | 0.347 | 733,232 |
| `earn_recent` | 1.0 | -0.135 | 0.357 | 54,588 |
| `earn_covered` | 0.0 | -0.165 | 0.367 | 739,721 |
| `earn_covered` | 1.0 | -0.134 | 0.348 | 787,820 |
| `vix_missing` | 0.0 | -0.120 | 0.376 | 900,095 |
| `vix_missing` | 1.0 | -0.189 | 0.331 | 627,446 |

### IC inside ATR terciles (the honest control)

| feature | pooled IC | T1 (low ATR) | T2 | T3 (high ATR) | survives? |
|---|---|---|---|---|---|
| `atr_pct14` | -0.0474 | -0.1631 | -0.1673 | -0.0837 | yes |
| `cs_atr_rank` | -0.0474 | -0.1631 | -0.1673 | -0.0837 | yes |
| `park_vol_21` | -0.0473 | -0.1334 | -0.1266 | -0.0742 | yes |
| `rvol_21` | -0.0409 | -0.1056 | -0.0861 | -0.0540 | yes |
| `rvol_63` | -0.0404 | -0.1128 | -0.0949 | -0.0546 | yes |
| `idio_vol_63` | -0.0396 | -0.0889 | -0.0783 | -0.0541 | yes |
| `rvol_10` | -0.0373 | -0.0905 | -0.0631 | -0.0465 | yes |
| `rvol_252` | -0.0372 | -0.1082 | -0.0825 | -0.0470 | yes |
| `range_pct_1d` | -0.0331 | -0.0738 | -0.0503 | -0.0385 | yes |
| `min_ret_21` | +0.0323 | +0.0694 | +0.0511 | +0.0389 | yes |
| `accel` | +0.0007 | +0.0053 | -0.0038 | -0.0028 | NO |
| `rs_1m` | -0.0071 | -0.0050 | -0.0065 | +0.0014 | NO |
| `mom_score` | -0.0070 | -0.0090 | -0.0030 | +0.0046 | NO |

## 5. Segmentation — is one pooled model right?

A deliberately simple pooled linear score (OLS of the within-date rank of the plan return on the within-date ranks of 8 cluster representatives: `atr_pct14`, `range_pct_1d`, `min_ret_21`, `max_ret_21`, `beta_63`, `gap_vol_21`, `px_ath`, `px_52wl`), fitted on 2005-2015 and measured out of sample on 2016-2025 production-floored rows. Pooled IC **+0.0303**.

| segment | slice | IC | 95% CI | vs pooled | dates | flag |
|---|---|---|---|---|---|---|
| pooled | all | +0.0303 | [+0.0047, +0.0591] | 1.0 | 607 | ok |
| regime_ew63 | up | +0.0433 | [+0.0185, +0.0686] | 1.43 | 410 | ok |
| regime_ew63 | down | +0.0033 | [-0.0369, +0.0479] | 0.11 | 197 | HALVED |
| atr_tercile | T1_low | +0.1459 | [+0.1179, +0.1708] | 4.81 | 607 | ok |
| atr_tercile | T2 | +0.1352 | [+0.1140, +0.1558] | 4.45 | 607 | ok |
| atr_tercile | T3_high | +0.0503 | [+0.0326, +0.0696] | 1.66 | 607 | ok |
| price_bucket | lt10 | +0.0056 | [-0.0178, +0.0286] | 0.19 | 607 | HALVED |
| price_bucket | 10_50 | +0.0276 | [+0.0010, +0.0543] | 0.91 | 607 | ok |
| price_bucket | gt50 | +0.0622 | [+0.0332, +0.0909] | 2.05 | 607 | ok |
| dollarvol_tercile | T1_small | +0.0325 | [+0.0076, +0.0569] | 1.07 | 607 | ok |
| dollarvol_tercile | T2 | +0.0338 | [+0.0075, +0.0619] | 1.11 | 607 | ok |
| dollarvol_tercile | T3_large | +0.0284 | [-0.0021, +0.0596] | 0.93 | 607 | ok |
| earn_window | no | +0.0328 | [+0.0045, +0.0627] | 1.08 | 607 | ok |
| earn_window | yes | +0.0631 | [+0.0309, +0.0973] | 2.08 | 339 | ok |
| sector | Consumer Discretionary | +0.0586 | [+0.0314, +0.0856] | 1.93 | 607 | ok |
| sector | Consumer Staples | +0.0443 | [+0.0133, +0.0734] | 1.46 | 607 | ok |
| sector | Energy | +0.0748 | [+0.0388, +0.1139] | 2.46 | 606 | ok |
| sector | Financials | +0.0852 | [+0.0500, +0.1179] | 2.81 | 607 | ok |
| sector | Health Care | +0.0093 | [-0.0216, +0.0365] | 0.31 | 607 | HALVED |
| sector | Industrials | +0.0600 | [+0.0332, +0.0885] | 1.98 | 607 | ok |
| sector | Information Technology | +0.0430 | [+0.0183, +0.0687] | 1.42 | 607 | ok |
| sector | Materials | +0.0479 | [+0.0203, +0.0793] | 1.58 | 607 | ok |
| sector | Real Estate | +0.0990 | [+0.0617, +0.1343] | 3.26 | 607 | ok |
| sector | Communication Services | +0.0335 | [+0.0068, +0.0650] | 1.1 | 503 | ok |
| sector | Utilities | +0.0680 | [+0.0302, +0.1083] | 2.24 | 441 | ok |
| vix_tercile | low | +0.0539 | [+0.0190, +0.0851] | 1.78 | 192 | ok |
| vix_tercile | mid | +0.0574 | [+0.0136, +0.0948] | 1.89 | 192 | ok |
| vix_tercile | high | -0.0145 | [-0.0639, +0.0267] | -0.48 | 192 | SIGN REVERSAL |

## 6. Block knock-out (data criticality)

- main chain: walk-forward OOS 2016-2025 + accept (results/walkforward_swing.json)
- detached job: OOS_FROM=2020, xgb on ranks, n_jobs=6 (results/knockout_swing.json) — `code/f_knockout.py`, log `state/knockout.log`, marker `state/KNOCKOUT_DONE`

- _xgb_rank_nomom: pending in the main walk-forward chain_
- _xgb_rank_novol: pending in the main walk-forward chain_
- _detached_job: not finished — state/KNOCKOUT_DONE absent; job code/f_knockout.py waits for state/WF_RUN_DONE, log state/knockout.log_

## 7. Recommendation

**Core set (30 features).** One representative per correlated cluster, VIF < 10, ranked on IC-with-CI, sign consistency, survival of the ATR-tercile control and coverage, kept block-diverse so monitoring still covers every data axis.

| # | feature | block | reason |
|---|---|---|---|
| 1 | `atr_pct14` | volatility | volatility axis; IC -0.0474 (CI excl 0); survives the ATR-tercile control; rank-PSI 0.00 |
| 2 | `range_pct_1d` | volatility | volatility axis; IC -0.0331 (CI excl 0); survives the ATR-tercile control; rank-PSI 0.00 |
| 3 | `min_ret_21` | volatility | volatility axis; IC +0.0323 (CI excl 0); survives the ATR-tercile control; rank-PSI 0.00 |
| 4 | `max_ret_21` | volatility | volatility axis; IC -0.0300 (CI excl 0); rank-PSI 0.00 |
| 5 | `beta_63` | volatility | volatility axis; IC -0.0284 (CI excl 0); rank-PSI 0.00 |
| 6 | `gap_vol_21` | volatility | volatility axis; IC -0.0225 (CI excl 0); rank-PSI 0.00 |
| 7 | `px_ath` | position | position axis; IC +0.0152 (CI excl 0); rank-PSI 0.00 |
| 8 | `px_52wl` | position | position axis; IC -0.0151 (CI excl 0); rank-PSI 0.00 |
| 9 | `px_52wh` | position | position axis; IC +0.0141 (CI excl 0); rank-PSI 0.00 |
| 10 | `days_since_earn` | events | events axis; IC +0.0134 (CI excl 0); rank-PSI 0.00; coverage 0.45 — needs a missing-indicator |
| 11 | `r_10d` | momentum | momentum axis; IC -0.0115 (CI excl 0); rank-PSI 0.00 |
| 12 | `r_5d` | momentum | momentum axis; IC -0.0113 (CI excl 0); rank-PSI 0.00 |
| 13 | `r_2d` | reversal | reversal axis; IC -0.0100 (CI excl 0); rank-PSI 0.00 |
| 14 | `vol_ratio_21_252` | volatility | volatility axis; IC -0.0086 (CI excl 0); rank-PSI 0.00 |
| 15 | `gap_1d` | reversal | reversal axis; IC -0.0080 (CI excl 0); rank-PSI 0.00 |
| 16 | `px_sma50` | momentum | momentum axis; IC -0.0085 (CI excl 0); rank-PSI 0.00 |
| 17 | `up_share_10` | reversal | reversal axis; IC -0.0074 (CI excl 0); rank-PSI 0.00 |
| 18 | `streak` | reversal | reversal axis; IC -0.0070 (CI excl 0); rank-PSI 0.01 |
| 19 | `earn_window` | events | events axis; IC +0.0086 (CI excl 0); rank-PSI 0.00; coverage 0.45 — needs a missing-indicator |
| 20 | `bbw_pct` | volatility | volatility axis; IC -0.0074 (CI excl 0); rank-PSI 0.00 |
| 21 | `r_1d` | reversal | reversal axis; IC -0.0073 (CI excl 0); rank-PSI 0.00 |
| 22 | `earn_recent` | events | events axis; IC -0.0074 (CI excl 0); rank-PSI 0.00; coverage 0.45 — needs a missing-indicator |
| 23 | `log_dv20` | volume | volume axis; IC +0.0059 (CI excl 0); rank-PSI 0.00 |
| 24 | `n_3sig_vol_21` | volume | volume axis; IC -0.0049 (CI excl 0); rank-PSI 0.03 |
| 25 | `clv_1d` | reversal | reversal axis; IC -0.0051 (CI excl 0); rank-PSI 0.00 |
| 26 | `days_since_maxvol_63` | volume | volume axis; IC +0.0037 (CI excl 0); rank-PSI 0.03 |
| 27 | `rvol5` | volume | volume axis; IC -0.0038 (CI excl 0); rank-PSI 0.00 |
| 28 | `up_share_21` | reversal | reversal axis; IC -0.0057 (CI excl 0); rank-PSI 0.00 |
| 29 | `ew_vol_21` | regime | regime axis (date-level: no cross-sectional IC exists); time-series rho 0.1266 vs the day's mean plan return; lets the model condition on the regime (section 5 shows the score reverses in high VIX); rank-PSI 2.80 |
| 30 | `ew_dd_252` | regime | regime axis (date-level: no cross-sectional IC exists); time-series rho -0.1203 vs the day's mean plan return; lets the model condition on the regime (section 5 shows the score reverses in high VIX); rank-PSI 0.35 |

**Dropped (59).** Full reasons in `results/feature_audit.json["drop"]`; the categories are: cluster duplicates (including the exact within-date-rank duplicates), VIF casualties, features whose IC CI spans zero, and weaker carriers of an axis already represented.

