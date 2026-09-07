# M-021 SWING TARGET ODDS MODEL — LANE B: BOOK BACKTEST, SENSITIVITY, SCENARIOS, MONTE CARLO

Generated 2026-09-07 22:27. Champion under test: **`xgb_reg_rank_from2016`** (chosen on the pre-registered walk-forward metric — pooled floored top-10 mean net plan return, SPEC §0 G-B/G-C — not on anything in this file).

## 1. Verdict

- **Does the champion book beat the ATR benchmark book?** YES — champion mean trade -0.096% (95% CI -0.449% to +0.250%) vs bench_atr -0.726%; the champion's CI lower bound is above the benchmark mean.
- **Does it make money at all?** NO — the 95% month-block bootstrap CI on the mean net trade includes zero. Annualised return on the $56,000 book: -1.8% (95% CI -8.1% to +4.5%).
- **Does it beat SPY?** SPY buy-and-hold over the same window returned +28.3% a year at Sharpe 0.86 and a -34% drawdown; the champion book returned -1.8% at Sharpe -0.16 and a -39% drawdown.
- **Deflated Sharpe** (Bailey–López de Prado, 30 logged trials): p = 0.000 — the probability the observed Sharpe is not the best of that many tries under the null. Below ~0.95 means the book is not distinguishable from the best of the noise.
- **Acceptance window (2025-09→2026-08, true daily cadence, scored once):** champion +29.8% on the book vs bench_atr -18.2%, random -3.8%, SPY +20.6%.

## 2. What is being simulated

The owner's actual book, not a portfolio abstraction: **7 slots x $8,000, whole shares**, entry at the next session open, exit on the plan (target +5%, stop atr1.5, time-out at 10 sessions), capital recycled the moment a slot frees. Fill assumptions come from the dataset's own label convention: a gap through the stop fills at the open, a target fills at max(target, open), a same-session double touch counts as the stop, and every trade carries a 0.25% round trip. Ranking is over the production-floored (>= $10M/day) names only, at most one new name per sector, and a name cannot be re-entered for 10 sessions after it exits. Daily P&L is marked to market on panel closes, so the Sharpe and the drawdown are path metrics, not closed-trade artefacts.

> **Cadence caveat.** 2016-2025 rows are every 4th session, so the sampled-era book only gets an entry opportunity every 4th session: exposure, trades/week and turnover are LOWER than a live daily book would deliver. The acceptance window (2025-09>2026-08) runs at the true daily cadence and is the honest cadence read.

> **Label replication.** All 36 (target x horizon x stop) outcome sets are recomputed from the raw panel with an exact copy of `build_dataset.plan()`. Against the dataset's own 1.5xATR labels: exit-session agreement 99.97%, return disagreement >1e-4 on 0.013% of 108,227 rows.

## 3. Primary cell — every book on the same dates

### 2016–2025 walk-forward OOS rows (entry days are every 4th session)

Book returns are arithmetic on a **non-compounding** fixed-$8,000-a-slot book (cumulative P&L / initial capital, annualised by 252/sessions) because that is how the owner sizes. Buy-and-hold rows are compounded CAGR, which is the fair comparison for a fully invested index.

| book | trades | ann. ret on book | mean trade (95% CI) | Sharpe | max DD | win % | PF | hold | stop % | expo | trades/wk | turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **xgb_reg_rank_from2016** | 1252 | -1.8% | -0.096% [-0.449%, +0.250%] | -0.16 | -39.3% | 53.9% | 0.96 | 5.7 | 34.1% | 42% | 2.6 | 18.4x |
| bench_atr | 1729 | -18.1% | -0.726% [-1.358%, -0.101%] | -0.75 | -217.4% | 72.8% | 0.84 | 3.6 | 16.9% | 36% | 3.6 | 25.5x |
| bench_random | 2207 | -0.5% | -0.016% [-0.245%, +0.245%] | -0.03 | -42.4% | 52.7% | 0.99 | 5.8 | 36.9% | 75% | 4.5 | 32.5x |
| bench_accel | 1950 | -6.5% | -0.235% [-0.650%, +0.152%] | -0.36 | -90.9% | 60.9% | 0.93 | 4.1 | 31.8% | 46% | 4.0 | 28.7x |
| bench_mom_score | 1606 | -9.9% | -0.424% [-0.888%, +0.045%] | -0.61 | -129.8% | 65.4% | 0.88 | 3.3 | 30.0% | 32% | 3.3 | 23.7x |
| bench_r5d_rev | 2157 | -3.9% | -0.134% [-0.566%, +0.301%] | -0.18 | -103.8% | 66.3% | 0.96 | 4.6 | 19.7% | 58% | 4.4 | 31.8x |
| bench_rs1m | 1949 | -7.9% | -0.285% [-0.666%, +0.075%] | -0.45 | -107.5% | 64.0% | 0.92 | 3.4 | 31.5% | 39% | 4.0 | 28.8x |
| bench_rvol21 | 1687 | -9.8% | -0.412% [-0.951%, +0.134%] | -0.45 | -152.1% | 70.7% | 0.90 | 3.8 | 19.6% | 37% | 3.5 | 24.8x |
| logit_rank | 1780 | -4.0% | -0.155% [-0.707%, +0.424%] | -0.17 | -108.5% | 71.8% | 0.96 | 3.3 | 21.7% | 35% | 3.7 | 26.3x |
| ridge_rank_all | 1704 | +2.6% | +0.104% [-0.164%, +0.438%] | 0.23 | -27.0% | 49.9% | 1.06 | 6.5 | 36.2% | 65% | 3.5 | 25.2x |
| ridge_rank_core30 | 1741 | +0.9% | +0.034% [-0.208%, +0.281%] | 0.09 | -36.3% | 46.1% | 1.02 | 6.7 | 41.7% | 68% | 3.6 | 25.5x |
| ridge_rank_core30_p10h14 | 2092 | -1.2% | -0.039% [-0.310%, +0.221%] | -0.09 | -66.1% | 48.2% | 0.98 | 5.7 | 40.5% | 70% | 4.3 | 30.8x |
| ridge_rank_core8 | 1313 | -1.6% | -0.085% [-0.276%, +0.112%] | -0.26 | -26.1% | 44.0% | 0.93 | 7.0 | 42.8% | 54% | 2.7 | 19.3x |
| ridge_rank_core8_p10h14 | 1943 | +0.0% | -0.001% [-0.242%, +0.239%] | 0.00 | -48.5% | 50.0% | 1.00 | 6.1 | 37.8% | 69% | 4.0 | 28.6x |
| rule_m011_mom | 1845 | -8.9% | -0.327% [-0.720%, +0.014%] | -0.56 | -99.5% | 59.4% | 0.89 | 3.9 | 35.4% | 42% | 3.8 | 27.2x |
| xgb3_rank | 1799 | -11.5% | -0.441% [-1.040%, +0.129%] | -0.48 | -166.7% | 72.0% | 0.89 | 3.7 | 17.6% | 40% | 3.7 | 26.5x |
| xgb_rank | 1818 | -13.9% | -0.531% [-1.133%, -0.004%] | -0.56 | -172.3% | 72.1% | 0.88 | 3.5 | 20.5% | 37% | 3.7 | 26.9x |
| xgb_reg_rank | 1721 | +0.9% | +0.035% [-0.230%, +0.329%] | 0.07 | -27.3% | 52.0% | 1.02 | 6.1 | 37.1% | 62% | 3.5 | 25.3x |
| xgb_reg_rank_core30 | 1998 | -1.4% | -0.048% [-0.355%, +0.274%] | -0.10 | -58.9% | 49.7% | 0.98 | 6.1 | 38.3% | 72% | 4.1 | 29.4x |
| xgb_reg_rank_floor | 1776 | -0.1% | -0.004% [-0.270%, +0.301%] | -0.01 | -44.0% | 49.7% | 1.00 | 5.9 | 37.9% | 61% | 3.7 | 26.2x |
| xgb_reg_rank_from2009 | 1510 | +0.4% | +0.020% [-0.228%, +0.296%] | 0.04 | -27.5% | 50.5% | 1.01 | 6.2 | 37.2% | 55% | 3.1 | 22.2x |
| xgb_reg_rank_nomom | 1951 | -0.9% | -0.030% [-0.287%, +0.262%] | -0.06 | -47.6% | 50.3% | 0.99 | 6.0 | 38.4% | 68% | 4.0 | 28.7x |
| xgb_reg_rank_novol | 1707 | -1.5% | -0.061% [-0.337%, +0.236%] | -0.11 | -62.6% | 50.8% | 0.97 | 5.9 | 37.6% | 59% | 3.5 | 25.1x |
| xgb_reg_rank_p10h14 | 1901 | -4.9% | -0.177% [-0.521%, +0.175%] | -0.31 | -90.6% | 53.3% | 0.93 | 5.2 | 36.3% | 58% | 3.9 | 28.1x |
| xgb_reg_rank_p3h5 | 1784 | -2.2% | -0.082% [-0.378%, +0.207%] | -0.17 | -35.4% | 49.2% | 0.96 | 6.2 | 39.8% | 65% | 3.7 | 26.3x |
| xgbrank_ndcg | 1820 | -13.3% | -0.499% [-1.027%, +0.053%] | -0.54 | -176.0% | 72.3% | 0.88 | 3.5 | 18.8% | 38% | 3.7 | 26.9x |
| SPY buy & hold | - | +15.0% | - | 0.86 | -33.7% | - | - | - | - | 100% | - | - |
| equal-weight panel buy & hold | - | +11.5% | - | 0.62 | -42.8% | - | - | - | - | 100% | - | - |

> Entry days in this era: 607 (every 4th session over 2431 sessions). Per **entry day** the books take xgb_reg_rank_from2016 2.06, bench_atr 2.85, bench_random 3.64 new positions; a live daily book would get four times as many chances to fill a free slot, so exposure, trades/week and turnover here are floors, not estimates.

> Books whose cumulative P&L exceeded the initial capital (would have been wiped out at fixed $8k sizing): `bench_atr`, `xgb3_rank`, `xgb_rank`, `xgbrank_ndcg`.

### Acceptance window 2025-09-01 → 2026-08-14 (every session)

Book returns are arithmetic on a **non-compounding** fixed-$8,000-a-slot book (cumulative P&L / initial capital, annualised by 252/sessions) because that is how the owner sizes. Buy-and-hold rows are compounded CAGR, which is the fair comparison for a fully invested index.

| book | trades | ann. ret on book | mean trade (95% CI) | Sharpe | max DD | win % | PF | hold | stop % | expo | trades/wk | turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **xgb_reg_rank_from2016** | 250 | +30.5% | +0.832% [+0.183%, +1.537%] | 2.51 | -7.6% | 57.6% | 1.47 | 5.3 | 30.4% | 78% | 5.1 | 36.2x |
| bench_atr | 253 | -18.5% | -0.513% [-2.115%, +0.783%] | -0.63 | -35.7% | 77.9% | 0.89 | 3.1 | 13.8% | 45% | 5.1 | 36.5x |
| bench_random | 297 | -3.9% | -0.095% [-0.595%, +0.328%] | -0.25 | -15.8% | 52.2% | 0.96 | 5.7 | 37.0% | 98% | 6.0 | 43.2x |
| bench_accel | 277 | -10.2% | -0.262% [-0.885%, +0.303%] | -0.48 | -16.5% | 63.2% | 0.92 | 3.7 | 31.8% | 59% | 5.6 | 40.0x |
| bench_mom_score | 207 | +2.5% | +0.084% [-1.050%, +1.255%] | 0.13 | -15.6% | 73.4% | 1.02 | 2.7 | 23.7% | 33% | 4.3 | 30.5x |
| bench_r5d_rev | 344 | +10.6% | +0.213% [-0.821%, +1.209%] | 0.35 | -27.8% | 71.8% | 1.06 | 4.1 | 13.1% | 80% | 6.9 | 49.4x |
| bench_rs1m | 279 | +23.8% | +0.590% [-0.557%, +1.626%] | 1.16 | -13.9% | 73.5% | 1.20 | 2.5 | 23.7% | 40% | 5.6 | 40.4x |
| bench_rvol21 | 206 | -21.6% | -0.718% [-2.440%, +1.062%] | -0.93 | -40.4% | 72.8% | 0.83 | 3.3 | 18.0% | 39% | 4.2 | 30.3x |
| logit_rank | 266 | -9.6% | -0.252% [-1.731%, +0.972%] | -0.32 | -25.7% | 78.2% | 0.94 | 2.9 | 18.4% | 46% | 5.5 | 39.2x |
| ridge_rank_all | 242 | -2.9% | -0.084% [-0.686%, +0.495%] | -0.18 | -14.8% | 49.6% | 0.96 | 6.5 | 30.6% | 91% | 4.9 | 35.2x |
| ridge_rank_core30 | 237 | -0.4% | -0.013% [-0.546%, +0.544%] | -0.03 | -12.6% | 42.2% | 0.99 | 6.7 | 39.7% | 92% | 4.8 | 34.3x |
| ridge_rank_core30_p10h14 | 283 | +4.2% | +0.114% [-0.503%, +0.702%] | 0.31 | -15.4% | 49.1% | 1.05 | 5.9 | 38.5% | 96% | 5.7 | 40.7x |
| ridge_rank_core8 | 153 | -6.4% | -0.286% [-0.821%, +0.393%] | -0.89 | -9.0% | 37.3% | 0.79 | 7.0 | 43.8% | 63% | 3.1 | 22.4x |
| ridge_rank_core8_p10h14 | 293 | +4.3% | +0.094% [-0.358%, +0.524%] | 0.30 | -11.7% | 52.6% | 1.05 | 5.7 | 35.8% | 97% | 6.0 | 42.6x |
| rule_m011_mom | 330 | +42.9% | +0.896% [-0.118%, +1.749%] | 2.21 | -15.2% | 71.8% | 1.32 | 2.4 | 26.4% | 47% | 6.7 | 48.1x |
| xgb3_rank | 272 | +11.8% | +0.295% [-1.535%, +1.725%] | 0.34 | -38.2% | 79.4% | 1.08 | 3.3 | 10.7% | 52% | 5.5 | 39.8x |
| xgb_rank | 299 | -18.3% | -0.426% [-2.107%, +1.190%] | -0.51 | -41.6% | 77.6% | 0.90 | 3.0 | 18.1% | 52% | 6.1 | 43.7x |
| xgb_reg_rank | 294 | +21.4% | +0.510% [+0.062%, +0.859%] | 1.42 | -9.5% | 55.8% | 1.26 | 5.5 | 32.7% | 93% | 5.9 | 42.1x |
| xgb_reg_rank_core30 | 310 | -0.5% | -0.005% [-0.915%, +0.825%] | -0.03 | -21.5% | 51.6% | 1.00 | 5.4 | 39.0% | 97% | 6.2 | 44.6x |
| xgb_reg_rank_floor | 295 | -1.6% | -0.045% [-0.905%, +0.657%] | -0.09 | -20.3% | 51.9% | 0.98 | 5.4 | 40.3% | 90% | 5.9 | 42.1x |
| xgb_reg_rank_from2009 | 243 | -3.4% | -0.094% [-0.478%, +0.371%] | -0.23 | -15.9% | 51.0% | 0.96 | 5.8 | 35.8% | 83% | 5.0 | 35.7x |
| xgb_reg_rank_nomom | 305 | +18.1% | +0.408% [-0.130%, +0.936%] | 1.11 | -11.3% | 52.5% | 1.20 | 5.4 | 35.1% | 94% | 6.1 | 43.9x |
| xgb_reg_rank_novol | 303 | +15.8% | +0.361% [-0.045%, +0.781%] | 0.93 | -9.1% | 56.8% | 1.17 | 5.4 | 34.3% | 94% | 6.1 | 43.3x |
| xgb_reg_rank_p10h14 | 319 | +24.9% | +0.547% [-0.188%, +1.227%] | 1.41 | -12.0% | 58.9% | 1.24 | 5.0 | 32.9% | 91% | 6.4 | 45.6x |
| xgb_reg_rank_p3h5 | 292 | +11.1% | +0.254% [-0.281%, +0.792%] | 0.72 | -11.9% | 54.5% | 1.13 | 5.5 | 35.6% | 93% | 5.9 | 42.3x |
| xgbrank_ndcg | 302 | -37.2% | -0.858% [-2.190%, +0.455%] | -1.12 | -46.9% | 76.2% | 0.81 | 3.2 | 15.6% | 55% | 6.1 | 43.6x |
| SPY buy & hold | - | +21.2% | - | 1.56 | -8.9% | - | - | - | - | 100% | - | - |
| equal-weight panel buy & hold | - | +28.3% | - | 1.63 | -9.2% | - | - | - | - | 100% | - | - |

## 4. Per year (champion vs the ATR benchmark)

| year | champ trades | champ ret on book | champ win % | champ mean trade | champ max DD | bench_atr ret | bench_atr mean trade |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2016 | 126 | -1.6% | 52% | +0.003% | -8% | -2.9% | -0.100% |
| 2017 | 151 | +14.4% | 62% | +0.613% | -8% | +5.3% | +0.178% |
| 2018 | 124 | -10.0% | 55% | -0.593% | -17% | -4.4% | -0.114% |
| 2019 | 146 | -15.2% | 55% | -0.680% | -26% | -3.2% | -0.186% |
| 2020 | 121 | -5.0% | 54% | -0.351% | -16% | -48.5% | -1.748% |
| 2021 | 101 | +3.4% | 57% | +0.211% | -8% | -35.4% | -1.500% |
| 2022 | 149 | -5.4% | 52% | -0.081% | -12% | -72.3% | -2.325% |
| 2023 | 112 | +5.9% | 49% | +0.127% | -8% | +6.8% | +0.042% |
| 2024 | 136 | +5.6% | 54% | +0.341% | -7% | -13.3% | -0.314% |
| 2025 | 68 | +0.8% | 49% | +0.281% | -6% | -22.1% | -1.241% |
| 2026 | 182 | +29.0% | 61% | +1.038% | -8% | +3.9% | -0.090% |

> 2025 mixes the sampled era (Jan–Aug entries) with the acceptance window (Sep–Dec entries); 2026 is acceptance only.

## 6. Sensitivity grid

*(grid for `xgb_reg_rank_from2016` not yet run)*

*(grid for `bench_atr` not yet run)*

## 8. Scenarios

| scenario | trades | win % | mean trade | book return | max DD | stop share | SPY |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2016-17 melt-up | 277 | 57% | +0.336% | +12.8% | -8% | +32% | +31.2% |
| 2018Q4 selloff | 26 | 62% | +0.183% | +2.0% | -5% | +35% | -14.0% |
| 2020 crash+rebound | 57 | 61% | -0.593% | -3.9% | -16% | +33% | -3.9% |
| 2021-22 speculative bust | 100 | 54% | -0.050% | +1.1% | -8% | +38% | +21.2% |
| 2022 bear | 149 | 52% | -0.081% | -5.4% | -12% | +38% | -18.6% |
| 2023-24 recovery | 248 | 52% | +0.244% | +11.5% | -8% | +37% | +58.2% |
| acceptance 2025-09>2026-08 | 250 | 58% | +0.832% | +29.8% | -8% | +30% | +21.1% |

**Stress: the worst 10 equal-weight-index sessions in each era, and the 10 sessions after each**

| era | mean book return on the worst EW sessions | mean book return over the next 10 sessions |
|---|---:|---:|
| sampled | -1.00% | -1.56% |
| accept | -0.19% | +3.04% |

<details><summary>sampled: the ten sessions</summary>

| date | EW index | book that day | book next 10 sessions |
|---|---:|---:|---:|
| 2020-03-16 | -12.88% | -4.31% | +4.07% |
| 2020-03-12 | -11.00% | +0.00% | -0.24% |
| 2020-03-18 | -10.60% | +0.00% | +4.74% |
| 2020-03-09 | -9.92% | -1.37% | -10.80% |
| 2020-06-11 | -7.53% | -1.58% | -1.52% |
| 2020-03-11 | -6.06% | -0.44% | -6.26% |
| 2020-04-01 | -6.05% | +0.68% | -1.91% |
| 2025-04-03 | -5.81% | -1.57% | -1.53% |
| 2025-04-04 | -5.03% | -0.64% | -1.49% |
| 2022-06-13 | -5.00% | -0.78% | -0.64% |

</details>

<details><summary>accept: the ten sessions</summary>

| date | EW index | book that day | book next 10 sessions |
|---|---:|---:|---:|
| 2025-10-10 | -3.11% | -1.41% | +0.86% |
| 2026-06-05 | -2.42% | +1.10% | -3.02% |
| 2026-02-05 | -2.14% | +0.33% | +6.16% |
| 2026-02-12 | -2.03% | +0.61% | +3.61% |
| 2026-03-12 | -2.03% | -1.46% | +1.01% |
| 2025-11-13 | -2.01% | -1.30% | +3.54% |
| 2026-03-20 | -1.99% | -0.35% | +4.89% |
| 2026-03-27 | -1.82% | +0.12% | +6.07% |
| 2025-11-17 | -1.80% | -0.30% | +4.70% |
| 2026-05-15 | -1.74% | +0.76% | +2.56% |

</details>

## 9. Monte Carlo

**(a) Calendar-month block resample of the daily book P&L → distribution of 12-month outcomes** (1,000 draws, months drawn with replacement)

| era | month blocks | median | 5th pct | 95th pct | P(<0) | P(<−10%) | P(>+20%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| sampled | 117 | -2.6% | -18.9% | +15.1% | 61% | 22% | 2% |
| accept | 12 | +30.0% | +4.7% | +57.7% | 2% | 0% | 76% |

**(b) Trade-level bootstrap of the 6–7 concurrent-trade plan at $8,000 a slot**

| era | trades/month assumed | median monthly P&L | 5th pct | 95th pct | P(losing month) | median 12-month P&L | P(losing year) |
|---|---:|---:|---:|---:|---:|---:|---:|
| sampled | 11 | $-15 | $-2,639 | $2,219 | 50% | $-952 | 57% |
| accept | 22 | $1,495 | $-1,304 | $4,289 | 19% | $17,588 | 0% |

## 10. Capacity

Share of picks where an $8,000 slot exceeds 0.1% (10bp) of the name's 20-day median dollar volume: **0.00%** — as expected, none: the $10M/day production floor already puts 10bp at $10,000. Median slot size is 0.43bp of the name's daily dollar volume; the single worst pick is 7.92bp. Capacity is not a constraint at this sizing; it would start to bind above roughly $80k a slot.

## 11. Rules the evidence supports

*(written after the grid completes — see state/LANE_B.md)*

---

Reproduce: `python3 code/b_backtest.py <config>` then `python3 code/b_grid.py <config>` then `python3 code/b_report.py <champion>`. Per-config JSON: `results/backtest_swing_<config>.json`.
