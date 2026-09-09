# M-021 SWING TARGET ODDS MODEL — LANE B: BOOK BACKTEST, SENSITIVITY, SCENARIOS, MONTE CARLO

Generated 2026-09-08 06:35. Champion under test: **`xgb_rank_p10h14`** (chosen on the pre-registered walk-forward metric — pooled floored top-10 mean net plan return, SPEC §0 G-B/G-C — not on anything in this file).

## 1. Verdict

- **Does the champion book beat the ATR benchmark book?** NO — champion mean trade -0.232% (95% CI -0.735% to +0.315%) vs bench_atr -0.726%; the champion's CI lower bound does not clear the benchmark mean.
- **Does it make money at all?** NO — the 95% month-block bootstrap CI on the mean net trade includes zero. Annualised return on the $56,000 book: -6.0% (95% CI -18.3% to +7.7%).
- **Does it beat SPY?** SPY buy-and-hold over the same window returned +28.8% a year at Sharpe 0.86 and a -34% drawdown; the champion book returned -6.0% at Sharpe -0.25 and a -124% drawdown.
- **Deflated Sharpe** (Bailey–López de Prado, 43 logged trials): p = 0.000 — the probability the observed Sharpe is not the best of that many tries under the null. Below ~0.95 means the book is not distinguishable from the best of the noise.
- **Acceptance window (2025-09→2026-08, true daily cadence, scored once):** champion -1.8% on the book vs bench_atr -18.2%, random -3.8%, SPY +21.4%.

## 2. What is being simulated

The owner's actual book, not a portfolio abstraction: **7 slots x $8,000, whole shares**, entry at the next session open, exit on the plan (target +5%, stop atr1.5, time-out at 10 sessions), capital recycled the moment a slot frees. Fill assumptions come from the dataset's own label convention: a gap through the stop fills at the open, a target fills at max(target, open), a same-session double touch counts as the stop, and every trade carries a 0.25% round trip. Ranking is over the production-floored (>= $10M/day) names only, at most one new name per sector, and a name cannot be re-entered for 10 sessions after it exits. Daily P&L is marked to market on panel closes, so the Sharpe and the drawdown are path metrics, not closed-trade artefacts.

> **Cadence caveat.** 2016-2025 rows are every 4th session, so the sampled-era book only gets an entry opportunity every 4th session: exposure, trades/week and turnover are LOWER than a live daily book would deliver. The acceptance window (2025-09>2026-08) runs at the true daily cadence and is the honest cadence read.

> **Label replication.** All 36 (target x horizon x stop) outcome sets are recomputed from the raw panel with an exact copy of `build_dataset.plan()`. Against the dataset's own 1.5xATR labels: exit-session agreement 99.96%, return disagreement >1e-4 on 0.012% of 92,163 rows.

## 3. Primary cell — every book on the same dates

### 2016–2025 walk-forward OOS rows (entry days are every 4th session)

Book returns are arithmetic on a **non-compounding** fixed-$8,000-a-slot book (cumulative P&L / initial capital, annualised by 252/sessions) because that is how the owner sizes. Buy-and-hold rows are compounded CAGR, which is the fair comparison for a fully invested index.

| book | trades | ann. ret on book | mean trade (95% CI) | Sharpe | max DD | win % | PF | hold | stop % | expo | trades/wk | turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **xgb_rank_p10h14** | 1777 | -6.0% | -0.232% [-0.735%, +0.315%] | -0.25 | -124.2% | 73.5% | 0.94 | 3.5 | 18.9% | 36% | 3.6 | 26.2x |
| bench_atr | 1729 | -18.1% | -0.726% [-1.358%, -0.101%] | -0.75 | -217.4% | 72.8% | 0.84 | 3.6 | 16.9% | 36% | 3.6 | 25.5x |
| bench_random | 2207 | -0.5% | -0.016% [-0.245%, +0.245%] | -0.03 | -42.4% | 52.7% | 0.99 | 5.8 | 36.9% | 75% | 4.5 | 32.5x |
| bench_accel | 1950 | -6.5% | -0.235% [-0.650%, +0.152%] | -0.36 | -90.9% | 60.9% | 0.93 | 4.1 | 31.8% | 46% | 4.0 | 28.7x |
| bench_mom_score | 1606 | -9.9% | -0.424% [-0.888%, +0.045%] | -0.61 | -129.8% | 65.4% | 0.88 | 3.3 | 30.0% | 32% | 3.3 | 23.7x |
| bench_r5d_rev | 2157 | -3.9% | -0.134% [-0.566%, +0.301%] | -0.18 | -103.8% | 66.3% | 0.96 | 4.6 | 19.7% | 58% | 4.4 | 31.8x |
| bench_rs1m | 1949 | -7.9% | -0.285% [-0.666%, +0.075%] | -0.45 | -107.5% | 64.0% | 0.92 | 3.4 | 31.5% | 39% | 4.0 | 28.8x |
| bench_rvol21 | 1687 | -9.8% | -0.412% [-0.951%, +0.134%] | -0.45 | -152.1% | 70.7% | 0.90 | 3.8 | 19.6% | 37% | 3.5 | 24.8x |
| logit_rank | 1780 | -4.0% | -0.155% [-0.707%, +0.424%] | -0.17 | -108.5% | 71.8% | 0.96 | 3.3 | 21.7% | 35% | 3.7 | 26.3x |
| rf_rank | 1743 | -18.8% | -0.742% [-1.281%, -0.176%] | -0.80 | -220.8% | 70.9% | 0.83 | 3.5 | 20.7% | 36% | 3.6 | 25.7x |
| ridge_rank_all | 1704 | +2.6% | +0.104% [-0.164%, +0.438%] | 0.23 | -27.0% | 49.9% | 1.06 | 6.5 | 36.2% | 65% | 3.5 | 25.2x |
| ridge_rank_core30 | 1741 | +0.9% | +0.034% [-0.208%, +0.281%] | 0.09 | -36.3% | 46.1% | 1.02 | 6.7 | 41.7% | 68% | 3.6 | 25.5x |
| ridge_rank_core30_p10h14 | 2092 | -1.2% | -0.039% [-0.310%, +0.221%] | -0.09 | -66.1% | 48.2% | 0.98 | 5.7 | 40.5% | 70% | 4.3 | 30.8x |
| ridge_rank_core8 | 1313 | -1.6% | -0.085% [-0.276%, +0.112%] | -0.26 | -26.1% | 44.0% | 0.93 | 7.0 | 42.8% | 54% | 2.7 | 19.3x |
| ridge_rank_core8_p10h14 | 1943 | +0.0% | -0.001% [-0.242%, +0.239%] | 0.00 | -48.5% | 50.0% | 1.00 | 6.1 | 37.8% | 69% | 4.0 | 28.6x |
| rule_m011_mom | 1845 | -8.9% | -0.327% [-0.720%, +0.014%] | -0.56 | -99.5% | 59.4% | 0.89 | 3.9 | 35.4% | 42% | 3.8 | 27.2x |
| xgb3_rank | 1799 | -11.5% | -0.441% [-1.040%, +0.129%] | -0.48 | -166.7% | 72.0% | 0.89 | 3.7 | 17.6% | 40% | 3.7 | 26.5x |
| xgb_rank | 1818 | -13.9% | -0.531% [-1.133%, -0.004%] | -0.56 | -172.3% | 72.1% | 0.88 | 3.5 | 20.5% | 37% | 3.7 | 26.9x |
| xgb_rank_floor | 1806 | -12.0% | -0.451% [-1.026%, +0.061%] | -0.49 | -162.7% | 72.2% | 0.89 | 3.4 | 21.2% | 37% | 3.7 | 26.7x |
| xgb_rank_from2003 | 1808 | -17.6% | -0.666% [-1.270%, -0.092%] | -0.71 | -186.8% | 71.7% | 0.85 | 3.4 | 20.5% | 37% | 3.7 | 26.7x |
| xgb_rank_from2009 | 1777 | -9.7% | -0.382% [-0.951%, +0.179%] | -0.40 | -148.0% | 72.5% | 0.91 | 3.5 | 19.5% | 37% | 3.7 | 26.3x |
| xgb_rank_from2016 | 1726 | -7.4% | -0.305% [-0.736%, +0.155%] | -0.33 | -101.5% | 71.4% | 0.93 | 3.7 | 20.3% | 38% | 3.5 | 25.5x |
| xgb_rank_from2021 | 1557 | -3.4% | -0.150% [-0.578%, +0.256%] | -0.18 | -86.9% | 62.3% | 0.95 | 4.7 | 28.4% | 43% | 3.2 | 23.0x |
| xgb_rank_nomom | 1820 | -15.1% | -0.577% [-1.152%, -0.065%] | -0.62 | -173.4% | 71.4% | 0.87 | 3.5 | 20.4% | 37% | 3.7 | 26.9x |
| xgb_rank_novol | 1915 | -10.9% | -0.396% [-0.912%, +0.054%] | -0.47 | -129.6% | 71.6% | 0.90 | 3.4 | 21.7% | 38% | 3.9 | 28.3x |
| xgb_rank_p3h5 | 1959 | -6.0% | -0.201% [-0.704%, +0.242%] | -0.24 | -102.4% | 72.7% | 0.95 | 3.2 | 21.4% | 37% | 4.0 | 29.0x |
| xgb_raw | 1736 | -5.0% | -0.196% [-0.697%, +0.329%] | -0.21 | -95.4% | 73.6% | 0.95 | 3.5 | 17.3% | 36% | 3.6 | 25.6x |
| xgb_reg_rank | 1721 | +0.9% | +0.035% [-0.230%, +0.329%] | 0.07 | -27.3% | 52.0% | 1.02 | 6.1 | 37.1% | 62% | 3.5 | 25.3x |
| xgb_reg_rank_core30 | 1998 | -1.4% | -0.048% [-0.355%, +0.274%] | -0.10 | -58.9% | 49.7% | 0.98 | 6.1 | 38.3% | 72% | 4.1 | 29.4x |
| xgb_reg_rank_floor | 1776 | -0.1% | -0.004% [-0.270%, +0.301%] | -0.01 | -44.0% | 49.7% | 1.00 | 5.9 | 37.9% | 61% | 3.7 | 26.2x |
| xgb_reg_rank_from2009 | 1510 | +0.4% | +0.020% [-0.228%, +0.296%] | 0.04 | -27.5% | 50.5% | 1.01 | 6.2 | 37.2% | 55% | 3.1 | 22.2x |
| xgb_reg_rank_from2016 | 1252 | -1.8% | -0.096% [-0.449%, +0.250%] | -0.16 | -39.3% | 53.9% | 0.96 | 5.7 | 34.1% | 42% | 2.6 | 18.4x |
| xgb_reg_rank_nomom | 1951 | -0.9% | -0.030% [-0.287%, +0.262%] | -0.06 | -47.6% | 50.3% | 0.99 | 6.0 | 38.4% | 68% | 4.0 | 28.7x |
| xgb_reg_rank_novol | 1707 | -1.5% | -0.061% [-0.337%, +0.236%] | -0.11 | -62.6% | 50.8% | 0.97 | 5.9 | 37.6% | 59% | 3.5 | 25.1x |
| xgb_reg_rank_p10h14 | 1901 | -4.9% | -0.177% [-0.521%, +0.175%] | -0.31 | -90.6% | 53.3% | 0.93 | 5.2 | 36.3% | 58% | 3.9 | 28.1x |
| xgb_reg_rank_p3h5 | 1784 | -2.2% | -0.082% [-0.378%, +0.207%] | -0.17 | -35.4% | 49.2% | 0.96 | 6.2 | 39.8% | 65% | 3.7 | 26.3x |
| xgbrank_ndcg | 1820 | -13.3% | -0.499% [-1.027%, +0.053%] | -0.54 | -176.0% | 72.3% | 0.88 | 3.5 | 18.8% | 38% | 3.7 | 26.9x |
| SPY buy & hold | - | +15.1% | - | 0.86 | -33.7% | - | - | - | - | 100% | - | - |
| equal-weight panel buy & hold | - | +11.5% | - | 0.62 | -42.8% | - | - | - | - | 100% | - | - |

> Entry days in this era: 607 (every 4th session over 2435 sessions). Per **entry day** the books take xgb_rank_p10h14 2.93, bench_atr 2.85, bench_random 3.64 new positions; a live daily book would get four times as many chances to fill a free slot, so exposure, trades/week and turnover here are floors, not estimates.

> Books whose cumulative P&L exceeded the initial capital (would have been wiped out at fixed $8k sizing): `bench_atr`, `rf_rank`, `xgb3_rank`, `xgb_rank`, `xgb_rank_floor`, `xgb_rank_from2003`, `xgb_rank_from2009`, `xgb_rank_nomom`, `xgb_rank_novol`, `xgbrank_ndcg`.

### Acceptance window 2025-09-01 → 2026-08-14 (every session)

Book returns are arithmetic on a **non-compounding** fixed-$8,000-a-slot book (cumulative P&L / initial capital, annualised by 252/sessions) because that is how the owner sizes. Buy-and-hold rows are compounded CAGR, which is the fair comparison for a fully invested index.

| book | trades | ann. ret on book | mean trade (95% CI) | Sharpe | max DD | win % | PF | hold | stop % | expo | trades/wk | turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **xgb_rank_p10h14** | 265 | -1.8% | -0.049% [-1.596%, +1.514%] | -0.05 | -38.3% | 78.9% | 0.99 | 3.0 | 17.0% | 47% | 5.5 | 39.2x |
| bench_atr | 253 | -18.5% | -0.513% [-2.115%, +0.783%] | -0.63 | -35.7% | 77.9% | 0.89 | 3.1 | 13.8% | 45% | 5.1 | 36.5x |
| bench_random | 297 | -3.9% | -0.095% [-0.595%, +0.328%] | -0.25 | -15.8% | 52.2% | 0.96 | 5.7 | 37.0% | 98% | 6.0 | 43.2x |
| bench_accel | 277 | -10.2% | -0.262% [-0.885%, +0.303%] | -0.48 | -16.5% | 63.2% | 0.92 | 3.7 | 31.8% | 59% | 5.6 | 40.0x |
| bench_mom_score | 207 | +2.5% | +0.084% [-1.050%, +1.255%] | 0.13 | -15.6% | 73.4% | 1.02 | 2.7 | 23.7% | 33% | 4.3 | 30.5x |
| bench_r5d_rev | 344 | +10.6% | +0.213% [-0.821%, +1.209%] | 0.35 | -27.8% | 71.8% | 1.06 | 4.1 | 13.1% | 80% | 6.9 | 49.4x |
| bench_rs1m | 279 | +23.8% | +0.590% [-0.557%, +1.626%] | 1.16 | -13.9% | 73.5% | 1.20 | 2.5 | 23.7% | 40% | 5.6 | 40.4x |
| bench_rvol21 | 206 | -21.6% | -0.718% [-2.440%, +1.062%] | -0.93 | -40.4% | 72.8% | 0.83 | 3.3 | 18.0% | 39% | 4.2 | 30.3x |
| logit_rank | 266 | -9.6% | -0.252% [-1.731%, +0.972%] | -0.32 | -25.7% | 78.2% | 0.94 | 2.9 | 18.4% | 46% | 5.5 | 39.2x |
| rf_rank | 267 | -32.1% | -0.840% [-2.220%, +0.496%] | -1.00 | -59.8% | 76.8% | 0.82 | 3.1 | 17.6% | 48% | 5.4 | 38.6x |
| ridge_rank_all | 242 | -2.9% | -0.084% [-0.686%, +0.495%] | -0.18 | -14.8% | 49.6% | 0.96 | 6.5 | 30.6% | 91% | 4.9 | 35.2x |
| ridge_rank_core30 | 237 | -0.4% | -0.013% [-0.546%, +0.544%] | -0.03 | -12.6% | 42.2% | 0.99 | 6.7 | 39.7% | 92% | 4.8 | 34.3x |
| ridge_rank_core30_p10h14 | 283 | +4.2% | +0.114% [-0.503%, +0.702%] | 0.31 | -15.4% | 49.1% | 1.05 | 5.9 | 38.5% | 96% | 5.7 | 40.7x |
| ridge_rank_core8 | 153 | -6.4% | -0.286% [-0.821%, +0.393%] | -0.89 | -9.0% | 37.3% | 0.79 | 7.0 | 43.8% | 63% | 3.1 | 22.4x |
| ridge_rank_core8_p10h14 | 293 | +4.3% | +0.094% [-0.358%, +0.524%] | 0.30 | -11.7% | 52.6% | 1.05 | 5.7 | 35.8% | 97% | 6.0 | 42.6x |
| rule_m011_mom | 330 | +42.9% | +0.896% [-0.118%, +1.749%] | 2.21 | -15.2% | 71.8% | 1.32 | 2.4 | 26.4% | 47% | 6.7 | 48.1x |
| xgb3_rank | 272 | +11.8% | +0.295% [-1.535%, +1.725%] | 0.34 | -38.2% | 79.4% | 1.08 | 3.3 | 10.7% | 52% | 5.5 | 39.8x |
| xgb_rank | 299 | -18.3% | -0.426% [-2.107%, +1.190%] | -0.51 | -41.6% | 77.6% | 0.90 | 3.0 | 18.1% | 52% | 6.1 | 43.7x |
| xgb_rank_floor | 284 | -34.3% | -0.830% [-2.432%, +0.691%] | -1.05 | -59.8% | 74.6% | 0.82 | 3.1 | 16.9% | 50% | 5.7 | 41.3x |
| xgb_rank_from2003 | 291 | -45.4% | -1.073% [-3.104%, +0.705%] | -1.26 | -58.8% | 74.9% | 0.78 | 3.0 | 19.6% | 52% | 5.9 | 42.5x |
| xgb_rank_from2009 | 275 | -32.2% | -0.811% [-2.627%, +0.714%] | -0.94 | -51.2% | 76.0% | 0.83 | 3.3 | 16.4% | 51% | 5.5 | 39.7x |
| xgb_rank_from2016 | 280 | -54.6% | -1.325% [-2.771%, -0.044%] | -1.66 | -58.4% | 74.6% | 0.74 | 3.0 | 18.6% | 50% | 5.8 | 41.4x |
| xgb_rank_from2021 | 287 | -41.3% | -0.980% [-2.531%, +0.463%] | -1.19 | -58.1% | 74.6% | 0.80 | 3.0 | 19.5% | 50% | 5.9 | 42.3x |
| xgb_rank_nomom | 289 | -11.8% | -0.286% [-1.065%, +0.579%] | -0.35 | -31.0% | 77.5% | 0.93 | 2.9 | 17.0% | 49% | 5.9 | 42.2x |
| xgb_rank_novol | 329 | -1.6% | -0.038% [-1.863%, +1.330%] | -0.05 | -42.5% | 78.7% | 0.99 | 2.9 | 16.7% | 55% | 6.6 | 47.7x |
| xgb_rank_p3h5 | 315 | -32.3% | -0.707% [-2.387%, +0.633%] | -0.91 | -52.4% | 74.6% | 0.85 | 3.0 | 19.0% | 55% | 6.4 | 46.0x |
| xgb_raw | 290 | -21.0% | -0.506% [-2.299%, +1.139%] | -0.61 | -51.4% | 76.9% | 0.89 | 3.2 | 14.8% | 54% | 5.8 | 41.9x |
| xgb_reg_rank | 294 | +21.4% | +0.510% [+0.062%, +0.859%] | 1.42 | -9.5% | 55.8% | 1.26 | 5.5 | 32.7% | 93% | 5.9 | 42.1x |
| xgb_reg_rank_core30 | 310 | -0.5% | -0.005% [-0.915%, +0.825%] | -0.03 | -21.5% | 51.6% | 1.00 | 5.4 | 39.0% | 97% | 6.2 | 44.6x |
| xgb_reg_rank_floor | 295 | -1.6% | -0.045% [-0.905%, +0.657%] | -0.09 | -20.3% | 51.9% | 0.98 | 5.4 | 40.3% | 90% | 5.9 | 42.1x |
| xgb_reg_rank_from2009 | 243 | -3.4% | -0.094% [-0.478%, +0.371%] | -0.23 | -15.9% | 51.0% | 0.96 | 5.8 | 35.8% | 83% | 5.0 | 35.7x |
| xgb_reg_rank_from2016 | 250 | +30.5% | +0.832% [+0.183%, +1.537%] | 2.51 | -7.6% | 57.6% | 1.47 | 5.3 | 30.4% | 78% | 5.1 | 36.2x |
| xgb_reg_rank_nomom | 305 | +18.1% | +0.408% [-0.130%, +0.936%] | 1.11 | -11.3% | 52.5% | 1.20 | 5.4 | 35.1% | 94% | 6.1 | 43.9x |
| xgb_reg_rank_novol | 303 | +15.8% | +0.361% [-0.045%, +0.781%] | 0.93 | -9.1% | 56.8% | 1.17 | 5.4 | 34.3% | 94% | 6.1 | 43.3x |
| xgb_reg_rank_p10h14 | 319 | +24.9% | +0.547% [-0.188%, +1.227%] | 1.41 | -12.0% | 58.9% | 1.24 | 5.0 | 32.9% | 91% | 6.4 | 45.6x |
| xgb_reg_rank_p3h5 | 292 | +11.1% | +0.254% [-0.281%, +0.792%] | 0.72 | -11.9% | 54.5% | 1.13 | 5.5 | 35.6% | 93% | 5.9 | 42.3x |
| xgbrank_ndcg | 302 | -37.2% | -0.858% [-2.190%, +0.455%] | -1.12 | -46.9% | 76.2% | 0.81 | 3.2 | 15.6% | 55% | 6.1 | 43.6x |
| SPY buy & hold | - | +22.4% | - | 1.63 | -8.9% | - | - | - | - | 100% | - | - |
| equal-weight panel buy & hold | - | +29.3% | - | 1.68 | -9.2% | - | - | - | - | 100% | - | - |

## 4. Per year (champion vs the ATR benchmark)

| year | champ trades | champ ret on book | champ win % | champ mean trade | champ max DD | bench_atr ret | bench_atr mean trade |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2016 | 157 | -7.3% | 73% | -0.252% | -17% | -2.9% | -0.100% |
| 2017 | 168 | -4.7% | 65% | -0.269% | -12% | +5.3% | +0.178% |
| 2018 | 174 | +5.4% | 72% | +0.302% | -20% | -4.4% | -0.114% |
| 2019 | 170 | -6.1% | 69% | -0.280% | -29% | -3.2% | -0.186% |
| 2020 | 210 | +39.5% | 78% | +1.327% | -21% | -48.5% | -1.748% |
| 2021 | 205 | -41.9% | 73% | -1.484% | -52% | -35.4% | -1.500% |
| 2022 | 206 | -59.4% | 68% | -2.099% | -77% | -72.3% | -2.325% |
| 2023 | 198 | +38.2% | 83% | +1.166% | -15% | +6.8% | +0.042% |
| 2024 | 183 | -17.4% | 75% | -0.373% | -28% | -13.3% | -0.314% |
| 2025 | 104 | -8.7% | 79% | -0.329% | -26% | -22.1% | -1.241% |
| 2026 | 161 | +6.9% | 79% | +0.133% | -31% | +3.9% | -0.090% |

> 2025 mixes the sampled era (Jan–Aug entries) with the acceptance window (Sep–Dec entries); 2026 is acceptance only.

## 6. Sensitivity grid

*(grid for `xgb_rank_p10h14` not yet run)*

*(grid for `bench_atr` not yet run)*

## 8. Scenarios

| scenario | trades | win % | mean trade | book return | max DD | stop share | SPY |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2016-17 melt-up | 325 | 69% | -0.261% | -12.0% | -20% | +24% | +31.2% |
| 2018Q4 selloff | 43 | 63% | -1.458% | -10.8% | -15% | +28% | -14.0% |
| 2020 crash+rebound | 84 | 76% | +0.919% | +17.3% | -20% | +19% | -3.9% |
| 2021-22 speculative bust | 200 | 71% | -1.772% | -51.6% | -56% | +17% | +21.2% |
| 2022 bear | 206 | 68% | -2.099% | -59.4% | -77% | +23% | -18.6% |
| 2023-24 recovery | 381 | 79% | +0.427% | +20.7% | -34% | +14% | +58.2% |
| acceptance 2025-09>2026-08 | 265 | 79% | -0.049% | -1.8% | -38% | +17% | +21.1% |

**Stress: the worst 10 equal-weight-index sessions in each era, and the 10 sessions after each**

| era | mean book return on the worst EW sessions | mean book return over the next 10 sessions |
|---|---:|---:|
| sampled | -1.47% | +4.11% |
| accept | -3.58% | +1.25% |

<details><summary>sampled: the ten sessions</summary>

| date | EW index | book that day | book next 10 sessions |
|---|---:|---:|---:|
| 2020-03-16 | -12.88% | -3.48% | +7.43% |
| 2020-03-12 | -11.00% | -1.73% | +6.13% |
| 2020-03-18 | -10.60% | -1.73% | +9.43% |
| 2020-03-09 | -9.92% | -3.15% | -0.94% |
| 2020-06-11 | -7.53% | +1.81% | +5.52% |
| 2020-03-11 | -6.06% | -2.17% | +2.36% |
| 2020-04-01 | -6.05% | -0.34% | +4.54% |
| 2025-04-03 | -5.81% | -0.93% | +2.24% |
| 2025-04-04 | -5.03% | +0.00% | +1.86% |
| 2022-06-13 | -5.00% | -2.97% | +2.50% |

</details>

<details><summary>accept: the ten sessions</summary>

| date | EW index | book that day | book next 10 sessions |
|---|---:|---:|---:|
| 2025-10-10 | -3.11% | -5.13% | +2.81% |
| 2026-06-05 | -2.42% | -4.05% | +4.45% |
| 2026-02-05 | -2.14% | -6.23% | -9.36% |
| 2026-02-12 | -2.03% | -4.04% | +0.46% |
| 2026-03-12 | -2.03% | -2.92% | -1.89% |
| 2025-11-13 | -2.01% | -5.24% | -1.57% |
| 2026-03-20 | -1.99% | -3.15% | -3.70% |
| 2026-03-27 | -1.82% | -2.69% | +6.81% |
| 2025-11-17 | -1.80% | -0.43% | -0.55% |
| 2026-05-15 | -1.74% | -1.94% | +15.08% |

</details>

## 9. Monte Carlo

**(a) Calendar-month block resample of the daily book P&L → distribution of 12-month outcomes** (1,000 draws, months drawn with replacement)

| era | month blocks | median | 5th pct | 95th pct | P(<0) | P(<−10%) | P(>+20%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| sampled | 117 | -5.7% | -41.0% | +30.8% | 61% | 42% | 12% |
| accept | 12 | -0.3% | -50.7% | +46.6% | 50% | 40% | 24% |

**(b) Trade-level bootstrap of the 6–7 concurrent-trade plan at $8,000 a slot**

| era | trades/month assumed | median monthly P&L | 5th pct | 95th pct | P(losing month) | median 12-month P&L | P(losing year) |
|---|---:|---:|---:|---:|---:|---:|---:|
| sampled | 16 | $-176 | $-5,850 | $4,554 | 52% | $-3,320 | 62% |
| accept | 24 | $-81 | $-7,665 | $7,002 | 51% | $-1,502 | 54% |

## 10. Capacity

Share of picks where an $8,000 slot exceeds 0.1% (10bp) of the name's 20-day median dollar volume: **0.00%** — as expected, none: the $10M/day production floor already puts 10bp at $10,000. Median slot size is 1.25bp of the name's daily dollar volume; the single worst pick is 7.96bp. Capacity is not a constraint at this sizing; it would start to bind above roughly $80k a slot.

## 11. Rules the evidence supports

*(written after the grid completes — see state/LANE_B.md)*

---

Reproduce: `python3 code/b_backtest.py <config>` then `python3 code/b_grid.py <config>` then `python3 code/b_report.py <champion>`. Per-config JSON: `results/backtest_swing_<config>.json`.
