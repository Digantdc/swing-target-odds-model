# SWING TARGET ODDS MODEL (M-021) — SPEC v1.0 (2026-09-07)

## 0. The brief, refined (iteration 1 of the "refine the prompt" loop)

**Owner's ask, in his words:** swing trading, 6–7 concurrent positions of $5–10k, goal +3% to +10% per
trade inside 1–14 days, exit on the same day or up to 14 days later; wants a daily ML model (run at the open
or at the best measured time) that lists the top-10 names for the day; wants to know whether the Performance
tab's `Accel` column alone, or 1–4 week returns, or "good businesses" vs beaten-down/turnaround names
(META, IREN) is the right way to pick; wants the moonshot (M-001) discipline applied end to end
(train/test split, champion–challenger, sensitivity, back-test, scenario, out-of-time, correlation, feature
selection, calibration, monitoring, docs, platform); wants the data-window question (5/10/15/20 years)
and the holding-window question (is 1–14 days right?) answered empirically; his recent trades are
reference only — no force-fit.

**Refined into a model problem.**

| Element | Statement |
|---|---|
| Decision | Each US trading day before the open, choose ≤10 long names to enter at the open with a fixed plan: take profit at +T, stop at −1.5×ATR14, time-exit at H sessions. |
| Decision-maker / cadence | Owner; daily; the model is a *ranked candidate list*, sizing is his ($5–10k per name, 6–7 names). |
| Primary target (label) | `y_p5_h10` = 1 if the +5% target is touched (session high ≥ entry×1.05) **before** the stop (session low ≤ entry×(1−1.5·ATR14%)) within 10 sessions from the next open; 0 otherwise (stop first or time-out). Entry = next session open (`O1`). |
| Graded target | `plan_ret_p5_h10` = realised return of that plan net of 0.25% round-trip cost (used for NDCG and economics). |
| Sensitivity labels | T ∈ {3, 5, 10}% × H ∈ {5, 10, 14}; plus fixed −5% stop; plus same-day exit (`O1→C1`), close-to-close 10-session return and its SPY-relative version. The holding-window question is answered by the plan-return surface over (T, H). |
| Score consumed as | Ranks (top-10 of the day). Level probabilities are reported only if calibration passes G4; otherwise lift bands. |
| Scope | US primary listings in the repaired deep panel (3,351 names incl. 241 recovered delistings), ≥126 sessions history, close ≥ $2, 20-day median $vol ≥ $2M (train) / ≥ $10M (production floor). ETFs excluded. Out of scope: intraday timing, options, India. |
| Minimum useful performance (pre-registered honesty gates, evaluated on the walk-forward OOS years 2016–2025 and the untouched acceptance window 2025-09→2026-08, production-floored) | G-A: top-10/day precision (share hitting +5% first) ≥ 1.3× the cohort base rate in ≥ 8 of 10 OOS years. G-B: mean net plan return of the daily top-10 > 0 with a 95% month-block-bootstrap CI excluding 0 (pooled). G-C: beats the ATR%-rank benchmark on net plan return in ≥ 6 of 10 years **and** pooled CI lower bound above the benchmark's mean. If G-B fails: the model is declared a *capability ranker* (which names can travel), disclosed as such, and the platform verdict says "no directional edge". No gate-shopping. |
| Benchmarks (built first) | B0 random liquid name; B1 rank by ATR14%; B2 rank by rvol_21; B3 rank by `accel` (the owner's question); B4 rank by 1-month RS; B5 M-011 momentum-track rule (52w-high ≤8% & ATR≥5% & >50-DMA, ranked by RS 1m). |
| Tier | Materiality Medium (his 25% momentum sleeve, $50–70k deployed) × Complexity High (ML) → **Tier 2** (retrain quarterly, revalidate 12m, monitor monthly; daily freshness check). |

**What the priors already say (must be beaten, not ignored).** In this project: edge-lab ML on a
10-session direction label, 106 features, 7 families: test AUC 0.505 (nothing). Daily Picks gap analysis
(2018–2026, 2.1M name-days): no pre-open price/volume screen clears 2 s.e. of SPY-relative alpha at 5–10
sessions; P(touch +10% in 10 sessions) is 4% for <2.5%-ATR names and 48–62% for >9%-ATR names — the
right tail is a volatility property; gap-ups fade monotonically; gap-down 3–8% in an intact trend was the
one 2-s.e. edge (+1.14pp/10 sessions). Momentum inputs sign-flip out of sample. Hence: the honest
benchmark is ATR%-rank, and the ML has to add *selection inside the volatility tier* (which movers move
up before they move down) to be worth anything.

## 1. Data (TradingView-sourced, no Yahoo except the 241 owner-approved delisted names; no usage-billed calls)
- Prices: `../growth-model/data/ohlcv_repaired.parquet` (split-adjusted OHLCV, 1981→2026-09-04; ≥1,200
  names/yr from 1998, 2,300+ from 2015; volume present 98–99.7%). Refresh path for production:
  `../growth-model/code/exp/refresh_deep_panel.py` then the same for the repaired panel (code/refresh_panel.py).
- Benchmarks: `../sp500-dashboard/data/benchmarks.parquet` (SPY, QQQ, sector SPDRs, ^VIX; 2016-07→). Pre-2016
  regime features use panel-internal proxies (equal-weight index, breadth, dispersion).
- Sector: `../sp500-dashboard/data/universe.csv` (current GICS-11 by industry; not point-in-time — documented).
- Events (point-in-time by EDGAR acceptance timestamp): `../growth-model/data/edgar_8k_events.parquet`
  (8-K item 2.02 = results announced, 107k events, 1,584 panel names 2004→); Form 4 insider transactions
  `insider_trans.parquet` (filing_date).
- Known biases: survivorship partially repaired (241 delisted names; measured bound from M-001: precision is
  an upper bound by ~15–25% relative); sector not PIT; earnings dates unknown for ~half the names pre-2010.

## 2. Cohorts, eligibility, labels
- Formation dates: every 4th US trading day 1998-01→2025-08 (weekday rotates), plus EVERY trading day in the
  acceptance window 2025-09-01→2026-08-14 (labels matured by 2026-09-04). Scoring date: last settled session.
- Eligibility at formation: ≥126 sessions of history, close ≥ $2, 20-day median $vol ≥ $2M, non-ETF.
- Labels as in §0; ATR14% measured at formation; barriers checked on session highs/lows from `O1`;
  same-session double touch counts as stop-first (conservative); a name whose bars end inside the window
  (delisting) is settled at its last close (censoring flag kept).

## 3. Features (~75, point-in-time, price/volume/regime/events; within-date ranks for cross-sectional ones)
Returns r_1d…r_252d, r_12_1 · RS ranks rs_1w/1m/3m/6m, `accel`=rs_1m−rs_6m, mom_score · trend/position
(px_sma20/50/200, slopes, px_52wh/52wl/ath, 20d-high distance, rng52w_pos, days_since_52wh) · volatility
(atr_pct14, rvol_10/21/63/252, vol ratios, bbw_pct, Parkinson, gap vol, max/min ret 21, skew/kurt 63,
vol-of-vol, idio vol, beta) · candle (clv_1d, gap_1d, range_pct_1d, up-day share, streak) · volume (log_dv20,
rvol5, dv_ratio_5_60, up/down volume, OBV slope, Amihud, 3σ-volume days, days since max volume) · sector
(sector median r_5d/r_21d, name−sector, sector breadth, cs ranks of ATR and $vol) · regime (EW index
returns/vol/drawdown, breadth_50/200, dispersion, share up yesterday, new-highs share, SPY r_21d & VIX
2016→ with missing indicator) · events (days since last earnings 8-K, expected days to next = 91−since,
in-window flag, insider net buy 90d) · calendar (dow, month) · log price.
Expected sign and availability lag written per feature in `results/feature_dictionary.json`.

## 4. Protocol
- Walk-forward, expanding window, annual refits: OOS years 2016…2025; purge 14 sessions + embargo 21
  sessions at every boundary; acceptance window scored once by the model fitted through 2025-07.
- Training-window ablation on identical folds: train from 1998 / 2003 / 2009 / 2016 (answers 5/10/15/20y).
- Learners on identical folds: logit-on-ranks (baseline), RF (M-001 frozen config), XGBoost hist
  (classifier on y, regressor on plan return), XGBoost rank:ndcg grouped by date; benchmarks B0–B5.
- Hyperparameters frozen from M-001 unless a challenger needs a search (≤20 trials, logged in
  `experiments.log` before each run); seeds fixed (7); 3-seed variance on the champion.
- Metrics (per year and pooled, month-block bootstrap CIs): AUC/PR-AUC (screening); precision@10/day, lift,
  NDCG@10 graded by plan return, rank IC/ICIR; top-10 mean/median net plan return, hit/stop/timeout shares,
  MFE/MAE; SPY-relative; economics of the 6–7-name book (turnover, capacity at $10k/name); calibration
  (Brier skill, reliability by decile, top-decile ratio); PSI on ranks; CSCV PBO across configurations;
  deflated Sharpe on the daily top-10 book.
- Segments: ATR tier, sector, price bucket, size proxy, regime (EW 63d up/down, VIX tercile), day of week,
  earnings-window vs not, near-52w-high vs deep-drawdown (the "good business vs turnaround" question).
- Explainability: SHAP on the walk-forward champion; knock-out by block.

## 5. Lanes (all detached, checkpointed under state/; agents write only their own state/LANE_*.md)
Q (questions & trade forensics) · D (dataset) · H (harness + benchmarks + ablation + challengers) ·
F (feature audit) · B (backtest / sensitivity / scenario / Monte Carlo) · C (calibration + PBO) ·
V (independent 7-lane validation) · K (card + docs + monitoring + platform + daily job).

## 6. Outputs
`data/dataset_swing.parquet`, `results/dataset_meta.json`, `results/feature_dictionary.json`,
`results/walkforward_swing.json`, `results/feature_audit.json`, `results/backtest_swing.json`,
`results/calibration_swing.json`, `results/pbo_swing.json`, `results/scores_today.csv`, `MODEL_CARD.json`,
`docs/DEV_M-021_v1.md`, `docs/VAL_M-021_v1.md`, `docs/MON_M-021_2026-09.md`, platform entry M-021.
