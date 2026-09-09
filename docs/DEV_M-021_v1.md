# Model Development Document — Swing Target Odds Model (M-021), version 1

Owner/developer: Digant (built with Claude) · date: 2026-09-07 · tier: 2 (materiality Medium × complexity High) · status: development → validation ·
data snapshot: `data/panel.parquet` ending 2026-09-04, dataset built 2026-09-07 18:51 · code: `code/build_dataset.py`, `code/wf_swing.py`, `code/score_today.py`, `code/monitor.py`, `code/run_daily.sh` ·
this document describes `data/dataset_swing.parquet`, `results/walkforward_swing.json`, `results/feature_audit.json`, `results/backtest_swing_*.json`, `results/calibration_swing.json`, `results/pbo_swing.json`, `results/scores_today.csv`.

## 1. Purpose, decision and use boundary
**Decision.** Every US trading day, before the open, the owner chooses up to 10 long names to enter at the open under a fixed plan — take profit at +5%, stop at −1.5×ATR14, time exit after 10 sessions — sized $5–10k each, 6–7 concurrent positions in his 25% momentum sleeve. The model ranks the eligible universe for that plan; the owner takes the top of the ranked list subject to the screen (liquidity floor, no earnings expected inside the window, price ≥ $5) and his own judgement on entry timing.
**What changes when the score changes.** A name moving from the 50th to the 1st percentile of the daily rank moves from "not considered" to "one of tomorrow's ten candidates". Example: on the last settled session the top of the list is the set of names the owner would enter at tomorrow's open; a name that drops out of the top-10 the next day is simply not entered — open positions are managed by the plan, not by the score.
**Out of scope.** Intraday timing (daily bars only), options, India and other markets, names under $10M/day, holding periods beyond 14 sessions, and any level probability (see §11 — the score is consumed as a rank).

## 2. Business need and materiality
The owner already trades this way (6–7 trades/week, +3–10% targets, 1–14 day holds) from a discretionary read of the dashboard's Performance tab. This project's prior tests found that no pre-open price/volume screen at a 5–10 session horizon cleared two standard errors of SPY-relative alpha, and that the right tail (+10% touched in 10 sessions) is a volatility property (4% for <2.5%-ATR names, 48–62% for >9%-ATR names). The need is therefore a ranker that beats the volatility rank on the *economics* of the plan (net plan return of the daily top-10), not on hit rate alone. Exposure: ~$56k deployed at any time in a $5–10k-per-name book; a wrong list costs a few hundred dollars a day; a systematically wrong list costs the sleeve. Materiality Medium × complexity High (ML) → **Tier 2**: retrain quarterly, revalidate every 12 months, monitor daily (freshness) and monthly (outcomes).

## 3. Data and lineage
| source | provider / file | fields | span | refresh | point-in-time treatment |
|---|---|---|---|---|---|
| Daily OHLCV, US listings incl. recovered delistings | TradingView (websocket + scanner) via M-001's repaired deep panel → `data/panel.parquet` | open, high, low, close, volume; split-adjusted | 1981→2026-09-04 (≥1,178 names/yr from 1998, 2,300+ from 2015) | nightly (dashboard 06:15 SGT close job → `code/refresh_panel.py`) | bar date = session date; features use bars ≤ formation date only |
| Benchmarks | `sp500-dashboard/data/benchmarks.parquet` (SPY, ^VIX) | close | 2016-07→ | nightly | ≤ formation date; NaN before 2016 with a missing indicator |
| Sector | `sp500-dashboard/data/universe.csv` | GICS-11 by industry | current snapshot | nightly | **not point-in-time** (documented limitation; sector rarely changes) |
| Earnings events | SEC EDGAR 8-K item 2.02 (`growth-model/data/edgar_8k_events.parquet`) | acceptance timestamp | 2004→ (1,584 panel names) | monthly pull | known if accepted by end of the formation day (ET) |
| Insider transactions | SEC Form 4 (`growth-model/data/insider_trans.parquet`) | filing date, code P/S, value | 2016→ | monthly pull | by filing date |
No Yahoo data except the 241 owner-approved delisted names recovered by M-001; no usage-billed calls. One row was traced by hand from the raw panel (IVZ, formation 2014-02-10): entry open, ATR stop, first-touch logic, plan return and MFE all matched to 5 decimals (`state/smoke.log`).
Row counts: 3,161,755 rows, 3,271 names, 1,995 formation dates (1998-01-02 → 2026-09-04); 3,119,004 matured. Rows by year in §5.

## 4. Exclusions and filters
| filter (in order) | rows remaining | rationale |
|---|---|---|
| panel symbols (US, incl. 241 recovered delistings) | 3,351 | universe |
| ETF / index lines removed | 29 | not a stock |
| candidate rows = formation dates x names with a bar that day | 4,257,666 | 1,995 formation dates |
| history >= 126 sessions | 4,154,195 | features need 6 months of bars (new listings enter after ~6 months) |
| close >= $2 | 4,024,395 | sub-$2 names: spreads and manipulation dominate the plan |
| 20-day median dollar volume >= $2M | 3,161,842 | training floor; production floor is $10M/day |
| next-session open exists (entry possible) | 3,161,755 | delisted at formation -> no trade |

Consequence: the model is valid for US-listed common stocks with ≥6 months of history, price ≥ $2 and ≥$2M/day traded; it is *used* only above $10M/day (production floor), price ≥ $5, and outside expected earnings windows. All filters apply identically at scoring time.

## 5. Target definition and horizon
**Primary label.** `y_p5_h10` = 1 if, entering at the next session's open, the session high reaches entry × 1.05 *before* any session low reaches entry × (1 − 1.5 × ATR14%/close) within 10 sessions; 0 if the stop is touched first or neither is touched by the close of session 10 (time exit). A same-session double touch is scored stop-first (conservative). The graded target `plan_ret_p5_h10` is the realised return of that plan net of a 0.25% round trip (10bp slippage each way + commission), with a gap-through-stop filled at the open and a limit target filled at max(target, open). Names whose bars end inside the window (delisting) settle at the last close. This is the owner's own trade plan written as a label (SPEC §0); a close-to-close return would answer a different question (he exits on touch, not on the close).
**Why 10 sessions / +5%.** The owner's stated window is 1–14 days and 3–10%; the plan surface over T ∈ {3,5,10}% × H ∈ {5,10,14} is a pre-registered sensitivity (Lane Q §Q4 and the label-variant configurations), and the primary point is the middle of his range.
**Base rates (matured rows, all eligible names):**
| year | rows | P(+3%/5) | P(+5%/10) | P(+10%/14) | mean net plan ret +5%/10 |
|---|---|---|---|---|---|
| 2000 | 36,615 | 58.1% | 52.2% | 34.4% | -0.35% |
| 2001 | 39,340 | 53.5% | 46.0% | 26.7% | -0.12% |
| 2002 | 43,684 | 49.8% | 41.2% | 21.3% | -0.44% |
| 2003 | 47,157 | 44.5% | 39.1% | 20.0% | +0.40% |
| 2004 | 55,366 | 36.9% | 31.4% | 13.7% | -0.07% |
| 2005 | 61,179 | 36.1% | 30.5% | 13.8% | +0.01% |
| 2006 | 68,028 | 35.9% | 29.9% | 13.3% | -0.17% |
| 2007 | 75,510 | 40.2% | 33.5% | 14.9% | -0.28% |
| 2008 | 75,868 | 55.7% | 47.7% | 28.6% | -1.01% |
| 2009 | 71,686 | 56.9% | 51.3% | 33.3% | +0.05% |
| 2010 | 76,264 | 43.3% | 38.7% | 18.6% | +0.16% |
| 2011 | 81,063 | 43.7% | 37.3% | 18.5% | -0.26% |
| 2012 | 81,239 | 35.7% | 29.5% | 12.8% | -0.18% |
| 2013 | 87,432 | 35.8% | 30.5% | 12.5% | +0.26% |
| 2014 | 95,713 | 32.9% | 26.6% | 10.9% | -0.26% |
| 2015 | 100,692 | 34.7% | 27.3% | 11.3% | -0.65% |
| 2016 | 103,957 | 41.8% | 36.1% | 18.1% | +0.20% |
| 2017 | 109,735 | 32.8% | 28.3% | 12.6% | +0.05% |
| 2018 | 117,798 | 38.6% | 31.1% | 13.7% | -0.46% |
| 2019 | 119,648 | 41.3% | 34.7% | 16.5% | +0.21% |
| 2020 | 126,670 | 53.8% | 49.2% | 32.9% | -0.08% |
| 2021 | 143,174 | 47.2% | 39.7% | 21.1% | -0.33% |
| 2022 | 148,205 | 51.9% | 44.4% | 24.0% | -0.59% |
| 2023 | 148,030 | 47.2% | 40.6% | 21.9% | -0.09% |
| 2024 | 157,123 | 44.7% | 39.0% | 21.2% | -0.11% |
| 2025 | 346,574 | 49.6% | 43.0% | 24.9% | +0.02% |
| 2026 | 497,498 | 56.8% | 49.3% | 29.8% | +0.10% |

Reading: the unconditional plan is close to zero or negative net of costs in most years — the hit rate is ~30–50% but a 1.5×ATR stop loses more per stop than a +5% target earns per hit on high-volatility names. The model's job is selection inside that asymmetry.
**Alternatives considered.** Close-to-close 10-session return (rejected: not how the owner exits; retained as `r_o1_c10` for the direction read); +10%/14 sessions and +3%/5 sessions (kept as sensitivity labels); fixed −5% stop (kept as `y_p5_h10_fix5`); vol-scaled targets (T = k×ATR) — assessed in the backtest lane as a plan alternative, not as the label.




## 6. Feature engineering, correlation and segmentation evidence (`results/FEATURE_AUDIT.md`, `results/feature_audit.json`)

Univariate strength on the production-floored universe, per-date Spearman IC against the plan return (month-block CI), IC against the 10-day direction, AUC against the hit label, sign consistency across years:

| feature | block | IC vs plan return | 95% CI | IC vs 10d direction | AUC(hit) | sign-consistency |
|---|---|---|---|---|---|---|
| `atr_pct14` | volatility | -0.0474 | [-0.0635, -0.0290] | -0.0059 | 0.659 | 0.91 |
| `cs_atr_rank` | volatility | -0.0474 | [-0.0635, -0.0290] | -0.0059 | 0.659 | 0.91 |
| `park_vol_21` | volatility | -0.0473 | [-0.0626, -0.0299] | -0.0065 | 0.652 | 0.95 |
| `rvol_21` | volatility | -0.0409 | [-0.0552, -0.0240] | -0.0084 | 0.641 | 0.91 |
| `rvol_63` | volatility | -0.0404 | [-0.0553, -0.0232] | -0.0067 | 0.652 | 0.91 |
| `idio_vol_63` | volatility | -0.0396 | [-0.0529, -0.0243] | -0.0094 | 0.642 | 0.91 |
| `rvol_10` | volatility | -0.0373 | [-0.0512, -0.0217] | -0.0093 | 0.630 | 0.91 |
| `rvol_252` | volatility | -0.0372 | [-0.0550, -0.0216] | -0.0035 | 0.653 | 0.91 |
| `range_pct_1d` | volatility | -0.0331 | [-0.0442, -0.0203] | -0.0070 | 0.622 | 0.91 |
| `min_ret_21` | volatility | +0.0323 | [+0.0180, +0.0451] | +0.0084 | 0.380 | 0.86 |
| `max_ret_21` | volatility | -0.0300 | [-0.0428, -0.0164] | -0.0070 | 0.616 | 0.95 |
| `beta_63` | volatility | -0.0284 | [-0.0438, -0.0104] | -0.0036 | 0.612 | 0.86 |
| `gap_vol_21` | volatility | -0.0225 | [-0.0346, -0.0084] | -0.0054 | 0.610 | 0.81 |
| `amihud_21` | volume | -0.0160 | [-0.0233, -0.0078] | -0.0021 | 0.572 | 0.91 |
| `px_ath` | position | +0.0152 | [+0.0044, +0.0249] | +0.0145 | 0.417 | 0.86 |

**Correlation structure.** 62 clusters at |ρ| ≥ 0.8 over 89 features; {'rvol_21': {'kept': 'atr_pct14', 'rho_rank': 0.898, 'rho_level': 0.919, 'block': 'volatility', 'ic_dropped': -0.04091, 'ic_kept': -0.04741, 'reason': '|rho|>=0.8 with atr_pct14'}, 'rvol_63': {'kept': 'atr_pct14', 'rho_rank': 0.913, 'rho_level': 0.912, 'block': 'volatility', 'ic_dropped': -0.04039, 'ic_kept': -0.04741, 'reason': '|rho|>=0.8 with atr_pct14'}, 'rvol_252': {'kept': 'atr_pct14', 'rho_rank': 0.882, 'rho_level': 0.834, 'block': 'volatility', 'ic_dropped': -0.03716, 'ic_kept': -0.04741, 'reason': '|rho|>=0.8 with atr_pct14'}, 'park_vol_21': {'kept': 'atr_pct14', 'rho_rank': 0.965, 'rho_level': 0.969, 'block': 'volatility', 'ic_dropped': -0.0473, 'ic_kept': -0.04741, 'reason': '|rho|>=0.8 with atr_pct14'}, 'idio_vol_63': {'kept': 'atr_pct14', 'rho_rank': 0.867, 'rho_level': 0.864, 'block': 'volatility', 'ic_dropped': -0.03956, 'ic_kept': -0.04741, 'reason': '|rho|>=0.8 with atr_pct14'}, 'cs_atr_rank': {'kept': 'atr_pct14', 'rho_rank': 1.0, 'rho_level': 0.843, 'block': 'volatility', 'ic_dropped': -0.04741, 'ic_kept': -0.04741, 'reason': 'exact duplicate under within-date ranks'}, 'r_21d': {'kept': 'px_sma50', 'rho_rank': 0.854, 'rho_level': 0.852, 'block': 'momentum', 'ic_dropped': -0.00706, 'ic_kept': -0.0085, 'reason': '|rho|>=0.8 with px_sma50'}, 'rs_1m': {'kept': 'px_sma50', 'rho_rank': 0.854, 'rho_level': 0.735, 'block': 'momentum', 'ic_dropped': -0.00706, 'ic_kept': -0.0085, 'reason': '|rho|>=0.8 with px_sma50'}, 'sec_rs_21d': {'kept': 'px_sma50', 'rho_rank': 0.803, 'rho_level': 0.694, 'block': 'momentum', 'ic_dropped': -0.00724, 'ic_kept': -0.0085, 'reason': '|rho|>=0.8 with px_sma50'}, 'r_126d': {'kept': 'px_sma200', 'rho_rank': 0.92, 'rho_level': 0.917, 'block': 'momentum', 'ic_dropped': -0.00489, 'ic_kept': -0.00646, 'reason': '|rho|>=0.8 with px_sma200'}, 'rs_6m': {'kept': 'px_sma200', 'rho_rank': 0.92, 'rho_level': 0.799, 'block': 'momentum', 'ic_dropped': -0.00489, 'ic_kept': -0.00646, 'reason': '|rho|>=0.8 with px_sma200'}, 'mom_score': {'kept': 'px_sma200', 'rho_rank': 0.922, 'rho_level': 0.802, 'block': 'momentum', 'ic_dropped': -0.007, 'ic_kept': -0.00646, 'reason': '|rho|>=0.8 with px_sma200'}, 'sma50_slope': {'kept': 'r_63d', 'rho_rank': 0.903, 'rho_level': 0.899, 'block': 'momentum', 'ic_dropped': -0.00814, 'ic_kept': -0.00783, 'reason': '|rho|>=0.8 with r_63d'}, 'rs_3m': {'kept': 'r_63d', 'rho_rank': 1.0, 'rho_level': 0.858, 'block': 'momentum', 'ic_dropped': -0.00783, 'ic_kept': -0.00783, 'reason': 'exact duplicate under within-date ranks'}, 'r_252d': {'kept': 'r_12_1', 'rho_rank': 0.95, 'rho_level': 0.948, 'block': 'momentum', 'ic_dropped': -0.00103, 'ic_kept': 0.00174, 'reason': '|rho|>=0.8 with r_12_1'}, 'sma200_slope': {'kept': 'r_12_1', 'rho_rank': 0.861, 'rho_level': 0.857, 'block': 'momentum', 'ic_dropped': -0.00035, 'ic_kept': 0.00174, 'reason': '|rho|>=0.8 with r_12_1'}, 'updown_vol_20': {'kept': 'up_share_21', 'rho_rank': 0.819, 'rho_level': 0.837, 'block': 'volume', 'ic_dropped': -0.00352, 'ic_kept': -0.00566, 'reason': '|rho|>=0.8 with up_share_21'}, 'obv_slope_20': {'kept': 'up_share_21', 'rho_rank': 0.819, 'rho_level': 0.838, 'block': 'volume', 'ic_dropped': -0.00354, 'ic_kept': -0.00566, 'reason': '|rho|>=0.8 with up_share_21'}, 'amihud_21': {'kept': 'log_dv20', 'rho_rank': -0.964, 'rho_level': -0.949, 'block': 'volume', 'ic_dropped': -0.01602, 'ic_kept': 0.00589, 'reason': '|rho|>=0.8 with log_dv20'}, 'cs_dv_rank': {'kept': 'log_dv20', 'rho_rank': 1.0, 'rho_level': 0.937, 'block': 'volume', 'ic_dropped': 0.00589, 'ic_kept': 0.00589, 'reason': 'exact duplicate under within-date ranks'}, 'rs_1w': {'kept': 'r_5d', 'rho_rank': 1.0, 'rho_level': 0.834, 'block': 'momentum', 'ic_dropped': -0.01134, 'ic_kept': -0.01134, 'reason': 'exact duplicate under within-date ranks'}, 'px_sma20': {'kept': 'r_10d', 'rho_rank': 0.892, 'rho_level': 0.892, 'block': 'momentum', 'ic_dropped': -0.01094, 'ic_kept': -0.01153, 'reason': '|rho|>=0.8 with r_10d'}, 'rng52w_pos': {'kept': 'px_52wh', 'rho_rank': 0.904, 'rho_level': 0.916, 'block': 'position', 'ic_dropped': 0.00441, 'ic_kept': 0.01409, 'reason': '|rho|>=0.8 with px_52wh'}, 'dv_ratio_5_60': {'kept': 'rvol5', 'rho_rank': 0.957, 'rho_level': 0.953, 'block': 'volume', 'ic_dropped': -0.00813, 'ic_kept': -0.00379, 'reason': '|rho|>=0.8 with rvol5'}, 'exp_days_to_earn': {'kept': 'days_since_earn', 'rho_rank': -0.986, 'rho_level': -0.986, 'block': 'events', 'ic_dropped': -0.01362, 'ic_kept': 0.0134, 'reason': '|rho|>=0.8 with days_since_earn'}, 'breadth_50': {'kept': 'ew_r_21d', 'rho_rank': 0.83, 'rho_level': 0.833, 'block': 'regime', 'ic_dropped': -0.0, 'ic_kept': -0.0, 'reason': '|rho|>=0.8 with ew_r_21d'}, 'breadth_200': {'kept': 'ew_dd_252', 'rho_rank': 0.808, 'rho_level': 0.829, 'block': 'regime', 'ic_dropped': -0.0, 'ic_kept': -0.0, 'reason': '|rho|>=0.8 with ew_dd_252'}} redundant features dropped; max VIF on the representative set see report. One representative per cluster on economic grounds (volatility axis → `atr_pct14`; position axis → `px_52wh`/`px_ath`/`px_52wl`; reversal → `r_5d`, `r_2d`, `clv_1d`; events → `days_since_earn`).

**Drift.** Level distributions of the volatility and volume blocks move strongly across eras (PSI > 0.25 for dispersion, VIX, breadth, insider counts); within-date ranks have median PSI 0.000 — the rank convention removes the drift by construction, which is why every learner is fitted on ranks.

**The ATR control.** Every feature that ranks the *hit rate* is a volatility proxy (ATR%, realised vol, Parkinson, MAX/MIN daily return, beta); held inside ATR terciles the owner's `accel`, `rs_1m` and `mom_score` carry no information about either the hit rate or the plan return. The features that survive the ATR control on the *plan return* are position (`px_ath`, `px_52wh`, `px_52wl`: below-the-high names do better than near-high names, the opposite of intuition), short-term reversal (`r_2d`, `r_5d`, `r_10d`, `gap_1d` — negative signs), and event timing (`days_since_earn`).

**Segmentation.** A pooled 8-feature linear score fitted 2005–2015 and measured 2016–2025 has rank IC +0.030 [+0.005, +0.059] against the plan return; it is +0.043 in up-markets (EW index 63d > 0) and +0.003 in down-markets (halved), broadly stable across sectors, price and size buckets. One pooled model with the regime carried as a feature is the right structure; a separate down-market model has no positive signal to fit.

**Core set.** 30 representatives (`results/feature_audit.json['core_features']`) — used by the `*_core30` configurations; the champion uses 89 features.

**Block knock-out** (same protocol, OOS 2020–2025, XGBoost classifier on ranks; deltas vs the all-feature baseline `ko_base`):

| removed block | Δ precision@10 | Δ net plan return@10 | Δ AUC |
|---|---|---|---|
| ko_no_reversal | -0.004 | -0.09pp | +0.002 |
| ko_no_position | -0.002 | +0.01pp | +0.001 |
| ko_no_volume | -0.003 | -0.05pp | +0.003 |
| ko_no_events | +0.006 | +0.01pp | +0.002 |
| ko_no_regime | -0.018 | -0.07pp | -0.003 |
| xgb_rank_core | +0.001 | +0.17pp | -0.002 |

## 7. Methodology and alternatives considered (`results/walkforward_swing.json`, `results/trial_ledger.jsonl`)

Every configuration on identical chronological folds (expanding walk-forward, annual refits 2016–2025, 50-day purge+embargo, acceptance window 2025-09→2026-08 scored once). Production-floored (≥$10M/day) daily top-10; `ret@10` = mean net plan return per trade under the owner's plan unless the row says otherwise; CI = month-block bootstrap.

| configuration | learner | inputs | label | AUC | prec@10 | base | lift | ret@10 | 95% CI | accept ret@10 | years > ATR bench | G-A | G-B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xgb_rank_p10h14 | xgb | 89 ranks | y_p10_h14 | 0.743 | 0.592 | 0.190 | 3.11 | +0.36% | [-0.36%, +1.17%] | +0.51% | 8/10 | pass | fail |
| xgb_reg_rank_from2016 | xgb_reg | 89 ranks from 2016 | y_p5_h10 | 0.508 | 0.410 | 0.370 | 1.11 | +0.00% | [-0.28%, +0.25%] | +0.56% | 7/10 | fail | fail |
| xgb_reg_rank_p10h14 | xgb_reg | 89 ranks | y_p10_h14 | 0.500 | 0.245 | 0.190 | 1.29 | -0.02% | [-0.43%, +0.38%] | +0.66% | 7/10 | fail | fail |
| rule_m011_mom | rule | 4 levels | y_p5_h10 | 0.504 | 0.533 | 0.370 | 1.44 | -0.06% | [-0.35%, +0.23%] | +0.30% | 6/10 | pass | fail |
| xgb_reg_rank_novol | xgb_reg | 70 ranks | y_p5_h10 | 0.495 | 0.345 | 0.370 | 0.93 | -0.06% | [-0.27%, +0.18%] | +0.18% | 6/10 | fail | fail |
| xgb_reg_rank | xgb_reg | 89 ranks | y_p5_h10 | 0.485 | 0.330 | 0.370 | 0.89 | -0.09% | [-0.29%, +0.14%] | +0.21% | 7/10 | fail | fail |
| bench_random | random | 1 levels | y_p5_h10 | 0.500 | 0.376 | 0.370 | 1.02 | -0.09% | [-0.31%, +0.15%] | -0.10% | 7/10 | fail | fail |
| xgb_reg_rank_nomom | xgb_reg | 67 ranks | y_p5_h10 | 0.495 | 0.330 | 0.370 | 0.89 | -0.09% | [-0.29%, +0.12%] | +0.27% | 5/10 | fail | fail |
| xgb_rank_from2021 | xgb | 89 ranks from 2021 | y_p5_h10 | 0.576 | 0.517 | 0.370 | 1.40 | -0.12% | [-0.45%, +0.19%] | -0.56% | 7/10 | fail | fail |
| xgb_reg_rank_from2009 | xgb_reg | 89 ranks from 2009 | y_p5_h10 | 0.495 | 0.324 | 0.370 | 0.88 | -0.14% | [-0.36%, +0.07%] | +0.22% | 6/10 | fail | fail |
| xgb_reg_rank_floor | xgb_reg | 89 ranks | y_p5_h10 | 0.488 | 0.332 | 0.370 | 0.90 | -0.15% | [-0.40%, +0.14%] | +0.01% | 6/10 | fail | fail |
| xgb_reg_rank_p3h5 | xgb_reg | 89 ranks | y_p3_h5 | 0.478 | 0.350 | 0.432 | 0.81 | -0.19% | [-0.35%, -0.05%] | -0.11% | 5/10 | fail | fail |
| bench_r5d_rev | bench | 1 levels | y_p5_h10 | 0.525 | 0.612 | 0.370 | 1.65 | -0.22% | [-0.63%, +0.15%] | +0.07% | 8/10 | pass | fail |
| **logit_rank** | logit | 89 ranks | y_p5_h10 | 0.692 | 0.710 | 0.370 | 1.92 | -0.25% | [-0.70%, +0.20%] | -0.65% | 7/10 | pass | fail |
| bench_accel | bench | 1 levels | y_p5_h10 | 0.501 | 0.571 | 0.370 | 1.54 | -0.25% | [-0.55%, +0.09%] | -0.04% | 5/10 | pass | fail |
| xgb_raw | xgb | 89 levels | y_p5_h10 | 0.680 | 0.724 | 0.370 | 1.96 | -0.27% | [-0.71%, +0.17%] | -0.19% | 7/10 | pass | fail |
| bench_rs1m | bench | 1 levels | y_p5_h10 | 0.479 | 0.607 | 0.370 | 1.64 | -0.34% | [-0.63%, -0.05%] | +0.04% | 5/10 | pass | fail |
| bench_mom_score | bench | 1 levels | y_p5_h10 | 0.481 | 0.640 | 0.370 | 1.73 | -0.36% | [-0.76%, +0.00%] | -0.41% | 4/10 | pass | fail |
| xgb_rank_novol | xgb | 70 ranks | y_p5_h10 | 0.674 | 0.704 | 0.370 | 1.91 | -0.38% | [-0.83%, -0.00%] | -0.14% | 5/10 | pass | fail |
| xgb_rank_floor | xgb | 89 ranks | y_p5_h10 | 0.683 | 0.714 | 0.370 | 1.93 | -0.39% | [-0.85%, +0.07%] | -0.38% | 6/10 | pass | fail |
| xgb_rank | xgb | 89 ranks | y_p5_h10 | 0.682 | 0.718 | 0.370 | 1.94 | -0.40% | [-0.82%, +0.01%] | -0.10% | 7/10 | pass | fail |
| xgb3_rank | xgb3 | 89 ranks | y_p5_h10 | 0.658 | 0.715 | 0.370 | 1.94 | -0.40% | [-0.93%, +0.05%] | -0.10% | 4/10 | pass | fail |
| bench_rvol21 | bench | 1 levels | y_p5_h10 | 0.681 | 0.673 | 0.370 | 1.82 | -0.41% | [-0.88%, +0.05%] | -0.25% | 5/10 | pass | fail |
| xgb_rank_from2003 | xgb | 89 ranks from 2003 | y_p5_h10 | 0.682 | 0.720 | 0.370 | 1.95 | -0.41% | [-0.86%, -0.00%] | -0.29% | 6/10 | pass | fail |
| xgb_rank_from2009 | xgb | 89 ranks from 2009 | y_p5_h10 | 0.675 | 0.724 | 0.370 | 1.96 | -0.42% | [-0.87%, +0.00%] | -0.56% | 6/10 | pass | fail |
| xgb_rank_from2016 | xgb | 89 ranks from 2016 | y_p5_h10 | 0.658 | 0.675 | 0.370 | 1.83 | -0.43% | [-0.93%, +0.00%] | -0.30% | 4/10 | pass | fail |
| bench_atr | bench | 1 levels | y_p5_h10 | 0.699 | 0.727 | 0.370 | 1.97 | -0.46% | [-0.95%, -0.01%] | -0.71% | 0/10 | pass | fail |
| rf_rank | rf | 89 ranks | y_p5_h10 | 0.692 | 0.714 | 0.370 | 1.93 | -0.48% | [-0.93%, -0.04%] | -0.74% | 5/10 | pass | fail |
| xgbrank_ndcg | xgbrank | 89 ranks | y_p5_h10 | 0.648 | 0.716 | 0.370 | 1.94 | -0.49% | [-0.97%, -0.06%] | -0.10% | 5/10 | pass | fail |
| xgb_rank_nomom | xgb | 67 ranks | y_p5_h10 | 0.684 | 0.713 | 0.370 | 1.93 | -0.50% | [-0.93%, -0.12%] | -0.25% | 4/10 | pass | fail |
| xgb_rank_p3h5 | xgb | 89 ranks | y_p3_h5 | 0.684 | 0.759 | 0.432 | 1.76 | -0.66% | [-0.95%, -0.40%] | -0.61% | 3/10 | pass | fail |

31 configurations here + 8 knock-out runs; ledger entries 43. **Champion:** `logit_rank` — documented negative result (no edge over the ATR% rank; validation NOT FIT); selection rule: Rule actually applied (C2): G-B failed for every configuration, so the SPEC §0 fallback was invoked and the champion was chosen for the capability (hit-rate) use by the pre-registered parsimony rule — the simplest classifier (logit) unless a challenger beats it by ≥2pp precision with a CI above it and no year worse by >5pp (xgb_rank +0.8pp: not promoted). Under the profit rule ('best pooled floored ret@10') the winner would be xgb_reg_rank_from2016 at +0.00% — indistinguishable from random. Lane V then showed the ATR% rank beats the champion on precision (paired CI excluding zero), so no ML champion is fit for either use..

**Rejected alternatives, with the evidence:** hit-rate classifiers (XGBoost/logit/RF/3-class/rank:ndcg) rank the hit rate at ~1.9× lift but lose money under the plan (−0.25% to −0.49% per trade) because they select the highest-ATR names, whose 1.5×ATR stop costs 3× the +5% target; plan-return regressors (XGBoost on 89/30 ranks, ridge on 8/30/89 ranks) sit at −0.14% to +0.09% with every CI spanning zero — indistinguishable from the random benchmark (−0.09%); training from 2009 or 2016 instead of 1998 does not help (−0.14% / +0.00%); the +3%/5-session label is negative with a CI below zero even with a model fitted to it; the +10%/14-session label lifts every configuration by ~0.1–0.4pp but none to a CI above zero. Neural networks and quantum methods were not built: with a rank IC of 0.005–0.03 the ceiling is the label noise, not the learner (M-001 v4 methods assessment applies).

## 9. Overfitting evidence

- **CSCV probability of backtest overfitting** across 20 configurations on the daily floored top-10 plan-return series (8 blocks, 70 combinations): **PBO = 0.31**; the in-sample best (`xgb_reg_rank_from2016`) has an out-of-sample rank median of 0.62.
- **Deflated Sharpe** of the in-sample best series: probability 0.05 that its Sharpe (0.001 per entry day, T=607) beats the expected maximum of 32 zero-skill trials.
- **Train vs out-of-sample:** the production fit's in-sample AUC/precision is recorded in `results/scores_meta.json` ({'auc': 0.6958791289366002, 'n': 520133, 'note': 'in-sample (training rows, every 5th) — compare with the walk-forward OOS AUC'}); walk-forward OOS AUC 0.692.
- **Multiple testing:** 43 logged trials; with the honest deflation rule (√(2 ln M) ≈ 2.7 standard errors) no configuration's plan-return advantage over random survives.
- **Capacity:** the parsimonious ridge (8 and 30 features) and the 500-tree XGBoost land in the same band — the performance-vs-capacity curve is flat, the signature of label noise rather than under-fitting.

## 10. Performance

Primary metric: mean net plan return of the floored daily top-10 (decision economics); secondary: precision@10 and lift (hit rate), NDCG@10, rank IC; per year with month-block CIs. Champion vs the ATR benchmark and random:

| year | champion prec@10 | base | champion ret@10 | ATR-rank ret@10 | random ret@10 | champion stop-out |
|---|---|---|---|---|---|---|
| 2016 | 0.695 | 0.337 | +0.04% | -0.05% | +0.12% | 27% |
| 2017 | 0.639 | 0.259 | +0.34% | +0.15% | +0.03% | 25% |
| 2018 | 0.702 | 0.297 | +0.39% | +0.09% | -0.41% | 22% |
| 2019 | 0.654 | 0.331 | +0.00% | -0.70% | +0.35% | 24% |
| 2020 | 0.751 | 0.478 | -0.27% | -0.84% | -0.24% | 18% |
| 2021 | 0.697 | 0.383 | -1.49% | -1.00% | -0.06% | 23% |
| 2022 | 0.708 | 0.435 | -1.30% | -2.16% | -0.55% | 24% |
| 2023 | 0.749 | 0.387 | +0.09% | +0.14% | +0.14% | 18% |
| 2024 | 0.754 | 0.373 | -0.07% | +0.30% | -0.04% | 20% |
| 2025 | 0.776 | 0.441 | -0.15% | -0.52% | -0.29% | 16% |
| accept | 0.763 | 0.456 | -0.65% | -0.71% | -0.10% | 18% |

Pooled walk-forward: precision 0.710 vs base 0.370 (lift 1.92×), net plan return -0.25% [-0.70%, +0.20%], NDCG@10 0.700, rank IC -0.0266 (ICIR -0.10). Top-5 / top-20: -0.32% / -0.19%.

**Exit plans recomputed from the raw panel for the champion's top-10 (walk-forward; acceptance in brackets):**

| plan | mean | 95% CI | median | P(<0) | 5th pct | worst | share < −10% |
|---|---|---|---|---|---|---|---|
| A_hold10 | +1.62% (+1.05%) | [+0.08, +2.86] | -0.92% | 0.53 | -29.1% | -76.5% | 0.284 |
| A_hold14 | +2.57% (+1.42%) | [+0.39, +4.50] | -1.42% | 0.53 | -33.4% | -83.9% | 0.322 |
| B_wide_t10_s2_h14 | +0.65% (+0.14%) | [-0.24, +1.47] | +9.75% | 0.36 | -25.4% | -86.7% | 0.277 |
| C_trail1.5_h14 | +1.87% (+1.01%) | [+0.01, +3.36] | -3.57% | 0.57 | -27.2% | -81.9% | 0.351 |
| C_trail1.5_t10_h14 | +0.67% (+0.22%) | [-0.17, +1.43] | +9.75% | 0.37 | -25.6% | -81.9% | 0.260 |
| D_owner_t5_s1.5_h10 | -0.25% (-0.65%) | [-0.70, +0.19] | +4.75% | 0.28 | -18.5% | -86.7% | 0.196 |
| E_t10_s1.5_h14 | +0.32% (-0.01%) | [-0.45, +1.08] | +9.75% | 0.40 | -21.7% | -86.7% | 0.292 |
| F_t5_s2_h14 | -0.02% (-0.52%) | [-0.57, +0.49] | +4.75% | 0.23 | -22.6% | -86.7% | 0.193 |

## 11. Calibration (`results/calibration_swing.json`, lift bands `results/lift_bands_logit_rank.json`)

Classifier output vs realised hit rate per walk-forward year: median ECE 0.031, median Brier skill 0.093, recalibration slope median 1.02, top-decile predicted/realised ratio 0.88–1.22. **Level-valid: False**; the score is consumed as a rank (rank-valid) and the platform shows lift bands, never a probability.

| rank bin | lift (median yr) | lift (worst yr) | precision (median) | net plan return median / worst yr | years ret > 0 | acceptance lift / ret |
|---|---|---|---|---|---|---|
| top0.5% | 1.98 | 1.60 | 0.721 | -0.06% / -1.37% | 4/10 | 1.67 / -0.61% |
| top1% | 1.89 | 1.46 | 0.674 | -0.29% / -1.73% | 3/10 | 1.65 / -0.19% |
| top2% | 1.82 | 1.43 | 0.684 | -0.19% / -0.95% | 4/10 | 1.58 / -0.42% |
| top5% | 1.72 | 1.40 | 0.636 | -0.09% / -1.16% | 4/10 | 1.55 / 0.04% |
| top10% | 1.59 | 1.32 | 0.591 | -0.21% / -0.97% | 4/10 | 1.47 / 0.11% |
| top20% | 1.43 | 1.26 | 0.537 | -0.04% / -0.78% | 5/10 | 1.38 / 0.17% |
| rest | 0.86 | 0.79 | 0.325 | -0.03% / -0.49% | 4/10 | 0.89 / -0.04% |

## 12. Assumptions (register)
| # | assumption | type | why reasonable | tested | if wrong |
|---|---|---|---|---|---|
| A1 | Entry at the next session's open; gap-through stops fill at the open; targets are limits filled at max(target, open) | operational | matches a pre-open order plan | Lane B replicated all outcomes from raw bars (exit-session agreement 99.96%) | fills worse than assumed → every plan return shifts down by the slippage difference |
| A2 | 0.25% round-trip cost | operational | 10bp/side slippage + IBKR commission on $8k tickets of ≥$10M/day names | sensitivity: every conclusion holds at 0.10% and 0.50% (the gap to zero is structural) | costs above 0.5% make the hold-14 mean marginal |
| A3 | Bars ≤ formation date are all the model knows; EDGAR events by acceptance date | modelling (PIT) | features built on the full grid then sampled; hand trace | leakage tests: no future column in the feature set (harness excludes labels/diagnostics by name) | any leak would inflate OOS — the OOS results are ~zero, the opposite signature |
| A4 | Within-date ranks remove level drift without removing signal | modelling | M-001 v4 evidence; rank PSI ≈ 0 here | xgb_raw (levels) vs xgb_rank (ranks) on identical folds | if levels carried extra signal the raw model would lead — it does not |
| A5 | Every-4th-session cohorts represent the daily decision | modelling | weekday rotates; the acceptance window is every session and agrees with the sampled era | acceptance-window metrics vs sampled-era metrics | cadence effects would show as an acceptance/sampled gap — none material |
| A6 | Current sector map is a fair proxy for the point-in-time sector | data | sectors rarely change; used only for sector-relative features and the sector cap | not testable without a PIT sector history | small distortion of sector features; no effect on the verdict |
| A7 | Survivorship is partially repaired (241 delisted names) and the residual bias inflates precision by ~15–25% relative (M-001 measurement) | data | same panel as M-001 | adversarial test in M-001 | measured precision is an upper bound; the money verdict (≈0) becomes more negative, not less |

## 13. Limitations and their treatment
| limitation | treatment |
|---|---|
| No configuration is positive under the owner's plan with a CI above zero | disclosed as the verdict; model shipped as a capability ranker; plan guidance (wider target / longer hold / trailing stop, gap veto, signal-close entry) documented with its own uncertainty |
| Daily bars only — the +0.09pp signal-close-entry effect and the gap veto cannot be executed by the pre-open list itself | the daily job publishes the list before the open; the owner applies the veto from the pre-open gap board; a close-entry variant is a documented follow-up |
| Plan-return signal present only in up-markets (IC +0.04 vs +0.00) | regime shown on the monitoring panel; no hard gate (M-001 lesson: hard gates cost more than they saved) |
| Sector not point-in-time; earnings dates unknown for ~half the panel pre-2010 | coverage indicators carried as features; documented |
| Right-skew: the "hold 14 sessions" mean is carried by rare +50–200% names; medians are negative | never reported without the median, P(<0) and the worst trade; not recommended as a plan |

## 14. Sensitivity, scenario and stress testing (`results/BACKTEST.md`, `results/backtest_swing_logit_rank.json`)

- **sampled**: 1780 trades, book return -38.80% (annualised -4.02%), Sharpe -0.17, max DD -108.51%, win rate +71.80%; SPY +28.34%/yr; Monte Carlo 12-month P(<0) 0.58, P(<−10%) 0.39, median -3.94%.
  - scenarios (sampled): 2016-17 melt-up: -19.78%; 2018Q4 selloff: -5.98%; 2020 crash+rebound: -17.65%; 2021-22 speculative bust: -50.91%; 2022 bear: -20.86%; 2023-24 recovery: -5.85%
- **accept**: 266 trades, book return -9.32% (annualised -9.63%), Sharpe -0.32, max DD -25.75%, win rate +78.20%; SPY +21.18%/yr; Monte Carlo 12-month P(<0) 0.64, P(<−10%) 0.48, median -8.97%.
  - scenarios (accept): acceptance 2025-09>2026-08: -9.32%

**Reverse stress.** The list is most harmful when traded with a tight take-profit and a wide ATR stop in a falling tape: 2022 cost the classifier book −2.3% per trade; the same list held without a stop in 2020-Q1 carried −80% single-name outcomes. The gap-up veto and the regime panel exist for that configuration.

## 15. Implementation
`code/run_daily.sh` (launchd `com.digant.swingodds.daily`, 09:05 SGT with an 11:05 retry, after the dashboard's settled-close refresh): guard (dashboard panel must hold the last settled US session) → `code/refresh_panel.py` (append nightly bars; thin-session refusal) → `code/build_dataset.py` (full rebuild, ~4 min) → `code/score_today.py` (fit the champion on every matured row, score the last session; `results/scores_today.csv`, `models/final_y_p5_h10.joblib`) → `code/monitor.py` → platform engine. Research and production share the same feature code and the same `wf_swing` learners; the scorer's in-sample metrics are stamped into `results/scores_meta.json`. Failure behaviour: any step failing exits non-zero and leaves the previous list in place with its old `as_of` (the monitor then reports RED/stale).

## 16. Monitoring plan (`code/monitor.py`, `results/monitoring/latest.json`)
| layer | metric | threshold | action | owner |
|---|---|---|---|---|
| freshness | scores `as_of` = last settled US session | mismatch | RED — do not trade the list | daily job / owner |
| coverage | names scored vs trailing-20 median; screen size | < 90%; < 100 names | AMBER — inspect the panel refresh | owner |
| stability | top-30 overlap with the previous session; score PSI vs the fit-time reference | < 40%; PSI ≥ 0.25 | AMBER — inspect inputs / re-baseline at retrain | owner |
| outcomes | settled 10-session vintages: precision and mean net plan return of the daily top-10 (90-day window) | mean plan return CI < 0; precision < 1.2× base | RED — suspend and retrain; AMBER — review | owner |
| regime | EW-index 63d return, breadth, VIX | descriptive | no gate; shown on the panel | — |
Retrain: quarterly, or on any RED, or score PSI ≥ 0.25 for two consecutive months. Vintages are appended to `results/picks_log.json` and never deleted.

## 17. Governance
Owner/developer/approver: Digant (single-person shop; independence by role and session — the validation lane is a separate agent session with its own code). Tier 2 (Medium materiality × High complexity): quarterly retrain, 12-month revalidation, daily freshness monitoring. Change control: a retrain that changes the champion configuration, the label or the feature set is material and routes to re-validation; a same-configuration refit is a recalibration (light path). Dependencies: consumes the M-001 repaired panel and the dashboard's nightly bars; feeds the Model Hub only.

## 18. Appendices
Feature dictionary `results/feature_dictionary.json` · exclusion funnel `results/filter_funnel.json` · dataset profile `results/dataset_meta.json` · trial ledger `results/trial_ledger.jsonl` and `experiments.log` · reproduction: `python3 code/build_dataset.py && zsh code/run_wf_master.sh && python3 code/c_calib_pbo.py && python3 code/finalize.py logit_rank` · glossary: ATR14 = Wilder average true range over 14 sessions as a share of the close; plan return = realised return of the owner's exit plan net of cost; lift = precision in a bin / the cohort base rate; PBO = probability of backtest overfitting (CSCV).

_Rendered 2026-09-09 14:07 by code/docs_dev.py from the logged results._
