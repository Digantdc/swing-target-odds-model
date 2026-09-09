# M-022 — SWING EXCESS-RETURN RANKER — SPEC v0.1 (refined brief, 2026-09-09; probe numbers appended when the run lands)

## 0. The brief, refined
**Owner's ask.** Turn M-021 into a high-performing model that picks the top 5–10 stocks for swing trading; I may choose the
holding period, the target (beat SPY if possible), the method, the features, the training period — anything. The result will
be benchmarked against other vendors' models on the same exercise.

**What the evidence forces.** M-021 (independently validated NOT FIT) established three facts that any successor must respect:
(1) a fixed-% take-profit with a volatility-scaled stop is structurally unprofitable at every volatility level — the break-even
hit rate rises with volatility faster than the achievable hit rate (VAL V-01); (2) price/volume features alone carry ~0.01
rank-IC of *direction* at 10 sessions (Lane F "IC dir"; edge-lab AUC 0.505) — the learner is not the constraint, the
information is; (3) the drift that exists accrues from day 2 onward and is still accruing at day 14 (Lane Q §Q4), while day 1
is negative and gap-up opens lose (−0.48pp) — so the horizon should lengthen and the entry should move to the close.

**The model problem, restated.**
| element | statement |
|---|---|
| Decision | Every Friday close (weekly cadence; a daily variant is a sensitivity), choose 10 (report 5 too) US names to enter at the close, hold **21 sessions** as one tranche (four overlapping weekly tranches make the book), exit at the horizon; a disaster stop only (close < entry − 3×ATR14, or −20%); no take-profit cap. |
| Target / label | `y21` = 21-session return from entry, **within-date demeaned** (= excess over the equal-weight universe; rank-equivalent to any market benchmark); reported against SPY. Graded relevance for a rank objective (quintile of y21). |
| Why 21 sessions | Signal-to-noise improves with horizon for cross-sectional signals (PEAD, revisions, reversal, residual momentum peak at 2–8 weeks); trade count falls 5–10× so the 0.25% round trip stops mattering; the measured drift is still accruing at day 14. 10 and 42 sessions are pre-registered sensitivities. |
| Universe | US common stocks ≥ $10M/day, ≥ $5, ≥ 6 months listed, ex-ETF; training on ≥ $2M/day; 2016→ includes recovered delistings, pre-2017 is survivor-only (disclosed; claims restricted to 2016→ where it matters). |
| Information (the change that can matter) | A = M-021's 89 price/volume/regime features (ranks) · **E = events**: earnings-announcement reaction (EAR = 3-day abnormal return around the 8-K item 2.02, abnormal volume, days since), XBRL standardised unexpected earnings (SUE) and revenue growth by *filing* date, FINRA short interest (level, change; 2020→), Form 4 insider net buying, 8-K financing (2.03/3.02) and officer-change (5.02) flags · **F = fundamentals (PIT, XBRL)**: accruals, asset growth, gross-margin trend, shares-outstanding change (buybacks/dilution), cash runway · **X = cross-sectional structure**: industry momentum, residual (idiosyncratic) 6-1 momentum, 52-week-high proximity, overnight-vs-intraday return split, IPO age · **regime as features** (no hard gate). News/sentiment (Alpaca–Benzinga, owner approval) and analyst revisions (paid) are phase 2. |
| Method | Champion class: gradient-boosted trees on within-date ranks — XGBoost regressor on clipped y21 and LambdaMART (rank:ndcg) with graded relevance, 3-seed ensemble; challengers: ridge on ranks, industry-neutralised ranks, a two-stage (stage 1 rank, stage 2 sizing/meta-label). Hyperparameters frozen from M-001/M-021 unless a logged search is run (≤ 20 trials). |
| Execution rules carried from evidence | enter at the close (not the next open); veto a gap-up ≥ 1×ATR at the next open for the daily variant; one name per industry; equal $ weights; no earnings-window exclusion (a PEAD-driven model *wants* post-announcement names — the exclusion is tested, not assumed). |
| Benchmark ladder (identical folds; the vendor comparison uses the same ladder) | random · ATR% · 1-month reversal (−r_21d) · 12-1 momentum · residual momentum · EAR top decile · SUE top decile · insider-buying · the M-011 momentum rule · SPY buy-and-hold · equal-weight universe. |
| Pre-registered success criteria (walk-forward 2016–2025, floored, plus the untouched acceptance window) | S1 pooled rank IC ≥ 0.03 with month-block CI > 0 and IC > 0 in ≥ 7/10 years · S2 floored top-10 mean excess return per entry ≥ +0.8% (≈ +10%/yr gross) with CI > 0 · S3 staggered top-10 book: net return above SPY over 2016–2025 with CI > 0, max drawdown ≤ 1.5× SPY's, positive in ≥ 6/10 years · S4 deflated-Sharpe probability ≥ 0.9 given the trial count; CSCV PBO ≤ 0.3 · S5 same sign in the acceptance window. If S1–S2 pass but S3 fails, the deliverable is a validated *signal* (for the owner's discretionary use) and not a book. |
| Honest expectation (from the literature and this project's priors) | monthly rank IC 0.03–0.05 is a real, sustainable signal for a full ML cross-sectional model; top-decile long-only excess of ~0.5–1%/month gross is typical in small caps and roughly half that above a $10M/day floor; a 10-name book carries large idiosyncratic noise, so year-by-year outperformance of SPY is a coin flip even for a good model. Any vendor claiming daily-horizon "accuracy" above ~53% will be run through this ladder. |

## 1. Protocol (unchanged discipline)
Chronological expanding walk-forward, annual refits 2016–2025, purge 21 sessions + embargo 21 sessions, acceptance window
2025-09→2026-07 scored once; training cohorts every 5th session (weekly) with a weekday rotation; month-block bootstrap CIs;
CSCV/PBO and deflated Sharpe across every configuration in the ledger; independent validation (7 lanes) before any use;
platform card M-022 with the same honesty rules (NOT FIT stays NOT FIT).

## 2. Feasibility probe (pre-registered 2026-09-09, `probe/m022_probe.py`)
Before building, measure the ceiling on the *existing* data: XGB/ridge on ranks, feature sets A vs A+E vs E, 21-session
EW-excess label, walk-forward 2016–2025 + acceptance. Decision rule: build M-022 only if A+E reaches pooled IC ≥ 0.02 with
CI > 0 (half of S1 — the remaining half is expected from the F/X blocks and the weekly cadence); otherwise the honest answer
to "can this be made high-performing" is "not with free point-in-time data" and the next step is a paid information source
(analyst revisions, news archive), not a new learner.

### Probe results (run 2026-09-09 15:40–16:25 SGT)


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

Decision rule met (A+E pooled IC 0.030 > 0.02). Audit of tails, volatility tilt, floors, beta, sectors and a tranche book follows before the build (`probe/AUDIT.md`).

