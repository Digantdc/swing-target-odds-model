# M-021 SWING TARGET ODDS MODEL — LANE Q: the owner's six questions, answered

Dataset `data/dataset_swing.parquet` — **2,600,661 matured name-days, 3,271 US names, 1998-01-02..2026-08-17**, 1,801 formation dates. Every number below is the owner's plan: **enter at the next open, take profit at +T, stop at −1.5×ATR14, time-exit at H sessions, minus a 0.25% round trip**. `plan ret` is that plan's mean net return in **percentage points per trade**.

Method (non-negotiable, applied everywhere): month-block bootstrap CIs (500 draws, calendar months of `fdate` resampled — rows inside a date share a factor); chronological split TRAIN 1998–2019 / TEST 2020–2026 plus four 2-year blocks; the **production-floored** universe (20-day median $vol ≥ $10M) is the headline and the ≥$2M universe sits beside it; effect sizes in pp with n and the number of independent date/month blocks. Pooled estimates thin the 2025-09→ daily era to every 4th session, otherwise the last year carries ~4× weight.

> **Read this first.** On this plan the *average* liquid US name loses **−0.12pp per trade** (95% CI −0.25 to +0.01). Nothing in Q1–Q3 turns that positive. So the questions below are really *"which slice is least negative"*, and the one thing that moves the number materially is not the stock-picking rule at all — it is the **exit rule** (Q4) and the **entry price** (Q5).

---

## Q1 — Is `Accel` (RS 1m − RS 6m) alone a useful ranking?

**Verdict: no. Accel carries no information about this plan's outcome — rank IC −0.0004 (95% CI −0.008 to +0.007) — its top decile returns *less* than its bottom decile, and the U-shaped hit rate that makes it look alive is an ATR artifact that vanishes completely once you hold ATR fixed. It is not additive to ATR.**

| Accel decile | median Accel | n | P(+3%/5d) | P(+5%/10d) | P(+10%/14d) | plan ret +5/10 (pp, 95% CI) | stop-out % | median ATR% |
|---|---|---|---|---|---|---|---|---|
| D1 | -54 | 180,861 | 50.3% | 43.9% | 25.1% | -0.131 [-0.28,+0.02] | 38.1% | 3.51% |
| D2 | -31 | 181,808 | 42.3% | 35.9% | 17.4% | -0.106 [-0.23,+0.02] | 40.9% | 2.74% |
| D3 | -19 | 181,927 | 41.0% | 34.5% | 16.4% | -0.112 [-0.24,+0.02] | 41.1% | 2.62% |
| D4 | -11 | 181,808 | 41.5% | 35.1% | 17.2% | -0.109 [-0.25,+0.02] | 40.8% | 2.66% |
| D5 | -4 | 181,578 | 43.7% | 37.4% | 19.4% | -0.094 [-0.22,+0.04] | 39.8% | 2.81% |
| D6 | +1 | 182,146 | 44.4% | 38.1% | 20.2% | -0.119 [-0.25,+0.00] | 39.9% | 2.86% |
| D7 | +7 | 181,963 | 41.6% | 35.3% | 17.7% | -0.112 [-0.26,+0.02] | 40.9% | 2.65% |
| D8 | +16 | 181,772 | 40.8% | 34.5% | 16.7% | -0.098 [-0.21,+0.04] | 41.2% | 2.57% |
| D9 | +28 | 181,960 | 41.5% | 35.2% | 17.3% | -0.127 [-0.25,+0.01] | 41.5% | 2.64% |
| D10 | +51 | 182,860 | 48.1% | 41.6% | 23.2% | -0.203 [-0.36,-0.07] | 40.1% | 3.25% |

_≥$10M/day universe, 344 month blocks. ≥$2M view: the same shape, D10−D1 plan ret -0.11pp._

- **Accel vs the alternatives (D10−D1 spread on P(+5%/10d) / on plan return, and rank IC vs plan return):** `accel` -2.4pp / -0.07pp, IC -0.0004; `atr_pct14` +44.2pp / -0.25pp, IC -0.0432; `rs_1m` -4.4pp / -0.06pp, IC -0.0076; `rs_3m` -3.1pp / -0.06pp, IC -0.0078; `mom_score` -2.0pp / -0.03pp, IC -0.0068; `rvol_21` +39.1pp / -0.23pp, IC -0.0371. Only `atr_pct14` and `rvol_21` rank the *hit rate* (+44pp and +39pp), and both rank the *plan return* the wrong way (−0.25pp, −0.23pp). Momentum ranks everything slightly negatively.
- **Accel × ATR (the additivity test).** Inside ATR tercile 1 (median 1.9% ATR) P(+5%/10d) by Accel tercile is 23.3% / 22.6% / 22.9%; in tercile 2 36.3% / 36.2% / 36.5%; in tercile 3 51.7% / 53.1% / 51.5%. Flat in every row. Where Accel *does* move the plan return it moves it down: high-Accel × high-ATR is -0.252 [-0.44,-0.08], the single worst cell in the 3×3.
- **Stability.** The D10−D1 plan-return spread by 2-year block: 2019-20 -0.36pp, 2021-22 +0.17pp, 2023-24 +0.03pp, 2025-26 -0.24pp. TRAIN -0.08pp / TEST -0.06pp — consistently mildly negative, never an edge.
- **What Accel is actually measuring.** Both tails of Accel are high-ATR names (D1 3.51% ATR, D10 3.25% vs 2.6% in the middle) — a big RS-1m-minus-RS-6m gap in either direction is a volatility signature. That is the whole of the decile U-shape.

---
## Q2 — Do 1–4 week returns pick winners? Continuation or reversal?

**Verdict: mild REVERSAL, not continuation. "Buy last week's winners" is the worst version of the plan — -0.234 [-0.36,-0.10]pp per trade, stable at −0.23pp in TRAIN and −0.24pp in TEST — while last week's losers lose less. The rank IC of every 2-to-21-day return against the plan return is negative and its CI excludes zero.**

| r_5d decile | median r_5d | n | P(+3%/5d) | P(+5%/10d) | P(+10%/14d) | plan ret +5/10 (pp, 95% CI) | plan ret +10/14 | median ATR% |
|---|---|---|---|---|---|---|---|---|
| D1 | -7.00% | 180,933 | 54.6% | 48.4% | 29.8% | -0.131 [-0.29,+0.03] | +0.052 | 4.21% |
| D2 | -3.19% | 181,870 | 46.0% | 39.8% | 21.1% | -0.063 [-0.20,+0.08] | +0.058 | 3.04% |
| D3 | -1.79% | 181,978 | 42.4% | 36.0% | 17.9% | -0.068 [-0.20,+0.07] | +0.068 | 2.7% |
| D4 | -0.83% | 181,860 | 40.1% | 34.0% | 16.2% | -0.090 [-0.24,+0.03] | +0.042 | 2.54% |
| D5 | -0.06% | 181,648 | 39.1% | 32.9% | 15.3% | -0.089 [-0.20,+0.04] | +0.027 | 2.46% |
| D6 | +0.67% | 182,215 | 38.7% | 32.5% | 15.1% | -0.108 [-0.24,+0.01] | +0.020 | 2.44% |
| D7 | +1.46% | 182,018 | 39.3% | 33.0% | 15.3% | -0.112 [-0.24,+0.01] | +0.007 | 2.47% |
| D8 | +2.42% | 181,821 | 40.4% | 33.9% | 16.2% | -0.139 [-0.25,-0.02] | -0.032 | 2.57% |
| D9 | +3.86% | 182,023 | 43.2% | 36.5% | 18.4% | -0.177 [-0.29,-0.05] | -0.080 | 2.8% |
| D10 | +7.73% | 182,918 | 51.4% | 44.4% | 25.5% | -0.234 [-0.36,-0.10] | -0.127 | 3.61% |

- **Every window says the same thing.** D10−D1 plan return: `r_2d` -0.07pp (IC -0.0105 [-0.0164,-0.0051]), `r_5d` -0.10pp (IC -0.0116 [-0.0179,-0.0058]), `r_10d` -0.06pp (IC -0.0116 [-0.0181,-0.0052]), `r_21d` -0.06pp (IC -0.0076 [-0.0152,-0.0005]). The r_5d IC is negative in TRAIN (−0.0099) *and* TEST (−0.0174).
- **The absolute economics of "buy last week's winners".** Top-decile 5-day winners: P(+5%/10d) 44.4% — which looks good against the 37.1% cohort base rate — but they also stop out 39.0% of the time and the net plan return is the most negative slice in the table. The hit-rate lift is again pure ATR (3.61% vs 2.45% for the middle deciles).
- **Trend does not rescue it.** Top-decile 5-day winners above the 200-DMA: -0.217 [-0.33,-0.10]pp; below it -0.271 [-0.53,-0.04]pp. Bottom-decile losers above the 200-DMA -0.127 [-0.29,+0.02]pp — the least-bad of the four.
- **Where the reversal comes from.** The plan-return column falls monotonically from D2 to D10 while the hit-rate column is U-shaped; i.e. recent winners *do* keep moving (high MFE **and** high MAE), they just hit the stop as often as the target. Deciles 8–10 are the only ones whose CI excludes zero — the signal is reliable only as a thing to **avoid**.

---
## Q3 — Good business near its highs, or beaten-down turnaround?

**Verdict: the "good business near its high" bucket is the one bucket that is *significantly negative* (-0.169 [-0.27,-0.07]pp, CI excludes 0, and negative in TRAIN and TEST). Beaten-down names show the highest hit rates, but that is volatility, not skill — once you match on ATR the drawdown buckets are neutral-to-slightly-positive and the leaders are still negative. The META/IREN-shaped setup (mega-liquid, 10–30% under its all-time high, RS 1m ≥ 0.5) is the least-bad slice in the whole study.**

| bucket | % of universe | n | P(+3%/5d) | P(+5%/10d) | P(+10%/14d) | plan ret +5/10 (pp) | plan ret +10/14 (pp) | stop-out % | med MFE/MAE 10d | med ATR% |
|---|---|---|---|---|---|---|---|---|---|---|
| a leaders ≥−8% of 52wh, >200DMA | 32.83% | 597,211 | 31.8% | 25.7% | 9.9% | -0.169 [-0.27,-0.07] | -0.121 [-0.26,+0.02] | 44.3% | 3.01/-2.89 | 2.08% |
| b pullback −20..−8%, >200DMA | 20.12% | 365,962 | 44.6% | 37.7% | 18.1% | -0.110 [-0.24,+0.01] | -0.021 [-0.19,+0.14] | 40.9% | 4.04/-3.80 | 2.88% |
| c deep drawdown ≤−40% | 12.11% | 220,231 | 65.8% | 60.0% | 42.9% | -0.156 [-0.47,+0.15] | +0.235 [-0.27,+0.76] | 31.9% | 7.83/-7.06 | 5.71% |
| d turnaround ≤−30% + RS1m≥0.6 | 5.94% | 108,017 | 62.1% | 55.8% | 37.4% | -0.173 [-0.45,+0.13] | +0.108 [-0.32,+0.56] | 35.6% | 6.86/-6.40 | 4.81% |
| e mega-liquid 10–30% under ATH, RS1m≥0.5 | 2.0% | 36,300 | 40.1% | 33.1% | 14.2% | -0.073 [-0.22,+0.07] | -0.014 [-0.24,+0.20] | 41.1% | 3.62/-3.30 | 2.48% |
| f leaders also >50DMA | 29.52% | 536,989 | 32.5% | 26.3% | 10.4% | -0.177 [-0.27,-0.08] | -0.137 [-0.28,+0.01] | 44.2% | 3.06/-2.96 | 2.12% |
| g deep DD, no bounce | 7.3% | 132,864 | 66.1% | 60.4% | 43.3% | -0.162 [-0.48,+0.15] | +0.216 [-0.27,+0.73] | 30.7% | 7.84/-7.06 | 5.92% |
| — whole cohort — | 100.0% | 1,819,318 | 43.5% | 37.1% | 19.1% | -0.121 [-0.25,+0.01] | +0.003 [-0.21,+0.20] | 40.4% | 3.95/-3.71 | 2.81% |

- **Leaders — the worst.** Lowest hit rate (25.7%), highest stop-out share (44.3%), the only bucket whose plan-return CI excludes zero, and it gets *worse* out of sample (TRAIN −0.15pp → TEST −0.21pp). Adding ">50-DMA too" makes it worse again (−0.18pp). A low-ATR name near its high simply cannot travel 5% in 10 sessions often enough to pay for a −3% stop.
- **Deep drawdown — highest odds, no edge.** P(+5%/10d) 60.0% and P(+10%/14d) 42.9% look spectacular until you see the 5.71% median ATR: these names move 7.8% up and 7.1% down in 10 days. Plan return −0.16pp [−0.47,+0.15] at T=5, but **+0.24pp [−0.27,+0.76] at T=10/H=14** — the only bucket where a wide target is better than a tight one.
- **Turnaround (bounced) — no better than deep-drawdown-without-a-bounce.** 55.8% vs 60.4% hit, −0.17pp vs −0.16pp plan return. Requiring the bounce (RS 1m ≥ 0.6) buys nothing; it just lowers ATR slightly.
- **The META/IREN setup — the least-bad thing in the study.** −0.07pp [−0.22,+0.07] pooled, **+0.05pp in TEST**, and positive in 3 of 4 two-year blocks (2019-20 +0.28, 2023-24 +0.10, 2025-26 +0.22; only 2021-22 negative at −0.21). Inside the *lowest* ATR tercile it is +0.04pp while leaders in the same tercile are −0.14pp. Still not a 2-s.e. edge — but it is the shape worth carrying into the model.
- **ATR-matched read (the honest comparison).** In ATR tercile 1: leaders -0.137 [-0.24,-0.04], deep drawdown +0.196 [-0.79,+1.07], mega-liquid-under-ATH +0.038 [-0.11,+0.19]. In ATR tercile 3 everything is negative (leaders -0.23, deep DD -0.22, mega-liquid -0.32). **Conditional on volatility, being beaten down is not the handicap — being near the high is.**

---
## Q4 — Is 1–14 days the right holding window?

**Verdict: the window is not the problem — the exit rules are. Every (T,H) cell has a mean net return ≤ 0, and the surface improves monotonically as you *lengthen* H and *widen* T. Decomposed: holding to a pure time exit at H=10 is +0.16pp and at H=14 +0.35pp; adding the −1.5×ATR stop costs ~0.09pp; adding the +5% take-profit costs another ~0.13pp; both together cost 0.28pp and turn it negative. H=5 is too short to clear the 0.25% cost under any rule. Recommendation: H=14 with T=10% or no target at all, in every ATR tercile.**

| plan | P(target first) | plan ret (pp, 95% CI) | stop-out % | mean days held | ret/day (bp) | median hit day |
|---|---|---|---|---|---|---|
| T=+3%, H=5 | 43.5% | -0.228 [-0.31,-0.15] | 25.7% | 3.4 | -6.70 | d2 |
| T=+3%, H=10 | 54.6% | -0.188 [-0.29,-0.10] | 35.2% | 4.43 | -4.25 | d3 |
| T=+3%, H=14 | 57.6% | -0.180 [-0.28,-0.09] | 37.8% | 4.74 | -3.79 | d3 |
| T=+5%, H=5 | 24.8% | -0.191 [-0.30,-0.09] | 27.5% | 3.95 | -4.83 | d3 |
| T=+5%, H=10 | 37.1% | -0.121 [-0.25,+0.01] | 40.4% | 5.74 | -2.11 | d4 |
| T=+5%, H=14 | 42.1% | -0.098 [-0.24,+0.04] | 44.9% | 6.48 | -1.52 | d5 |
| T=+10%, H=5 | 7.5% | -0.160 [-0.29,-0.03] | 28.3% | 4.34 | -3.68 | d3 |
| T=+10%, H=10 | 14.7% | -0.050 [-0.23,+0.13] | 43.5% | 7.04 | -0.72 | d5 |
| T=+10%, H=14 | 19.1% | +0.003 [-0.21,+0.20] | 49.9% | 8.54 | +0.04 | d7 |

_≥$10M/day, 1,819,318 rows / 344 month blocks. TEST-only surface has the same ordering (best cell T=10/H=14 +0.034 [-0.30,+0.38]pp)._

- **Exit-rule decomposition (net of cost, ≥$10M, T=5%/H=10):** target+stop -0.121 [-0.25,+0.01] → target only -0.055 [-0.26,+0.14] → stop only +0.077 [-0.14,+0.29] → time exit only +0.162 [-0.15,+0.46]. The take-profit is the bigger destroyer because the 10-day return distribution is right-skewed: capping the winner at +5% while carrying a −1.5×ATR (≈−4%) tail is a losing trade in expectation. Same ordering in TRAIN and TEST and in all three ATR terciles.
- **Marginal value of the days.** Mean MFE 5/10/14 days: ATR-t1 2.51/3.68/4.44%; ATR-t2 3.55/5.22/6.29%; ATR-t3 5.92/8.73/10.54%. Open-to-close drift O1→C1/C5/C10/C14: ATR-t1 -0.018/+0.112/+0.288/+0.418pp; ATR-t2 -0.028/+0.148/+0.389/+0.565pp; ATR-t3 -0.079/+0.187/+0.557/+0.811pp. **Day 1 is negative in all three terciles**; all the drift is in days 2–14 and it is still accruing at day 14.
- **When the +5% target actually gets hit (T=5, H=14).** Share of *all* trades hitting in days 1–5 / 6–10 / 11–14: ATR-t1 11.18%/11.72%/6.13%; ATR-t2 22.72%/13.66%/5.31%; ATR-t3 40.4%/11.69%/3.34%. High-ATR names resolve fast (73% of their eventual hits land by day 5); low-ATR names need the full window (only 38% by day 5, and 21% of them are still open at day 14). Cutting to H=5 throws away half the hits of a low-ATR name and gains nothing.
- **Recommended (T, H) by ATR tercile — all evidence-based, none of them positive with a CI excluding 0:** ATR-t1 (≈1.9%): T=10%/H=14 +0.006 [-0.13,+0.16]pp — in practice that is a 14-day hold, since P(+10%) is only 7.3%; ATR-t2 (≈2.7%): T=10%/H=14 +0.033 [-0.18,+0.22]pp; ATR-t3 (≈4.5%): T=10%/H=14 -0.029 [-0.32,+0.25]pp — the high-ATR tier is the one place where even the best plan stays negative, so it should be *down-weighted*, not chased.
- **A fixed −5% stop is not the fix either**: -0.123 [-0.25,-0.01]pp vs -0.121 [-0.25,+0.01]pp for −1.5×ATR (hit rate 35.1% vs 37.1%).

---
## Q5 — Entry timing: when should the daily model run, and is a gap-up veto warranted?

**Verdict: two real, measurable effects. (1) Entering at the signal-day close beats waiting for the next open by +0.088pp [+0.025,+0.145] — a CI that excludes zero — so the overnight leg is a cost, not an opportunity. (2) A pre-open gap-up veto IS warranted: buying into a >+3% gap loses −0.59pp on the owner's own leaders cohort against −0.14pp for everything else, and >+1×ATR gaps lose −0.48pp [−0.79,−0.19]. Gap-*downs* are the best bucket in the whole study (+0.45pp).**

| entry gap (O1 vs prior close) | % of rows | n | P(+3%/5d) | P(+5%/10d) | plan ret +5/10 (pp) | plan ret +10/14 | TEST plan ret | med ATR% |
|---|---|---|---|---|---|---|---|---|
| gap<=-3% | 2.09% | 37,953 | 69.3% | 62.4% | +0.450 [-0.18,+1.00] | +0.936 | +0.820 | 5.21% |
| -3..-1% | 9.45% | 171,865 | 55.2% | 48.2% | -0.071 [-0.38,+0.22] | +0.164 | +0.043 | 3.73% |
| -1..+1% | 75.4% | 1,371,768 | 39.5% | 33.3% | -0.131 [-0.26,-0.02] | -0.049 | -0.146 | 2.56% |
| +1..+3% | 10.94% | 199,084 | 52.8% | 46.3% | -0.110 [-0.35,+0.12] | +0.101 | -0.002 | 3.71% |
| +3..+6% | 1.66% | 30,129 | 60.5% | 53.0% | -0.601 [-1.26,+0.00] | -0.275 | -0.714 | 5.29% |
| gap>+6% | 0.47% | 8,519 | 64.9% | 57.9% | -0.714 [-1.58,+0.05] | -0.183 | -0.945 | 6.1% |

- **The veto, on his own cohort.** Names within 20% of the 52w high and above the 200-DMA: all -0.147 [-0.25,-0.05]pp; those gapping >+3% into the entry -0.586 [-0.86,-0.32]pp (n=10,779); everything else -0.142 [-0.24,-0.05]pp. The gap-up slice is only 1.1% of the cohort, so vetoing it costs almost no candidates and removes the worst 0.44pp. **This is the one 2-s.e. gate Lane Q found.**
- **ATR-normalised gaps say the same thing without the volatility confound**: gap<=-1 ATR +0.161pp; -1..-0.25 ATR +0.019pp; flat -0.141pp; +0.25..+1 ATR -0.164pp; +1..+2 ATR -0.477pp; gap>+2 ATR -0.427pp. Monotone from gap-down to gap-up. Use `gap ≥ +1×ATR` as the veto so it self-scales.
- **The same-day leg is a small drag.** O1→C1 mean -0.042 [-0.10,+0.02]pp, median -0.015 [-0.06,+0.00]pp, P(up) 48.9%. Buying at the open and holding to that day's close is a coin-flip that loses to costs; the drift only starts on day 2 (Q4).
- **Close entry vs next-open entry** (independent replication on 300 random names, 134,252 rows, 2016→, T=5%/H=10, same stop; my open-entry replication agrees with the dataset labels on 99.99% of rows, so the machinery is verified): next open -0.088 [-0.27,+0.09]pp vs signal close -0.000 [-0.19,+0.18]pp; floored, -0.085 vs +0.004. Caveat: close entry needs the decision made *before* 16:00 on the signal day — an upper bound, and it changes the model's feature cut-off.
- **Recommendation on run time.** Score on the settled close, then either (a) enter in the last 30 minutes of the *next* session rather than at its opening auction, or (b) if entering at the open, apply the gap veto and use a limit at or below the prior close. Do **not** run the model pre-open and market-order the opening print — that is the worst of the three on the measured numbers.

---
## Q6 — Trade forensics (reference only — nothing here is fitted to these trades)

**Verdict: his style is NOT "mega-cap leaders near their highs". The median buy is a $3.1bn/day name **26% BELOW** its 52-week high, mid-pack RS (1m 0.52), mid-pack ATR (3.75%, cross-sectional rank 0.55), and **negative** Accel (-15); only 5% of the buys were within 8% of a high and 50% were above the 200-DMA. That is dip-buying mega-liquid tech, and its matched history is **neutral** (cells from −0.14 to +0.10pp, every CI spanning zero). The style the brief hypothesised — near-high, low-ATR, high-RS — is the one cell that is *significantly negative* (-0.191 [-0.34,-0.02]pp). The leak is on the exit side: 11 of the 13 names he sold that week were higher at the 2026-09-04 close (median +2.3%, IREN +14.8%, DELL +9.2/+10.6%).**

| date | side | symbol | signal bar | ATR% | RS 1m | Accel | vs 52wh | $vol/day | matched cell | cell P(+5%/10d) | cell plan ret (pp) | vs 2026-09-04 close |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-09-05 | BUY | KEYS | 2026-09-04 | 3.5 | 0.36 | -29 | -12.7% | $349M | pullback · atr_t2 · rs_t2 | 41.4% | -0.106 | n/a (after last bar) |
| 2026-09-05 | BUY | NFLX | 2026-09-04 | 3.1 | 0.76 | +67 | -38.2% | $2,130M | mid_dd · atr_t2 · rs_t3 | 46.1% | -0.070 | n/a (after last bar) |
| 2026-09-05 | BUY | AVGO | 2026-09-04 | 3.6 | 0.06 | -42 | -27.7% | $7,156M | mid_dd · atr_t2 · rs_t1 | 44.3% | +0.046 | n/a (after last bar) |
| 2026-09-05 | BUY | P | 2026-09-04 | 5.9 | 0.88 | -3 | -16.4% | $357M | pullback · atr_t3 · rs_t3 | 59.7% | -0.186 | n/a (after last bar) |
| 2026-09-05 | BUY | LLY | 2026-09-04 | 3.1 | 0.33 | -27 | -11.1% | $2,903M | pullback · atr_t2 · rs_t1 | 38.8% | -0.101 | n/a (after last bar) |
| 2026-09-05 | BUY | INOD | 2026-09-04 | 6.6 | 0.06 | -63 | -55.5% | $63M | deep_dd · atr_t3 · rs_t1 | 65.0% | +0.095 | n/a (after last bar) |
| 2026-09-05 | BUY | AAOI | 2026-09-04 | 10.8 | 0.06 | -46 | -54.8% | $1,223M | deep_dd · atr_t3 · rs_t1 | 65.0% | +0.095 | n/a (after last bar) |
| 2026-09-04 | BUY | TSLA | 2026-09-03 | 3.9 | 0.90 | +64 | -24.6% | $11,649M | mid_dd · atr_t2 · rs_t3 | 46.1% | -0.070 | +0.51% |
| 2026-09-04 | BUY | AAPL | 2026-09-03 | 2.2 | 0.73 | -3 | -4.8% | $12,267M | near_high · atr_t1 · rs_t3 | 23.1% | -0.191 | +0.31% |
| 2026-09-04 | SELL | MRVL | 2026-09-03 | 7.5 | 0.50 | -49 | -36.7% | $4,818M | — | — | — | +2.31% |
| 2026-09-04 | SELL | ORCL | 2026-09-03 | 4.5 | 0.76 | +40 | -55.4% | $3,245M | — | — | — | -0.06% |
| 2026-09-04 | SELL | WDC | 2026-09-03 | 7.7 | 0.09 | -85 | -44.8% | $2,654M | — | — | — | +2.51% |
| 2026-09-04 | SELL | AVGO | 2026-09-03 | 3.8 | 0.09 | -40 | -27.9% | $7,072M | — | — | — | -0.17% |
| 2026-09-04 | SELL | NBIS | 2026-09-03 | 8.8 | 0.36 | -62 | -29.8% | $3,925M | — | — | — | +5.92% |
| 2026-09-04 | SELL | STX | 2026-09-03 | 7.0 | 0.33 | -65 | -30.2% | $2,811M | — | — | — | +2.67% |
| 2026-09-03 | SELL | DELL | 2026-09-02 | 6.3 | 0.75 | -25 | -4.2% | $2,323M | — | — | — | +1.30% |
| 2026-09-03 | SELL | DOCU | 2026-09-02 | 3.9 | 0.87 | -0 | -24.5% | $187M | — | — | — | +1.53% |
| 2026-09-03 | SELL | META | 2026-09-02 | 3.4 | 0.62 | +39 | -25.0% | $8,285M | — | — | — | +1.05% |
| 2026-09-03 | BUY | AVGO | 2026-09-02 | 3.5 | 0.15 | -51 | -25.8% | $6,920M | mid_dd · atr_t2 · rs_t1 | 44.3% | +0.046 | +3.36% |
| 2026-09-03 | BUY | ORCL | 2026-09-02 | 4.5 | 0.59 | +26 | -57.8% | $3,245M | deep_dd · atr_t3 · rs_t2 | 61.7% | -0.144 | +4.30% |
| 2026-09-03 | BUY | META | 2026-09-02 | 3.4 | 0.62 | +39 | -25.0% | $8,285M | mid_dd · atr_t2 · rs_t2 | 46.2% | +0.076 | +0.94% |
| 2026-09-03 | BUY | DOCU | 2026-09-02 | 3.9 | 0.87 | -0 | -24.5% | $187M | mid_dd · atr_t2 · rs_t3 | 46.1% | -0.070 | +5.25% |
| 2026-09-03 | BUY | AMZN | 2026-09-02 | 2.7 | 0.24 | -44 | -11.2% | $8,568M | pullback · atr_t1 · rs_t1 | 25.5% | -0.026 | +1.54% |
| 2026-09-03 | BUY | GOOG | 2026-09-02 | 2.4 | 0.17 | -40 | -17.5% | $5,204M | pullback · atr_t1 · rs_t1 | 25.5% | -0.026 | +0.34% |
| 2026-09-03 | SELL | IREN | 2026-09-02 | 8.8 | 0.45 | +20 | -48.5% | $1,738M | — | — | — | +14.83% |
| 2026-09-02 | BUY | STX | 2026-09-01 | 7.0 | 0.49 | -49 | -28.7% | $3,404M | mid_dd · atr_t3 · rs_t2 | 57.4% | -0.184 | +7.98% |
| 2026-09-02 | BUY | CRDO | 2026-09-01 | 9.2 | 0.33 | -65 | -33.1% | $964M | mid_dd · atr_t3 · rs_t1 | 57.7% | -0.018 | -1.30% |
| 2026-09-02 | BUY | RCAT | 2026-09-01 | 8.6 | 0.55 | +53 | -56.1% | $83M | deep_dd · atr_t3 · rs_t2 | 61.7% | -0.144 | +1.27% |
| 2026-09-02 | BUY | NOK | 2026-09-01 | 4.9 | 0.75 | -0 | -43.1% | $617M | deep_dd · atr_t3 · rs_t3 | 62.8% | -0.297 | +2.35% |
| 2026-09-02 | SELL | DELL | 2026-09-01 | 6.6 | 0.52 | -48 | -17.3% | $2,323M | — | — | — | +9.20% |
| 2026-09-02 | SELL | DELL | 2026-09-01 | 6.6 | 0.52 | -48 | -17.3% | $2,323M | — | — | — | +10.58% |
| 2026-08-28 | SELL | NVDA | 2026-08-27 | 3.2 | 0.84 | +10 | -3.6% | $24,665M | — | — | — | +1.48% |
| 2026-08-31 | BUY | META | 2026-08-28 | 3.5 | 0.71 | +47 | -26.9% | $8,732M | mid_dd · atr_t2 · rs_t3 | 46.1% | -0.070 | +8.21% |

_Matched cell (bucket · ATR tercile · RS-1m tercile) = same px-52wh bucket × ATR tercile × RS-1m tercile, ≥$10M/day, 2016→; n per cell 20k–122k. Panel's last bar is 2026-09-04, so the seven 2026-09-05 buys are **not yet measurable**._

- **Style cohort, measured.** "log_dv20>=$500M/day, within 20% of the 52w high, above the 200-DMA, rs_1m>=0.5, 2016->": n=39,834, P(+3%/5d) 43.3%, P(+5%/10d) 36.6%, plan ret -0.104 [-0.31,+0.13]pp, stop-out 42.6%, mean MFE/MAE 10d 6.30/-5.55%. TRAIN -0.034 [-0.34,+0.27] / TEST -0.115 [-0.37,+0.16] — neutral, not an edge, and not a disaster.
- **His 1–3 day holding is the part the data likes least.** Q4 shows day 1 is negative and H=5 is negative under every exit rule; his realised week worked because he was long a rallying tape, not because 1–3 days is a good horizon. Of the 13 buys made before the panel's last bar, 12 were above the fill at the 2026-09-04 close (META(Aug 31) +8.2%, STX +8.0%, DOCU +5.3%, ORCL +4.3%, AVGO +3.4%, NOK +2.4%, AMZN +1.5%, RCAT +1.3%, META(Sep 3) +0.9%, TSLA +0.5%, GOOG +0.3%, AAPL +0.3%; only CRDO −1.3%) — one week, one regime, n=13, long a tape that rallied: that is noise, and it must not be read as validation of the style.
- **Gap discipline: already good.** None of the seven 2026-09-05 fills paid a >+1% gap over the prior close (NFLX +0.95% was the largest; KEYS −0.68%, P −1.25%, INOD −1.33%, AVGO −0.75% were bought *below* the prior close). The Q5 veto would not have blocked a single one.
- **The one behaviour worth changing.** Selling into strength on day 1–2 is exactly the +T take-profit rule that Q4 measures as the single biggest drag on this plan. On the five same-week round trips he captured most of the move on three (ORCL +4.4% vs +4.3% by 09-04, AVGO +3.5% vs +3.4%, META ≈flat) but gave up ground on two (DOCU +3.7% vs +5.3%, STX +5.2% vs +8.0%); on the six *outright* exits of older positions every name kept going (IREN +14.8%, DELL +9.2/+10.6%, NBIS +5.9%, WDC +2.5%, MRVL +2.3%, NVDA +1.5%). Widening the target and letting the time exit do the work is the change the data supports. **Caveat on this column:** the 2026-09-04 sells are marked against that same day's close, so they measure only the rest of the session; the 09-02/09-03 sells are marked 1–2 sessions forward.

---
## What this means for the model

**Supported — carry these into the harness:**
1. **ATR%/rvol as the volatility tier, not as alpha.** `atr_pct14` ranks P(+5%/10d) by +44pp and P(+10%/14d) by +39pp — the SPEC's prior is confirmed on 2.6M rows. It ranks the *net plan return* the wrong way (−0.25pp). Use it to define the tier the model selects **within**, exactly as SPEC §0 says; benchmark B1 is the right benchmark.
2. **The gap-up veto (`gap_at_entry ≥ +1×ATR`, or ≥+3%).** −0.48pp [−0.79,−0.19] and −0.59pp [−0.86,−0.32] on the leaders cohort; costs ~1% of candidates. This is the only pre-registered gate Lane Q can support at 2 s.e. **Note it needs a feature the dataset does not yet carry**: `entry_gap = entry_open/close_t − 1` is reconstructable from the panel but is not a column (I merged it in Q5).
3. **Longer H, wider T.** Re-cut the primary label to **T=10%, H=14** (or keep T=5/H=10 as the label but score on `plan_ret_p10_h14`): the whole surface improves monotonically with H and T, and days 11–14 still add MFE. H=5 cannot clear a 0.25% round trip under any exit rule and should be dropped from the sensitivity grid as a *production* candidate.
4. **Bucket features that are worth their place:** `px_52wh` / `px_ath` (the leaders-vs-drawdown axis is the largest non-volatility effect found, and it points the *opposite* way to intuition), `log_dv20` (the mega-liquid-under-ATH cell is the only positive-leaning one in TEST), `px_sma200`.

**Killed or demoted — do not spend model capacity here:**
5. **`accel` as a standalone ranker (benchmark B3).** IC −0.0004 [−0.008,+0.007]; zero inside every ATR tercile; D10−D1 plan return −0.07pp. Keep it in the feature matrix if the ML wants it as an interaction, but the answer to the owner's question is no. Same for `mom_score` (IC −0.007) and `rs_1m`/`rs_3m` — B4 and B5 will not clear G-C.
6. **"Buy last week's winners".** r_5d/r_10d/r_21d all have negative rank IC with CIs excluding zero and the top decile is the most negative slice measured (−0.23pp, stable TRAIN/TEST). If anything, short-term return enters with a *negative* sign — which is a reversal factor, not the momentum factor the dashboard implies.
7. **"Good business near its high".** −0.17pp with a CI excluding zero, worse in TEST than TRAIN, worse still with a >50-DMA filter. If the model ends up over-weighting near-high low-ATR names it is walking into the one cell that is reliably negative.
8. **Tight take-profits.** T=3% is the worst column of the surface at every H and in every ATR tercile (−0.19 to −0.29pp). The +3% end of the owner's +3–10% ambition is not reachable profitably with an ATR stop.

**Framing the gates (SPEC §0).** Because the cohort mean is −0.12pp, **G-B (top-10 net plan return > 0 with a CI excluding 0) is a hard gate**: the model has to find ~+0.3pp of selection just to reach zero at T=5/H=10, or it has to be run at T=10/H=14 where the cohort mean is already ~0.00pp. I recommend the harness reports both labels so the gate is not silently decided by the label choice. If Lane H's champion clears G-A (precision lift) but not G-B, SPEC's "capability ranker" disclosure is the honest outcome, and Q1–Q3 say that is the likely one.

## Data defects and traps found

- **Sampling cadence trap (material for every lane).** Formation dates are every 4th session 1998→2025-08 but **every** session from 2025-09-01. Pooling without thinning gives 2025-26 roughly 4× its share of any pooled estimate. Lane Q thins the daily era to every 4th session for all pooled numbers; `q_common.load(thin_daily=True)` does it. Lanes H/B/C should do the same or weight by cadence.
- **`entry_open` is 0 or NaN on 2,962 rows (0.09%)** — the `divide by zero` warning at build_dataset.py:326. All of them are unmatured rows (mostly the scoring date), so **no matured label is affected**; `r_o1_c1` is finite on 100% of matured rows. Cosmetic, but worth guarding before the daily scoring job uses `entry_open`.
- **No `entry_gap` column.** The single most useful gate Lane Q found needs `entry_open / close_t − 1`; `gap_1d` is the *formation-bar* gap, not the entry gap. Add it to the builder (I reconstruct it from `ohlcv_repaired.parquet` in `code/q5.py`).
- **`px_ath` and `px_52wh` diverge hugely for long-term decliners** (DOCU −78.9% vs −24.5%, NOK −83.8% vs −43.1%). Not a bug — but any bucket rule must say which one it means; Q3 bucket (e) deliberately uses `px_ath`.
- **Label machinery verified.** An independent re-implementation of the next-open barrier walk on 300 names / 134,252 rows agrees with the dataset's `y_p5_h10` on 99.99% of rows and correlates 0.9999 with `plan_ret_p5_h10`. No defect found in the labels.
- **Ticker `P` resolves inside the panel** (ATR 5.9%, +32% over the 200-DMA, $357M/day). If that is not the instrument the owner traded, the Q6 row for it is wrong; every other symbol matched.

_Lane Q scripts: `code/q_common.py`, `code/q1.py` … `code/q6.py`, `code/q4b.py`, `code/q_assemble.py`. Machine-readable numbers in `results/questions.json`._
