# Independent Validation Report — Swing Target Odds Model (M-021), version 1

| field | value |
|---|---|
| Model | M-021 · Swing Target Odds Model · champion configuration `logit_rank` (logistic regression on 89 within-date rank inputs, label `y_p5_h10`) |
| Model version | v1 (developer document `docs/DEV_M-021_v1.md`, rendered 2026-09-08 02:07) |
| Validator | independent lane V (separate session; own code under `code/v_*.py`; nothing imported from `code/wf_swing.py` for any replication figure) |
| Validation date | 2026-09-08 |
| Tier | 2 (materiality Medium × complexity High) — tier assignment reviewed and accepted; see §10 |
| Scope | Full seven-lane review: conceptual soundness, data, implementation, out-of-time and segment performance, calibration, robustness/sensitivity, governance. Covers the walk-forward object (OOS 2016–2025 + the untouched 2025-09→2026-08 acceptance window) and the production scoring path as at 2026-09-04. |
| Out of scope | The economics of the owner's discretionary overlay (entry timing, sizing, the pre-open gap board); the M-001 repaired panel's own construction; other markets. |
| Materials reviewed | `SPEC.md`, `docs/DEV_M-021_v1.md`, `MODEL_CARD.json`, `results/champion.json`, `results/walkforward_swing.json`, `results/calibration_swing.json`, `results/lift_bands_logit_rank.json`, `results/pbo_swing.json`, `results/replan_swing.json`, `results/plans_extra_logit_rank.json`, `results/feature_audit.json` + `FEATURE_AUDIT.md`, `results/BACKTEST.md` + `backtest_swing_*.json`, `results/QUESTIONS.md`, `results/dataset_meta.json`, `results/filter_funnel.json`, `results/feature_dictionary.json`, `results/trial_ledger.jsonl`, `experiments.log`, `results/scores_today.csv` + `scores_meta.json`, `code/build_dataset.py`, `code/wf_swing.py`, `code/score_today.py`, `code/monitor.py`, `code/run_daily.sh`, `code/c_calib_pbo.py`, `code/finalize.py`. |
| Data accessed | `data/dataset_swing.parquet` (3,161,755 rows), `data/panel.parquet` (14,677,973 bars), `validation/wf_preds/*.parquet` (27 configurations), `models/final_y_p5_h10.joblib`. Read-only; no repository artefact was modified. |
| Validator code | `code/v_00_base.py`, `v_01_replicate.py`, `v_02_data.py`, `v_03_perf.py`, `v_04_calib.py`, `v_05_robust.py`, `v_06_prod.py`, `v_07_control.py`, `v_08_gov.py`, `v_09_decomp.py` |

---

## 1. Executive summary

**Purpose.** M-021 ranks liquid US names each day for the owner's swing plan — enter at the next open, take profit at +5%, stop at 1.5×ATR14, time-exit after 10 sessions. The development lane concluded that the money gate (G-B) failed and shipped the model as a *capability ranker* ("which names can travel") with plan guidance, disclosing "no directional edge".

**Scope of this validation.** Independent re-derivation of every headline number from the stored out-of-sample predictions and from the raw bars; independent re-scoring of the production path; a 1,296-cell sensitivity grid; paired benchmark tests; a data-integrity trace; and a governance review against the 18-section development standard.

**Limitations of this validation.** I validated the *artifacts as they stand*. I did not re-fit the walk-forward (the folds were not re-estimated from scratch, so a defect inside `fit_predict` that is invisible in the stored predictions would not be caught — although the exactness of the production re-score, which does re-fit end to end, materially reduces that risk). Survivorship was bounded from the panel itself, not against an external delisting reference. The 27 configurations were taken as given; I did not search for a better learner. The acceptance window is a single 12-month period.

**Conclusion.** The developer's own headline verdict — *no directional edge, the plan does not pay* — is correct, honestly reached, and I confirm it with an exact replication and with a 1,296-cell grid in which **not one cell** produces a positive plan return with a confidence interval above zero. But the *surviving* claim does not stand. The champion is, to three significant figures, a monotone transform of `atr_pct14` (per-date Spearman 0.971), and on the single gate it passes it is **significantly worse** than that one free variable (paired precision difference −0.0166, 95% CI [−0.0286, −0.0044]). The reason is structural and is the finding the development document does not draw: the classifier's objective is *anti-correlated with the decision's payoff*. Because the stop is volatility-scaled and the target is fixed, the break-even hit rate rises with volatility faster than the hit rate does — and P(hit) sits below break-even in **all ten ATR deciles**. A model that maximises P(hit) is therefore built to lose, and 90.8% of its top-10 comes from the single worst decile for that purpose.

**RATING**

| stated use | rating |
|---|---|
| **"Capability ranker with plan guidance"** | **NOT FIT** — the model has no incremental value over `atr_pct14` and is significantly worse than it on the only metric it passes; the precision claim additionally rests on a panel with 100% five-year survival before 2017. |
| **"Profit ranker for the owner's plan"** | **NOT FIT** — G-B and G-C fail as the developer reports; the champion also loses to a random top-10 pooled (−0.158pp) and in the untouched acceptance window (−0.548pp); 0 of 1,296 sensitivity cells produce a CI above zero. |

**Reliance.** None. No position decision may rely on M-021 output. The model may be relied on as a documented negative result and as evidence for the exit-plan and volatility findings — each of which is reproducible without it.

**Conditions.**

| # | condition | owner | due |
|---|---|---|---|
| C1 | Withdraw the "capability ranker" claim, or re-establish it with a pre-registered paired test against `atr_pct14` | Digant | 2026-10-15 |
| C2 | Correct the champion-selection rule so it reproduces the champion, or re-apply the documented rule and re-run `finalize.py` | Digant | 2026-09-30 |
| C3 | Set the Model Hub status to "research — not fit for use"; gate or stop the published daily list | Digant | 2026-09-30 |
| C4 | Run `monitor.py` on every exit path of `run_daily.sh`; make a stale/missing `monitoring/latest.json` render RED | Digant | 2026-09-30 |
| C5 | Persist the imputation medians in the model artifact; add a reload-and-reproduce test | Digant | 2026-10-31 |
| C6 | Publish target/stop as percentages, or relabel them "from last close — recompute at your fill" | Digant | 2026-09-30 |
| C7 | Quantify the missing delisting mass and restate precision as a numeric upper bound | Digant | 2026-11-30 |
| C8 | Split the earnings screen into pass / fail / unknown | Digant | 2026-10-15 |
| C9 | Re-run at least three OOS folds at daily cadence, or label every walk-forward number "every-4th-session" | Digant | 2026-10-31 |
| C10 | Version-control the project; rebuild the dataset with the current builder before drawing further conclusions | Digant | 2026-09-30 |

**Findings: 5 High, 8 Medium, 6 Low.**

| id | High finding (one line) |
|---|---|
| V-01 | Objective/decision mismatch — maximising P(+5% before a 1.5×ATR stop) anti-selects on the economics; P(hit) is below break-even in all ten ATR deciles and 90.8% of the top-10 sits in the worst one. |
| V-02 | No incremental value over `atr_pct14` (Spearman 0.971) and significantly worse on precision (paired −0.0166, CI [−0.029, −0.004]); loses to random pooled and in the acceptance window. |
| V-04 | The documented champion-selection rule selects `xgb_reg_rank_from2016`, not `logit_rank`; the champion is 12th of 20 on the primary metric and 19th of 20 in the untouched window. |
| V-05 | Survivorship essentially unrepaired — five-year panel survival is 100.0% for the 2000, 2005 and 2010 cohorts; dead rows are 0.65% of matured rows and none pre-2017. |
| V-06 | Every failure path in `run_daily.sh` returns before `monitor.py` runs, so the freshness RED is bypassed by exactly the event it exists to detect. |

---

## 2. Conceptual soundness

**Is a logistic classifier on the hit-before-stop label the right object?** No. The label is right; the *estimand* is wrong.

The triple-barrier label `y_p5_h10` is a faithful encoding of the owner's plan — he exits on touch, so a close-to-close return would answer a different question, and the developer is right to reject it. But the decision's value is `p·T − (1−p)·S(name)`, where the target `T` is **fixed at 5%** and the stop `S = 1.5 × ATR14%` is **volatility-scaled**. `S` ranges from 2.1% to 12.9% across ATR deciles — a factor of six. A classifier that maximises `p` therefore climbs a gradient that is *negatively* related to the payoff, because break-even `p* = S/(T+S)` rises faster in `S` than `p` does:

| ATR decile | ATR%/day | stop distance | P(hit) | break-even p* | P(hit) − p* | mean plan return | share of the champion's top-10 |
|---|---|---|---|---|---|---|---|
| 0 (lowest) | 1.40% | 2.10% | 0.120 | 0.296 | −0.176 | −0.134% | 0.0% |
| 3 | 2.38% | 3.58% | 0.295 | 0.417 | −0.122 | −0.139% | 0.0% |
| 6 | 3.46% | 5.19% | 0.444 | 0.509 | −0.065 | −0.030% | 0.0% |
| 8 | 5.06% | 7.59% | 0.567 | 0.603 | −0.036 | −0.041% | 8.5% |
| 9 (highest) | 8.60% | 12.90% | 0.673 | 0.721 | −0.047 | −0.089% | **90.8%** |

`P(hit) − p*` is negative in **every** decile. There is no volatility tier in which this plan is a positive-expectation bet, and the ranking problem the model was set is therefore unwinnable as specified. This is the single most important thing the development document does not say: it attributes the failure to "label noise" and a "flat performance-vs-capacity curve" (§9), which is a statement about the learner. The correct attribution is to the *objective*, and it is arithmetic, not empirical.

The realised decomposition of the champion's floored top-10 over the walk-forward makes the same point in money:

| list | P(hit) | return \| hit | P(stop) | return \| stop | P(time) | return \| time | total | realised break-even p |
|---|---|---|---|---|---|---|---|---|
| champion | 0.710 | +5.11% | 0.220 | −14.84% | 0.070 | −8.76% | **−0.247%** | 0.724 |
| ATR rank | 0.727 | +5.09% | 0.169 | −18.21% | 0.105 | −10.40% | **−0.459%** | 0.749 |
| random | 0.376 | +5.02% | 0.382 | −5.16% | 0.242 | −0.03% | **−0.089%** | 0.387 |
| whole floored cohort | 0.376 | +5.00% | 0.385 | −5.15% | 0.239 | −0.00% | **−0.103%** | 0.387 |

Every list falls 1.1–2.2 points short of its own break-even hit rate. The shortfall is the 0.25% round-trip cost plus the conservative same-session double-touch rule — it is not a selection failure, it is the plan.

**Is the "capability ranker" reframing legitimate, or gate-shopping?** Legitimate *in form* — SPEC §0 pre-registered the fallback verbatim ("If G-B fails: the model is declared a capability ranker … and the platform verdict says 'no directional edge'. No gate-shopping."). But the fallback was pre-registered **without a gate and without a benchmark of its own**, and when the obvious one is applied it fails (§7). Two further facts make the reframing unsafe in substance: the champion was selected on the *secondary* gate after the primary failed, by a rule that does not match the one documented (V-04); and G-A, the gate that survives, is passed by 11 of 20 configurations including five of the seven single-variable benchmarks.

**Is the target/horizon coherent with the owner's decision?** Yes. +5% at 10 sessions sits in the middle of his stated 3–10% / 1–14 day range, exits are on touch, entry is at the next open, and the (T, H) surface is carried as a pre-registered sensitivity. This part of the specification is sound.

**Is the ATR rank the right benchmark?** As a *hard* benchmark on the capability question, yes — it is the free alternative and it wins. But it is the wrong benchmark for G-C, because on the money metric `bench_atr` is the **second-worst of all 20 configurations** (−0.459%, one of only four with a pooled CI entirely below zero). Benchmarking the money gate against one of the two weakest comparators on money is a low bar. The decision-relevant baselines are the random top-10 (−0.089%) and the cohort mean (−0.103%), and the champion loses to both.

**Are the gates adequate?** G-B is a good gate: correctly specified, correctly evaluated, honestly failed. G-A is a weak gate — it is satisfiable by any volatility proxy, and I say so plainly: `bench_atr` passes it with a *higher* lift (1.966×) than the champion (1.921×). A gate the benchmark beats cannot certify the model. G-C is directionally right but mis-anchored, as above. Recommended replacements are in observation V-03.

---

## 3. Data quality

**Point-in-time integrity — verified by hand from the raw bars.** Three random matured rows were drawn and every feature and label recomputed with independent code straight from `data/panel.parquet`:

| row | r_21d | atr_pct14 | px_52wh | log_dv20 | entry_open | y_p5_h10 | plan_ret | exit_k | mfe_10 |
|---|---|---|---|---|---|---|---|---|---|
| BALL 2019-09-20 | ✓ 9e-8 | ✓ 1e-8 | ✓ 1e-8 | ✓ 1e-8 | ✓ exact | ✓ 0 | ✓ 2e-9 | ✓ 8 | ✓ 5e-8 |
| MO 2021-11-16 | ✓ 2e-9 | ✓ 6e-9 | ✓ 1e-8 | ✓ 5e-7 | ✓ 1e-6 | ✓ 0 | ✓ 8e-8 | ✓ 7 | ✓ 4e-8 |
| BKR 2005-11-15 | ✓ 2e-8 | ✓ 6e-9 | ✓ 3e-8 | ✓ 2e-7 | ✓ 1e-6 | ✓ 1 | ✓ 8e-8 | ✓ 3 | ✓ 2e-8 |

All differences are at float32 precision. The Wilder ATR recursion, the 252-day high on *highs*, the 20-day median dollar volume, the next-open entry, the 1.5×ATR stop, the stop-first double-touch rule, the gap-through fill at the open and the time-exit at the tenth close all reproduce.

**No feature uses bars after the formation date.** `code/build_dataset.py` contains seven `shift(-k)` uses; all seven are inside the label block (`O1`, `Hk`, `Lk`, `Ck`, `Ok` at lines 278–282) or the two market-return diagnostics (`ew_ret_10`, `spy_ret_10` at lines 333–336). The harness excludes every one of them from the feature set by name prefix (`y_`, `plan_ret_`, `exit_k_`, `mfe_`, `mae_`, `r_o1_`, `ew_ret_`, `spy_ret_`) plus an explicit `META_COLS` set that correctly catches the four columns that would otherwise leak: `entry_open`, `entry_gap`, `n_fwd_bars`, `censored` (and `stop_pct_atr`, `matured_14`). The champion's 89-feature list contains none of them. The date-level regime features are ranked by an *expanding* percentile over prior dates only — no cross-sectional lookahead there either. One cosmetic exception is noted at V-16: the trading-date grid uses a centred 21-day rolling median of the name count, a whole-sample cleaning step that affects which dates exist, not any value.

**Earnings features are point-in-time.** `days_since_earn` is built from 8-K item 2.02 rows whose EDGAR *acceptance* timestamp, converted to New York time and normalised, is on or before the formation date (`np.searchsorted(ed, fd, side="right") - 1`). `exp_days_to_earn = 91 − days_since` is an explicitly-flagged cadence proxy, not a knowable future date, and the developer says so in the dictionary. Correct.

**Survivorship — the material data defect (V-05).** The panel is a survivor panel for the whole training era:

| cohort active in | names | still trading five years later | five-year survival |
|---|---|---|---|
| 2000 | 1,260 | 1,260 | **100.0%** |
| 2005 | 1,494 | 1,494 | **100.0%** |
| 2010 | 1,781 | 1,781 | **100.0%** |
| 2015 | 2,180 | 2,114 | 97.0% |
| 2020 | 2,579 | 2,523 | 97.8% |

Only 184 of 3,351 symbols have bars ending before 2026-06, and **none end before 2017**. Dead-name rows are 0.65% of matured rows (0.60% inside the OOS years) against a realistic US five-year delisting rate in the 25–35% range. The "241 recovered delistings" of SPEC §1 therefore repair the last nine years, not the first nineteen. Dead rows carry a *higher* hit rate (0.489 vs 0.397) and a much worse plan return (−0.71% vs −0.11%), so the direction of the bias is as assumption A7 states — but A7's magnitude ("15–25% relative", imported from M-001) is not measurable in this dataset, and the claim it qualifies (precision 0.710) is the only claim the model still makes.

**Cadence trap.** The dataset is every 4th session 1998→2025-08 (1,740 cohorts) plus every session 2025-09→2026-09 (255 cohorts) — 23.3% of all rows come from the final 3.6% of the time span. The lanes handle this correctly where it matters: `f1_univariate.py`, `c_calib_pbo.py` and `b_common.py` all separate `daily==0` from `daily==1`, and the walk-forward folds use `daily==0` only. Two residual traps: the §5 base-rate table pools both cadences inside 2025 and 2026 without saying so, and the "2025" OOS fold is only 41 sampled days (January–August) because September onwards belongs to the daily era (V-18). The cadence *effect* is measured in §4 and is not negligible (V-08).

---

## 4. Assumptions

**Developer's register (§12), assessed.**

| # | assumption | validator's assessment |
|---|---|---|
| A1 | Entry at next open; gap-through stops fill at the open; targets are limits filled at max(target, open); | **Accepted.** Reproduced exactly on three hand traces. Conservative on the double touch. |
| A2 | 0.25% round trip | **Accepted, and immaterial to the verdict.** At 10bp the base cell is −0.097%, at 50bp −0.497%; no cost in the tested range makes the plan positive with a CI above zero. |
| A3 | Bars ≤ formation date; EDGAR by acceptance date | **Accepted.** Verified by code audit and by hand trace. The developer's "a leak would inflate OOS — the results are ~zero, the opposite signature" is a sound argument and it holds. |
| A4 | Within-date ranks remove level drift without removing signal | **Accepted.** Rank PSI ≈ 0; the raw-level challenger does not lead. |
| A5 | Every-4th-session cohorts represent the daily decision | **REJECTED.** Measured directly on the acceptance window: 240 daily dates give −0.652%, the every-4th-day subsample of the same dates gives −0.441% — a 0.21pp artefact, the size of the entire claimed advantage over the benchmark (V-08). |
| A6 | Current sector map is a fair PIT proxy | **Accepted as immaterial.** Sector segmentation shows no cell where the champion beats the ATR rank by more than 0.15pp. |
| A7 | Survivorship partially repaired; precision inflated ~15–25% relative | **Not evidenced.** The bound is imported from M-001; in *this* panel the repair covers 2017+ only and pre-2017 survival is 100% (V-05). |

**Implicit assumptions the validator adds.**

| # | implicit assumption | why it matters |
|---|---|---|
| B1 | The published `target_px` / `stop_px` are actionable order levels | They are computed off the **last close**, while every label and metric is defined off the **next open** (V-11). On a list averaging 8.6% daily ATR in its top decile this is a material basis difference. |
| B2 | A missing earnings date means no earnings inside the window | `screen = … & (earn_window.fillna(0) != 1)`. 48.4% of screened names have no EDGAR coverage, so the owner's earnings rule silently does not apply to half the list (V-09). |
| B3 | The persisted model artifact is the model | It is not: the imputation medians live only inside the fitting script, and 49.3% of live rows need them (V-10). |
| B4 | The dataset on disk was produced by the builder on disk | It was not: `build_dataset.py` is 20 minutes newer and writes a column the dataset lacks (V-12). |
| B5 | Level probabilities are unusable | The classifier is in fact well calibrated on the walk-forward (BSS +0.108, ECE 0.012, slope 1.00); the suppression is more conservative than the evidence requires, and the acceptance-window ECE of 0.095 that *would* justify caution is not disclosed (V-17). |
| B6 | SPY-relative returns measure selection | They are not beta-adjusted; the champion top-10's +1.03% ten-session SPY-relative return is largely compensation for carrying 8.6%-ATR names in a tape that was up on 68% of the sampled days (V-19). |

---

## 5. Implementation review — replication

**Method.** `code/v_01_replicate.py` re-implements the top-K decision metrics from first principles (within-date rank, top-10, per-day precision and mean plan return, cohort base rate as the mean of daily means, month-block bootstrap with 300 draws at seed 7) and applies them to `validation/wf_preds/<config>.parquet` joined to `data/dataset_swing.parquet` on (fdate, symbol). Nothing is imported from `code/wf_swing.py`.

**Tolerance declared before running:** precision ±0.002, net plan return ±0.02pp, lift ±0.01, day counts exact.

| metric | scope | developer | validator | difference | within tolerance |
|---|---|---|---|---|---|
| precision@10 | logit_rank pooled | 0.71021 | 0.71021 | 0.00000 | ✓ |
| base rate | logit_rank pooled | 0.36966 | 0.36966 | 0.00000 | ✓ |
| net plan return | logit_rank pooled | −0.2467% | −0.2467% | 0.0000pp | ✓ |
| bootstrap CI | logit_rank pooled | [−0.696%, +0.197%] | [−0.696%, +0.197%] | 0.000pp | ✓ |
| decision days | logit_rank pooled | 607 | 607 | 0 | ✓ |
| precision@10 | logit_rank acceptance | 0.76333 | 0.76333 | 0.00000 | ✓ |
| net plan return | logit_rank acceptance | −0.6517% | −0.6517% | 0.0000pp | ✓ |
| precision@10 | bench_atr pooled | 0.72685 | 0.72685 | 0.00000 | ✓ |
| net plan return | bench_atr pooled | −0.4587% | −0.4587% | 0.0000pp | ✓ |
| per-year precision and return | both configs, 2016–2025 | 40 values | 40 values | max \|diff\| 0.00000 / 0.0000pp | ✓ |

**Every difference is zero.** There is nothing to explain. The reported walk-forward numbers are correctly computed from the stored predictions, and the day counts confirm the sampled cadence (63 days/year, 41 in the truncated 2025 fold, 240 in the acceptance window).

**Production path — independent re-score.** `code/v_06_prod.py` loads `models/final_y_p5_h10.joblib`, rebuilds the 89 rank inputs for the last formation date (2026-09-04) with its own code — within-date percentile ranks for the 72 cross-sectional features, and the expanding prior-dates percentile reconstructed by bisection for the 17 date-level features — and re-scores all 2,962 names. *(`code/score_today.py` was not executed: it would overwrite `results/scores_today.csv`.)*

| check | result |
|---|---|
| Spearman, 200 random names | **0.9999940** |
| Pearson, same 200 | 0.9999995 |
| Spearman, all 2,962 | 0.9999988 |
| median \| score difference \| | 2.9e-08 |
| max \| score difference \| | 3.6e-04 |
| top-10 symbols | **identical** (FCEL, AXTI, UMAC, KEEL, AEHR, HYMC, WYFI, MXL, RXT, LPTH) |

The residual 3.6e-04 is diagnostic rather than benign: it occurs only on rows with NaN features, where I had to substitute the scoring-date median because the *training* medians used by `score_today.py` are not saved in the artifact (V-10).

**Missing-input and boundary behaviour.**

| test | result | assessment |
|---|---|---|
| all-NaN row through the persisted artifact | `ValueError: Input X contains NaN` | The artifact has no imputer; production imputes outside it. **Defect** (V-10). |
| share of live rows with ≥1 NaN feature | 1,459 / 2,962 = **49.3%** | Driven by the earnings block (`days_since_earn` 48.4%, `exp_days_to_earn` 48.9% missing). |
| all inputs at rank 0.0 | score 0.0517 | Monotone, bounded, sensible. |
| all inputs at rank 0.5 | score 0.3562 | ≈ the cohort base rate. Sensible. |
| all inputs at rank 1.0 | score 0.8487 | Sensible. |
| out-of-range inputs (−5, +5) | 4.7e-12 / 1.0000 | Saturates rather than extrapolating wildly — acceptable, but no input-range guard exists. |
| observed live score range | 0.103 – 0.676 | Well inside the boundary responses. |

---

## 6. Limitations

1. **The verdict is a property of the plan, not only of the model.** Every configuration tested, including a random draw, loses money under +5% / 1.5×ATR / 10 sessions. This validation does not establish that no swing model can work — only that this objective cannot.
2. **The walk-forward was not re-fitted.** I replicated metrics from stored predictions and re-fitted only the production model. A defect inside the fold-level fitting that reproduces itself identically in the stored predictions would not be caught.
3. **Survivorship is bounded, not corrected.** I measured what the panel is missing; I did not measure the true delisting distribution against an external reference, so the size of the inflation in precision remains unquantified.
4. **One acceptance window.** Twelve months, 240 decision days, one market regime (68% of sampled walk-forward days are up-tape and the acceptance window is a rising market).
5. **The sensitivity grid is exhaustive in the plan dimensions but not in the model dimension.** I did not search for a learner or a feature set that would work; the developer's 27 configurations and the flat capacity curve make that search unpromising, but it was not done.
6. **Sector labels are the current GICS map.** Segment results by sector are indicative only.
7. **Fills are assumed, not observed.** No execution data exists for this strategy; A1 is untested against real fills.

---

## 7. Alternatives and benchmarking

**The champion is the ATR rank.** Per-date Spearman correlation between the champion's score and `atr_pct14` is **0.971 mean, 0.973 median** (p10 0.959, p90 0.981) over a 400k-row sample of the walk-forward. The 89-feature logistic regression is a monotone transform of one free variable. The top-10 lists differ (mean overlap 4.24/10 walk-forward, 3.79/10 acceptance) only because a 0.97-correlated ranking still shuffles at the very tip.

**Paired month-block bootstrap of the daily difference (4,000 draws, blocks = calendar months).**

| comparison | era | mean difference | 95% CI | verdict |
|---|---|---|---|---|
| precision, champion − `bench_atr` | walk-forward | **−0.0166** | **[−0.0286, −0.0044]** | champion **significantly worse** |
| precision, champion − `bench_atr` | acceptance | −0.0058 | [−0.0252, +0.0148] | no difference |
| plan return, champion − `bench_atr` | walk-forward | +0.212pp | [−0.051, +0.479] | **not significant** |
| plan return, champion − `bench_atr` | acceptance | +0.062pp | [−0.333, +0.528] | not significant |
| plan return, champion − `bench_random` | walk-forward | −0.158pp | [−0.514, +0.185] | champion worse, not significant |
| plan return, champion − `bench_random` | acceptance | −0.548pp | [−1.792, +0.486] | champion worse, not significant |

**This refutes the development document's claim** that the model is "less bad" than the ATR rank (−0.25% vs −0.46%): the paired difference is +0.21pp with a CI that spans zero. The point estimate is in the model's favour; the evidence is not.

**Inside ATR terciles** — the control SPEC §0 said the ML "has to add … selection inside the volatility tier to be worth anything":

| ATR tercile | champion precision | ATR-rank precision | champion return | ATR-rank return | difference |
|---|---|---|---|---|---|
| low | 0.339 | 0.322 | −0.19% | +0.01% | **−0.20pp** |
| mid | 0.464 | 0.451 | −0.12% | −0.08% | **−0.03pp** |
| high | 0.710 | 0.727 | −0.25% | −0.46% | +0.21pp |

The pooled "advantage" is entirely the high tercile, which *is* the unconstrained top-10. Inside the volatility tier, the model adds nothing on return in two of three terciles. It does add a little precision in the low and mid terciles — and loses money doing so, which is V-01 again.

**Exit-plan control (the "plan guidance" claim).** The re-plan table in DEV §10 recommends a longer hold; recomputed on identical folds with the controls the development document omits:

| plan (from the next open) | champion top-10 | ATR-rank top-10 | random top-10 | whole floored cohort |
|---|---|---|---|---|
| +3% / 5 sessions | −0.54% | −0.64% | −0.19% | −0.20% |
| +5% / 10 sessions (the owner's) | −0.25% | −0.46% | −0.09% | −0.09% |
| +10% / 14 sessions | +0.32% | −0.03% | +0.06% | +0.06% |
| hold 10 sessions, no barriers | +1.87% | +1.45% | +0.48% | +0.41% |
| hold 14 sessions, no barriers | +2.82% | +2.28% | +0.77% | +0.63% |

The surface is monotone in the target for the champion, the ATR rank **and** random alike — it is a right-tail payoff property of high-volatility names, not model guidance (V-14). The champion's edge over the free ATR rank on the best cell is +0.54pp with no interval; its edge over random is the volatility tier, which the owner can select himself.

**Other benchmarks.** The seven pre-registered benchmarks were built first, as required, and are evaluated on identical folds — good practice, correctly executed. `bench_r5d_rev` (short-term reversal) beats the champion on plan return in 8 of 10 years against the ATR rank versus the champion's 7, and `rule_m011_mom` is the second-best configuration overall — both are one-line rules.

---

## 8. Monitoring assessment

The five-layer plan is well structured and the freshness, coverage and stability thresholds are sensible in isolation. Three defects:

1. **The controls are bypassed on failure (V-06, High).** `code/run_daily.sh` calls `monitor.py` only on the success path. `refresh_panel.py`, `build_dataset.py` and `score_today.py` each `exit 1` on failure; the settled-session guard `exit 3`; the already-scored guard `exit 0`. On any of those paths `results/monitoring/latest.json` retains the previous GREEN, which the platform then reads. The freshness RED — the control that exists precisely to catch a stale list — cannot fire on the event that makes the list stale.
2. **The outcomes threshold cannot fire at the model's own performance (V-07).** RED requires the 90-day mean plan return to have a bootstrap CI *entirely below zero*. At −0.25% per trade with a per-day standard error of roughly 0.20–0.27pp over ~90 decision days, that CI spans zero. The monitor is calibrated to detect something materially worse than a model already known to lose money.
3. **Nothing is monitored against the benchmark.** For a "capability ranker" the only decision-relevant question is whether the list still beats the ATR rank. No layer computes that. The precision AMBER floor (1.2× base) sits far below the validated 1.92× and would tolerate a 38% deterioration silently.

**Observed in practice.** The first monitoring report (`docs/MON_M-021_2026-09.md`, cycle 2026-09-04) returns **GREEN — no breach** with every discriminating layer reading "not measurable": 0 settled picks, no overlap baseline, no PSI reference, no live reliability. A monitor whose default state on no information is GREEN, on a model rated NOT FIT, is a control that reports the absence of evidence as evidence of health. It should read AMBER — insufficient data until the first vintages settle.

Retrain triggers (quarterly, any RED, or PSI ≥ 0.25 for two consecutive months) are appropriate in form. Change control (a champion, label or feature-set change routes to re-validation; a same-configuration refit is a light-path recalibration) is correctly specified. `results/picks_log.json` appends vintages and never deletes — good.

---

## 9. Testing performed

| # | test | purpose | method | criterion | result | pass/fail |
|---|---|---|---|---|---|---|
| T1 | Metric replication | Confirm the headline is correctly computed from the OOS predictions | Own top-K code on `wf_preds` × dataset; pooled, 10 folds, acceptance; both `logit_rank` and `bench_atr` | \|Δprecision\| ≤ 0.002 and \|Δreturn\| ≤ 0.02pp on every cell | max Δ = 0.00000 / 0.0000pp; CI reproduced to 3 dp; day counts identical | **PASS** |
| T2 | Raw-bar hand trace | Confirm features and labels are what the definitions say | 3 random matured rows recomputed from `panel.parquet` (10 quantities each) | relative difference < 1e-4 | max 1.4e-6 (price), 8e-8 (ratio) | **PASS** |
| T3 | Leakage audit | Confirm no feature uses post-formation bars | Static audit of all 7 `shift(-k)` uses + `feature_cols` prefix rules + `META_COLS` + the champion's 89-name list | no forward column reachable as a feature | none reachable; date-level ranks use prior dates only | **PASS** |
| T4 | Earnings PIT | Confirm event features respect the acceptance date | Code trace of `searchsorted(ed, fdate, side="right")−1` on EDGAR acceptance timestamps in New York time | events on or before the formation date only | satisfied | **PASS** |
| T5 | Survivorship | Quantify the residual bias | Five-year survival of the panel's 2000/2005/2010/2015/2020 cohorts; label statistics on dead vs live rows | five-year survival materially below 100% | 100.0% / 100.0% / 100.0%; dead rows 0.65% of matured rows | **FAIL** (V-05) |
| T6 | Cadence (A5) | Test the claim that every-4th-session cohorts represent the daily decision | Same model, same acceptance window, all 240 dates vs the every-4th subsample | difference materially below the claimed edge (0.21pp) | −0.652% vs −0.441% = 0.21pp | **FAIL** (V-08) |
| T7 | Production re-score | Confirm the published list is reproducible from the persisted artifact | Reload joblib, rebuild the 89 rank inputs independently, re-score 2,962 names | Spearman ≈ 1.0 on 200 random rows | 0.999994; top-10 identical | **PASS** |
| T8 | Missing-input / boundary | Confirm graceful degradation | NaN rows, all-0 / all-0.5 / all-1 rows, out-of-range ranks, through the artifact | no unhandled exception; bounded monotone output | bounded and monotone, but `ValueError` on NaN and 49.3% of live rows carry one | **FAIL** (V-10) |
| T9 | Paired benchmark test | Test "less bad than the ATR rank" | 4,000-draw month-block bootstrap of the daily paired difference, both eras | CI on the return difference above zero | +0.212pp, CI [−0.051, +0.479] | **FAIL** (claim unsupported) |
| T10 | Benchmark precision test | Test the surviving capability claim | Same, on precision | champion ≥ benchmark | −0.0166, CI [−0.0286, −0.0044] — champion significantly worse | **FAIL** (V-02) |
| T11 | ATR control | Test for selection inside the volatility tier | Top-10 chosen inside each within-date ATR tercile | positive return difference in ≥ 2 of 3 terciles | −0.20pp / −0.03pp / +0.21pp | **FAIL** |
| T12 | Objective coherence | Test whether maximising P(hit) can pay | Break-even p* = S/(T+S) vs realised P(hit) by ATR decile | P(hit) > p* in at least one decile | negative in all ten | **FAIL** (V-01) |
| T13 | Sensitivity grid | Find any configuration in which the plan pays | 1,296 cells: cost × floor × K × T × H × filters × era; month-block CI on the leading positive cells | ≥ 1 cell with a CI above zero | 0 of 1,296 | **FAIL** (as expected) |
| T14 | Multiple testing | Test whether the best cell survives deflation | √(2 ln M) with M = 1,296 → 3.79 s.e.; Bonferroni two-sided z = 4.12 | best \|t\| > 3.79 | best t = +1.61; largest \|t\| cells are negative (t = −5.0) | **FAIL** (no surviving cell) |
| T15 | Calibration | Test the "no level probability" claim | Own decile reliability, Brier skill, ECE, slope, per year and pooled | ECE < 0.05 and slope in [0.8, 1.2] to call the level usable | pooled: BSS +0.108, ECE 0.0115, slope 1.00, top-decile ratio 1.03. Acceptance: BSS +0.046, **ECE 0.095**, ratio 0.91 | **PASS on the walk-forward, FAIL out of time** (V-17) |
| T16 | Lift-band stability | Test whether the published bands hold out of time | Recompute every band in the acceptance window | realised lift within 10% of the card | top0.5% 1.98 → 1.67; top1% 1.89 → 1.67; top5% 1.72 → 1.58 (−15%) | **FAIL** (V-15) |
| T17 | Champion-selection audit | Confirm the documented rule reproduces the champion | Apply the stated rule to `walkforward_swing.json` | rule returns `logit_rank` | returns `xgb_reg_rank_from2016` | **FAIL** (V-04) |
| T18 | Card spot-check | Confirm the inventory entry is accurate | 10 numbers traced to `walkforward_swing.json`, `dataset_meta.json`, `pbo_swing.json`, `champion.json` | all match | 10/10 exact | **PASS** |
| T19 | Screen behaviour | Confirm the production screen implements the stated rule | Join `scores_today.csv` to the dataset on earnings coverage | earnings rule applies to the whole screened list | 1,094/2,259 (48.4%) have no coverage and are treated as "no earnings" | **FAIL** (V-09) |
| T20 | Artifact/code coherence | Confirm the results are reproducible from the code on disk | File times and column sets | builder no newer than its output | builder 20 min newer; writes `entry_gap`, dataset lacks it | **FAIL** (V-12) |
| T21 | Reverse stress | Identify where the list is most harmful | Worst cells of the 1,296-cell grid | — | +3% target / 5-session horizon at 50bp, K=5: −0.85% to −0.91% per trade (t = −4.6 to −5.0), i.e. a tight target with a wide volatility stop | recorded |
| T22 | Regime, VIX, sector, price, earnings segmentation | Locate any cell of genuine advantage | Day-weighted top-10 by segment, champion vs ATR rank | a segment with a difference > 0.5pp | best is EW-up +0.28pp, VIX-high +0.30pp, VIX-mid +0.31pp; none exceeds the 0.21pp cadence artefact by a meaningful margin | **FAIL** |

**Robustness detail (T13).** One-factor sensitivity around the owner's plan (walk-forward, floored, K=10): cost 10/25/50bp → −0.097% / −0.247% / −0.497%; floor $10M/$50M → −0.247% / −0.337%; K 5/10/20 → −0.319% / −0.247% / −0.189%; filter none/gap-veto/regime/both → −0.247% / −0.212% / −0.299% / −0.278%. The gap veto helps by 0.035pp; the up-market regime filter *hurts*. The best cell in the whole grid is +0.528% (T=10%, H=14, gap veto, K=5, 10bp cost, $10M floor), t = 1.61, CI [−0.113%, +1.156%] — and it is a 10% target, i.e. not the owner's plan.

---

## 10. Governance

**Inventory entry.** `MODEL_CARD.json` is arithmetically accurate: all ten spot-checked numbers (pooled precision, pooled return, pooled AUC, the G-B CI lower bound, the acceptance return, dataset rows, symbol count, PBO, the ATR benchmark return, feature count) tie exactly to their source files. The limitations, caveats and the "no directional edge" verdict are stated honestly and without spin — this is a materially better-than-average card. Two entries are wrong in substance rather than arithmetic: `summary.perf` presents "−0.25% vs ATR-rank −0.46%" as a comparison the evidence supports (it does not — T9), and `development.performance.headline` carries "Best exit plan … time_c14 +2.5%" without the controls that make it meaningless (T14/V-14).

**`may_use` / `must_not`.** The card's `must_not` is correct as far as it goes (no directional edge, no level probabilities, no tight-target/wide-stop trading). Its `may_use` — "ranking which liquid names are CAPABLE of a +5% move … reading the plan guidance and lift bands" — is not supported and must be withdrawn (C1). My replacements are in `validation/synthesis.json`.

**Tier.** Tier 2 (Medium materiality × High complexity) is the right cell of the grid for a model of this kind, and the cadence attached to it (quarterly retrain, 12-month revalidation, daily freshness) is proportionate. But tiering answers "how much governance if we use it", and the answer here is that it should not be used. The correct disposition is **decommission, or demote to a tool** (a published ATR-based capability list carries no estimation of an unknown outcome and would not be a model at all). Continuing to retrain quarterly a model rated NOT FIT would consume Tier-2 governance for no decision value.

**Documentation completeness.** Seventeen of the eighteen standard sections are present and substantive; **section 8 is missing** (headings run 1–7 then jump to 9) — V-13. The document is unusually candid about its own negative result, carries a full assumption register with tests, a filter funnel, a trial ledger and a reproduction command line. The two gaps are the missing section and the absence of the benchmark-control tables in §7 and §10.

**Reproducibility and change control.** The project is **not under version control**, and `code/build_dataset.py` is newer than the dataset it supposedly produced and writes a column that dataset does not contain (V-12). The stated reproduction command would therefore not reproduce the pack. In an estate where concurrent sessions edit shared files, this is a real exposure.

**Retrain trigger.** Quarterly, or on any RED, or PSI ≥ 0.25 for two consecutive months. Given V-06 and V-07, "any RED" is close to unreachable, so the effective trigger is the calendar alone. Fix the monitor before relying on the trigger.

**What happens if the daily job silently fails.** `run_daily.sh` exits non-zero, the previous `results/scores_today.csv` and `scores_meta.json` stay in place with an old `as_of`, `monitor.py` never runs, `results/monitoring/latest.json` keeps its last GREEN, and the platform's Model Hub entry continues to show a fresh-looking list. There is no launchd failure alert in the plist and no external heartbeat. **The system's stated failure behaviour ("the monitor then reports RED/stale", DEV §15) is not what the code does.** This is C4, and it is the condition to fix first if the list stays published at all.

---

## 11. Observation listing

| id | sev | area | observation (short) | recommendation (short) | owner | due |
|---|---|---|---|---|---|---|
| V-01 | High | Conceptual | Binary classifier on a fixed-target / volatility-scaled-stop label anti-selects on payoff; P(hit) < break-even in all 10 ATR deciles; 90.8% of the top-10 in the worst decile | Fit the plan return directly, or scale the target to ATR so the payoff ratio is constant | Digant | 2026-11-30 |
| V-02 | High | Benchmarking | Score is a monotone transform of `atr_pct14` (Spearman 0.971); paired precision −0.0166 CI [−0.029, −0.004] (worse); return difference not significant; loses to random | Withdraw the capability-ranker claim or re-establish it with a paired test vs `atr_pct14` | Digant | 2026-10-15 |
| V-04 | High | Governance | Documented selection rule returns `xgb_reg_rank_from2016`, not the champion; champion is 12/20 on the primary metric, 19/20 in the untouched window | Restate the rule to what was applied, or re-apply the documented rule | Digant | 2026-09-30 |
| V-05 | High | Data | 100.0% five-year panel survival for 2000/2005/2010; dead rows 0.65% of matured rows, none pre-2017; dead names hit more and pay less | Quantify the missing delisting mass; restate precision as a numeric upper bound | Digant | 2026-11-30 |
| V-06 | High | Monitoring | Every failure and guard path in `run_daily.sh` returns before `monitor.py`; the freshness RED cannot fire on staleness | Run the monitor on every exit path; make stale/missing monitoring output render RED | Digant | 2026-09-30 |
| V-03 | Medium | Gates | G-A passed by 11/20 configurations and 5/7 single-variable benchmarks; `bench_atr` passes with a higher lift; G-C anchored on the second-worst configuration for the money metric | Replace G-A with a paired test vs `atr_pct14`; re-anchor G-C on random / cohort mean | Digant | 2026-10-15 |
| V-07 | Medium | Monitoring | Outcomes RED needs a 90-day CI entirely below zero — unreachable at the validated −0.25%; no layer compares against the ATR rank | Monitor the paired difference vs the ATR rank and a two-sided band on the 1.92× lift | Digant | 2026-10-31 |
| V-08 | Medium | Data / cadence | Same model, same acceptance window: 240 daily dates −0.652% vs every-4th −0.441% (0.21pp artefact = the whole claimed edge). A5 rejected | Re-run three folds at daily cadence, or label every number "every-4th-session" | Digant | 2026-10-31 |
| V-09 | Medium | Production screen | 48.4% of screened names have no earnings coverage and are treated as "no earnings"; 3 of the current top-10 | Split the screen into pass / fail / unknown; surface "earnings unknown" | Digant | 2026-10-15 |
| V-10 | Medium | Artifact | joblib omits the imputation medians; `predict_proba` raises on the 49.3% of live rows with a NaN | Move imputation into the pipeline or persist the medians; add a reload-and-reproduce test | Digant | 2026-10-31 |
| V-11 | Medium | Published output | `target_px` / `stop_px` computed off the last close while every metric is next-open based | Publish percentages, or relabel "from last close — recompute at your fill" | Digant | 2026-09-30 |
| V-12 | Medium | Reproducibility | Builder newer than its own dataset and writes a column the dataset lacks; no version control | Version-control, stamp a code hash into `dataset_meta.json`, rebuild before further conclusions | Digant | 2026-09-30 |
| V-14 | Medium | Plan guidance | "Best exit plan +2.5%" is a plan/volatility property: hold-14 gives +2.82% (champion), +2.28% (ATR), +0.77% (random), +0.63% (cohort); median −1.42% | Report every re-plan number with the ATR/random controls and the median and P(<0) | Digant | 2026-10-15 |
| V-13 | Low | Documentation | DEV doc missing section 8 (headings 1–7 then 9) | Add or renumber; check `code/docs_dev.py` | Digant | 2026-09-30 |
| V-15 | Low | Lift bands | Bands are exclusive bins with cumulative-sounding labels; row-weighted while the headline is date-weighted; ~15% decay out of time | Rename to true intervals, state the weighting, publish the acceptance-window lift | Digant | 2026-10-31 |
| V-16 | Low | Data / PIT | Trading-date grid uses a centred 21-day rolling median (whole-sample); affects grid membership only | Use a trailing median, or freeze the grid and append | Digant | 2026-11-30 |
| V-17 | Low | Calibration | The suppressed probability is the best-calibrated output (BSS +0.108, ECE 0.012, slope 1.00); the acceptance-window ECE 0.095 that would justify caution is undisclosed | State the probability with its out-of-time ECE and a recalibration step, or disclose the evidence for suppressing it | Digant | 2026-10-31 |
| V-18 | Low | Reporting | The "2025" fold is 41 sampled days (Jan–Aug), presented as a full year in the gate arithmetic | Label it "2025 (Jan–Aug)" everywhere | Digant | 2026-09-30 |
| V-19 | Low | Reporting | SPY-relative (+1.03% top-10 vs −0.16% cohort) is not beta-adjusted on a list averaging 8.6% daily ATR | Report beta- or ATR-matched relative returns, or drop the column | Digant | 2026-11-30 |

---

## 12. Rating definitions

| rating | meaning |
|---|---|
| **FIT** | The model is conceptually sound, correctly implemented, and demonstrably fit for the stated use. It may be relied on within its documented boundary with routine monitoring. |
| **FIT WITH CONDITIONS** | The model supports the stated use, but named defects must be remediated by named dates. Reliance is permitted within the stated boundary while the conditions are open, subject to any compensating control listed. |
| **NOT FIT** | The model does not support the stated use — because the estimand does not answer the decision, because the evidence does not survive an appropriate benchmark or control, or because a defect invalidates the results. Reliance is not permitted. Remediation may be attempted, but a new validation is required before any use. |

| severity | meaning |
|---|---|
| **High** | Changes the conclusion, or leaves the user exposed to a loss the controls will not detect. Must be remediated before any reliance. |
| **Medium** | Materially weakens a claim or a control without changing the headline verdict. Remediate on the stated date. |
| **Low** | Presentation, documentation or reproducibility defect. Remediate at the next revision. |

---

## 13. Materials

**Developer artefacts reviewed:** `SPEC.md` · `docs/DEV_M-021_v1.md` (17 of 18 sections) · `MODEL_CARD.json` · `PROJECT_STATE.md` · `experiments.log` · `results/champion.json` · `results/walkforward_swing.json` (27 configurations) · `results/backtest_swing_*.json` (20 files) · `results/calibration_swing.json` · `results/CALIBRATION.md` · `results/lift_bands_*.json` · `results/pbo_swing.json` · `results/replan_swing.json` + `REPLAN.md` · `results/plans_extra_logit_rank.json` + `PLANS_EXTRA.md` · `results/feature_audit.json` + `FEATURE_AUDIT.md` · `results/BACKTEST.md` · `results/QUESTIONS.md` + `questions.json` · `results/dataset_meta.json` · `results/filter_funnel.json` · `results/feature_dictionary.json` · `results/trial_ledger.jsonl` · `results/scores_today.csv` + `scores_meta.json` · `results/picks_log.json` · `state/LANE_B.md`, `LANE_F.md`, `LANE_Q.md`.

**Code reviewed:** `code/build_dataset.py` · `code/wf_swing.py` · `code/score_today.py` · `code/monitor.py` · `code/run_daily.sh` · `code/c_calib_pbo.py` · `code/finalize.py` · `code/f_common.py` · `code/b_common.py` · `code/docs_dev.py`.

**Data accessed:** `data/dataset_swing.parquet` · `data/panel.parquet` · `validation/wf_preds/{logit_rank, bench_atr, bench_random, bench_accel, xgb_rank, xgb_reg_rank_from2016}.parquet` · `models/final_y_p5_h10.joblib`.

**Validator code and outputs:** `code/v_00_base.py` (validation base table) · `v_01_replicate.py` (§5) · `v_02_data.py` (§3) · `v_03_perf.py` (§7, T9–T11, T22) · `v_04_calib.py` (T15–T16) · `v_05_robust.py` (T13–T14, T21) · `v_06_prod.py` (T7–T8) · `v_07_control.py` (exit-plan controls, NaN rates) · `v_08_gov.py` (T18–T20) · `v_09_decomp.py` (§2, T12). Findings register: `validation/observations.json`. Machine-readable synthesis: `validation/synthesis.json`.

_Independent validation lane V · 2026-09-08 · this document supersedes the "PENDING" validation block in `MODEL_CARD.json`, which the owner should update with the ratings, conditions and finding counts above._
