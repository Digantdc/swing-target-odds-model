"""q_assemble.py — merge the six question parts into results/QUESTIONS.md + results/questions.json."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_common import SCRATCH, ROOT

P = {k: json.load(open(f"{SCRATCH}/{k}.json")) for k in ["q1", "q2", "q3", "q4", "q4b", "q5", "q6"]}
L = []
A = L.append


def ci(d, dp=3):
    if d is None or d.get("est") is None:
        return "—"
    return f"{d['est']:+.{dp}f} [{d['lo']:+.2f},{d['hi']:+.2f}]"


def v(d, dp=1):
    return "—" if d is None or d.get("est") is None else f"{d['est']:.{dp}f}"


# ================================================================= header
u = P["q1"]["universe"]
A("# M-021 SWING TARGET ODDS MODEL — LANE Q: the owner's six questions, answered\n")
A(f"Dataset `data/dataset_swing.parquet` — **{u['rows']:,} matured name-days, {u['names']:,} US names, "
  f"{u['span']}**, 1,801 formation dates. Every number below is the owner's plan: **enter at the next open, "
  f"take profit at +T, stop at −1.5×ATR14, time-exit at H sessions, minus a 0.25% round trip**. "
  f"`plan ret` is that plan's mean net return in **percentage points per trade**.\n")
A("Method (non-negotiable, applied everywhere): month-block bootstrap CIs (500 draws, calendar months of "
  "`fdate` resampled — rows inside a date share a factor); chronological split TRAIN 1998–2019 / TEST 2020–2026 "
  "plus four 2-year blocks; the **production-floored** universe (20-day median $vol ≥ $10M) is the headline and "
  "the ≥$2M universe sits beside it; effect sizes in pp with n and the number of independent date/month blocks. "
  "Pooled estimates thin the 2025-09→ daily era to every 4th session, otherwise the last year carries ~4× weight.\n")
A("> **Read this first.** On this plan the *average* liquid US name loses **−0.12pp per trade** "
  "(95% CI −0.25 to +0.01). Nothing in Q1–Q3 turns that positive. So the questions below are really "
  "*\"which slice is least negative\"*, and the one thing that moves the number materially is not the "
  "stock-picking rule at all — it is the **exit rule** (Q4) and the **entry price** (Q5).\n")
A("---\n")

# ================================================================= Q1
b1 = P["q1"]["floor10"]
A("## Q1 — Is `Accel` (RS 1m − RS 6m) alone a useful ranking?\n")
A("**Verdict: no. Accel carries no information about this plan's outcome — rank IC −0.0004 (95% CI −0.008 to "
  "+0.007) — its top decile returns *less* than its bottom decile, and the U-shaped hit rate that makes it look "
  "alive is an ATR artifact that vanishes completely once you hold ATR fixed. It is not additive to ATR.**\n")
A("| Accel decile | median Accel | n | P(+3%/5d) | P(+5%/10d) | P(+10%/14d) | plan ret +5/10 (pp, 95% CI) | stop-out % | median ATR% |")
A("|---|---|---|---|---|---|---|---|---|")
for r in b1["accel_deciles"]["ALL"]:
    A(f"| D{r['decile']} | {r['feat_med']:+.0f} | {r['n']:,} | {v(r['p3_h5'])}% | {v(r['p5_h10'])}% | "
      f"{v(r['p10_h14'])}% | {ci(r['ret_p5_h10'])} | {v(r['stop_share_p5_h10'])}% | {r['atr_pct14']}% |")
A(f"\n_≥$10M/day universe, 344 month blocks. ≥$2M view: the same shape, D10−D1 plan ret "
  f"{P['q1']['all2M']['feature_spreads']['accel']['ALL']['ret_p5_h10']:+.2f}pp._\n")
sp = b1["feature_spreads"]; icb = b1["rank_ic"]
A("- **Accel vs the alternatives (D10−D1 spread on P(+5%/10d) / on plan return, and rank IC vs plan return):** "
  + "; ".join(f"`{f}` {sp[f]['ALL']['p5_h10']:+.1f}pp / {sp[f]['ALL']['ret_p5_h10']:+.2f}pp, "
              f"IC {icb[f]['ALL']['vs_plan_ret_p5_h10']['est']:+.4f}" for f in ["accel", "atr_pct14", "rs_1m", "rs_3m", "mom_score", "rvol_21"])
  + ". Only `atr_pct14` and `rvol_21` rank the *hit rate* (+44pp and +39pp), and both rank the *plan return* "
    "the wrong way (−0.25pp, −0.23pp). Momentum ranks everything slightly negatively.")
g = {(r["atr_tercile"], r["accel_tercile"]): r for r in b1["accel_x_atr"]}
A(f"- **Accel × ATR (the additivity test).** Inside ATR tercile 1 (median 1.9% ATR) P(+5%/10d) by Accel tercile is "
  f"{g[(1,1)]['p5_h10']['est']:.1f}% / {g[(1,2)]['p5_h10']['est']:.1f}% / {g[(1,3)]['p5_h10']['est']:.1f}%; "
  f"in tercile 2 {g[(2,1)]['p5_h10']['est']:.1f}% / {g[(2,2)]['p5_h10']['est']:.1f}% / {g[(2,3)]['p5_h10']['est']:.1f}%; "
  f"in tercile 3 {g[(3,1)]['p5_h10']['est']:.1f}% / {g[(3,2)]['p5_h10']['est']:.1f}% / {g[(3,3)]['p5_h10']['est']:.1f}%. "
  f"Flat in every row. Where Accel *does* move the plan return it moves it down: high-Accel × high-ATR is "
  f"{ci(g[(3,3)]['ret_p5_h10'])}, the single worst cell in the 3×3.")
A(f"- **Stability.** The D10−D1 plan-return spread by 2-year block: "
  + ", ".join(f"{k} {x['ret_p5_h10']:+.2f}pp" for k, x in b1["accel_blocks"].items())
  + f". TRAIN {sp['accel']['TRAIN']['ret_p5_h10']:+.2f}pp / TEST {sp['accel']['TEST']['ret_p5_h10']:+.2f}pp — "
    "consistently mildly negative, never an edge.")
A("- **What Accel is actually measuring.** Both tails of Accel are high-ATR names (D1 3.51% ATR, D10 3.25% vs "
  "2.6% in the middle) — a big RS-1m-minus-RS-6m gap in either direction is a volatility signature. That is the "
  "whole of the decile U-shape.\n")

# ================================================================= Q2
b2 = P["q2"]["floor10"]
A("---\n## Q2 — Do 1–4 week returns pick winners? Continuation or reversal?\n")
w = b2["winners_vs_losers"]
A("**Verdict: mild REVERSAL, not continuation. \"Buy last week's winners\" is the worst version of the plan — "
  f"{ci(w['winners_D10_r5d']['ALL']['ret_p5_h10'])}pp per trade, stable at −0.23pp in TRAIN and −0.24pp in TEST — "
  "while last week's losers lose less. The rank IC of every 2-to-21-day return against the plan return is "
  "negative and its CI excludes zero.**\n")
A("| r_5d decile | median r_5d | n | P(+3%/5d) | P(+5%/10d) | P(+10%/14d) | plan ret +5/10 (pp, 95% CI) | plan ret +10/14 | median ATR% |")
A("|---|---|---|---|---|---|---|---|---|")
for r in b2["deciles"]["r_5d"]["ALL"]:
    A(f"| D{r['decile']} | {r['feat_med']:+.2f}% | {r['n']:,} | {v(r['p3_h5'])}% | {v(r['p5_h10'])}% | "
      f"{v(r['p10_h14'])}% | {ci(r['ret_p5_h10'])} | {r['ret_p10_h14']['est']:+.3f} | {r['atr_pct14']}% |")
A("")
s2 = b2["spreads"]; i2 = b2["ic"]
A("- **Every window says the same thing.** D10−D1 plan return: "
  + ", ".join(f"`r_{k}` {s2['r_'+k]['ALL']['ret_p5_h10']:+.2f}pp (IC {i2['r_'+k]['ALL']['est']:+.4f}"
              f" [{i2['r_'+k]['ALL']['lo']:+.4f},{i2['r_'+k]['ALL']['hi']:+.4f}])" for k in ["2d", "5d", "10d", "21d"])
  + ". The r_5d IC is negative in TRAIN (−0.0099) *and* TEST (−0.0174).")
A(f"- **The absolute economics of \"buy last week's winners\".** Top-decile 5-day winners: "
  f"P(+5%/10d) {v(w['winners_D10_r5d']['ALL']['p5_h10'])}% — which looks good against the "
  f"{v(w['cohort_all']['ALL']['p5_h10'])}% cohort base rate — but they also stop out "
  f"{v(w['winners_D10_r5d']['ALL']['stop_share_p5_h10'])}% of the time and the net plan return is the most "
  f"negative slice in the table. The hit-rate lift is again pure ATR (3.61% vs 2.45% for the middle deciles).")
wt = b2["winners_by_trend"]
A(f"- **Trend does not rescue it.** Top-decile 5-day winners above the 200-DMA: "
  f"{ci(wt['D10_r5d_above_sma200']['ret_p5_h10'])}pp; below it {ci(wt['D10_r5d_below_sma200']['ret_p5_h10'])}pp. "
  f"Bottom-decile losers above the 200-DMA {ci(wt['D1_r5d_above_sma200']['ret_p5_h10'])}pp — the least-bad of the four.")
A("- **Where the reversal comes from.** The plan-return column falls monotonically from D2 to D10 while the "
  "hit-rate column is U-shaped; i.e. recent winners *do* keep moving (high MFE **and** high MAE), they just "
  "hit the stop as often as the target. Deciles 8–10 are the only ones whose CI excludes zero — the signal is "
  "reliable only as a thing to **avoid**.\n")

# ================================================================= Q3
b3 = P["q3"]["floor10"]; bk = b3["buckets"]
A("---\n## Q3 — Good business near its highs, or beaten-down turnaround?\n")
A("**Verdict: the \"good business near its high\" bucket is the one bucket that is *significantly negative* "
  f"({ci(bk['a_leaders_near_high']['ALL']['ret_p5_h10'])}pp, CI excludes 0, and negative in TRAIN and TEST). "
  "Beaten-down names show the highest hit rates, but that is volatility, not skill — once you match on ATR the "
  "drawdown buckets are neutral-to-slightly-positive and the leaders are still negative. The META/IREN-shaped "
  "setup (mega-liquid, 10–30% under its all-time high, RS 1m ≥ 0.5) is the least-bad slice in the whole study.**\n")
A("| bucket | % of universe | n | P(+3%/5d) | P(+5%/10d) | P(+10%/14d) | plan ret +5/10 (pp) | plan ret +10/14 (pp) | stop-out % | med MFE/MAE 10d | med ATR% |")
A("|---|---|---|---|---|---|---|---|---|---|---|")
NAMES = {"a_leaders_near_high": "a leaders ≥−8% of 52wh, >200DMA", "b_pullback_in_uptrend": "b pullback −20..−8%, >200DMA",
         "c_deep_drawdown": "c deep drawdown ≤−40%", "d_turnaround_bounced": "d turnaround ≤−30% + RS1m≥0.6",
         "e_megaliquid_10_30_below_ath": "e mega-liquid 10–30% under ATH, RS1m≥0.5", "x_cohort_all": "— whole cohort —",
         "f_leaders_above_sma50_too": "f leaders also >50DMA", "g_deep_dd_no_bounce": "g deep DD, no bounce"}
for k in ["a_leaders_near_high", "b_pullback_in_uptrend", "c_deep_drawdown", "d_turnaround_bounced",
          "e_megaliquid_10_30_below_ath", "f_leaders_above_sma50_too", "g_deep_dd_no_bounce", "x_cohort_all"]:
    a = bk[k]["ALL"]
    A(f"| {NAMES[k]} | {a['share_of_universe_pct']}% | {a['n']:,} | {v(a['p3_h5'])}% | {v(a['p5_h10'])}% | "
      f"{v(a['p10_h14'])}% | {ci(a['ret_p5_h10'])} | {ci(a['ret_p10_h14'])} | {v(a['stop_share_p5_h10'])}% | "
      f"{v(a['med_mfe_10'],2)}/{v(a['med_mae_10'],2)} | {a['atr_pct14']}% |")
A("")
for k, txt in [("a_leaders_near_high", "**Leaders — the worst.** Lowest hit rate (25.7%), highest stop-out share "
                "(44.3%), the only bucket whose plan-return CI excludes zero, and it gets *worse* out of sample "
                "(TRAIN −0.15pp → TEST −0.21pp). Adding \">50-DMA too\" makes it worse again (−0.18pp). A "
                "low-ATR name near its high simply cannot travel 5% in 10 sessions often enough to pay for a −3% stop."),
               ("c_deep_drawdown", "**Deep drawdown — highest odds, no edge.** P(+5%/10d) 60.0% and P(+10%/14d) 42.9% "
                "look spectacular until you see the 5.71% median ATR: these names move 7.8% up and 7.1% down in "
                "10 days. Plan return −0.16pp [−0.47,+0.15] at T=5, but **+0.24pp [−0.27,+0.76] at T=10/H=14** — "
                "the only bucket where a wide target is better than a tight one."),
               ("d_turnaround_bounced", "**Turnaround (bounced) — no better than deep-drawdown-without-a-bounce.** "
                "55.8% vs 60.4% hit, −0.17pp vs −0.16pp plan return. Requiring the bounce (RS 1m ≥ 0.6) buys nothing; "
                "it just lowers ATR slightly."),
               ("e_megaliquid_10_30_below_ath", "**The META/IREN setup — the least-bad thing in the study.** "
                "−0.07pp [−0.22,+0.07] pooled, **+0.05pp in TEST**, and positive in 3 of 4 two-year blocks "
                "(2019-20 +0.28, 2023-24 +0.10, 2025-26 +0.22; only 2021-22 negative at −0.21). Inside the *lowest* "
                "ATR tercile it is +0.04pp while leaders in the same tercile are −0.14pp. Still not a 2-s.e. edge — "
                "but it is the shape worth carrying into the model.")]:
    A(f"- {txt}")
am = b3["atr_matched"]
A("- **ATR-matched read (the honest comparison).** In ATR tercile 1: leaders "
  f"{ci(am['a_leaders_near_high|atr_t1']['ret_p5_h10'])}, deep drawdown "
  f"{ci(am['c_deep_drawdown|atr_t1']['ret_p5_h10'])}, mega-liquid-under-ATH "
  f"{ci(am['e_megaliquid_10_30_below_ath|atr_t1']['ret_p5_h10'])}. In ATR tercile 3 everything is negative "
  f"(leaders {am['a_leaders_near_high|atr_t3']['ret_p5_h10']['est']:+.2f}, deep DD "
  f"{am['c_deep_drawdown|atr_t3']['ret_p5_h10']['est']:+.2f}, mega-liquid "
  f"{am['e_megaliquid_10_30_below_ath|atr_t3']['ret_p5_h10']['est']:+.2f}). **Conditional on volatility, being "
  "beaten down is not the handicap — being near the high is.**\n")

# ================================================================= Q4
b4 = P["q4"]["floor10"]; sf = b4["surface"]["ALL"]; b4b = P["q4b"]["floor10"]
A("---\n## Q4 — Is 1–14 days the right holding window?\n")
A("**Verdict: the window is not the problem — the exit rules are. Every (T,H) cell has a mean net return ≤ 0, and "
  "the surface improves monotonically as you *lengthen* H and *widen* T. Decomposed: holding to a pure time exit "
  f"at H=10 is {b4b['T5_H10']['ALL']['D_time_exit_only']['est']:+.2f}pp and at H=14 "
  f"{b4b['T5_H14']['ALL']['D_time_exit_only']['est']:+.2f}pp; adding the −1.5×ATR stop costs ~0.09pp; adding the "
  "+5% take-profit costs another ~0.13pp; both together cost 0.28pp and turn it negative. H=5 is too short to "
  "clear the 0.25% cost under any rule. Recommendation: H=14 with T=10% or no target at all, in every ATR tercile.**\n")
A("| plan | P(target first) | plan ret (pp, 95% CI) | stop-out % | mean days held | ret/day (bp) | median hit day |")
A("|---|---|---|---|---|---|---|")
for t in [3, 5, 10]:
    for h in [5, 10, 14]:
        k = f"p{t}_h{h}"; x = sf[k]
        A(f"| T=+{t}%, H={h} | {v(x['hit_pct'])}% | {ci(x['ret_pp'])} | {v(x['stop_pct'])}% | "
          f"{x['mean_days_held']} | {x['ret_per_day_bp']:+.2f} | d{int(x['med_hit_day'])} |")
A(f"\n_≥$10M/day, 1,819,318 rows / 344 month blocks. TEST-only surface has the same ordering "
  f"(best cell T=10/H=14 {ci(b4['surface']['TEST']['p10_h14']['ret_pp'])}pp)._\n")
A("- **Exit-rule decomposition (net of cost, ≥$10M, T=5%/H=10):** target+stop "
  f"{ci(b4b['T5_H10']['ALL']['A_target_and_stop'])} → target only "
  f"{ci(b4b['T5_H10']['ALL']['B_target_only'])} → stop only {ci(b4b['T5_H10']['ALL']['C_stop_only'])} → "
  f"time exit only {ci(b4b['T5_H10']['ALL']['D_time_exit_only'])}. The take-profit is the bigger destroyer "
  "because the 10-day return distribution is right-skewed: capping the winner at +5% while carrying a "
  "−1.5×ATR (≈−4%) tail is a losing trade in expectation. Same ordering in TRAIN and TEST and in all three "
  "ATR terciles.")
mg = b4["marginal_days"]
A("- **Marginal value of the days.** Mean MFE 5/10/14 days: "
  + "; ".join(f"ATR-t{t} {mg[f'atr_t{t}']['mfe']['5']['est']:.2f}/{mg[f'atr_t{t}']['mfe']['10']['est']:.2f}/"
              f"{mg[f'atr_t{t}']['mfe']['14']['est']:.2f}%" for t in [1, 2, 3])
  + ". Open-to-close drift O1→C1/C5/C10/C14: "
  + "; ".join(f"ATR-t{t} {mg[f'atr_t{t}']['r_o1_c']['1']['est']:+.3f}/{mg[f'atr_t{t}']['r_o1_c']['5']['est']:+.3f}/"
              f"{mg[f'atr_t{t}']['r_o1_c']['10']['est']:+.3f}/{mg[f'atr_t{t}']['r_o1_c']['14']['est']:+.3f}pp"
              for t in [1, 2, 3])
  + ". **Day 1 is negative in all three terciles**; all the drift is in days 2–14 and it is still accruing at day 14.")
A("- **When the +5% target actually gets hit (T=5, H=14).** Share of *all* trades hitting in days 1–5 / 6–10 / 11–14: "
  + "; ".join(f"ATR-t{t} {mg[f'atr_t{t}']['exit_windows_pct_of_all']['hit_d1_5']}%/"
              f"{mg[f'atr_t{t}']['exit_windows_pct_of_all']['hit_d6_10']}%/"
              f"{mg[f'atr_t{t}']['exit_windows_pct_of_all']['hit_d11_14']}%" for t in [1, 2, 3])
  + ". High-ATR names resolve fast (73% of their eventual hits land by day 5); low-ATR names need the full window "
    "(only 38% by day 5, and 21% of them are still open at day 14). Cutting to H=5 throws away half the hits of a "
    "low-ATR name and gains nothing.")
A("- **Recommended (T, H) by ATR tercile — all evidence-based, none of them positive with a CI excluding 0:** "
  f"ATR-t1 (≈1.9%): T=10%/H=14 {ci(b4['surface_by_atr']['atr_t1']['ALL']['p10_h14']['ret_pp'])}pp — in practice "
  "that is a 14-day hold, since P(+10%) is only 7.3%; ATR-t2 (≈2.7%): T=10%/H=14 "
  f"{ci(b4['surface_by_atr']['atr_t2']['ALL']['p10_h14']['ret_pp'])}pp; ATR-t3 (≈4.5%): T=10%/H=14 "
  f"{ci(b4['surface_by_atr']['atr_t3']['ALL']['p10_h14']['ret_pp'])}pp — the high-ATR tier is the one place where "
  "even the best plan stays negative, so it should be *down-weighted*, not chased.")
sv = b4["stop_variant"]
A(f"- **A fixed −5% stop is not the fix either**: {ci(sv['fixed_5pct']['ret'])}pp vs "
  f"{ci(sv['atr_stop_1.5x']['ret'])}pp for −1.5×ATR (hit rate 35.1% vs 37.1%).\n")

# ================================================================= Q5
b5 = P["q5"]["floor10"]; ce = P["q5"]["close_entry_variant"]
A("---\n## Q5 — Entry timing: when should the daily model run, and is a gap-up veto warranted?\n")
A("**Verdict: two real, measurable effects. (1) Entering at the signal-day close beats waiting for the next open "
  f"by {ce['close_minus_open_ret_pp']['est']:+.3f}pp [{ce['close_minus_open_ret_pp']['lo']:+.3f},"
  f"{ce['close_minus_open_ret_pp']['hi']:+.3f}] — a CI that excludes zero — so the overnight leg is a cost, not an "
  "opportunity. (2) A pre-open gap-up veto IS warranted: buying into a >+3% gap loses −0.59pp on the owner's own "
  "leaders cohort against −0.14pp for everything else, and >+1×ATR gaps lose −0.48pp [−0.79,−0.19]. Gap-*downs* "
  "are the best bucket in the whole study (+0.45pp).**\n")
A("| entry gap (O1 vs prior close) | % of rows | n | P(+3%/5d) | P(+5%/10d) | plan ret +5/10 (pp) | plan ret +10/14 | TEST plan ret | med ATR% |")
A("|---|---|---|---|---|---|---|---|---|")
for k, x in b5["entry_gap_buckets"].items():
    a = x["ALL"]
    A(f"| {k} | {a['share_pct']}% | {a['n']:,} | {v(a['p3_h5'])}% | {v(a['p5_h10'])}% | {ci(a['ret_p5_h10'])} | "
      f"{a['ret_p10_h14']['est']:+.3f} | {x.get('TEST',{}).get('ret_p5_h10',{}).get('est',float('nan')):+.3f} | {a['atr_pct14']}% |")
A("")
gv = b5["gap_veto_on_leaders"]; sd = b5["same_day_leg"]
A(f"- **The veto, on his own cohort.** Names within 20% of the 52w high and above the 200-DMA: all "
  f"{ci(gv['all_leaders']['ret_p5_h10'])}pp; those gapping >+3% into the entry "
  f"{ci(gv['leaders_gap_gt_3pct']['ret_p5_h10'])}pp (n=10,779); everything else "
  f"{ci(gv['leaders_gap_le_3pct']['ret_p5_h10'])}pp. The gap-up slice is only 1.1% of the cohort, so vetoing it "
  "costs almost no candidates and removes the worst 0.44pp. **This is the one 2-s.e. gate Lane Q found.**")
A("- **ATR-normalised gaps say the same thing without the volatility confound**: "
  + "; ".join(f"{k} {b5['entry_gap_atr_buckets'][k]['ret_p5_h10']['est']:+.3f}pp"
              for k in ["gap<=-1 ATR", "-1..-0.25 ATR", "flat", "+0.25..+1 ATR", "+1..+2 ATR", "gap>+2 ATR"])
  + ". Monotone from gap-down to gap-up. Use `gap ≥ +1×ATR` as the veto so it self-scales.")
A(f"- **The same-day leg is a small drag.** O1→C1 mean {ci(sd['mean_r_o1_c1_pp'])}pp, median "
  f"{ci(sd['median_r_o1_c1_pp'])}pp, P(up) {v(sd['p_up_pct'],1)}%. Buying at the open and holding to that day's "
  "close is a coin-flip that loses to costs; the drift only starts on day 2 (Q4).")
A(f"- **Close entry vs next-open entry** (independent replication on {ce['n_names']} random names, "
  f"{ce['n_rows']:,} rows, 2016→, T=5%/H=10, same stop; my open-entry replication agrees with the dataset labels "
  f"on {ce['self_check_open_entry_vs_dataset_label_agreement']*100:.2f}% of rows, so the machinery is verified): "
  f"next open {ci(ce['entry_next_open']['ret_pp'])}pp vs signal close {ci(ce['entry_signal_close']['ret_pp'])}pp; "
  f"floored, {ce['floored_entry_next_open_ret_pp']['est']:+.3f} vs {ce['floored_entry_signal_close_ret_pp']['est']:+.3f}. "
  f"Caveat: close entry needs the decision made *before* 16:00 on the signal day — an upper bound, and it changes "
  "the model's feature cut-off.")
A("- **Recommendation on run time.** Score on the settled close, then either (a) enter in the last 30 minutes of "
  "the *next* session rather than at its opening auction, or (b) if entering at the open, apply the gap veto and "
  "use a limit at or below the prior close. Do **not** run the model pre-open and market-order the opening print — "
  "that is the worst of the three on the measured numbers.\n")

# ================================================================= Q6
q6 = P["q6"]; prof = q6["style_profile"]; mc = q6["matched_cohorts"]; sc = q6["style_cohort"]
A("---\n## Q6 — Trade forensics (reference only — nothing here is fitted to these trades)\n")
sells = [t for t in q6["trades"] if t.get("side") == "SELL" and t.get("mark_vs_fill_pct") is not None]
up = [t for t in sells if t["mark_vs_fill_pct"] > 0]
med_sell = float(np.median([t["mark_vs_fill_pct"] for t in sells]))
A(f"**Verdict: his style is NOT \"mega-cap leaders near their highs\". The median buy is a $3.1bn/day name "
  f"**{abs(prof['median_px_52wh_pct']):.0f}% BELOW** its 52-week high, mid-pack RS (1m {prof['median_rs_1m']:.2f}), "
  f"mid-pack ATR ({prof['median_atr_pct']}%, cross-sectional rank {prof['median_atr_cs_rank']}), and **negative** "
  f"Accel ({prof['median_accel']:+.0f}); only {prof['share_near_high']*100:.0f}% of the buys were within 8% of a "
  f"high and {prof['share_above_sma200']*100:.0f}% were above the 200-DMA. That is dip-buying mega-liquid tech, and "
  "its matched history is **neutral** (cells from −0.14 to +0.10pp, every CI spanning zero). The style the brief "
  f"hypothesised — near-high, low-ATR, high-RS — is the one cell that is *significantly negative* "
  f"({ci(mc['near_high|atr_t1|rs_t3']['ret_p5_h10'])}pp). The leak is on the exit side: "
  f"{len(up)} of the {len(sells)} names he sold that week were higher at the 2026-09-04 close (median "
  f"{med_sell:+.1f}%, IREN +14.8%, DELL +9.2/+10.6%).**\n")
A("| date | side | symbol | signal bar | ATR% | RS 1m | Accel | vs 52wh | $vol/day | matched cell | cell P(+5%/10d) | cell plan ret (pp) | vs 2026-09-04 close |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for t in q6["trades"]:
    if t.get("status"):
        A(f"| {t['date']} | {t['side']} | {t['symbol']} | not in universe | | | | | | | | | |"); continue
    c = t.get("matched_cohort")
    cell = c["cell"].replace("|", " · ") if c else "—"
    ph = f"{c['p5_h10']['est']:.1f}%" if c else "—"
    pr = f"{c['ret_p5_h10']['est']:+.3f}" if c else "—"
    mk = "n/a (after last bar)" if t["date"] > "2026-09-04" else (f"{t['mark_vs_fill_pct']:+.2f}%" if t.get("mark_vs_fill_pct") is not None else "—")
    A(f"| {t['date']} | {t['side']} | {t['symbol']} | {t['signal_fdate']} | {t['atr_pct14']*100:.1f} | "
      f"{t['rs_1m']:.2f} | {t['accel']:+.0f} | {t['px_52wh']*100:+.1f}% | ${t['dv20_musd']:,.0f}M | {cell} | {ph} | {pr} | {mk} |")
A(f"\n_Matched cell (bucket · ATR tercile · RS-1m tercile) = same px-52wh bucket × ATR tercile × RS-1m tercile, ≥$10M/day, 2016→; n per cell 20k–122k. "
  f"Panel's last bar is {q6['panel_last_bar']}, so the seven 2026-09-05 buys are **not yet measurable**._\n")
A(f"- **Style cohort, measured.** \"{sc['definition']}\": n={sc['n']:,}, P(+3%/5d) {v(sc['p3_h5'],1)}%, "
  f"P(+5%/10d) {v(sc['p5_h10'],1)}%, plan ret {ci(sc['ret_p5_h10'])}pp, stop-out {v(sc['stop_share_p5_h10'],1)}%, "
  f"mean MFE/MAE 10d {v(sc['mfe_10'],2)}/{v(sc['mae_10'],2)}%. TRAIN {ci(q6['style_cohort_TRAIN']['ret_p5_h10'])} / "
  f"TEST {ci(q6['style_cohort_TEST']['ret_p5_h10'])} — neutral, not an edge, and not a disaster.")
A("- **His 1–3 day holding is the part the data likes least.** Q4 shows day 1 is negative and H=5 is negative under "
  "every exit rule; his realised week worked because he was long a rallying tape, not because 1–3 days is a good "
  "horizon. Of the 13 buys made before the panel's last bar, 12 were above the fill at the 2026-09-04 close "
  "(META(Aug 31) +8.2%, STX +8.0%, DOCU +5.3%, ORCL +4.3%, AVGO +3.4%, NOK +2.4%, AMZN +1.5%, RCAT +1.3%, "
  "META(Sep 3) +0.9%, TSLA +0.5%, GOOG +0.3%, AAPL +0.3%; only CRDO −1.3%) — one week, one regime, n=13, "
  "long a tape that rallied: that is noise, and it must not be read as validation of the style.")
A("- **Gap discipline: already good.** None of the seven 2026-09-05 fills paid a >+1% gap over the prior close "
  "(NFLX +0.95% was the largest; KEYS −0.68%, P −1.25%, INOD −1.33%, AVGO −0.75% were bought *below* the prior "
  "close). The Q5 veto would not have blocked a single one.")
A("- **The one behaviour worth changing.** Selling into strength on day 1–2 is exactly the +T take-profit rule "
  "that Q4 measures as the single biggest drag on this plan. On the five same-week round trips he captured most "
  "of the move on three (ORCL +4.4% vs +4.3% by 09-04, AVGO +3.5% vs +3.4%, META ≈flat) but gave up ground on "
  "two (DOCU +3.7% vs +5.3%, STX +5.2% vs +8.0%); on the six *outright* exits of older positions every name kept "
  "going (IREN +14.8%, DELL +9.2/+10.6%, NBIS +5.9%, WDC +2.5%, MRVL +2.3%, NVDA +1.5%). Widening the target and "
  "letting the time exit do the work is the change the data supports. **Caveat on this column:** the 2026-09-04 "
  "sells are marked against that same day's close, so they measure only the rest of the session; the 09-02/09-03 "
  "sells are marked 1–2 sessions forward.\n")

# ================================================================= implications
A("---\n## What this means for the model\n")
A("**Supported — carry these into the harness:**")
A("1. **ATR%/rvol as the volatility tier, not as alpha.** `atr_pct14` ranks P(+5%/10d) by +44pp and P(+10%/14d) "
   "by +39pp — the SPEC's prior is confirmed on 2.6M rows. It ranks the *net plan return* the wrong way "
   "(−0.25pp). Use it to define the tier the model selects **within**, exactly as SPEC §0 says; benchmark B1 is "
   "the right benchmark.")
A("2. **The gap-up veto (`gap_at_entry ≥ +1×ATR`, or ≥+3%).** −0.48pp [−0.79,−0.19] and −0.59pp [−0.86,−0.32] on "
   "the leaders cohort; costs ~1% of candidates. This is the only pre-registered gate Lane Q can support at 2 s.e. "
   "**Note it needs a feature the dataset does not yet carry**: `entry_gap = entry_open/close_t − 1` is "
   "reconstructable from the panel but is not a column (I merged it in Q5).")
A("3. **Longer H, wider T.** Re-cut the primary label to **T=10%, H=14** (or keep T=5/H=10 as the label but score "
   "on `plan_ret_p10_h14`): the whole surface improves monotonically with H and T, and days 11–14 still add MFE. "
   "H=5 cannot clear a 0.25% round trip under any exit rule and should be dropped from the sensitivity grid as a "
   "*production* candidate.")
A("4. **Bucket features that are worth their place:** `px_52wh` / `px_ath` (the leaders-vs-drawdown axis is "
   "the largest non-volatility effect found, and it points the *opposite* way to intuition), `log_dv20` "
   "(the mega-liquid-under-ATH cell is the only positive-leaning one in TEST), `px_sma200`.")
A("\n**Killed or demoted — do not spend model capacity here:**")
A("5. **`accel` as a standalone ranker (benchmark B3).** IC −0.0004 [−0.008,+0.007]; zero inside every ATR "
   "tercile; D10−D1 plan return −0.07pp. Keep it in the feature matrix if the ML wants it as an interaction, but "
   "the answer to the owner's question is no. Same for `mom_score` (IC −0.007) and `rs_1m`/`rs_3m` — B4 and B5 "
   "will not clear G-C.")
A("6. **\"Buy last week's winners\".** r_5d/r_10d/r_21d all have negative rank IC with CIs excluding zero and the "
   "top decile is the most negative slice measured (−0.23pp, stable TRAIN/TEST). If anything, short-term return "
   "enters with a *negative* sign — which is a reversal factor, not the momentum factor the dashboard implies.")
A("7. **\"Good business near its high\".** −0.17pp with a CI excluding zero, worse in TEST than TRAIN, worse still "
   "with a >50-DMA filter. If the model ends up over-weighting near-high low-ATR names it is walking into the one "
   "cell that is reliably negative.")
A("8. **Tight take-profits.** T=3% is the worst column of the surface at every H and in every ATR tercile "
   "(−0.19 to −0.29pp). The +3% end of the owner's +3–10% ambition is not reachable profitably with an ATR stop.")
A("\n**Framing the gates (SPEC §0).** Because the cohort mean is −0.12pp, **G-B (top-10 net plan return > 0 with a "
  "CI excluding 0) is a hard gate**: the model has to find ~+0.3pp of selection just to reach zero at T=5/H=10, or "
  "it has to be run at T=10/H=14 where the cohort mean is already ~0.00pp. I recommend the harness reports both "
  "labels so the gate is not silently decided by the label choice. If Lane H's champion clears G-A (precision lift) "
  "but not G-B, SPEC's \"capability ranker\" disclosure is the honest outcome, and Q1–Q3 say that is the likely one.\n")

# ================================================================= defects
A("## Data defects and traps found\n")
A("- **Sampling cadence trap (material for every lane).** Formation dates are every 4th session 1998→2025-08 but "
  "**every** session from 2025-09-01. Pooling without thinning gives 2025-26 roughly 4× its share of any pooled "
  "estimate. Lane Q thins the daily era to every 4th session for all pooled numbers; `q_common.load(thin_daily=True)` "
  "does it. Lanes H/B/C should do the same or weight by cadence.")
A("- **`entry_open` is 0 or NaN on 2,962 rows (0.09%)** — the `divide by zero` warning at build_dataset.py:326. "
  "All of them are unmatured rows (mostly the scoring date), so **no matured label is affected**; `r_o1_c1` is "
  "finite on 100% of matured rows. Cosmetic, but worth guarding before the daily scoring job uses `entry_open`.")
A("- **No `entry_gap` column.** The single most useful gate Lane Q found needs `entry_open / close_t − 1`; "
  "`gap_1d` is the *formation-bar* gap, not the entry gap. Add it to the builder (I reconstruct it from "
  "`ohlcv_repaired.parquet` in `code/q5.py`).")
A("- **`px_ath` and `px_52wh` diverge hugely for long-term decliners** (DOCU −78.9% vs −24.5%, NOK −83.8% vs "
  "−43.1%). Not a bug — but any bucket rule must say which one it means; Q3 bucket (e) deliberately uses `px_ath`.")
A("- **Label machinery verified.** An independent re-implementation of the next-open barrier walk on 300 names / "
  f"134,252 rows agrees with the dataset's `y_p5_h10` on {ce['self_check_open_entry_vs_dataset_label_agreement']*100:.2f}% "
  f"of rows and correlates {ce['self_check_ret_corr']:.4f} with `plan_ret_p5_h10`. No defect found in the labels.")
A("- **Ticker `P` resolves inside the panel** (ATR 5.9%, +32% over the 200-DMA, $357M/day). If that is not the "
  "instrument the owner traded, the Q6 row for it is wrong; every other symbol matched.\n")
A("_Lane Q scripts: `code/q_common.py`, `code/q1.py` … `code/q6.py`, `code/q4b.py`, `code/q_assemble.py`. "
  "Machine-readable numbers in `results/questions.json`._")

open(f"{ROOT}/results/QUESTIONS.md", "w").write("\n".join(L) + "\n")
print(f"wrote results/QUESTIONS.md ({len('\n'.join(L))} chars)")

# ================================================================= json
J = {"model": "M-021", "lane": "Q", "built": "2026-09-07",
     "dataset": P["q1"]["universe"],
     "method": {"bootstrap": "month-block, 500 draws, calendar months of fdate",
                "splits": {"TRAIN": "1998-2019", "TEST": "2020-2026",
                           "blocks": ["2019-20", "2021-22", "2023-24", "2025-26"]},
                "floors": {"headline": "log_dv20>=ln(1e7) (>=$10M/day)", "secondary": ">=$2M/day (all eligible)"},
                "units": "plan returns and probabilities in percentage points",
                "daily_thinning": "2025-09-> daily rows thinned to every 4th session for pooled estimates"},
     "verdicts": {
         "q1_accel": "No edge. Rank IC vs plan return -0.0004 [-0.0079,+0.0072]; D10-D1 plan return -0.07pp; "
                     "flat inside every ATR tercile; the decile U-shape is an ATR artifact. Not additive to ATR.",
         "q2_1_4wk_returns": "Mild reversal, not continuation. r_5d IC -0.0116 [-0.0179,-0.0058]; top-decile "
                             "5-day winners -0.234pp [-0.36,-0.10] (TRAIN -0.23 / TEST -0.24). Buying last "
                             "week's winners does not work net of the stop.",
         "q3_leaders_vs_turnaround": "Leaders near highs are the only significantly negative bucket "
                                     "(-0.169pp [-0.27,-0.07]); deep-drawdown hit rates are a volatility "
                                     "artifact; the mega-liquid 10-30%-below-ATH setup is the least-bad "
                                     "(-0.073pp, TEST +0.053pp).",
         "q4_holding_window": "The window is not the problem, the exits are. Time-exit-only H=10 +0.162pp, "
                              "H=14 +0.348pp; the -1.5xATR stop costs ~0.09pp and the +5% target ~0.13pp; both "
                              "-> -0.121pp. H=5 negative under every rule. Recommend H=14 with T=10% or no target.",
         "q5_entry_timing": "Signal-day close beats next open by +0.088pp [+0.025,+0.145]. Gap-up veto warranted: "
                            ">+3% gap -0.601pp, >+1xATR -0.477pp [-0.79,-0.19], leaders gapping >+3% -0.586pp "
                            "[-0.86,-0.32]. Gap-downs <=-3% are the best bucket (+0.450pp).",
         "q6_trade_forensics": "Style is dip-buying mega-liquid tech ~26% below the 52w high with mid RS and "
                               "negative Accel, not leaders near highs. Matched history neutral (-0.14..+0.10pp, "
                               "CIs span 0). The hypothesised near-high/low-ATR/high-RS cell is the significantly "
                               "negative one (-0.191pp [-0.34,-0.02]). Exits, not entries, are the leak."},
     "supported": ["atr_pct14 as the volatility tier (not alpha)", "entry gap veto >= +1xATR or >= +3%",
                   "longer H (14) and wider T (10%)", "px_52wh / px_ath / log_dv20 / px_sma200 bucket features"],
     "killed": ["accel as a standalone ranker (B3)", "mom_score / rs_1m / rs_3m rankers (B4, B5)",
                "buy-last-week's-winners (r_5d/r_10d/r_21d positive sign)",
                "leaders-near-high preference", "T=3% take-profit"],
     "defects": ["daily-era sampling cadence 4x weight if not thinned",
                 "entry_open==0/NaN on 2,962 unmatured rows (build_dataset.py:326 divide-by-zero)",
                 "no entry_gap column (gap_1d is the formation-bar gap)",
                 "px_ath vs px_52wh diverge for long-term decliners",
                 "labels independently verified: 99.99% agreement on a 300-name replication"],
     "detail": P}
json.dump(J, open(f"{ROOT}/results/questions.json", "w"), indent=1, default=str)
print("wrote results/questions.json")
