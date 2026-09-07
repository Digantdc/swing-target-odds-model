# LANE Q — questions & trade forensics (M-021)
Writes only: code/q*.py, results/QUESTIONS.md, results/questions.json, this file.

- [x] SPEC read; helper code/q_common.py (month-block bootstrap 500d, within-date deciles, rank IC, splits, floors)
- [x] Full dataset used: 3,119,004 matured rows / 3,271 names / 1998-01-02..2026-09-04 (2,600,661 after
      thinning the 2025-09-> daily era to every 4th session; 1,819,318 at the >=$10M/day production floor)
- [x] Q1 accel  [x] Q2 1-4wk returns  [x] Q3 buckets  [x] Q4 (T,H) surface  [x] Q4b exit-rule decomposition
- [x] Q5 entry timing + close-entry replication (300 names, 99.99% label agreement)  [x] Q6 trade forensics
- [x] results/QUESTIONS.md (29.5k) + results/questions.json (700k, full detail under "detail")

Verdicts: Q1 accel = no edge (IC -0.0004 [-0.008,+0.007], flat inside ATR terciles). Q2 = mild reversal
(r_5d IC -0.0116 [-0.018,-0.006]; top-decile winners -0.234pp [-0.36,-0.10]). Q3 = leaders near highs are
the only significantly negative bucket (-0.169pp); mega-liquid 10-30% under ATH is least-bad (-0.073, TEST
+0.053). Q4 = the exits, not the window: time-exit-only H=10 +0.162pp / H=14 +0.348pp, stop costs ~0.09pp,
+5% target ~0.13pp; H=5 negative under every rule. Q5 = close entry beats next open +0.088pp [+0.025,+0.145];
gap-up veto >=+1xATR is the ONE 2-s.e. gate (-0.477pp [-0.79,-0.19]). Q6 = his style is dip-buying
mega-liquid tech ~26% below the 52w high (NOT leaders near highs); matched history neutral; exits are the leak.

Defects flagged: daily-era 4x sampling weight if pooled unthinned; entry_open=0/NaN on 2,962 unmatured rows;
no entry_gap column (gap_1d is the formation-bar gap); labels independently verified clean.

LANE_Q DONE
