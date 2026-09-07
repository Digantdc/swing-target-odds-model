# LANE B (backtest / sensitivity / scenario / Monte Carlo) — M-021

Code (mine only): code/b_common.py (book simulator + exact plan() replication), b_backtest.py (per-config
book, scenarios, MC, capacity), b_grid.py (15,552-cell sensitivity), b_extra.py (universe plan surface +
ATR-ceiling sweep), b_report.py (results/BACKTEST.md), b_watch.py / b_chain.py (detached pollers).

- [x] Panel cache (2,834 sessions x 3,351 symbols); all 36 (T,H,stop) outcomes recomputed from raw OHLC.
      Replication vs the dataset's 1.5xATR labels: exit_k 99.97% match, |ret diff|>1e-4 on 0.013% of rows.
- [x] Book = 7 slots x $8,000, whole shares, next-open entry, 10-session per-name cooldown, one name per
      sector, mark-to-market daily P&L. Sampled era (2016-2025) enters only every 4th session — stated.
- [x] 8 benchmark/rule books done. ALL lose in 2016-2025: random -0.5%/yr (mean trade -0.02%),
      bench_atr -18.1%/yr (mean trade -0.73%, win 73%, would have been wiped out).
- [x] Mechanism found: with a fixed +5% target and a 1.5xATR stop, the top-10 ATR names (median ATR 14%)
      risk ~21% to make 5% — 74% hit rate is not enough. Plan return falls monotonically as ATR rank
      rises (rank 1-10: -0.53%; rank 500+: -0.06%). A fixed -5% stop is WORSE on high-ATR names (-0.77%).
- [x] Universe plan surface (1.48M floored rows, 2016+): every T=3% and T=5% plan is negative net of the
      0.25% round trip; only T=10%/H=10-14 is positive (+0.02% / +0.08%) and its median is -1.1%/-2.4%.
- [x] xgb_rank walk-forward: AUC 0.682, prec@10 0.718 vs 0.370 base (GA passes 10/10 years) but pooled
      ret@10 -0.395%, CI [-0.82%, +0.01%] -> GB FAILS. Capability ranker, no directional edge (SPEC 0).
- [ ] Grids: bench_atr + bench_random running; champion grid chained (code/b_chain.py).
- [ ] BACKTEST.md final pass + "Rules the evidence supports".

Note for Lane H: logit_rank FAILED in the full run ("Input X contains NaN" — rank_transform leaves NaN in
expanding-percentile cohort features and the logit median-fill cannot cover an all-NaN train column).
