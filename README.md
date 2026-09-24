# Swing Target Odds Model (M-021)

Daily ranker that was supposed to answer: for a fixed swing plan (+5% target, −1.5×ATR stop, next-open
entry, 10-session time exit, ≤10 names/day), can any model beat picking by volatility alone? Independent
validation says **no** — the champion is `atr_pct14` in an 89-feature costume, and the plan itself is
unprofitable at every volatility level net of costs. It ships anyway, as a documented negative result with
shadow scoring and reusable evidence about the owner's swing-trading plan design.

## Status: NOT FIT for the stated use (shadow scoring only)

Validated 2026-09-08, rating **NOT FIT** (both as a capability ranker and as a profit ranker). Five open
**High** findings (see `docs/VAL_M-021_v1.md` and `MODEL_CARD.json` → `validation.observations` for the
full text and remediation):

- **V-01** — the champion optimizes P(hit +5% before a 1.5×ATR stop), but break-even rises with volatility
  faster than the achievable hit rate does; P(hit) is below break-even in all ten ATR deciles, so no learner
  on this label can pay.
- **V-02** — the champion adds nothing over the single free variable `atr_pct14` (per-date rank correlation
  0.971) and is significantly *worse* on the one precision gate it passes.
- **V-04** — the documented champion-selection rule does not reproduce the actual champion.
- **V-05** — survivorship is essentially unrepaired for the training era (five-year survival of 2000/2005/2010
  cohorts ≈ 100%), so precision claims are an upper bound, not a point estimate.
- **V-06** — every failure path in `code/run_daily.sh` used to return before `code/monitor.py` ran; fixed in
  code (condition C4 closed), but the platform's RED-on-stale behaviour still needs to be watched.

Two conditions are pre-registered as needing the owner, not the code: **C1** (withdraw or re-establish the
"capability ranker" claim — currently withdrawn on the card) and **C7** (a numeric survivorship bound, or
restrict every claim to 2017+). Sensitivity: 1,296 cells (cost × floor × K × T × H × filters × era) — zero
cells have a CI above zero.

**What still runs daily**: `code/run_daily.sh` (launchd `com.digant.swingodds.daily`, 09:05 SGT + 11:05
retry) scores the list purely as a monitored evidence stream, not a candidate list. Retrain quarterly
(next 2026-12-07), revalidate every 12 months (next 2027-09-07), Tier 2 (Medium materiality × High
complexity).

## What's on the site

Model Hub entry **M-021** at `https://markets.digantdc.com/#mrm/M-021` — status banner, the negative
verdict, lift bands, and the daily shadow-scored list (never surfaced as a trade candidate list). Feeds
`sp500-dashboard/web/data/mrm_models.json` via `model-risk-platform/pipeline/engine_models.py` reading
this repo's `MODEL_CARD.json`.

## Architecture

```
SPEC.md, SPEC_M022.md      spec (the refined brief, gates, data/label design); SPEC_M022 is the early
                            draft of the M-022 successor's problem statement (M-022 itself now lives in
                            the sibling swing-excess-ranker repo — see probe/ below)
PROJECT_STATE.md           resume protocol / build log (historical; the build is finished)
code/                      pipeline: refresh_panel -> build_dataset -> wf_swing (harness) -> f*(feature
                            audit) -> c_calib_pbo (calibration/PBO) -> b_*(backtest) -> h_*(plan/replan) ->
                            finalize -> score_today -> monitor; q*.py = one-off owner-brief analyses;
                            v_*.py = independent Lane V validation replication; docs_*.py render docs/
data/                      panel + modeling dataset (gitignored — see DATA_MANIFEST.md)
results/                   every logged number the docs and MODEL_CARD.json cite (tracked, small JSON/CSV/MD)
models/                    trained model binary (gitignored, regenerate via score_today.py)
validation/                Lane V synthesis + observations (tracked); wf_preds/ OOS prediction parquets (gitignored)
docs/                      rendered reports: DEV_M-021_v1.md, MON_M-021_2026-09.md, VAL_M-021_v1.md
probe/                     feasibility probe reusing this repo's panel to test M-022-style (21-session
                            excess-return) features before that model got its own repo — informational only
state/                     pipeline checkpoint markers, lane hand-off notes, and the daily launchd job
                            (com.digant.swingodds.daily.plist — a TEMPLATE, see step 6 below)
MODEL_CARD.json            Model Hub schema v3 card (summary, development, validation, artifacts)
DATA_MANIFEST.md           one row per data/results artifact: what it is, size, as_of, producer command
```

## Replicate in steps

This repo only *reads* prices; it never calls TradingView or IBKR itself. It depends on two sibling repos
having already built their own panels — `../growth-model` (repaired deep OHLCV + EDGAR events) and
`../sp500-dashboard` (nightly bars + universe/benchmarks). IB Gateway is never required for anything in
this repo.

1. **Environment**: Python 3.13. `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
2. **Path config**: everything resolves paths from `Path(__file__)`/`os.path.abspath(__file__)` — no
   hardcoded machine paths remain. The one exception is `code/run_daily.sh`'s `PY=` line, which points at a
   specific Python 3.13 framework build; edit it if your interpreter lives elsewhere. Optional env vars:
   `LF_SCRATCH` (default `state/scratch/`) for ad hoc lane scratch files.
3. **Data dependency**: build/refresh the two upstream panels first (see their own READMEs), then:
   `python3 code/refresh_panel.py` → writes `data/panel.parquet` (idempotent; refuses a thin session <90%
   of the trailing-20-day median symbol count).
4. **Build the dataset**: `python3 code/build_dataset.py` (~4 min; `SMOKE=1` for a fast slice) → writes
   `data/dataset_swing.parquet` + `results/dataset_meta.json` + `results/feature_dictionary.json`.
5. **Reproduce the research** (optional, several hours total; each stage is checkpointed under `state/`
   and safe to resume): `code/run_wf_chain.sh` (walk-forward harness) → `python3 code/f6_report.py`
   (feature audit; runs `f1..f5` first) → `python3 code/f_knockout.py` (block knock-outs) →
   `python3 code/c_calib_pbo.py` (calibration/PBO) → `python3 code/b_backtest.py` (per-config backtest) →
   `python3 code/finalize.py <config>` (card + champion) → `python3 code/docs_dev.py`.
6. **Score today** (what the daily job does): `python3 code/score_today.py` → `results/scores_today.csv` +
   `models/final_y_p5_h10.joblib`, then `python3 code/monitor.py` → `results/monitoring/latest.json`.
7. **Schedule it**: materialise the launchd template — `sed -e "s|__PROJECT_ROOT__|$(pwd)|g" -e
   "s|__HOME__|$HOME|g" state/com.digant.swingodds.daily.plist > ~/Library/LaunchAgents/com.digant.swingodds.daily.plist`
   then `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.digant.swingodds.daily.plist`.
8. **Validate the card**: `python3 ../model-risk-platform/pipeline/validate_card.py MODEL_CARD.json`.

## Data sources & licensing

Prices and volumes are sourced from **TradingView** only (via the sibling repos' panels); corporate
events from **SEC EDGAR** (8-K item 2.02 acceptance timestamps, Form 4). No Yahoo Finance, no
usage-billed API calls, no data redistributed in this repo — `data/` and `validation/wf_preds/` are
gitignored; see `DATA_MANIFEST.md` for exactly what each pipeline stage needs and produces, with the
command that regenerates it. TradingView data is subject to TradingView's terms and is not for
redistribution.

## Model/tool index

| ID | Name | Card | Rating |
|---|---|---|---|
| M-021 | Swing Target Odds Model (this repo) | `MODEL_CARD.json` | **NOT FIT** for the stated use (shadow scoring only); NOT FIT as capability ranker or profit ranker |

M-021's successor investigation (a 21-session excess-return objective instead of the fixed-%-target/stop
plan) is **M-022**, developed in the sibling `swing-excess-ranker` repo — this repo's `probe/` only holds
the early feasibility check that motivated that split.

## Known gaps

- Two conditions need an owner decision, not code: C1 (capability-ranker claim) and C7 (survivorship bound).
- `code/run_daily.sh` hardcodes its Python interpreter path (`/Library/Frameworks/Python.framework/...`) —
  adjust for your machine.
- The champion-selection rule as documented does not reproduce the actual champion (V-04) — resolve before
  trusting `results/champion.json` on a rebuild.
- `state/com.digant.swingodds.daily.plist` in this repo is a template (`__PROJECT_ROOT__`/`__HOME__`); the
  live loaded job is a separate, machine-specific copy under `~/Library/LaunchAgents/`.
