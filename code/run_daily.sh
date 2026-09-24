#!/bin/zsh
# M-021 daily job (SHADOW scoring — the model is rated NOT FIT for use; the list is evidence, not a candidate list).
# Settled-close data -> features -> champion score -> monitor -> platform feed. Runs after the dashboard's 06:15 SGT
# close refresh. Validation condition C4 (2026-09-08): monitor.py runs on EVERY exit path so a failed or skipped run
# surfaces as RED/stale on the platform instead of silently keeping yesterday's GREEN.
set -uo pipefail
PY="/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"
DIR="$(cd "$(dirname "$0")/.." && pwd)"; cd "$DIR"
DASH="$DIR/../sp500-dashboard"
export PYTHONWARNINGS=ignore
ts() { date '+%F %H:%M:%S'; }
RC=0
finish() {
  # always: monitor (reads results/scores_meta.json; stale as_of -> RED) and the platform engine
  "$PY" code/monitor.py || echo "$(ts) monitor.py FAILED (rc $?)"
  "$PY" "$DASH/pipeline/engine_models.py" > /dev/null 2>&1 || echo "$(ts) WARN engine_models failed"
  echo "$(ts) end rc=$RC"
}
trap finish EXIT
echo "$(ts) start"
SESSION=$("$PY" "$DASH/pipeline/market_calendar.py" --last-settled-us 2>/dev/null || true)
HAVE=$("$PY" - <<'PYEOF'
import pandas as pd, os
p=os.path.expanduser("~/Trading View/sp500-dashboard/data/ohlcv.parquet")
d=pd.read_parquet(p, columns=["symbol","date"]); d=d[~d.symbol.str.contains(r"\.")]
print(str(d.date.max().date()))
PYEOF
)
echo "$(ts) last settled US session: ${SESSION:-?}; dashboard panel ends: $HAVE"
if [ -n "${SESSION:-}" ] && [[ "$HAVE" < "$SESSION" ]] && [ "${FORCE_RUN:-0}" != "1" ]; then
  echo "$(ts) dashboard panel not yet at the settled session -> rc 3 (retry later)"; RC=3; exit 3
fi
if [ -f "results/scores_meta.json" ] && [ "${FORCE_RUN:-0}" != "1" ]; then
  DONE=$("$PY" -c "import json;print(json.load(open('results/scores_meta.json')).get('as_of',''))")
  if [ "$DONE" = "$HAVE" ]; then echo "$(ts) already scored $HAVE -> nothing to do"; exit 0; fi
fi
"$PY" code/refresh_panel.py        || { echo "$(ts) refresh_panel FAILED"; RC=1; exit 1; }
"$PY" code/build_dataset.py        || { echo "$(ts) build_dataset FAILED"; RC=1; exit 1; }
"$PY" code/score_today.py          || { echo "$(ts) score_today FAILED"; RC=1; exit 1; }
echo "$(ts) scored: $("$PY" -c 'import json;m=json.load(open("results/scores_meta.json"));print(m["as_of"],m["scored"],"names, screen",m["screen_pass"])')"
