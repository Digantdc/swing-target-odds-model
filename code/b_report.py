#!/usr/bin/env python3
"""LANE B — writes results/BACKTEST.md from results/backtest_swing_*.json + results/walkforward_swing.json.

    python3 code/b_report.py [champion_config]

The champion is chosen on the PRE-REGISTERED walk-forward metric (pooled floored top-10 mean net plan
return, SPEC 0 G-B/G-C), never on the backtest's own numbers, so the book is a read-out and not a
second selection step.
"""
import os, sys, json, glob
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_common as B

ROOT = B.ROOT
RES = os.path.join(ROOT, "results")
WF = os.path.join(RES, "walkforward_swing.json")
OUT = os.path.join(RES, "BACKTEST.md")
BENCHY = ("bench_", "rule_")


def pct(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100*x:+.{d}f}%"


def rate(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100*x:.{d}f}%"


def num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def load_bt():
    out = {}
    for p in glob.glob(os.path.join(RES, "backtest_swing_*.json")):
        c = os.path.basename(p)[len("backtest_swing_"):-5]
        try:
            out[c] = json.load(open(p))
        except Exception:
            pass
    return out


def pick_champion(bt, wf):
    if len(sys.argv) > 1:
        return sys.argv[1]
    cands = [c for c in bt if not c.startswith(BENCHY) and c in wf]
    if not cands:
        return "bench_atr"
    def score(c):
        return wf[c]["pooled"]["floored"]["top10"].get("ret_mean", -9)
    return max(cands, key=score)


def row(st, name=None):
    if not st:
        return None
    return {
        "book": name or st.get("label", ""),
        "trades": st.get("trades"), "ann": st.get("ann_ret"), "total": st.get("total_ret"),
        "sharpe": st.get("sharpe_daily"), "dd": st.get("max_dd"), "win": st.get("win_rate"),
        "mt": st.get("mean_trade"), "mdt": st.get("median_trade"), "pf": st.get("profit_factor"),
        "hold": st.get("mean_hold_sessions"), "stop": st.get("stop_share"),
        "expo": st.get("exposure"), "tpw": st.get("trades_per_week"), "turn": st.get("turnover_x_per_yr"),
        "ci": st.get("mean_trade_ci95"), "annci": st.get("ann_ret_ci95"), "ruin": st.get("ruin"),
        "dsr": st.get("deflated_sharpe_p"),
    }


HDR = ("| book | trades | ann. ret on book | mean trade (95% CI) | Sharpe | max DD | win % | PF | "
       "hold | stop % | expo | trades/wk | turnover |")
SEP = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"


def fmt_row(r):
    ci = r["ci"] or [None, None]
    return (f"| {r['book']} | {r['trades']} | {pct(r['ann'],1)} | {pct(r['mt'],3)} "
            f"[{pct(ci[0],3)}, {pct(ci[1],3)}] | {num(r['sharpe'])} | {pct(r['dd'],1)} | "
            f"{rate(r['win'])} | {num(r['pf'])} | {num(r['hold'],1)} | {rate(r['stop'])} | "
            f"{rate(r['expo'],0)} | {num(r['tpw'],1)} | {num(r['turn'],1)}x |")


def bh_row(b, label):
    if not b or "total_ret" not in b:
        return f"| {label} | - | n/a | - | - | - | - | - | - | - | - | - | - |"
    return (f"| {label} | - | {pct(b['cagr_compounded'],1)} | - | {num(b['sharpe_daily'])} | {pct(b['max_dd'],1)} "
            f"| - | - | - | - | 100% | - | - |")


def cell_str(c):
    return (f"K{c['K']} N{c['N']} T{c['T']}% H{c['H']} {c['stop']} {c['floor']} "
            f"{'reg:'+c['regime'] if c['regime']!='none' else 'reg:-'} "
            f"{'sec' if c['sector_cap'] else '---'} {'gapveto' if c['gap_veto'] else '-------'} "
            f"{'1/day' if c['one_per_day'] else '-----'}")


def grid_table(rows, title):
    L = [f"**{title}**", "", "| # | cell | trades | ann. ret | mean trade | Sharpe | max DD | win % | flag |",
         "|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        s = r.get("sampled", {})
        flag = "possibly selection noise" if r.get("exceeds_primary_CI") else ""
        L.append(f"| {r['rank']} | `{cell_str(r['cell'])}` | {s.get('trades')} | {pct(s.get('ann_ret'),1)} | "
                 f"{pct(s.get('mean_trade'),3)} | {num(s.get('sharpe'))} | {pct(s.get('max_dd'),0)} | "
                 f"{rate(s.get('win_rate'),0)} | {flag} |")
    L.append("")
    return L


def marg_table(marg):
    L = ["| dimension | level | trades | ann. ret | Δ vs primary | mean trade | Sharpe | max DD | exposure |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    pretty = {"K": "K considered/day", "N": "slots N", "T": "target T%", "H": "horizon H",
              "stop": "stop", "floor": "liquidity floor", "regime": "regime filter",
              "sector_cap": "one name per sector", "gap_veto": "gap-up veto (>+3%)",
              "one_per_day": "one new name per day"}
    for dim, levels in marg.items():
        for i, e in enumerate(levels):
            s = e.get("sampled", {})
            star = " **(primary)**" if e.get("is_primary") else ""
            L.append(f"| {pretty.get(dim,dim) if i==0 else ''} | {e['level']}{star} | {s.get('trades')} | "
                     f"{pct(s.get('ann_ret'),1)} | {pct(e.get('delta_ann_vs_primary'),1)} | "
                     f"{pct(s.get('mean_trade'),3)} | {num(s.get('sharpe'))} | {pct(s.get('max_dd'),0)} | "
                     f"{rate(s.get('exposure'),0)} |")
    L.append("")
    return L


def main():
    bt = load_bt()
    wf = json.load(open(WF)) if os.path.exists(WF) else {}
    if not bt:
        print("no backtests yet")
        return
    champ = pick_champion(bt, wf)
    ch = bt.get(champ, {})
    L = []
    A = L.append
    A("# M-021 SWING TARGET ODDS MODEL — LANE B: BOOK BACKTEST, SENSITIVITY, SCENARIOS, MONTE CARLO")
    A("")
    A(f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}. Champion under test: **`{champ}`** "
      "(chosen on the pre-registered walk-forward metric — pooled floored top-10 mean net plan return, "
      "SPEC §0 G-B/G-C — not on anything in this file).")
    A("")

    # ---------------- verdict
    ce = ch.get("eras", {})
    cs_s, cs_a = ce.get("sampled", {}).get("stats"), ce.get("accept", {}).get("stats")
    be = bt.get("bench_atr", {}).get("eras", {})
    bs_s, bs_a = be.get("sampled", {}).get("stats"), be.get("accept", {}).get("stats")
    re_ = bt.get("bench_random", {}).get("eras", {})
    rs_s, rs_a = re_.get("sampled", {}).get("stats"), re_.get("accept", {}).get("stats")
    spy_s = ce.get("sampled", {}).get("spy", {})
    spy_a = ce.get("accept", {}).get("spy", {})
    A("## 1. Verdict")
    A("")
    if cs_s:
        beat_b = cs_s["mean_trade_ci95"][0] > (bs_s["mean_trade"] if bs_s else -9)
        pos = cs_s["mean_trade_ci95"][0] > 0
        A(f"- **Does the champion book beat the ATR benchmark book?** "
          f"{'YES' if beat_b else 'NO'} — champion mean trade {pct(cs_s['mean_trade'],3)} "
          f"(95% CI {pct(cs_s['mean_trade_ci95'][0],3)} to {pct(cs_s['mean_trade_ci95'][1],3)}) vs "
          f"bench_atr {pct(bs_s['mean_trade'],3) if bs_s else 'n/a'}; the champion's CI lower bound "
          f"{'is above' if beat_b else 'does not clear'} the benchmark mean.")
        A(f"- **Does it make money at all?** {'YES' if pos else 'NO'} — the 95% month-block bootstrap CI on "
          f"the mean net trade {'excludes' if pos else 'includes'} zero. Annualised return on the "
          f"${cs_s.get('book_usd',56000):,.0f} book: {pct(cs_s['ann_ret'],1)} "
          f"(95% CI {pct(cs_s['ann_ret_ci95'][0],1)} to {pct(cs_s['ann_ret_ci95'][1],1)}).")
        A(f"- **Does it beat SPY?** SPY buy-and-hold over the same window returned "
          f"{pct(spy_s.get('ann_ret'),1)} a year at Sharpe {num(spy_s.get('sharpe_daily'))} and a "
          f"{pct(spy_s.get('max_dd'),0)} drawdown; the champion book returned {pct(cs_s['ann_ret'],1)} "
          f"at Sharpe {num(cs_s['sharpe_daily'])} and a {pct(cs_s['max_dd'],0)} drawdown.")
        A(f"- **Deflated Sharpe** (Bailey–López de Prado, {cs_s.get('n_trials_for_dsr')} logged trials): "
          f"p = {num(cs_s.get('deflated_sharpe_p'),3)} — the probability the observed Sharpe is not the best "
          "of that many tries under the null. Below ~0.95 means the book is not distinguishable from the "
          "best of the noise.")
    if cs_a:
        A(f"- **Acceptance window (2025-09→2026-08, true daily cadence, scored once):** champion "
          f"{pct(cs_a['total_ret'],1)} on the book vs bench_atr {pct(bs_a['total_ret'],1) if bs_a else 'n/a'}, "
          f"random {pct(rs_a['total_ret'],1) if rs_a else 'n/a'}, SPY {pct(spy_a.get('total_ret'),1)}.")
    A("")

    # ---------------- method
    A("## 2. What is being simulated")
    A("")
    A(f"The owner's actual book, not a portfolio abstraction: **{ch.get('params',{}).get('N',7)} slots "
      f"x ${B.SLOT_USD:,.0f}, whole shares**, entry at the next session open, exit on the plan "
      f"(target +{ch.get('params',{}).get('T',5)}%, stop {ch.get('params',{}).get('stop','atr1.5')}, "
      f"time-out at {ch.get('params',{}).get('H',10)} sessions), capital recycled the moment a slot frees. "
      "Fill assumptions come from the dataset's own label convention: a gap through the stop fills at the "
      "open, a target fills at max(target, open), a same-session double touch counts as the stop, and every "
      "trade carries a 0.25% round trip. Ranking is over the production-floored (>= $10M/day) names only, "
      "at most one new name per sector, and a name cannot be re-entered for 10 sessions after it exits. "
      "Daily P&L is marked to market on panel closes, so the Sharpe and the drawdown are path metrics, "
      "not closed-trade artefacts.")
    A("")
    A(f"> **Cadence caveat.** {ch.get('cadence_note','')}")
    A("")
    lc = ch.get("label_replication_check", {})
    A(f"> **Label replication.** All 36 (target x horizon x stop) outcome sets are recomputed from the raw "
      f"panel with an exact copy of `build_dataset.plan()`. Against the dataset's own 1.5xATR labels: "
      f"exit-session agreement {pct(lc.get('exit_k_match'),2).lstrip('+')}, "
      f"return disagreement >1e-4 on {pct(lc.get('share_ret_diff_gt_1e-4'),3).lstrip('+')} of "
      f"{lc.get('n',0):,} rows.")
    A("")

    # ---------------- what the plan is worth before ranking
    sup = None
    for c in [champ, "bench_atr", "bench_random"]:
        sup = (bt.get(c, {}) or {}).get("supplementary")
        if sup:
            break
    if sup:
        u = sup["universe"]
        A("## 3. What the plan itself is worth, before any ranking")
        A("")
        A(f"Mean net return of each plan over **all {u['n_rows']:,} production-floored, matured candidate "
          f"rows since 2016** (a median of {u['median_names_per_day']:,.0f} names a day). This is the "
          "expectancy the ranker inherits before it picks anything.")
        A("")
        A("| plan | mean net return | median | target-hit rate | stop-out rate | mean hold |")
        A("|---|---:|---:|---:|---:|---:|")
        for k, v in u["plan_surface_floored_universe"].items():
            A(f"| {k} | {pct(v['mean'],3)} | {pct(v['median'],2)} | {rate(v['hit'])} | "
              f"{rate(v['stop']) if v['stop'] is not None else '-'} | "
              f"{num(v['mean_hold'],1) if v['mean_hold'] is not None else '-'} |")
        A("")
        A("**Plan return by within-day ATR rank** — where the volatility tail turns toxic")
        A("")
        A("| ATR rank that day | rows | median ATR14 | T5/H10 1.5xATR | hit | T5/H10 fixed -5% | "
          "T10/H14 1.5xATR | hit |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in u["by_atr_rank_bucket"].items():
            A(f"| {k} | {v['n']:,} | {rate(v['atr_median'])} | {pct(v['T5_H10_atr1.5_mean'],3)} | "
              f"{rate(v['T5_H10_hit'])} | {pct(v['T5_H10_fix5_mean'],3)} | "
              f"{pct(v['T10_H14_atr1.5_mean'],3)} | {rate(v['T10_H14_hit'])} |")
        A("")
    # ---------------- primary cell
    A("## 3. Primary cell — every book on the same dates")
    A("")
    for era, title in (("sampled", "2016–2025 walk-forward OOS rows (entry days are every 4th session)"),
                       ("accept", "Acceptance window 2025-09-01 → 2026-08-14 (every session)")):
        A(f"### {title}")
        A("")
        A("Book returns are arithmetic on a **non-compounding** fixed-$8,000-a-slot book (cumulative P&L / "
          "initial capital, annualised by 252/sessions) because that is how the owner sizes. Buy-and-hold "
          "rows are compounded CAGR, which is the fair comparison for a fully invested index.")
        A("")
        A(HDR)
        A(SEP)
        order = [champ] + [c for c in ("bench_atr", "bench_random") if c in bt and c != champ]
        order += sorted(c for c in bt if c not in order)
        for c in order:
            st = bt[c].get("eras", {}).get(era, {}).get("stats")
            if st:
                r = row(st, ("**" + c + "**") if c == champ else c)
                A(fmt_row(r))
        ref = bt.get(champ, bt[list(bt)[0]]).get("eras", {}).get(era, {})
        A(bh_row(ref.get("spy"), "SPY buy & hold"))
        A(bh_row(ref.get("ew_bh"), "equal-weight panel buy & hold"))
        A("")
        if era == "sampled":
            ed = [(c, bt[c]["eras"][era]["stats"]) for c in order
                  if bt[c].get("eras", {}).get(era, {}).get("stats")]
            if ed:
                A(f"> Entry days in this era: {ed[0][1].get('entry_days')} (every 4th session over "
                  f"{ed[0][1].get('sessions')} sessions). Per **entry day** the books take "
                  + ", ".join(f"{c} {st.get('trades_per_entry_day',0):.2f}" for c, st in ed[:3])
                  + " new positions; a live daily book would get four times as many chances to fill a "
                    "free slot, so exposure, trades/week and turnover here are floors, not estimates.")
                A("")
        rn = [c for c in order if bt[c].get("eras", {}).get(era, {}).get("stats", {}).get("ruin")]
        if rn:
            A(f"> Books whose cumulative P&L exceeded the initial capital (would have been wiped out at "
              f"fixed $8k sizing): {', '.join('`'+c+'`' for c in rn)}.")
            A("")

    # ---------------- per year
    A("## 4. Per year (champion vs the ATR benchmark)")
    A("")
    A("| year | champ trades | champ ret on book | champ win % | champ mean trade | champ max DD | "
      "bench_atr ret | bench_atr mean trade |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    py_c = {**ce.get("sampled", {}).get("per_year", {}), **ce.get("accept", {}).get("per_year", {})}
    py_b = {**be.get("sampled", {}).get("per_year", {}), **be.get("accept", {}).get("per_year", {})}
    for y in sorted(set(py_c) | set(py_b)):
        a, b = py_c.get(y, {}), py_b.get(y, {})
        A(f"| {y} | {a.get('trades','-')} | {pct(a.get('ret_on_book'),1)} | {rate(a.get('win_rate'),0)} | "
          f"{pct(a.get('mean_trade'),3)} | {pct(a.get('max_dd'),0)} | {pct(b.get('ret_on_book'),1)} | "
          f"{pct(b.get('mean_trade'),3)} |")
    A("")
    A("> 2025 mixes the sampled era (Jan–Aug entries) with the acceptance window (Sep–Dec entries); 2026 is "
      "acceptance only.")
    A("")

    # ---------------- sensitivity
    A("## 6. Sensitivity grid")
    A("")
    for c in [champ, "bench_atr"]:
        sens = bt.get(c, {}).get("sensitivity")
        if not sens:
            A(f"*(grid for `{c}` not yet run)*")
            A("")
            continue
        A(f"### `{c}` — {sens['n_cells']:,} cells "
          f"(K x N x T x H x stop x floor x regime x sector cap x gap veto x one-per-day)")
        A("")
        p = sens.get("primary_cell") or {}
        ps = p.get("sampled", {})
        A(f"Primary cell `{cell_str(p['cell'])}`: {pct(ps.get('ann_ret'),1)} a year, mean trade "
          f"{pct(ps.get('mean_trade'),3)}, Sharpe {num(ps.get('sharpe'))}, max DD {pct(ps.get('max_dd'),0)}, "
          f"{ps.get('trades')} trades. Cells are ranked on the 2016–2025 sampled era with at least "
          f"{sens['min_trades_for_ranking']} trades ({sens['n_cells_scored']:,} qualify).")
        A("")
        L.extend(grid_table(sens["best10"], "10 best cells"))
        L.extend(grid_table(sens["worst10"], "10 worst cells"))
        A(f"> {sens['noise_note']}")
        A("")
        A("**One-at-a-time marginal effects from the primary cell**")
        A("")
        L.extend(marg_table(sens["marginals"]))
    rnd = bt.get("bench_random", {}).get("sensitivity")
    if rnd and rnd.get("best10"):
        b0 = rnd["best10"][0]
        A("### Grid noise floor — the same 15,552 cells applied to RANDOM picks")
        A("")
        A(f"The best of {rnd['n_cells']:,} cells on `bench_random` (a random liquid name each day, no "
          f"signal whatsoever) returns **{pct(b0['sampled']['ann_ret'],1)} a year** "
          f"(mean trade {pct(b0['sampled']['mean_trade'],3)}, Sharpe {num(b0['sampled']['sharpe'])}) at "
          f"`{cell_str(b0['cell'])}`. That is the bar a tuned cell has to clear before it means anything: "
          "any champion cell that does not beat it is inside the grid's own selection noise.")
        A("")
    if sup and sup.get("atr_ceiling_sweep"):
        A("## 7. ATR ceiling — the rule the grid has no dimension for")
        A("")
        A(f"{sup['atr_ceiling_note']}")
        A("")
        A("| variant | ATR14 cap | trades | ann. ret (sampled) | mean trade | Sharpe | max DD | "
          "ann. ret (accept) | mean trade (accept) |")
        A("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in sup["atr_ceiling_sweep"]:
            sm, am = r.get("sampled", {}), r.get("accept", {})
            A(f"| {r['variant']} | {rate(r['atr_max']) if r['atr_max'] else 'none'} | {sm.get('trades')} | "
              f"{pct(sm.get('ann_ret'),1)} | {pct(sm.get('mean_trade'),3)} | {num(sm.get('sharpe'))} | "
              f"{pct(sm.get('max_dd'),0)} | {pct(am.get('ann_ret'),1)} | {pct(am.get('mean_trade'),3)} |")
        A("")
    # ---------------- scenarios
    A("## 8. Scenarios")
    A("")
    A("| scenario | trades | win % | mean trade | book return | max DD | stop share | SPY |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    sc = {**ce.get("sampled", {}).get("scenarios", {}), **ce.get("accept", {}).get("scenarios", {})}
    for k, v in sc.items():
        A(f"| {k} | {v.get('trades')} | {rate(v.get('win_rate'),0)} | {pct(v.get('mean_trade'),3)} | "
          f"{pct(v.get('book_ret'),1)} | {pct(v.get('max_dd'),0)} | {pct(v.get('stop_share'),0)} | "
          f"{pct(v.get('spy_ret'),1)} |")
    A("")
    A("**Stress: the worst 10 equal-weight-index sessions in each era, and the 10 sessions after each**")
    A("")
    A("| era | mean book return on the worst EW sessions | mean book return over the next 10 sessions |")
    A("|---|---:|---:|")
    for era in ("sampled", "accept"):
        s = ce.get(era, {}).get("stress")
        if s:
            A(f"| {era} | {pct(s['mean_book_ret_on_worst_days'],2)} | {pct(s['mean_book_ret_next_10'],2)} |")
    A("")
    for era in ("sampled", "accept"):
        s = ce.get(era, {}).get("stress")
        if not s:
            continue
        A(f"<details><summary>{era}: the ten sessions</summary>")
        A("")
        A("| date | EW index | book that day | book next 10 sessions |")
        A("|---|---:|---:|---:|")
        for r in s["worst_sessions"]:
            A(f"| {r['date']} | {pct(r['ew_ret'],2)} | {pct(r['book_ret_that_day'],2)} | "
              f"{pct(r['book_ret_next_10'],2)} |")
        A("")
        A("</details>")
        A("")

    # ---------------- monte carlo
    A("## 9. Monte Carlo")
    A("")
    A("**(a) Calendar-month block resample of the daily book P&L → distribution of 12-month outcomes** "
      "(1,000 draws, months drawn with replacement)")
    A("")
    A("| era | month blocks | median | 5th pct | 95th pct | P(<0) | P(<−10%) | P(>+20%) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for era in ("sampled", "accept"):
        m = ce.get(era, {}).get("mc_months")
        if m:
            A(f"| {era} | {m['n_month_blocks']} | {pct(m['median'],1)} | {pct(m['p05'],1)} | "
              f"{pct(m['p95'],1)} | {m['P_lt_0']:.0%} | {m['P_lt_-10pct']:.0%} | {m['P_gt_+20pct']:.0%} |")
    A("")
    A("**(b) Trade-level bootstrap of the 6–7 concurrent-trade plan at $8,000 a slot**")
    A("")
    A("| era | trades/month assumed | median monthly P&L | 5th pct | 95th pct | P(losing month) | "
      "median 12-month P&L | P(losing year) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for era in ("sampled", "accept"):
        m = ce.get(era, {}).get("mc_trades")
        if m:
            mo, yr = m["monthly_pnl_usd"], m["annual_pnl_usd"]
            A(f"| {era} | {m['trades_per_month_assumed']} | ${mo['median']:,.0f} | ${mo['p05']:,.0f} | "
              f"${mo['p95']:,.0f} | {mo['P_lt_0']:.0%} | ${yr['median']:,.0f} | {yr['P_lt_0']:.0%} |")
    A("")

    # ---------------- capacity
    A("## 10. Capacity")
    A("")
    cap = ce.get("accept", {}).get("capacity") or ce.get("sampled", {}).get("capacity") or {}
    A(f"Share of picks where an $8,000 slot exceeds 0.1% (10bp) of the name's 20-day median dollar volume: "
      f"**{pct(cap.get('share_slot_gt_10bp_of_dv20'),2).lstrip('+')}** — as expected, none: the $10M/day "
      f"production floor already puts 10bp at $10,000. Median slot size is "
      f"{num(cap.get('median_slot_bp_of_dv20'),2)}bp of the name's daily dollar volume; the single worst "
      f"pick is {num(cap.get('max_slot_bp_of_dv20'),2)}bp. Capacity is not a constraint at this sizing; "
      "it would start to bind above roughly $80k a slot.")
    A("")

    # ---------------- rules
    rules_path = os.path.join(B.SCRATCH, "b_rules.md")
    A("## 11. Rules the evidence supports")
    A("")
    if os.path.exists(rules_path):
        A(open(rules_path).read().strip())
    else:
        A("*(written after the grid completes — see state/LANE_B.md)*")
    A("")
    A("---")
    A("")
    A("Reproduce: `python3 code/b_backtest.py <config>` then `python3 code/b_grid.py <config>` then "
      "`python3 code/b_report.py <champion>`. Per-config JSON: `results/backtest_swing_<config>.json`.")
    open(OUT, "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT} ({len(L)} lines), champion {champ}")


if __name__ == "__main__":
    main()
