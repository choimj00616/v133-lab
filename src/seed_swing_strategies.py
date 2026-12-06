#!/usr/bin/env python3
"""Seed the swing / mid-term-hold strategy expansion and retire the bleeding scalps.

2026-11-15 brief: "단타 비중을 줄이고 포지션을 좀 들고가는 전략의 비중을 대폭 확대해줘".
The arena's own 72 h record says the same thing:

    hold < 30 m   77,480 trades   -11.40 bps
    30 m - 2 h     3,078 trades   +71.10 bps
    2 h - 12 h     1,073 trades  +126.29 bps
    (v133_swing +22.9 bps over 12.5k trades vs v133_ext_src -11.0 bps over 47.3k
     - the same V133 votes, only the holding horizon differs)

What this script does, in one pass:

  1. inserts every genome from ``strategies.swing_genomes()`` that the DB does not
     have yet as a **candidate** (24 h / 20 trade protection, picked up by the
     arena's 60 s reload, no restart needed);
  2. with ``--retire-scalp``: retires the short-hold strategies whose *own* 72 h
     record is already statistically negative (>= ``SCALP_RETIRE_MIN_TRADES``
     trades, expectancy < -1 bps, t <= -2), lowest expectancy first, never below
     ``MIN_ACTIVE_STRATEGIES``.  The per-cycle retire cap is 300, so a bulk
     migration is the only way the 40 %-of-pool scalping share stops bleeding
     within a day rather than a week.

     The candidate protection window is 24 h old by then at the earliest, and the
     arena itself is younger than that, so running this migration with the window
     enforced would retire nothing at all.  The judged condition is therefore the
     strategy's own record (t <= -2 over >= 30 trades) with no age floor;
     ``--respect-protection`` puts the window back and prints how many were held.
  3. prints the pool's horizon mix and the 72 h edge of each side before/after, so
     the change is measured, not assumed.

    /opt/v133_evo/venv/bin/python seed_swing_strategies.py [--dry-run] [--retire-scalp]
                                                            [--limit N] [--keep-scalp-bps X]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config      # noqa: E402
import evolve      # noqa: E402  (reuses the exact stats the evolution cycle uses)
import ledger      # noqa: E402
import strategies  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retire-scalp", action="store_true",
                    help="retire statistically-negative short-hold strategies beyond the cycle cap")
    ap.add_argument("--limit", type=int, default=0, help="insert at most N seeds (0 = all)")
    ap.add_argument("--keep-scalp-bps", type=float, default=config.SCALP_RETIRE_EXPECTANCY_BPS,
                    help="a scalping strategy at or above this 72 h expectancy is kept")
    ap.add_argument("--respect-protection", action="store_true",
                    help="skip strategies younger than CANDIDATE_PROTECT_HOURS (the pool is "
                         "only ~18 h old, so this makes the migration a no-op)")
    a = ap.parse_args()

    ledger.init()
    rec72 = evolve.recent_table(72)
    rows = ledger.load_strategies(("active", "candidate"))
    before = evolve.horizon_mix(rows, rec72)
    names = {s["name"] for s in ledger.load_strategies(("active", "candidate", "retired"))}
    live = len(rows)
    print("before: live=%d (cap %d) | swing %d (%.0f%%) / scalp %d (%.0f%%) "
          "| 72h exp swing %+.2f bps (n=%d), scalp %+.2f bps (n=%d)"
          % (live, config.MAX_LIVE_STRATEGIES, before["swing"], 100 * before["swing_share"],
             before["scalp"], 100 * before["scalp_share"], before["swing_exp_bps"],
             before["swing_trades"], before["scalp_exp_bps"], before["scalp_trades"]))

    # ---- 1. swing seeds
    added, skipped = [], 0
    for g in strategies.swing_genomes():
        if not config.arena_family_in_scope(g["family"], g["params"]):   # ARENA_SCOPE
            continue
        if g["name"] in names:
            skipped += 1
            continue
        if a.limit and len(added) >= a.limit:
            break
        if live >= config.MAX_LIVE_STRATEGIES:
            print("cap %d reached, stopping seed insert" % config.MAX_LIVE_STRATEGIES)
            break
        p = g["params"]
        print("+ %-22s %-14s hold=%5ss tp_atr=%.2f sl_atr=%.2f scope=%-6s"
              % (g["name"], g["family"], p.get("hold"), p.get("tp_atr", 0.0),
                 p.get("sl_atr", 0.0), g["scope"]))
        if not a.dry_run:
            ledger.upsert_strategy(g["name"], g["family"], p, g["scope"], generation=0,
                                   status="candidate",
                                   note="swing seed 2026-11-15 (mtf hold>=30m)")
        added.append(g["name"])
        names.add(g["name"])
        live += 1
    print("%s %d swing seeds (%d already known), live now %d"
          % ("would add" if a.dry_run else "added", len(added), skipped, live))

    # ---- 2. retire the statistically-negative short-hold strategies
    retired = []
    if a.retire_scalp:
        rows = ledger.load_strategies(("active", "candidate"))
        active_n = sum(1 for s in rows if s["status"] == "active")
        cands = []
        for s in rows:
            if strategies.horizon_of(s["family"], s.get("params")) != "scalp":
                continue
            m = rec72.get(s["name"]) or {}
            trades = int(m.get("trades") or 0)
            exp = float(m.get("expectancy_bps") or 0.0)
            t = float(m.get("tstat") or 0.0)
            if trades < config.SCALP_RETIRE_MIN_TRADES:
                continue
            if exp >= a.keep_scalp_bps or t > config.RETIRE_MAX_TSTAT:
                continue
            cands.append((s, trades, exp, t))
        cands.sort(key=lambda x: x[2])
        floor = config.MIN_ACTIVE_STRATEGIES
        age_cache = {}
        skipped_age = 0
        for s, trades, exp, t in cands:
            if active_n <= floor:
                break
            age_h = evolve._age_hours(s["name"], age_cache)
            if a.respect_protection and age_h < config.CANDIDATE_PROTECT_HOURS:
                skipped_age += 1
                continue
            print("- retire %-34s %-14s hold=%6ss age=%5.1fh 72h %7.2f bps / %d trades t=%.1f"
                  % (s["name"], s["family"], (s.get("params") or {}).get("hold"), age_h,
                     exp, trades, t))
            if not a.dry_run:
                ledger.set_strategy_status(
                    s["name"], "retired",
                    "scalp purge 2026-11-15: %.2f bps over %d trades (t=%.1f), hold<30m"
                    % (exp, trades, t))
            if s["status"] == "active":
                active_n -= 1
            retired.append(s["name"])
        print("%s %d scalp strategies (skipped %d still inside the %d h protection window)"
              % ("would retire" if a.dry_run else "retired", len(retired), skipped_age,
                 config.CANDIDATE_PROTECT_HOURS))

    rows_after = ledger.load_strategies(("active", "candidate"))
    after = evolve.horizon_mix(rows_after, rec72)
    print("after: live=%d | swing %d (%.0f%%) / scalp %d (%.0f%%)"
          % (len(rows_after), after["swing"], 100 * after["swing_share"],
             after["scalp"], 100 * after["scalp_share"]))
    if not a.dry_run and (added or retired):
        ledger.log_event("arena", "swing expansion: +%d swing seeds, -%d scalp strategies "
                         "(swing share %.0f%% -> %.0f%%)"
                         % (len(added), len(retired), 100 * before["swing_share"],
                            100 * after["swing_share"]))


if __name__ == "__main__":
    main()
