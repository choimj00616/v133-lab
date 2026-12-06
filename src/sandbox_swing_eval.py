#!/usr/bin/env python3
"""Sandbox replay of the swing seeds over the real collected history.

Read-only: loads the last 12 h of 2 s feature rows (plus 4 h warm-up for the
15 m/1 h/4 h context), replays every genome through ``strategies.simulate_series``
with the arena's own cost model, and prints trades / net expectancy / hold time
per genome, rolled up by family and by holding horizon.

This is the check that answers "do the new swing seeds actually trade, and do they
clear the 11 bps fee on the recorded history" - before anything reaches the pool.

    /opt/v133_evo/venv/bin/python sandbox_swing_eval.py [--hours 12] [--top 25]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config      # noqa: E402
import evolve      # noqa: E402
import strategies  # noqa: E402
import v133_bridge  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=12)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    evolve.setup_logging()
    strategies.load_plugins()
    hist = evolve.load_history(a.hours)
    feed, info = evolve.load_feed_history(a.hours)
    strategies.set_feed_history(feed, v133_bridge.resolve)
    evolve.HIST = hist
    print("history: %d symbols, %d rows, feed %.1f h"
          % (len(hist), sum(len(v) for v in hist.values()), info.get("span_hours", 0.0)))

    seeds = strategies.swing_genomes()
    results = []
    for g in seeds:
        nm, m, err = evolve.backtest_child((g["name"], g["family"], g["params"], g["scope"]))
        hold = float(g["params"].get("hold") or 0)
        results.append({"name": nm, "family": g["family"], "hold": hold,
                        "horizon": strategies.horizon_of(g["family"], g["params"]),
                        "trades": m["trades"] if m else 0,
                        "exp_bps": m["expectancy_bps"] if m else None,
                        "win_rate": m["win_rate"] if m else None,
                        "tstat": m["tstat"] if m else None,
                        # 2026-11-21 (WP-C): replay now applies the live caps and
                        # marks open positions at the window end (seam C4/A5/C12)
                        "capped_out": m.get("capped_out") if m else None,
                        "window_end_marks": m.get("window_end_marks") if m else None,
                        "error": err})
    results.sort(key=lambda r: -(r["exp_bps"] if r["exp_bps"] is not None else -999))
    print("\n%-22s %-14s %6s %7s %9s %7s %6s" %
          ("seed", "family", "hold", "trades", "net bps", "win%", "t"))
    for r in results[:a.top]:
        print("%-22s %-14s %6.0f %7d %9.2f %7.1f %6.2f"
              % (r["name"], r["family"], r["hold"], r["trades"],
                 r["exp_bps"] or 0.0, 100.0 * (r["win_rate"] or 0.0), r["tstat"] or 0.0))

    fam = {}
    for r in results:
        d = fam.setdefault(r["family"], {"n": 0, "trades": 0, "sum": 0.0, "traded": 0,
                                         "positive": 0})
        d["n"] += 1
        d["trades"] += r["trades"]
        d["sum"] += (r["exp_bps"] or 0.0) * r["trades"]
        d["traded"] += 1 if r["trades"] > 0 else 0
        d["positive"] += 1 if (r["exp_bps"] or 0) > 0 else 0
    print("\n== by family ==")
    for k, d in sorted(fam.items()):
        print("  %-14s seeds %2d (traded %2d, positive %2d) trades %5d  net %8.2f bps"
              % (k, d["n"], d["traded"], d["positive"], d["trades"],
                 d["sum"] / d["trades"] if d["trades"] else 0.0))
    hz = {}
    for r in results:
        d = hz.setdefault(r["horizon"], [0, 0, 0.0])
        d[0] += 1
        d[1] += r["trades"]
        d[2] += (r["exp_bps"] or 0.0) * r["trades"]
    print("\n== by horizon ==")
    for k, d in sorted(hz.items()):
        print("  %-6s seeds %d trades %d net %8.2f bps"
              % (k, d[0], d[1], d[2] / d[1] if d[1] else 0.0))
    admitted = [r for r in results
                if r["trades"] >= config.CHILD_MIN_TRADES
                and (r["exp_bps"] or -99) > config.CHILD_MIN_EXPECTANCY_BPS]
    # NB: evolve.py admits children on the later holdout part of the window only
    # (EVOLVE_HOLDOUT_FRAC); this sandbox scores the whole window, so it is optimistic.
    print("\nwould pass the replay admission floor on the FULL window "
          "(>=%d trades, >%.1f bps; evolve uses the holdout only): %d / %d"
          % (config.CHILD_MIN_TRADES, config.CHILD_MIN_EXPECTANCY_BPS,
             len(admitted), len(results)))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"history_rows": sum(len(v) for v in hist.values()),
                       "results": results, "families": fam}, f, ensure_ascii=False, indent=1)
        print("wrote", a.json)


if __name__ == "__main__":
    main()
