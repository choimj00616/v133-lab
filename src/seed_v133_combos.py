#!/usr/bin/env python3
"""Seed the V133 simultaneous-entry (AND / QUORUM / SUM) combination strategies.

Every genome from ``strategies.v133_combo_genomes()`` that the DB does not have
yet is inserted as a **candidate** (so the 24 h / 20 trade protection applies and
the arena starts paper-trading it on its next 60 s reload - no restart needed).
Existing rows are never modified, and the ``MAX_LIVE_STRATEGIES`` cap is kept.

    /opt/v133_evo/venv/bin/python seed_v133_combos.py [--dry-run] [--limit N]
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config      # noqa: E402
import ledger      # noqa: E402
import strategies  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="insert at most N (0 = all)")
    a = ap.parse_args()
    ledger.init()
    existing = ledger.load_strategies(("active", "candidate", "retired"))
    names = {s["name"] for s in existing}
    live = sum(1 for s in existing if s["status"] in ("active", "candidate"))
    print("before: live=%d (active+candidate), cap=%d, known names=%d"
          % (live, config.MAX_LIVE_STRATEGIES, len(names)))

    added, skipped, by_mode = [], 0, Counter()
    for g in strategies.v133_combo_genomes():
        if g["name"] in names:
            skipped += 1
            continue
        if a.limit and len(added) >= a.limit:
            break
        if live >= config.MAX_LIVE_STRATEGIES:
            print("cap %d reached, stopping" % config.MAX_LIVE_STRATEGIES)
            break
        p = g["params"]
        mode = p.get("mode", "sum")
        print("+ %-26s %-7s %-46s scope=%-6s hold=%4s tp=%3s min_conf=%.2f"
              % (g["name"], mode.upper(), p["sources"], g["scope"],
                 p["hold"], p["tp"], p.get("min_conf", 0.0)))
        if not a.dry_run:
            ledger.upsert_strategy(g["name"], g["family"], p, g["scope"],
                                   generation=0, status="candidate",
                                   note="v133 combo seed mode=%s" % mode)
        added.append(g["name"])
        by_mode[mode] += 1
        live += 1

    if not a.dry_run and added:
        ledger.log_event("arena", "seeded %d V133 combination strategies (AND %d / QUORUM %d / SUM %d)"
                         % (len(added), by_mode["all"], by_mode["quorum"], by_mode["sum"]))
    print("%s %d combos (AND %d / QUORUM %d / SUM %d), skipped %d existing, live now %d"
          % ("would add" if a.dry_run else "added", len(added), by_mode["all"],
             by_mode["quorum"], by_mode["sum"], skipped, live))
    print(json.dumps({"added": len(added), "live": live,
                      "by_mode": dict(by_mode)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
