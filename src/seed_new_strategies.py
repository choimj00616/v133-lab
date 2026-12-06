#!/usr/bin/env python3
"""Seed any strategy in ``strategies.default_genomes()`` that the arena DB lacks.

The arena re-reads the DB every 60 s (``Arena.reload`` also seeds missing
defaults), so inserting rows here makes new seed families trade immediately
without restarting the arena (which would reset its in-memory open positions).

Only inserts names that are absent - existing rows (active/candidate/retired)
are never modified.  Run on the server:

    /opt/v133_evo/venv/bin/python seed_new_strategies.py [--dry-run] [--corrected]

``--corrected`` (2026-11-21 audit upgrade) instead inserts
``strategies.corrected_genomes()`` as **candidates**: the pair / swing / feed
seeds re-expressed on the corrected definitions (``pair_ver`` 2 1:1 spread
z-score, ``atr_ver`` 2 hourly ATR, ``feed_ver`` 2 live max_spread).  They get new
names (``_v2`` / ``_h1`` / ``_f2``) so the old lineages keep their own record.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config      # noqa: E402
import ledger      # noqa: E402
import strategies  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--corrected", action="store_true",
                    help="insert the corrected-definition seeds as candidates instead")
    a = ap.parse_args()
    pool = strategies.corrected_genomes() if a.corrected else strategies.default_genomes()
    if config.arena_scope_active():          # ARENA_SCOPE=swing_pair: swing set + pair_arb only
        n_all = len(pool)
        pool = [g for g in pool if config.arena_family_in_scope(g["family"], g["params"])]
        print("ARENA_SCOPE=swing_pair: %d of %d seed genomes in scope" % (len(pool), n_all))
    status = "candidate" if a.corrected else "active"
    note = "corrected-definition seed 2026-11-21" if a.corrected else "seed"
    ledger.init()
    existing = ledger.load_strategies(("active", "candidate", "retired"))
    names = {s["name"] for s in existing}
    live = sum(1 for s in existing if s["status"] in ("active", "candidate"))
    added = []
    for g in pool:
        if g["name"] in names:
            continue
        if live >= config.MAX_LIVE_STRATEGIES:
            print("cap reached, stopping")
            break
        print("+ %-20s %-14s %s" % (g["name"], g["family"], json.dumps(
            {k: v for k, v in g["params"].items() if k in ("sources", "min_conf", "hold", "tp", "sl", "cool")},
            sort_keys=True)))
        if not a.dry_run:
            ledger.upsert_strategy(g["name"], g["family"], g["params"], g["scope"],
                                   generation=0, status=status, parent=None, note=note)
        added.append(g["name"])
        live += 1
    if not a.dry_run and added:
        ledger.log_event("arena", "seeded %d new strategies: %s" % (len(added), ",".join(added)))
    print("%s %d strategies (live %d)" % ("would add" if a.dry_run else "added", len(added), live))


if __name__ == "__main__":
    main()
