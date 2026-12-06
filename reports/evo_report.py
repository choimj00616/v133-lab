#!/usr/bin/env python3
"""Read-only snapshot of the /opt/v133_evo arena DB: pool mix + per-family edge."""
import sqlite3, sys, time, json

DB = "/opt/v133_evo/db/arena.sqlite"
con = sqlite3.connect(DB)
con.row_factory = sqlite3.Row
now_ms = int(time.time() * 1000)
win = int(sys.argv[1]) if len(sys.argv) > 1 else 72

def q(sql, args=()):
    return con.execute(sql, args).fetchall()

print("== pool ==")
for r in q("SELECT status, COUNT(*) n FROM strategies GROUP BY status ORDER BY n DESC"):
    print("  %-10s %d" % (r["status"], r["n"]))
live = q("SELECT COUNT(*) n FROM strategies WHERE status IN ('active','candidate')")[0]["n"]
print("  live(active+candidate) %d" % live)

print("\n== live mix: family x hold bucket ==")
rows = q("""SELECT family, status, params FROM strategies WHERE status IN ('active','candidate')""")
from collections import Counter, defaultdict
buckets = Counter()
fam_hold = defaultdict(list)
for r in rows:
    try:
        p = json.loads(r["params"] or "{}")
    except Exception:
        p = {}
    h = float(p.get("hold") or 300)
    b = "<30m" if h < 1800 else ("30m-2h" if h < 7200 else ("2h-12h" if h <= 43200 else ">12h"))
    buckets[(r["family"], b)] += 1
    fam_hold[r["family"]].append(h)
print("  %-16s %-8s %6s" % ("family", "hold", "n"))
for (f, b), n in sorted(buckets.items(), key=lambda kv: -kv[1]):
    print("  %-16s %-8s %6d" % (f, b, n))
short = sum(n for (f, b), n in buckets.items() if b == "<30m")
long_ = live - short
print("  scalping(<30m) %d (%.1f%%) | swing/mid(>=30m) %d (%.1f%%)"
      % (short, 100.0 * short / max(1, live), long_, 100.0 * long_ / max(1, live)))

print("\n== edges, last %dh ==" % win)
rows = q("""SELECT s.family fam, COUNT(*) n, COUNT(DISTINCT s.name) ns,
                   AVG(t.net_bps) e, SUM(t.net_bps) tot
            FROM trades t JOIN strategies s ON s.name=t.strategy
            WHERE t.ts_close > ? GROUP BY s.family ORDER BY n DESC""", (now_ms - win * 3600 * 1000,))
print("  %-16s %7s %5s %9s %10s" % ("family", "trades", "strat", "exp_bps", "sum_bps"))
for r in rows:
    print("  %-16s %7d %5d %9.2f %10.0f" % (r["fam"], r["n"], r["ns"], r["e"] or 0, r["tot"] or 0))

print("\n== hold bucket edges, last %dh ==" % win)
rows = q("""SELECT t.net_bps, t.hold_sec, s.family fam FROM trades t
            JOIN strategies s ON s.name=t.strategy WHERE t.ts_close > ?""",
         (now_ms - win * 3600 * 1000,))
agg = defaultdict(lambda: [0, 0.0])
for r in rows:
    h = float(r["hold_sec"] or 0)
    b = "<30m" if h < 1800 else ("30m-2h" if h < 7200 else ("2h-12h" if h <= 43200 else ">12h"))
    agg[b][0] += 1
    agg[b][1] += float(r["net_bps"] or 0)
for b in ("<30m", "30m-2h", "2h-12h", ">12h"):
    n, s = agg.get(b, (0, 0.0))
    print("  %-8s %7d trades  avg %8.2f bps  sum %9.0f" % (b, n, s / n if n else 0, s))

print("\n== top/bottom families all-time ==")
rows = q("""SELECT s.family fam, COUNT(*) n, AVG(t.net_bps) e FROM trades t
            JOIN strategies s ON s.name=t.strategy GROUP BY s.family ORDER BY n DESC""")
for r in rows:
    print("  %-16s %7d  %8.2f bps" % (r["fam"], r["n"], r["e"] or 0))

print("\n== swing_atr members ==")
for r in q("""SELECT name, status, params, note FROM strategies WHERE family='swing_atr'"""):
    print("  %-40s %-9s %s" % (r["name"], r["status"], r["params"]))
    st = q("""SELECT COUNT(*) n, AVG(net_bps) e FROM trades WHERE strategy=?""", (r["name"],))[0]
    print("      trades=%d avg=%.2f note=%s" % (st["n"], st["e"] or 0, (r["note"] or "")[:80]))

print("\n== open positions (state) ==")
try:
    for r in q("SELECT COUNT(*) n FROM trades WHERE ts_close IS NULL"):
        print("  trades with null close: %d" % r["n"])
except Exception as exc:
    print("  n/a", exc)
