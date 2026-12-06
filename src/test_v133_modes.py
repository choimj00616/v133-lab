#!/usr/bin/env python3
"""Unit + replay tests for the V133 simultaneous-entry engine (no network, no DB).

Run locally or on the server:
    python3 scripts/test_v133_modes.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("V133_SRC") or os.path.join(os.path.dirname(HERE), "evo_src")
sys.path.insert(0, SRC)

import random  # noqa: E402

import strategies  # noqa: E402
import v133_bridge as B  # noqa: E402

FAIL = []


def check(name, got, want):
    ok = got == want
    if not ok:
        FAIL.append("%s: got %r want %r" % (name, got, want))
    print("%-58s %s  %r" % (name, "ok " if ok else "FAIL", got))


def close(a, b, eps=1e-9):
    return abs(a - b) <= eps


def P(**kw):
    return dict(kw)


def entry(votes, side=1, conf=0.9, ts=1794646000000):
    return {"ts": ts, "side": side, "conf": conf, "ttl_sec": 600, "votes": votes}


print("== sum (default, backward compatible)")
e = entry({"atropos": 0.7, "ult_beam": 0.6, "echo": -0.2})
check("sum pair -> +1", B.resolve(e, P(sources="atropos,ult_beam"))[0], 1)
check("sum conf tanh(1.3/2)", round(B.resolve(e, P(sources="atropos,ult_beam"))[1], 6),
      round(math.tanh(1.3 / 2.0), 6))
check("sum net cancels -> 0", B.resolve(entry({"a": 0.4, "b": -0.4}), P(sources="a,b")), (0, 0.0))
check("no sources -> aggregate", B.resolve(entry({}, side=-1, conf=0.42), P()), (-1, 0.42))
check("mode=sum explicit == default",
      B.resolve(e, P(sources="atropos,ult_beam", mode="sum")), B.resolve(e, P(sources="atropos,ult_beam")))

print("\n== all (strict AND / simultaneous entry)")
e = entry({"atropos": 0.7, "ult_beam": 0.6})
check("both +1 -> +1", B.resolve(e, P(sources="atropos,ult_beam", mode="all"))[0], 1)
check("all conf tanh(1.3/2)", round(B.resolve(e, P(sources="atropos,ult_beam", mode="all"))[1], 6),
      round(math.tanh(1.3 / 2.0), 6))
e2 = entry({"atropos": -0.7, "ult_beam": -0.5})
check("both -1 -> -1", B.resolve(e2, P(sources="atropos,ult_beam", mode="all"))[0], -1)
check("only one present -> 0",
      B.resolve(entry({"atropos": 0.7}), P(sources="atropos,ult_beam", mode="all"))[0], 0)
check("opposite signs -> 0",
      B.resolve(entry({"atropos": 0.7, "ult_beam": -0.6}), P(sources="atropos,ult_beam", mode="all"))[0], 0)
check("missing source -> 0 even if net is big",
      B.resolve(entry({"atropos": 0.7, "echo": 0.7}), P(sources="atropos,ult_beam", mode="all"))[0], 0)
check("zero vote counts as absent",
      B.resolve(entry({"atropos": 0.7, "ult_beam": 0.0}), P(sources="atropos,ult_beam", mode="all"))[0], 0)
check("min_vote: weak vote filtered -> 0",
      B.resolve(entry({"atropos": 0.7, "ult_beam": 0.1}),
                P(sources="atropos,ult_beam", mode="all", min_vote=0.2))[0], 0)
check("min_vote: both above -> +1",
      B.resolve(entry({"atropos": 0.7, "ult_beam": 0.3}),
                P(sources="atropos,ult_beam", mode="all", min_vote=0.2))[0], 1)
e3 = entry({"delta": 0.5, "key_levels": 0.4, "ob_walls": 0.3})
check("3-way all present -> +1", B.resolve(e3, P(sources="delta,key_levels,ob_walls", mode="all"))[0], 1)
check("3-way one missing -> 0",
      B.resolve(e3, P(sources="delta,key_levels,bb_multi", mode="all"))[0], 0)
check("3-way one opposed -> 0",
      B.resolve(entry({"delta": 0.5, "key_levels": 0.4, "ob_walls": -0.3}),
                P(sources="delta,key_levels,ob_walls", mode="all"))[0], 0)
check("unknown mode falls back to sum",
      B.resolve(e, P(sources="atropos,ult_beam", mode="bogus")),
      B.resolve(e, P(sources="atropos,ult_beam")))

print("\n== quorum (N-of-M)")
e = entry({"delta": 0.6, "vp": 0.5, "key_levels": -0.3})
check("2-of-3 two agree, third weak oppose -> +1", B.resolve(e, P(sources="delta,vp,key_levels", mode="quorum"))[0], 1)
check("2-of-3 two agree, third strong oppose -> 0",
      B.resolve(entry({"delta": 0.6, "vp": 0.5, "key_levels": -0.6}),
                P(sources="delta,vp,key_levels", mode="quorum"))[0], 0)
check("2-of-3 one agree -> 0",
      B.resolve(entry({"delta": 0.6, "vp": -0.5, "key_levels": -0.6}),
                P(sources="delta,vp,key_levels", mode="quorum"))[0], 0)
check("2-of-3 missing third still enters",
      B.resolve(entry({"delta": 0.6, "vp": 0.5}), P(sources="delta,vp,key_levels", mode="quorum"))[0], 1)
check("default min_agree for 4 sources is 3 (only 2 agree -> 0)",
      B.resolve(entry({"a1": 0.6, "a2": 0.5, "a3": -0.2}),
                P(sources="a1,a2,a3,a4", mode="quorum"))[0], 0)
check("default min_agree for 4 sources, 3 agree -> +1",
      B.resolve(entry({"a1": 0.6, "a2": 0.5, "a3": 0.4, "a4": -0.2}),
                P(sources="a1,a2,a3,a4", mode="quorum"))[0], 1)
check("4 sources, only 2 agree -> 0",
      B.resolve(entry({"a1": 0.6, "a2": 0.5, "a3": -0.2}),
                P(sources="a1,a2,a3,a4", mode="quorum"))[0], 0)
check("explicit min_agree=2 on 4 sources -> +1",
      B.resolve(entry({"a1": 0.6, "a2": 0.5}), P(sources="a1,a2,a3,a4", mode="quorum", min_agree=2))[0], 1)
check("strong opposing listed source blocks",
      B.resolve(entry({"delta": 0.6, "vp": 0.5, "key_levels": -0.65}),
                P(sources="delta,vp,key_levels", mode="quorum", oppose_vote=0.3))[0], 0)
check("weak opposing source does not block",
      B.resolve(entry({"delta": 0.6, "vp": 0.5, "key_levels": -0.1}),
                P(sources="delta,vp,key_levels", mode="quorum", oppose_vote=0.3))[0], 1)
check("both blocs meet min_agree -> net decides (+)",
      B.resolve(entry({"a1": 0.7, "a2": 0.7, "b1": -0.3, "b2": -0.3}),
                P(sources="a1,a2,b1,b2", mode="quorum", min_agree=2, oppose_vote=0.0))[0], 1)
check("both blocs meet min_agree -> net decides (-)",
      B.resolve(entry({"a1": 0.3, "a2": 0.3, "b1": -0.7, "b2": -0.7}),
                P(sources="a1,a2,b1,b2", mode="quorum", min_agree=2, oppose_vote=0.0))[0], -1)
check("quorum conf = tanh(agree/2)",
      round(B.resolve(entry({"delta": 0.6, "vp": 0.5}), P(sources="delta,vp,vp2", mode="quorum"))[1], 6),
      round(math.tanh(1.1 / 2.0), 6))
check("one source quorum (min_agree clamps to 1)",
      B.resolve(entry({"delta": 0.6}), P(sources="delta", mode="quorum"))[0], 1)

print("\n== hot-path cache")
p = P(sources="delta,vp", mode="all")
e1 = entry({"delta": 0.6, "vp": 0.5}, ts=1)
check("cache hit same symbol", B.resolve_cached(e1, p, "BTCUSDT"), B.resolve(e1, p))
check("cache miss other symbol uses that symbol's entry",
      B.resolve_cached(entry({"delta": 0.6, "vp": -0.5}, ts=1), p, "ETHUSDT")[0], 0)
check("cache invalidated on new feed ts",
      B.resolve_cached(entry({"delta": 0.6, "vp": 0.5}, ts=2), p, "BTCUSDT")[0], 1)

print("\n== replay engine (feed history path)")
# Build a synthetic 1-minute feed history and 2 s rows.
base_ts = 1794600000000


def feed_cycle(ts, votes, ttl=600):
    return (ts, ttl * 1000.0, {"ts": ts, "side": 1 if sum(votes.values()) > 0 else -1,
                               "conf": 0.5, "ttl_sec": ttl, "votes": votes})


cycles = [
    feed_cycle(base_ts, {"delta": 0.6, "vp": 0.5}, ttl=30),
    feed_cycle(base_ts + 60000, {"delta": 0.6, "vp": -0.5}, ttl=30),
    feed_cycle(base_ts + 120000, {"delta": 0.6}, ttl=30),
    feed_cycle(base_ts + 180000, {"delta": -0.6, "vp": -0.5}, ttl=30),
]
index = {"BTCUSDT": cycles}
rows = []
px = 100.0
for i in range(120):                       # 240 s of 2 s rows
    ts = base_ts + i * 2000
    px *= 1.0004 if i % 2 == 0 else 0.9996  # choppy so tp/sl fire
    rows.append({"ts": ts, "symbol": "BTCUSDT", "bid1": px, "ask1": px * 1.0001,
                 "spread_bps": 1.0, "depth_usd_25": 1e6})

strategies.set_feed_history(index, B.resolve)
p_and = {"sources": "delta,vp", "mode": "all", "min_conf": 0.3, "tp": 15, "sl": 15,
         "hold": 30, "cool": 5, "scope": "all", "flip": 0}
tr = strategies.simulate_series(rows, "v133_ext_src", p_and, "BTCUSDT")
check("AND replay only trades cycles 1 and 4 (same-sign)", len(tr) > 0, True)
open_ts = sorted({t["ts_open"] for t in tr})
check("AND replay never enters in a mixed-sign cycle",
      all(t < base_ts + 60000 or t >= base_ts + 120000 for t in open_ts), True)
check("AND replay never enters in cycle 3 (missing vp)",
      all(t < base_ts + 120000 or t >= base_ts + 180000 for t in open_ts), True)
check("AND replay never enters in the TTL gap after cycle 3",
      all(t < base_ts + 150000 or t >= base_ts + 180000 for t in open_ts), True)
check("AND replay long only on the +1 cycle", all(t["side"] == 1 for t in tr if t["ts_open"] < base_ts + 60000), True)
check("AND replay short only on the -1 cycle", all(t["side"] == -1 for t in tr if t["ts_open"] >= base_ts + 180000), True)

p_sum = dict(p_and, mode="sum")
tr_sum = strategies.simulate_series(rows, "v133_ext_src", p_sum, "BTCUSDT")
check("SUM replay also trades (net of 0.1 in mixed cycle -> +1)", len(tr_sum) > 0, True)

p_q = dict(p_and, mode="quorum")
tr_q = strategies.simulate_series(rows, "v133_ext_src", p_q, "BTCUSDT")
check("QUORUM replay trades", len(tr_q) > 0, True)

check("TTL expiry: no entry long after the last cycle",
      all(t["ts_open"] <= base_ts + 180000 + 30000 for t in tr), True)

# a long TTL keeps the last published entry valid across the next cycles
strategies.set_feed_history({"BTCUSDT": [feed_cycle(base_ts, {"delta": 0.6, "vp": 0.5}, ttl=600)]},
                            B.resolve)
# 2026-11-21 (C9): after an exit a feed genome must not re-enter on the vote it
# already traded.  The TTL-validity check therefore opts out of that guard
# (allow_stale_reentry=1); the default genome trades the single vote once.
tr_ttl = strategies.simulate_series(rows, "v133_ext_src", dict(p_and, allow_stale_reentry=1),
                                    "BTCUSDT")
check("long TTL: entry stays valid across later cycles",
      any(t["ts_open"] > base_ts + 60000 for t in tr_ttl), True)
check("long TTL: still expires after ttl",
      all(t["ts_open"] <= base_ts + 600000 for t in tr_ttl), True)
tr_once = strategies.simulate_series(rows, "v133_ext_src", p_and, "BTCUSDT")
check("stale vote: one entry per vote by default (C9)", len(tr_once), 1)
strategies.set_feed_history(index, B.resolve)

strategies.set_feed_history({}, B.resolve)
check("no feed history -> no replay trades",
      strategies.simulate_series(rows, "v133_ext_src", p_and, "BTCUSDT"), [])
strategies.set_feed_history(index, B.resolve)

print("\n== mutation of feed combinations")
rng = random.Random(7)
base = dict(strategies.DEFAULT_TIMING)
base.update({"sources": "delta,vp", "mode": "all", "min_conf": 0.3, "tp": 20, "sl": 20,
             "hold": 300, "cool": 60, "scope": "all", "_v133srcs": ("delta", "vp"),
             "_v133r": ("stale", 1), "flip": 0})
modes, sizes, bad = set(), set(), 0
for _ in range(400):
    c = strategies.mutate(base, rng, family="v133_ext_src")
    if any(k.startswith("_") and k not in ("_family",) for k in c):
        bad += 1
    srcs = c["sources"].split(",")
    if not set(srcs) <= set(strategies.config.V133_SOURCES) or len(srcs) < 1:
        bad += 1
    if c["mode"] not in ("sum", "all", "quorum", "sequence", "veto"):
        bad += 1
    if c["mode"] == "sequence" and not c.get("seq_first"):
        bad += 1
    if c["mode"] == "veto" and not c.get("veto_sources"):
        bad += 1
    if c["mode"] == "all" and "min_agree" in c:
        bad += 1
    modes.add(c["mode"])
    sizes.add(len(srcs))
check("mutated children never carry private cache keys", bad, 0)
check("all five modes reachable by mutation", sorted(modes),
      ["all", "quorum", "sequence", "sum", "veto"])
check("source count grows by one per mutation step (1..3 from a pair)",
      (min(sizes), max(sizes)), (1, 3))

print("\n== combo seed set")
g = strategies.v133_combo_genomes()
modes = {x["params"]["mode"] for x in g}
check("combo count in 180..220", 180 <= len(g) <= 220, True)
check("combo modes cover all/quorum/sum", {"all", "quorum", "sum"} - modes, set())
check("combo names unique", len({x["name"] for x in g}), len(g))
check("no combo seed name clashes with the 60 defaults",
      len({x["name"] for x in g} & {y["name"] for y in strategies.default_genomes()}), 0)
check("every combo has >=2 sources and valid scope",
      all(len(x["params"]["sources"].split(",")) >= 2 and x["scope"] in ("all", "majors", "alts")
          for x in g), True)

print("\n%s (%d failures)" % ("ALL OK" if not FAIL else "FAILURES", len(FAIL)))
for f in FAIL:
    print("  -", f)
sys.exit(0 if not FAIL else 1)
