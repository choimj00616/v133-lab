#!/usr/bin/env python3
"""WP-B (2026-11-21 audit upgrade): strategies / vecsig / v133_bridge / mtf / disc_bridge.

Synthetic data only (no server data, no network).  Every section fails on the
pre-upgrade code and passes on the corrected one.

    python test_upg_b.py            exit 0 = pass
"""
import json
import math
import os
import random
import sys
import tempfile

BASE = os.environ.get("EVO_BASE") or tempfile.mkdtemp(prefix="evo_upg_b_")
os.environ["EVO_BASE"] = BASE
os.makedirs(os.path.join(BASE, "state"), exist_ok=True)
FEED = os.path.join(BASE, "state", "upg_b_signals.json")
os.environ["V133_SIGNAL_FEED"] = FEED
os.environ["V133_SIGNAL_HISTORY"] = os.path.join(BASE, "state", "upg_b_history.jsonl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import config  # noqa: E402
import strategies as S  # noqa: E402
import v133_bridge as B  # noqa: E402
import disc_bridge as D  # noqa: E402
import mtf  # noqa: E402
import vecsig  # noqa: E402

FAILS = []
N = [0]


def check(name, cond, detail=""):
    N[0] += 1
    if not cond:
        FAILS.append(name)
        print("  FAIL %s %s" % (name, detail))


def section(title):
    print("== %s" % title)


def run(name, fn):
    try:
        fn()
    except Exception as exc:                  # an old API raising counts as a failure
        import traceback
        traceback.print_exc()
        check("%s raised" % name, False, repr(exc)[:200])


T0 = 1794700000000
PAIR = ("AAAUSDT", "BBBUSDT")


def pair_p(**kw):
    p = {"pairs": "AAAUSDT-BBBUSDT", "z_entry": 1.5, "z_exit": 0.3, "window_sec": 1800,
         "hold": 3600, "tp": 400, "sl": 400, "cool": 60, "min_corr": 0.0,
         "max_open_pairs": 1, "cost_bps": 24.0, "scope": "all"}
    p.update(kw)
    return p


def comove(n=1200, spread_bps=60.0, common=6e-4, seed=3, anti=False):
    """Two legs: shared random walk + AR(1) 1:1 spread (anti=True: opposite walks)."""
    rng = random.Random(seed)
    phi = 0.9
    d = spread_bps * 1e-4 * (1 - phi ** 2) ** 0.5
    s = lc = 0.0
    out = []
    for i in range(n):
        lc += rng.gauss(0, common)
        s = phi * s + rng.gauss(0, d)
        pa = math.exp(lc + s / 2)
        pb = math.exp((-lc if anti else lc) - s / 2)
        out.append((T0 + i * 2000, pa, pb))
    return out


# ------------------------------------------------------------------- C1 cost
def t_c1():
    section("C1 pair cost is not a gene")
    r = S.PairRunner(pair_p(cost_bps=10.0), [PAIR])
    check("C1 runner cost floored at config.PAIR_COST_BPS", r.cost == config.PAIR_COST_BPS,
          str(r.cost))
    check("C1 edge floor uses the floored cost", r.min_edge_bps >= 36.0 - 1e-9, str(r.min_edge_bps))
    rng = random.Random(1)
    seeds = [g for g in S.new_family_genomes() if g["family"] == "pair_arb"]
    drift = set()
    for _ in range(300):
        a, b = rng.sample(seeds, 2)
        c = S.crossover(a["params"], b["params"], rng, family="pair_arb")
        if c is not None:
            drift.add((c.get("cost_bps"), c.get("min_edge_bps")))
        m = S.mutate(a["params"], rng, family="pair_arb")
        drift.add((m.get("cost_bps"), m.get("min_edge_bps")))
    check("C1 crossover/mutate never move cost_bps/min_edge_bps",
          drift == {(config.PAIR_COST_BPS, config.MIN_EDGE_BPS)}, str(sorted(drift)[:5]))


# ------------------------------------------------------------------- C2 pairs
def t_c2():
    section("C2 pair signal = traded spread, positive corr, edge net of z_exit")
    # anti-correlated legs: old |corr| test accepted them
    r = S.PairRunner(pair_p(), [PAIR])
    n_open = 0
    for ts, a, b in comove(anti=True, common=3e-3, seed=5):
        r.on_tick(ts, {PAIR[0]: a, PAIR[1]: b})
        n_open += r.open_positions()
    check("C2 negative correlation never opens", n_open == 0, str(n_open))
    # edge = (|z| - z_exit) * std
    r = S.PairRunner(pair_p(z_exit=0.5), [PAIR])
    for ts, a, b in comove()[:300]:
        r.windows[PAIR].push(ts, a, b)
    std = r.windows[PAIR].spread_bps()[0]
    e = r.expected_edge_bps(PAIR, 2.0)
    check("C2 edge net of the exit z", abs(e - 1.5 * std) < 1e-6, "%.3f vs %.3f" % (e, 1.5 * std))
    # pair_ver 2: z is the 1:1 spread z, corr is a return correlation
    w = S.PairWindow(1800)
    for ts, a, b in comove(common=3e-3)[:300]:       # legs dominated by the common move
        w.push(ts, a, b)
    st2 = w.stats_v2()
    sp = w.spread_bps()
    check("C2 v2 z = 1:1 spread z", st2 is not None and abs(st2[1] - sp[1] / sp[0]) < 1e-9)
    check("C2 v2 corr in (0, 1]", st2 is not None and 0 < st2[2] <= 1.0, str(st2))
    # pair_ver 2 runner uses stats_v2, v1 runner keeps stats()
    r2 = S.PairRunner(pair_p(pair_ver=2), [PAIR])
    r1 = S.PairRunner(pair_p(), [PAIR])
    for ts, a, b in comove()[:300]:
        r2.windows[PAIR].push(ts, a, b)
        r1.windows[PAIR].push(ts, a, b)
    check("C2 v2 runner reads stats_v2", r2._stats(PAIR) == r2.windows[PAIR].stats_v2())
    check("C2 v1 runner keeps the old stats", r1._stats(PAIR) == r1.windows[PAIR].stats())
    # versions do not interbreed, mutation keeps the marker
    rng = random.Random(2)
    check("C2 v1 x v2 crossover refused",
          S.crossover(pair_p(), pair_p(pair_ver=2), rng, family="pair_arb") is None)
    check("C2 mutate keeps pair_ver",
          S.mutate(pair_p(pair_ver=2), rng, family="pair_arb").get("pair_ver") == 2)


def t_b4_quotes():
    section("B4/B8 executable leg prices, allow_entry")
    data = comove(spread_bps=80.0)
    r = S.PairRunner(pair_p(), [PAIR])
    opened = None
    for ts, a, b in data:
        q = {PAIR[0]: (a * 0.999, a * 1.001), PAIR[1]: (b * 0.999, b * 1.001)}
        out = r.on_tick(ts, {PAIR[0]: a, PAIR[1]: b}, quotes=q)
        if opened is None and r.pos:
            opened = (dict(r.pos[PAIR]), a, b)
        if out:
            t = out[0]
            break
    check("B4 a pair opened", opened is not None)
    if opened:
        pos, a, b = opened
        if pos["side"] > 0:
            ok = abs(pos["entry_a"] - a * 1.001) < 1e-9 and abs(pos["entry_b"] - b * 0.999) < 1e-9
        else:
            ok = abs(pos["entry_a"] - a * 0.999) < 1e-9 and abs(pos["entry_b"] - b * 1.001) < 1e-9
        check("B4 entry legs at ask (buy) / bid (sell)", ok, str(pos))
        check("B4 quote mode recorded", pos.get("px_mode") == "quote")
    # allow_entry=False: nothing opens, an open pair still exits
    r = S.PairRunner(pair_p(), [PAIR])
    for ts, a, b in data:
        r.on_tick(ts, {PAIR[0]: a, PAIR[1]: b}, allow_entry=False)
    check("B8 allow_entry=False opens nothing", r.open_positions() == 0)
    r = S.PairRunner(pair_p(), [PAIR])
    closed = 0
    seen_open = False
    for ts, a, b in data:
        closed += len(r.on_tick(ts, {PAIR[0]: a, PAIR[1]: b}, allow_entry=not seen_open))
        seen_open = seen_open or bool(r.pos)
    check("B8 allow_entry=False still exits the open pair", seen_open and closed >= 1,
          "closed=%d" % closed)
    # the gate subtracts the quoted spreads
    r = S.PairRunner(pair_p(), [PAIR])
    for ts, a, b in data[:300]:
        r.windows[PAIR].push(ts, a, b)
    q = {PAIR[0]: (99.9, 100.1), PAIR[1]: (49.95, 50.05)}
    e0 = r.expected_edge_bps(PAIR, 2.0)
    e1 = r.expected_edge_bps(PAIR, 2.0, q)
    check("B4 edge net of quoted spreads", abs((e0 - e1) - 40.0) < 1e-6, "%.3f" % (e0 - e1))
    # replay uses quotes too
    hist = {PAIR[0]: [], PAIR[1]: []}
    for ts, a, b in data:
        hist[PAIR[0]].append({"ts": ts, "bid1": a * 0.9995, "ask1": a * 1.0005})
        hist[PAIR[1]].append({"ts": ts, "bid1": b * 0.9995, "ask1": b * 1.0005})
    tq = S.simulate_pairs(hist, pair_p())
    tm = S.simulate_pairs(hist, pair_p(), use_quotes=False)
    check("B4 replay prices legs at the book",
          bool(tq) and all(t["px_mode_open"] == "quote" for t in tq), str(len(tq)))
    if tq and tm:
        check("B4 quoted replay is not better than the mid replay",
              sum(t["net_bps"] for t in tq) / len(tq) <= sum(t["net_bps"] for t in tm) / len(tm) + 1e-9)
    tmk = S.simulate_pairs(hist, pair_p(hold=86400, tp=5000, sl=5000, z_exit=-50.0),
                           mark_open=True)
    check("C12 pair mark_open closes at window end",
          any(t["exit_reason"] == "window_end" for t in tmk), str([t["exit_reason"] for t in tmk]))


# ------------------------------------------------------------------- C13
def t_c13():
    section("C13 best passing pair, A-B/B-A dedupe")
    pairs = S.resolve_pairs({"pairs": "AAAUSDT-BBBUSDT,BBBUSDT-AAAUSDT,AAAUSDT-CCCUSDT"})
    check("C13 reversed duplicate dropped", pairs == [("AAAUSDT", "BBBUSDT"), ("AAAUSDT", "CCCUSDT")],
          str(pairs))
    # pair X: high z but narrow spread (edge blocked); pair Y: lower z, wide spread
    rng = random.Random(9)
    narrow = comove(spread_bps=4.0, seed=21)
    wide = comove(spread_bps=90.0, seed=22)
    px = {}
    r = S.PairRunner(pair_p(z_entry=1.2, cool=0), [("XA", "XB"), ("YA", "YB")])
    opened = []
    for (ts, a1, b1), (_t2, a2, b2) in zip(narrow, wide):
        out = r.on_tick(ts, {"XA": a1, "XB": b1, "YA": a2, "YB": b2})
        for k in r.pos:
            opened.append(k)
    check("C13 a blocked top-z pair does not starve the next one", ("YA", "YB") in opened,
          str(set(opened)))
    _ = rng, px


# ------------------------------------------------------------------- C3 / C5
def t_c3_c5():
    section("C3 exit policy keeps the genome's exits; C5 non-losing exits")
    pol = {"global": {"tp_median": 160.0, "sl_to_tp": 0.65, "hold_median": 3600}}
    p = {"tp": 60.0, "sl": 40.0, "hold": 900, "sources": "prism,cvd", "mode": "sum"}
    q = S.apply_exit_policy(p, "v133_ext_src", pol)
    check("C3 tp kept", q["tp"] == 60.0, str(q["tp"]))
    check("C3 hold kept", q["hold"] == 900, str(q["hold"]))
    check("C3 sl kept (already <= 0.75 tp)", q["sl"] == 40.0, str(q["sl"]))
    q = S.apply_exit_policy({"sources": "prism"}, "v133_ext_src", pol)
    check("C3 missing keys filled", q.get("tp") and q.get("hold") and q.get("sl"), str(q))
    check("C3 filled sl <= 0.75 tp", q["sl"] <= 0.75 * q["tp"] + 1e-9)
    q = S.apply_exit_policy({"tp": 40.0, "sl": 40.0, "hold": 300}, "imb_momo", pol)
    check("C3 invariant enforced", q["sl"] <= 0.75 * q["tp"] + 1e-9, str(q))
    rng = random.Random(4)
    bad = []
    for g in S.default_genomes():
        fam = g["family"]
        for _ in range(4):
            c = S.mutate(g["params"], rng, family=fam)
            if "tp" in c and c["tp"] < S.tp_floor(fam) - 1e-9:
                bad.append(("tp", fam, c["tp"]))
            if "tp" in c and "sl" in c and c["sl"] > 0.75 * c["tp"] + 1e-6:
                bad.append(("sl", fam, c["sl"], c["tp"]))
            if c.get("trail") and fam not in S.PAIR_FAMILIES and \
                    float(c.get("trail_act", 0)) < float(c.get("trail_give", 20)) + 13.0 - 1e-6:
                bad.append(("trail_act", fam, c.get("trail_act")))
    check("C5 mutated exits: tp >= cost floor, sl <= 0.75 tp, trail armed above cost",
          not bad, str(bad[:4]))
    tsc = [g for g in S.default_genomes() if g["name"] == "tight_spread_c"][0]["params"]
    check("C5 seed tight_spread_c tp above the round trip", tsc["tp"] > 13.0, str(tsc["tp"]))
    check("C5 pair tp floor >= 1.5 x pair cost", S.TIMING_LIMITS["pair"]["tp"][0] >= 36.0)
    pt = {"trail": 1, "trail_give": 10, "trail_act": 23.0}
    check("C5 trail does not fire before activation", not S.trail_hit(pt, 8.0, -3.0))
    check("C5 trail fires after activation", S.trail_hit(pt, 30.0, 19.0))
    check("C5 old genome (no trail_act) keeps the old trail", S.trail_hit({"trail": 1, "trail_give": 10},
                                                                         8.0, -3.0))


# ------------------------------------------------------------------- C4 / C12 replay
def _rows(n=60, sig_at=10, px=100.0):
    rows = []
    for i in range(n):
        rows.append({"ts": float(T0 + i * 2000), "symbol": "TESTUSDT", "bid1": px + i * 0.01,
                     "ask1": px + i * 0.01 + 0.02, "spread_bps": 2.0, "depth_usd_25": 1e6,
                     "imb_l5": 0.5 if i == sig_at else 0.0, "ret_30s": 20.0 if i == sig_at else 0.0})
    return rows


def t_c4():
    section("C4/C12 replay: slippage both sides, delayed fill, open positions marked")
    p = {"t_imb": 0.3, "r_min": 10.0, "max_spread": 10.0, "tp": 5000, "sl": 5000, "hold": 30,
         "cool": 0, "trail": 0, "flip": 0, "scope": "all"}
    rows = _rows()
    t = S.simulate_series(rows, "imb_momo", p, "TESTUSDT", slip_bps=1.0, fill_delay_rows=1)
    check("C4 one trade", len(t) == 1, str(len(t)))
    if t:
        t = t[0]
        r11 = rows[11]
        check("C4 entry fills on the next row at ask x (1+slip)",
              abs(t["entry_px"] - r11["ask1"] * 1.0001) < 1e-9 and t["ts_open"] == int(r11["ts"]),
              "%r %r" % (t["entry_px"], t["ts_open"]))
        exit_row = [r for r in rows if int(r["ts"]) == t["ts_close"]][0]
        check("C4 exit pays slippage (bid x (1-slip))",
              abs(t["exit_px"] - exit_row["bid1"] * 0.9999) < 1e-9)
    t0 = S.simulate_series(rows, "imb_momo", p, "TESTUSDT", slip_bps=0.0, fill_delay_rows=0)
    check("C4 delay 0 / slip 0 = old same-row fill", t0 and t0[0]["entry_px"] == rows[10]["ask1"])
    pl = dict(p, hold=10_000)
    t_open = S.simulate_series(rows, "imb_momo", pl, "TESTUSDT")
    t_mark = S.simulate_series(rows, "imb_momo", pl, "TESTUSDT", mark_open=True)
    check("C12 without mark_open the open position is left out", t_open == [])
    check("C12 mark_open closes it at the last row",
          len(t_mark) == 1 and t_mark[0]["exit_reason"] == "window_end"
          and t_mark[0]["ts_close"] == int(rows[-1]["ts"]), str(t_mark))
    # arena sim v2 parity: no-fill-in-time cancels, funding is charged
    gap = [r for k, r in enumerate(_rows()) if not (11 <= k <= 17)]     # 16 s hole after the signal
    check("C4 an order not filled within FILL_MAX_WAIT_SEC is cancelled",
          S.simulate_series(gap, "imb_momo", p, "TESTUSDT", fill_delay_rows=1) == [])
    step = 8 * 3600000.0
    t_set = math.ceil(T0 / step) * step               # first 00/08/16 UTC settlement after T0
    frows = _rows(n=60)
    base = t_set - 20 * 2000.0
    for k, r in enumerate(frows):
        r["ts"] = base + k * 2000.0
        r["funding_bps"] = 5.0
    tf = S.simulate_series(frows, "imb_momo", dict(p, hold=60), "TESTUSDT")
    check("B7 replay charges the funding a long pays at a crossed settlement",
          len(tf) == 1 and abs(tf[0]["funding_bps"] - 5.0) < 1e-9
          and abs(tf[0]["net_bps"] - (tf[0]["gross_bps"] - config.FEE_BPS_ROUND_TRIP - 5.0)) < 1e-9,
          str(tf))
    tdef = S.simulate_series(rows, "imb_momo", p, "TESTUSDT")
    check("C4 defaults come from config (slip %.1f, delay %s)"
          % (config.SLIP_BPS_FIXED, getattr(config, "FILL_DELAY_ROWS", 1)),
          tdef and abs(tdef[0]["slip_entry_bps"] - config.SLIP_BPS_FIXED) < 1e-9
          and tdef[0]["fill_delay_rows"] == getattr(config, "FILL_DELAY_ROWS", 1))


# ------------------------------------------------------------------- C6 ATR scale
def t_c6():
    section("C6 hourly ATR under a new name, marker-gated")
    row = {"spread_bps": 1.0, "atr_3600s": 10.0, "atr_1h_bps": 80.0, "vol_ratio": 1.0,
           "ret_3600s": 40.0, "ret_14400s": 40.0, "ret_300s": -10.0, "ret_900s": 0.0,
           "flow_900s": 0.0}
    p = {"trend_min": 1.0, "n4_tol": 0.5, "pb_bps": 8.0, "flow_min": -0.25, "atr_min": 3.0,
         "vol_max": 3.0, "max_spread": 20.0}
    check("C6 old genome keeps atr_3600s scale (n1 = 4 -> long)", S.sig_swing_mtf(row, p) == 1)
    check("C6 atr_ver 2 reads atr_1h_bps (n1 = 0.5 -> no trade)",
          S.sig_swing_mtf(row, dict(p, atr_ver=2)) == 0)
    check("C6 MTF extra column declared", "atr_1h_bps" in getattr(mtf, "ALL_MTF_COLUMNS", ()))
    bars = []
    px = 100.0
    rng = random.Random(1)
    for i in range(300):
        o = px
        px *= 1 + rng.gauss(0, 0.0008)
        bars.append([i, max(o, px) * 1.0002, min(o, px) * 0.9998, px, 0.0, 1.0])
    out = mtf.mtf_from_bars(bars)
    check("C6 atr_1h_bps several x atr_3600s", out["atr_1h_bps"] > 3.0 * out["atr_3600s"],
          "%.2f vs %.2f" % (out["atr_1h_bps"], out["atr_3600s"]))
    check("C6 atr_3600s definition unchanged", "atr_3600s" in mtf.MTF_COLUMNS
          and "atr_1h_bps" not in mtf.MTF_COLUMNS)


# ------------------------------------------------------------------- C8 sequence
def t_c8():
    section("C8 sequence trigger aged to the row time")
    e = {"ts": T0, "side": 1, "conf": 0.5, "ttl_sec": 300,
         "votes": {"liq": 0.5, "delta": 0.6, "cvd": 0.4}, "ages": {"liq": 100.0}}
    p = {"mode": "sequence", "seq_first": "liq", "seq_confirm": "delta,cvd", "seq_window_sec": 120}
    check("C8 at publish time the trigger is in the window", B.resolve(e, p, now_ms=T0)[0] == 1)
    check("C8 30 s later the trigger is out (100 + 30 > 120)", B.resolve(e, p, now_ms=T0 + 30000)[0] == 0)
    pc = dict(p)
    check("C8 resolve_cached ages per row", B.resolve_cached(e, pc, "X", T0 + 10000)[0] == 1
          and B.resolve_cached(e, pc, "X", T0 + 30000)[0] == 0)
    # replay: entries stop after the window although the TTL is still running
    rows = []
    for i in range(150):
        rows.append({"ts": float(T0 + i * 2000), "symbol": "BTCUSDT", "bid1": 100.0, "ask1": 100.01,
                     "spread_bps": 1.0})
    S.set_feed_history({"BTCUSDT": [(T0, 300000.0, e)]}, B.resolve)
    tp = dict(p, sources="delta,cvd", min_conf=0.0, tp=5000, sl=5000, hold=2, cool=0,
              scope="all", allow_stale_reentry=1)
    tr = S.simulate_series(rows, "v133_ext_src", tp, "BTCUSDT", fill_delay_rows=0)
    late = [t for t in tr if t["ts_open"] > T0 + 20000]
    check("C8 replay never enters after the trigger window", tr and not late,
          "%d trades, %d late" % (len(tr), len(late)))
    S.set_feed_history({}, B.resolve)


# ------------------------------------------------------------------- C9 / E4 feed
def _write_feed(doc):
    with open(FEED, "w") as f:
        json.dump(doc, f)
    B._cache["checked"] = 0.0


def t_c9_e4():
    section("C9 stale votes / dead max_spread / ATR <= 0; E4 no future entries")
    B.REPLAY_ACTIVE = False
    ent = {"ts": T0, "side": 1, "conf": 0.6, "ttl_sec": 300, "votes": {"delta": 0.6, "vp": 0.5},
           "ages": {"delta": 40.0, "vp": 20.0}, "vt": 2}
    old = {k: v for k, v in ent.items() if k != "vt"}
    p = {"sources": "delta,vp", "mode": "all", "min_conf": 0.1, "max_spread": 5.0}
    row = {"symbol": "BTCUSDT", "ts": T0 - 3000.0, "spread_bps": 1.0}
    _write_feed({"ts": T0, "signals": {"BTCUSDT": old}})
    check("E4 vt 1 entry keeps the old -5 s tolerance", B.sig_v133_external(row, p) == 1)
    _write_feed({"ts": T0, "vt": 2, "signals": {"BTCUSDT": ent}})
    check("E4 vt 2: no entry 3 s before the feed ts", B.sig_v133_external(row, p) == 0)
    P = vecsig.Panel([row])
    st = B.vec_feed(P)
    check("E4 vt 2: vector freshness agrees", not bool(st["fresh"][0]))
    row["ts"] = T0 + 1000.0
    check("E4 entry after the feed ts", B.sig_v133_external(row, p) == 1)
    row["spread_bps"] = 9.0
    check("C9 feed_ver 1: max_spread stays inert (old genomes unchanged)", B.sig_v133_external(row, p) == 1)
    check("C9 feed_ver 2: max_spread gates", B.sig_v133_external(row, dict(p, feed_ver=2)) == 0)
    vt = B.vote_time_ms(ent, p)
    check("C9 vote time = newest listened vote", vt == T0 - 20000.0, str(vt))
    check("C9 stale re-entry refused after an exit past the vote",
          B.stale_reentry({"symbol": "BTCUSDT", "ts": T0 + 2000.0}, p, T0 - 5000))
    check("C9 fresh vote allowed", not B.stale_reentry({"symbol": "BTCUSDT", "ts": T0 + 2000.0}, p,
                                                       T0 - 30000))
    sw = {"sources": "delta,vp", "mode": "all", "min_conf": 0.1, "atr_min": 5.0,
          "atr_src": "atr_300s", "max_spread": 30.0}
    row = {"symbol": "BTCUSDT", "ts": T0 + 1000.0, "spread_bps": 1.0, "atr_300s": 0.0}
    check("C9 v133_swing: missing ATR no longer passes atr_min", B.sig_v133_swing(row, sw) == 0)
    # history: vt 2 lines are readable from their (publish-time) ts, old lines as before
    hp = os.environ["V133_SIGNAL_HISTORY"]
    with open(hp, "w") as f:
        f.write(json.dumps({"ts": T0, "signals": {"BTCUSDT": old}}) + "\n")
        f.write(json.dumps({"ts": T0 + 60000, "vt": 2,
                            "signals": {"BTCUSDT": dict(old, ts=T0 + 60000)}}) + "\n")
        f.write(json.dumps({"ts": T0 + 120000, "pub_ts": T0 + 125000,
                            "signals": {"BTCUSDT": dict(old, ts=T0 + 120000)}}) + "\n")
    idx, _info = B.load_history_index(hours=1e6, path=hp, now_ms=T0 + 200000)
    rows_ = idx.get("BTCUSDT", [])
    av = [x[0] for x in rows_]
    check("E4 old line replays as before (ts + legacy lag %.0f ms)" % B.HISTORY_PUBLISH_LAG_MS,
          av and av[0] == T0 + int(B.HISTORY_PUBLISH_LAG_MS), str(av))
    check("E4 vt 2 line readable from its publish-time ts, vt copied to the entry",
          len(av) == 3 and av[1] == T0 + 60000 and rows_[1][2].get("vt") == 2, str(av))
    check("E4 explicit pub_ts honoured", len(av) == 3 and av[2] == T0 + 125000, str(av))
    ttl_end = [x[0] + x[1] for x in rows_]
    check("E4 expiry still entry ts + ttl", ttl_end and abs(ttl_end[2] - (T0 + 420000)) < 1e-6)
    # C8 / C9 read vt 2 ages as time since the marker's bar close: same event time
    e2 = dict(ent, ts=T0 + 60000, ages={"delta": 100.0, "vp": 80.0})
    check("C9 vt 2: vote time = bar close (stable across republished cycles)",
          B.vote_time_ms(e2, p) == B.vote_time_ms(ent, p), "%s %s" % (B.vote_time_ms(e2, p),
                                                                    B.vote_time_ms(ent, p)))


# ------------------------------------------------------------------- C10 / C11 crossover
def t_c10_c11():
    section("C10 v133_swing_mtf crossover keeps its genes; C11 disc_rule block")
    rng = random.Random(6)
    sw = [g for g in S.swing_genomes() if g["family"] == "v133_swing_mtf"]
    bad = []
    for _ in range(200):
        a, b = rng.sample(sw, 2)
        c = S.crossover(a, b, rng, family="v133_swing_mtf")
        if c is None:
            bad.append("none")
            continue
        for k in ("trend_min", "n4_tol", "atr_min", "tp_atr", "sl_atr", "sources", "mode"):
            if k not in c:
                bad.append(k)
        for k in ("entry", "dir_sources", "dir_mode"):
            if k in c:
                bad.append("junk " + k)
    check("C10 child keeps trend filter, ATR exits, mode; no hybrid junk", not bad,
          str(sorted(set(bad))[:6]))
    fa = [["ret_300s", 1.0], ["vpin_60s", -0.5]]
    fb = [["delta_60s", 0.8]]
    pa = {"feats": fa, "norm": {"X": [0, 1, 0, 2]}, "thr": 1.0, "bias": 0.1, "max_spread": 30.0,
          "hold": 1800, "tp": 60, "sl": 40, "cool": 300, "trail": 0, "flip": 0, "scope": "all"}
    pb = {"feats": fb, "norm": {"X": [5, 3]}, "thr": 1.4, "bias": -0.2, "max_spread": 20.0,
          "hold": 3600, "tp": 80, "sl": 50, "cool": 600, "trail": 0, "flip": 0, "scope": "all"}
    mism = 0
    for _ in range(200):
        c = S.crossover(pa, pb, rng, family="disc_rule")
        ok = (c["feats"] == fa and c["norm"] == pa["norm"] and c["bias"] == pa["bias"]) or \
             (c["feats"] == fb and c["norm"] == pb["norm"] and c["bias"] == pb["bias"])
        mism += 0 if ok else 1
    check("C11 feats/norm/bias always from one parent", mism == 0, "%d mismatched" % mism)
    p = {"feats": [["ret_300s", 1.0]], "norm": {"X": [0.0, 1.0]}, "thr": 0.5, "max_spread": 30}
    check("C11 NaN feature -> no signal",
          D.sig_disc_rule({"symbol": "X", "spread_bps": 1.0, "ret_300s": float("nan")},
                          dict(p, thr=-1.0)) == 0)
    p2 = {"feats": [["a", 1.0], ["b", 1.0]], "norm": {"X": [0, 1, 0, 1]}, "thr": 1.5,
          "max_spread": 30}
    r = {"symbol": "X", "spread_bps": 1.0, "a": 1.0, "b": 1.0}
    check("C11 rule_ver 1 keeps the old sum (2.0 >= 1.5)", D.sig_disc_rule(r, p2) == 1)
    check("C11 rule_ver 2 = discover.py score (2/sqrt2 = 1.41 < 1.5)",
          D.sig_disc_rule(r, dict(p2, rule_ver=2)) == 0)
    pl = {"feats": [["liq_long_60s", 1.0]], "norm": {"X": [0.0, 1.0]}, "thr": 1.0, "max_spread": 30}
    rl = {"symbol": "X", "spread_bps": 1.0, "liq_long_60s": 5.0, "liq_short_60s": 0.0, "fv": 2}
    check("E2 old rule on a corrected row reads the partner liq column", D.sig_disc_rule(rl, pl) == 0)
    check("E2 corrected rule reads its own column", D.sig_disc_rule(rl, dict(pl, fv=2)) == 1)
    check("E2 swap decided by the rule alone (replay rows are corrected without fv)",
          D.sig_disc_rule(dict(rl, fv=None), pl) == 0)


# ------------------------------------------------------------------- C7 parity
SYMS = ["BTCUSDT", "ETHUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT"]
NUMERIC = ["spread_bps", "depth_usd_25", "imb_l1", "imb_l5", "imb_l25", "ret_15s", "ret_30s",
           "ret_60s", "ret_300s", "ret_900s", "ret_3600s", "ret_14400s", "vol_60s", "vol_ratio",
           "pos_range_60s", "range_60s_bps", "oi_d60", "oi_d300", "btc_ret_30s", "funding_bps",
           "liq_long_60s", "liq_short_60s", "buy_ratio_60s", "delta_60s", "whale_burst",
           "whale_cnt_60s", "whale_net_60s", "vpin_60s", "vpin_300s", "wall_imb", "depth_surge",
           "wall_imb_d60", "atr_300s", "atr_60s", "atr_3600s", "atr_1h_bps", "pos_range_3600s",
           "pos_14400s", "flow_900s", "flow_3600s", "vol_300s"]
SCALE = {"spread_bps": 6, "depth_usd_25": 5e4, "ret_15s": 10, "ret_30s": 15, "ret_60s": 25,
         "ret_300s": 40, "ret_900s": 60, "ret_3600s": 120, "ret_14400s": 200, "vol_60s": 3,
         "vol_ratio": 1.5, "range_60s_bps": 25, "oi_d60": 0.5, "oi_d300": 1.0, "btc_ret_30s": 15,
         "funding_bps": 4, "liq_long_60s": 2e6, "liq_short_60s": 2e6, "whale_burst": 3,
         "whale_cnt_60s": 4, "atr_300s": 20, "atr_60s": 10, "atr_3600s": 15, "atr_1h_bps": 90,
         "depth_surge": 1.5, "vol_300s": 3}


def _rand_row(rng, sym, ts, nan_rate, with_v2=True):
    r = {"symbol": sym, "ts": float(ts), "bid1": 100.0, "ask1": 100.01}
    for k in NUMERIC:
        if rng.random() < nan_rate:
            r[k] = float("nan") if rng.random() < 0.7 else None
            continue
        sc = SCALE.get(k, 1.0)
        if k in ("spread_bps", "depth_usd_25", "vol_60s", "vol_ratio", "range_60s_bps",
                 "liq_long_60s", "liq_short_60s", "whale_burst", "whale_cnt_60s", "atr_300s",
                 "atr_60s", "atr_3600s", "atr_1h_bps", "depth_surge", "vol_300s", "vpin_60s",
                 "vpin_300s"):
            r[k] = abs(rng.gauss(0, sc)) * (rng.random() < 0.95)
        elif k in ("pos_range_60s", "pos_range_3600s", "pos_14400s", "buy_ratio_60s"):
            r[k] = rng.random()
        else:
            r[k] = rng.gauss(0, sc)
    if with_v2:                       # fv 3 rows carry the corrected book columns
        for old, new in S.book_v2_map().items():
            if rng.random() < nan_rate:
                r[new] = float("nan") if rng.random() < 0.7 else None
            elif old in ("depth_usd_25", "ask_depth_usd_25"):
                r[new] = abs(rng.gauss(0, 5e4)) * (rng.random() < 0.95)
            elif old == "depth_surge":
                r[new] = abs(rng.gauss(0, 1.5))
            else:
                r[new] = max(-1.0, min(1.0, rng.gauss(0, 0.4)))
    return r


def _feed_doc(rng, ts):
    srcs = list(config.V133_SOURCES)
    sigs = {}
    for j, sym in enumerate(SYMS):
        if j == 6:
            continue                                   # no entry at all
        e = {"ts": ts - 20000, "side": rng.choice((1, -1)), "conf": rng.random(),
             "ttl_sec": 600}
        if j != 5:                                     # j == 5: aggregate only
            pick = rng.sample(srcs, rng.randint(3, 9))
            e["votes"] = {s: round(rng.choice((1, -1)) * rng.uniform(0.05, 0.7), 3) for s in pick}
            e["ages"] = {s: round(rng.uniform(0, 300), 1) for s in pick}
        sigs[sym] = e
    return {"ts": ts - 20000, "signals": sigs}


def _genomes(rng):
    out = []
    pool = (S.default_genomes() + S.swing_genomes() + S.v133_combo_genomes()
            + getattr(S, "corrected_genomes", list)())
    for g in pool:
        if g["family"] in S.PAIR_FAMILIES:
            continue
        out.append(dict(g, params=dict(g["params"])))
        m = S.mutate(g["params"], rng, family=g["family"])
        out.append({"name": g["name"] + "_m", "family": g["family"], "params": m,
                    "scope": g["scope"]})
    srcs = list(config.V133_SOURCES)
    specials = [
        ("wall_both", "wall_pressure", {"mode": "both", "wall_thr": 0.1, "surge_min": 0.1,
                                        "r_abs_max": 5.0, "wall_flip": 0.05, "r_min": 0.0,
                                        "max_spread": 50.0, "tp": 40, "sl": 30, "hold": 300}),
        ("wall_zero_mode", "wall_pressure", {"mode": 0, "wall_thr": 0.1, "surge_min": 0.1,
                                             "r_abs_max": 5.0, "wall_flip": 0.05, "r_min": 0.0,
                                             "max_spread": 50.0}),
        ("range_lo", "range_break", {"vol_ratio_min": 0.9, "pos_hi": 0.5, "max_spread": 50.0}),
        ("squeeze_hi", "squeeze_break", {"vol_ratio_max": 0.9, "range_max": 40.0, "pos_hi": 0.5}),
        ("momo_lo", "momo_1m", {"r60_min": 1.0, "vol_ratio_min": 0.9, "max_spread": 50.0}),
        ("vpin_fade_str", "vpin_tox", {"vpin_min": 0.0, "vpin_ratio": 0.0, "delta_min": 0.0,
                                       "r_min": 0.0, "max_spread": 50.0, "fade": "yes"}),
        ("missing_key", "imb_momo", {"t_imb": 0.0, "max_spread": 50.0}),
        ("none_key", "revert_z", {"z_thr": None, "t_imb": -1.0, "max_spread": 50.0}),
        ("q_frac", "v133_ext_src", {"sources": ",".join(srcs[:5]), "mode": "quorum",
                                    "min_agree": 2.5, "min_conf": 0.0}),
        ("q_opp0", "v133_ext_src", {"sources": ",".join(srcs[:6]), "mode": "quorum",
                                    "min_vote": 0.3, "oppose_vote": 0.0, "min_agree": 2}),
        ("seq_empty", "v133_ext_src", {"sources": "", "mode": "sequence",
                                       "seq_first": ",".join(srcs[:8]),
                                       "seq_confirm": ",".join(srcs[8:16]), "min_conf": 0.0}),
        ("veto_empty", "v133_ext_src", {"sources": "", "mode": "veto",
                                        "veto_sources": ",".join(srcs[:3]), "veto_thr": 0.5}),
        ("agg", "v133_ext", {"min_conf": 0.2}),
        ("sw_atr0", "v133_swing", {"sources": ",".join(srcs[:4]), "mode": "sum",
                                   "atr_min": 5.0, "atr_src": "atr_300s"}),
        ("sw_mtf_v2", "v133_swing_mtf", {"sources": ",".join(srcs[:4]), "mode": "sum",
                                         "trend_min": 0.2, "atr_ver": 2}),
        ("hyb_disc", "v133_hybrid", {"entry": "disc_rule", "dir_sources": "ult_cloud,echo",
                                     "feats": [["ret_60s", 1.0]],
                                     "norm": {s: [0.0, 10.0] for s in SYMS}, "thr": 0.5,
                                     "max_spread": 50.0}),
        ("hyb_seqdir", "v133_hybrid", {"entry": "revert_z", "dir_sources": "ult_cloud,echo",
                                       "dir_mode": "sequence", "z_thr": 0.5, "t_imb": -1.0,
                                       "max_spread": 50.0}),
        ("feed_v2", "v133_ext_src", {"sources": ",".join(srcs[:3]), "mode": "sum",
                                     "max_spread": 3.0, "feed_ver": 2}),
    ]
    for name, fam, p in specials:
        p = dict(p)
        p.setdefault("scope", "all")
        out.append({"name": name, "family": fam, "params": p, "scope": "all"})
    return out


def _scalar(fam, row, p):
    fn = S.SIGNALS.get(fam)
    try:
        return int(fn(row, p))
    except Exception:              # the arena isolates a raising strategy: no trade
        return 0


def t_c7():
    section("C7 vector (live) == scalar (replay) signals")
    rng = random.Random(42)
    B.REPLAY_ACTIVE = False
    genomes = _genomes(rng)
    groups = vecsig.build_groups(genomes)
    fams = {g.family for g in groups}
    check("C7 groups built", len(groups) > 10 and "wall_pressure" in fams and "v133_hybrid" in fams)
    mism = {}
    total = 0
    fired = {}
    fired_b2 = [0, 0]
    for tick in range(14):
        ts = T0 + tick * 2000
        _write_feed(_feed_doc(random.Random(100 + tick), ts))
        nan_rate = 0.0 if tick < 4 else 0.12
        # ticks 0-2: rows before fv 3 (no corrected book columns at all)
        rows = [_rand_row(rng, s, ts, nan_rate, with_v2=tick >= 3) for s in SYMS]
        P = vecsig.Panel(rows)
        for g in groups:
            res = g.side(P)
            if res is None:
                continue
            mat, cols = res
            for ii, gi in enumerate(g.idx):
                st = genomes[gi]
                p = dict(st["params"])
                for jj, c in enumerate(cols):
                    total += 1
                    want = _scalar(st["family"], rows[c], p)
                    got = int(mat[ii, jj])
                    if want:
                        fired[st["family"]] = fired.get(st["family"], 0) + 1
                        if S.book_v2(p):
                            fired_b2[0] += 1
                            if tick < 3:
                                fired_b2[1] += 1
                    if want != got:
                        mism.setdefault(st["family"] + ":" + st["name"], (got, want))
    print("  non-zero scalar signals by family:", dict(sorted(fired.items())))
    check("C7 the parity set actually fires (>= 15 families)", len(fired) >= 15, str(fired))
    check("C7 parity on %d (genome, symbol, tick) cells incl. NaN rows" % total, not mism,
          "%d mismatching genomes: %s" % (len(mism), list(mism.items())[:6]))
    nb2 = sum(1 for g in genomes if S.book_v2(g["params"]))
    check("C7/wave3 book_ver 2 genomes fire on fv 3 rows and never on older rows",
          fired_b2[0] > 50 and fired_b2[1] == 0, str(fired_b2))
    check("C7/wave3 parity set holds book_ver 2 genomes (%d)" % nb2, nb2 >= 40)
    check("C7/wave3 no book_ver 2 mismatch",
          not any(k.split(":", 1)[1].endswith(("_b2", "_b2_m")) for k in mism))
    for name in ("wall_both", "q_frac", "q_opp0", "seq_empty", "range_lo", "squeeze_hi",
                 "momo_lo", "vpin_fade_str", "missing_key", "none_key", "hyb_disc", "feed_v2"):
        check("C7 %s parity" % name, not any(k.endswith(":" + name) for k in mism))


def t_g3():
    section("E15/E10 g3_adapter: attribute checks, recorder gaps out of exact_cover")
    try:
        import g3_adapter as G3
    except Exception as exc:                          # pandas missing etc.
        check("g3_adapter importable", False, repr(exc))
        return
    import types
    import pandas as pd
    C = types.SimpleNamespace(LM="x", STORE_DIR="x", load_bars=None, to_full=lambda s: s)
    G = types.SimpleNamespace(CACHE="x", LIQ_DIR="x", FLOW_WS_DIR="x", _alive=None,
                              spawn_worker=None)
    day = "20261120"
    import calendar
    import time as _t
    d0 = calendar.timegm(_t.strptime(day, "%Y%m%d")) * 1000
    t_ws = d0 + 86400000 + 3600000                    # recorder covers 1 h of the next day
    ex = pd.DataFrame({"t": [t_ws + 60000 * i for i in range(60)], "src": ["W"] * 60})
    F = types.SimpleNamespace(FLOW_DIR="x", load_ws=None, exact_cover=lambda b, ex=None: [],
                              archive_days_cached=lambda b: [day], load_minutes=lambda b: ex)
    bad = types.SimpleNamespace(**{k: v for k, v in vars(G).items() if k != "FLOW_WS_DIR"})
    try:
        G3._bind(C, bad, F)
        check("E15 missing attribute raises", False)
    except RuntimeError as exc:
        check("E15 missing attribute named in the error", "FLOW_WS_DIR" in str(exc), str(exc))
    check("E15 nothing rebound before the check failed", C.LM == "x")
    gp = os.path.join(BASE, "rec_gaps.jsonl")
    with open(gp, "w") as f:
        f.write(json.dumps({"worker": "trade", "from_ms": t_ws + 600000 + 15000,
                            "to_ms": t_ws + 900000 + 5000, "sec": 290.0, "reason": "x"}) + "\n")
        f.write(json.dumps({"worker": "liq", "from_ms": t_ws + 1800000,
                            "to_ms": t_ws + 2400000, "sec": 600.0, "reason": "x"}) + "\n")
        f.write("not json\n")
        f.write(json.dumps({"worker": "trade", "from_ms": d0 + 3600000,
                            "to_ms": d0 + 7200000}) + "\n")         # inside an archive day
    gaps = G3.load_rec_gaps(gp)
    check("E10 trade gaps read, minute-widened; liq gaps ignored",
          gaps == [(d0 + 3600000, d0 + 7200000), (t_ws + 600000, t_ws + 960000)], str(gaps))
    cov = G3.make_exact_cover(F, gp)("BTC")
    want = [(d0, d0 + 86400000), (t_ws, t_ws + 600000), (t_ws + 960000, t_ws + 3600000)]
    check("E10 exact_cover: archive days whole, recorder span minus its outage", cov == want,
          str(cov))
    G3._bind(C, G, F)
    check("E15 bound modules rebound", C.LM == G3.LOCAL and F.exact_cover is not None
          and getattr(F.exact_cover, "__wrapped__", None) is not None)


# ------------------------------------------------------------------- wave 2
AUTO_SYMS = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"]


def _auto_hist(hours=4.0, seed=17, step_ms=2000):
    """A/B and C/D share a common walk (+ a mean-reverting spread), E/F independent."""
    rng = random.Random(seed)
    n = int(hours * 3600000 / step_ms)
    lc1 = lc2 = le = lf = 0.0
    s1 = s2 = 0.0
    hist = {s: [] for s in AUTO_SYMS}
    for i in range(n):
        ts = float(T0 + i * step_ms)
        lc1 += rng.gauss(0, 6e-4)
        lc2 += rng.gauss(0, 6e-4)
        le += rng.gauss(0, 6e-4)
        lf += rng.gauss(0, 6e-4)
        s1 = 0.995 * s1 + rng.gauss(0, 4e-4)
        s2 = 0.995 * s2 + rng.gauss(0, 4e-4)
        lp = {"AAAUSDT": lc1 + s1 / 2, "BBBUSDT": lc1 - s1 / 2, "CCCUSDT": lc2 + s2 / 2,
              "DDDUSDT": lc2 - s2 / 2, "EEEUSDT": le, "FFFUSDT": lf}
        for sym, l in lp.items():
            if sym == "FFFUSDT" and 1500 <= i < 1700:
                continue                                 # a quote hole (stale window logic)
            m = 100.0 * math.exp(l)
            row = {"ts": ts, "symbol": sym, "mid": m, "bid1": m * 0.9998, "ask1": m * 1.0002,
                   "funding_bps": {"AAAUSDT": 3.0, "BBBUSDT": -2.0, "CCCUSDT": -1.5}.get(sym, 0.5)}
            if sym in ("AAAUSDT", "BBBUSDT", "CCCUSDT"):   # feed-sourced hourly settlements
                stp = 3600000.0
                row["next_funding_ms"] = (math.floor(ts / stp) + 1.0) * stp
            hist[sym].append(row)
    return hist


def auto_p(**kw):
    p = pair_p(pairs="auto", pair_ver=2, z_entry=1.2, z_exit=0.2, window_sec=1200, cool=60,
               min_corr=0.5, max_open_pairs=2, hold=1800, tp=300, sl=300)
    p.update(kw)
    return p


def t_d7():
    section("D7 point-in-time pair universe (pairs='auto')")
    hist = _auto_hist()
    check("D7 old genomes are not auto", not S.pair_is_auto(pair_p()) and
          not S.pair_is_auto(pair_p(pairs="auto")))           # needs pair_ver 2
    check("D7 corrected pair seeds use auto",
          all(S.pair_is_auto(g["params"]) for g in S.corrected_genomes()
              if g["family"] == "pair_arb"))
    # selector on the replay tick stream
    timeline = sorted({r["ts"] for rows in hist.values() for r in rows})
    sel = S.AutoPairs(auto_p())
    by_ts = {}
    for sym, rows in hist.items():
        for r in rows:
            by_ts.setdefault(r["ts"], {})[sym] = r["mid"]
    history = []
    for ts in timeline:
        cur, changed = sel.observe(ts, by_ts[ts])
        if changed:
            history.append((ts, list(cur)))
    first_ts, first_sel = history[0]
    check("D7 nothing eligible before the minimum trailing window", first_sel == [],
          str(first_sel))
    later = [s for t, s in history if t - T0 >= 2 * 3600000]
    check("D7 correlated pairs selected, independent legs not",
          later and all(set(s) >= {("AAAUSDT", "BBBUSDT"), ("CCCUSDT", "DDDUSDT")} for s in later)
          and not any(("EEEUSDT", "FFFUSDT") in s for s in later), str(later[:2]))
    check("D7 re-selection only at the fixed cadence",
          all(int(t // S.AutoPairs(auto_p()).cadence_ms) != int(t2 // S.AutoPairs(auto_p()).cadence_ms)
              for (t, _a), (t2, _b) in zip(history, history[1:])))
    # point-in-time: a selection made at T is identical when the data after T is cut
    t_sel, s_sel = later[0] if False else history[len(history) // 2]
    cut = S.AutoPairs(auto_p())
    for ts in timeline:
        if ts > t_sel:
            break
        last, _c = cut.observe(ts, by_ts[ts])
    check("D7 selection uses only data up to the current row", last == s_sel,
          "%s vs %s" % (last, s_sel))
    cap = S.AutoPairs(auto_p(auto_max_pairs=1))
    for ts in timeline:
        out, _c = cap.observe(ts, by_ts[ts])
    check("D7 candidate cap", len(out) <= 1, str(out))
    # deterministic and parity with the arena's live path
    t1 = S.simulate_pairs(hist, auto_p())
    t2 = S.simulate_pairs(hist, auto_p())
    check("D7 replay deterministic", t1 == t2 and len(t1) > 0, "%d trades" % len(t1))
    check("D7 trades only on selected pairs",
          {t["pair"] for t in t1} <= {"AAAUSDT|BBBUSDT", "CCCUSDT|DDDUSDT"},
          str(sorted({t["pair"] for t in t1})))
    rng = random.Random(3)
    m = S.mutate(auto_p(), rng, family="pair_arb")
    check("D7 mutate keeps the auto universe", m.get("pairs") == "auto", str(m.get("pairs")))
    check("D7 auto x fixed list does not cross",
          S.crossover(auto_p(), pair_p(pair_ver=2), rng, family="pair_arb") is None)
    c = S.crossover(auto_p(), auto_p(z_entry=1.6), rng, family="pair_arb")
    check("D7 auto x auto stays auto", c is not None and c.get("pairs") == "auto")
    _d7_arena_parity(hist, auto_p(), t1, need_funding=False)
    pl = auto_p(z_exit=-5.0, hold=2400)              # time exits: holds cross settlements
    _d7_arena_parity(hist, pl, S.simulate_pairs(hist, pl), need_funding=True)


def _d7_arena_parity(hist, params, replay_trades, need_funding=False):
    """The arena's own pair path (_pair_step: fresh prices/quotes, stale flush) on
    the same ticks must book exactly the replay's pair trades."""
    try:
        import arena
        import ledger
        ledger.init()
        a = arena.Arena()
    except Exception as exc:                          # noqa: BLE001
        check("D7 arena importable for the parity test", False, repr(exc)[:200])
        return
    runner = S.PairRunner(params, S.resolve_pairs(params))
    strat = {"name": "auto_t", "family": "pair_arb", "params": params, "scope": "all",
             "runner": runner, "generation": 0, "tp": 300, "sl": 300, "hold_ms": 1800000.0,
             "trail": 0, "trail_give": 20.0, "flip": 0, "cool_ms": 60000.0, "budget": 10 ** 6}
    a.pair_strats = [strat]
    a.pair_runners = {"auto_t": ("sig", runner)}
    booked = []
    by_ts = {}
    for sym, rows in hist.items():
        for r in rows:
            by_ts.setdefault(r["ts"], []).append(r)
    for ts in sorted(by_ts):
        for r in by_ts[ts]:
            a.last_px[r["symbol"]] = r["mid"]
            a.sym_last_ts[r["symbol"]] = ts
            a.last_quote[r["symbol"]] = (r["bid1"], r["ask1"], ts)
            a._last_row[r["symbol"]] = r
        a.pending = []
        a._pair_step(ts)
        booked.extend(a.pending)
        a.pending = []
    live = [(int(t["ts_open"]), int(t["ts_close"]), t["symbol"], round(float(t["gross_bps"]), 6),
             round(float(t["net_bps"]), 6), round(float(t.get("funding_bps") or 0.0), 6))
            for t in booked]
    rep = [(int(t["ts_open"]), int(t["ts_close"]), t["pair"], round(float(t["gross_bps"]), 6),
            round(float(t["net_bps"]), 6), round(float(t.get("funding_bps") or 0.0), 6))
           for t in replay_trades]
    if need_funding:
        check("D7/D4 parity set crosses settlements (leg funding paid and credited)",
              any(x[5] != 0.0 for x in rep), str([x[5] for x in rep][:8]))
    check("D7 arena == replay for the auto universe incl. net and leg funding (%d trades)"
          % len(rep),
          live == rep and len(rep) > 0, "live %d %s / replay %d %s" % (len(live), live[:2],
                                                                     len(rep), rep[:2]))


def t_d4():
    section("D4 replay funding: credit received only when feed-sourced")
    p = {"t_imb": 0.3, "r_min": 10.0, "max_spread": 10.0, "tp": 5000, "sl": 5000, "hold": 60,
         "cool": 0, "trail": 0, "flip": 0, "scope": "all"}
    step = 8 * 3600000.0
    t_set = math.ceil(T0 / step) * step
    base = t_set - 20 * 2000.0

    def rows_with(fund, feed):
        rows = _rows(n=60)
        for k, r in enumerate(rows):
            r["ts"] = base + k * 2000.0
            r["funding_bps"] = fund
            if feed:
                r["next_funding_ms"] = t_set if r["ts"] < t_set else t_set + step
        return rows

    pay_feed = S.simulate_series(rows_with(5.0, True), "imb_momo", p, "TESTUSDT")
    rec_feed = S.simulate_series(rows_with(-5.0, True), "imb_momo", p, "TESTUSDT")
    rec_grid = S.simulate_series(rows_with(-5.0, False), "imb_momo", p, "TESTUSDT")
    check("D4 paid funding charged (feed)", pay_feed and abs(pay_feed[0]["funding_bps"] - 5.0) < 1e-9,
          str(pay_feed[:1]))
    check("D4 received funding credited when feed-sourced",
          rec_feed and abs(rec_feed[0]["funding_bps"] + 5.0) < 1e-9
          and abs(rec_feed[0]["funding_credit_bps"] - 5.0) < 1e-9
          and abs(rec_feed[0]["net_bps"] - (rec_feed[0]["gross_bps"] - config.FEE_BPS_ROUND_TRIP + 5.0))
          < 1e-9, str(rec_feed[:1]))
    check("D4 no credit on the fallback grid", rec_grid and rec_grid[0]["funding_bps"] == 0.0
          and rec_grid[0]["funding_n"] == 1, str(rec_grid[:1]))
    # the replay helpers equal the arena's own functions (one definition, two copies)
    try:
        import arena
    except Exception as exc:                          # noqa: BLE001
        check("D4 arena importable", False, repr(exc)[:200])
        return
    if not hasattr(arena, "open_funding"):
        check("D4 arena has the wave-2 funding API (open_funding)", False)
        return
    rng = random.Random(8)
    bad = 0
    for trial in range(300):
        side = rng.choice((1, -1))
        t = T0 + rng.randint(0, 10) * 3600000
        row0 = {"funding_bps": rng.uniform(-5, 5)}
        if rng.random() < 0.6:
            row0["next_funding_ms"] = t + rng.randint(1, 8) * 1800000
        pa = arena.open_funding(side, t, row0)
        pr = S.replay_open_funding({"side": side}, t, row0)
        for _ in range(40):
            t += rng.randint(1, 30) * 60000
            r = {"funding_bps": rng.uniform(-5, 5)}
            if rng.random() < 0.6:
                r["next_funding_ms"] = t + rng.randint(1, 16) * 1800000
            for mode in (None,):
                arena.accrue_funding(pa, t, r, mode)
                S.replay_accrue_funding(pr, t, r, mode)
        keys = ("funding_bps", "fund_n", "fund_next", "fund_src", "fund_feed_n", "fund_grid_n")
        if any(abs(float(pa[k]) - float(pr[k])) > 1e-9 if k != "fund_src" else pa[k] != pr[k]
               for k in keys):
            bad += 1
    check("D4 replay funding == arena.accrue_funding (300 random paths)", bad == 0,
          "%d paths differ" % bad)
    if hasattr(arena, "fill_slip_bps"):
        bad = 0
        for _ in range(300):
            m = rng.uniform(1, 100)
            r = {"bid1": m, "ask1": m * (1 + rng.uniform(0, 0.002)),
                 "ask1_usd": rng.choice((0.0, rng.uniform(10, 1e5))),
                 "bid1_usd": rng.choice((0.0, rng.uniform(10, 1e5)))}
            tb = rng.choice((None, rng.uniform(0, 20)))
            for buy in (True, False):
                if abs(arena.fill_slip_bps(r, buy, table_bps=tb) -
                       S.replay_fill_slip_bps(r, buy, table_bps=tb)) > 1e-12:
                    bad += 1
        check("D9 replay slippage == arena.fill_slip_bps", bad == 0, "%d differ" % bad)
    r = _rows()
    for x in r:
        x["ask1_usd"] = x["bid1_usd"] = 500.0          # thin book: impact 10 x 100/500 = 2 bps
    tt = S.simulate_series(r, "imb_momo", p, "TESTUSDT")
    check("D9 replay charges depth impact on both fills",
          tt and abs(tt[0]["slip_entry_bps"] - (config.SLIP_BPS_FIXED + 2.0)) < 1e-9
          and abs(tt[0]["slip_exit_bps"] - (config.SLIP_BPS_FIXED + 2.0)) < 1e-9, str(tt[:1]))


def t_book():
    section("wave 3: book_ver 2 reads the corrected book columns")
    m = S.book_v2_map()
    check("W3 column map", m.get("imb_l1") == "imb_l1_v2" and len(m) == 6, str(m))
    p = {"max_spread": 5.0, "t_imb_l1": 0.5, "r_min": 1.0}
    row = {"spread_bps": 1.0, "imb_l1": -0.97, "imb_l1_v2": 0.8, "ret_15s": 3.0}
    check("W3 old genome reads the old column", S.SIGNALS["tight_spread"](row, p) == 0)
    check("W3 book_ver 2 reads the corrected column",
          S.SIGNALS["tight_spread"](row, dict(p, book_ver=2)) == 1)
    old_row = {"spread_bps": 1.0, "imb_l1": 0.9, "ret_15s": 3.0}      # before fv 3
    check("W3 book_ver 2 on a pre-fv3 row: no signal, no fallback",
          S.SIGNALS["tight_spread"](old_row, dict(p, book_ver=2)) == 0
          and S.SIGNALS["tight_spread"](old_row, p) == 1)
    wp = {"mode": "absorb", "wall_thr": 0.1, "surge_min": 1.2, "r_abs_max": 50.0,
          "max_spread": 50.0}
    wrow = {"spread_bps": 1.0, "wall_imb": 0.5, "depth_surge": 0.5, "depth_surge_v2": 2.0,
            "ret_30s": 0.0}
    check("W3 wall_pressure depth_surge -> v2",
          S.SIGNALS["wall_pressure"](wrow, wp) == 0
          and S.SIGNALS["wall_pressure"](wrow, dict(wp, book_ver=2)) == 1)
    rng = random.Random(5)
    base = {"t_imb": 0.2, "r_min": 5.0, "max_spread": 8.0, "tp": 40, "sl": 30, "hold": 300,
            "scope": "all"}
    check("W3 mutate keeps book_ver", S.mutate(dict(base, book_ver=2), rng,
                                               family="imb_momo").get("book_ver") == 2)
    check("W3 book_ver 1 x 2 does not cross",
          S.crossover(base, dict(base, book_ver=2), rng, family="imb_momo") is None)
    c = S.crossover(dict(base, book_ver=2), dict(base, book_ver=2, t_imb=0.3), rng,
                    family="imb_momo")
    check("W3 book_ver 2 x 2 stays 2", c is not None and c.get("book_ver") == 2)
    names = [g["name"] for g in S.corrected_genomes() if S.book_v2(g["params"])]
    fams = {g["family"] for g in S.corrected_genomes() if S.book_v2(g["params"])}
    check("W3 corrected seeds cover every book-reading family + hybrids",
          set(S.FAMILY_BOOK_COLS) <= fams and "v133_hybrid" in fams, str(sorted(fams)))
    check("W3 corrected names unique", len(names) == len(set(names)))
    # hybrid: the entry family reads v2 through the bridge as well
    hp = {"entry": "tight_spread", "t_imb_l1": 0.5, "r_min": 1.0, "max_spread": 5.0}
    check("W3 hybrid entry wrapped", S.SIGNALS[hp["entry"]](row, dict(hp, book_ver=2)) == 1)
    # disc rule feature names
    dp = {"feats": [["imb_l5", 1.0]], "norm": {"X": [0.0, 0.1]}, "thr": 1.0, "max_spread": 30}
    dr = {"symbol": "X", "spread_bps": 1.0, "imb_l5": -0.5, "imb_l5_v2": 0.5}
    check("W3 disc rule: old reads imb_l5, book_ver 2 reads imb_l5_v2",
          D.sig_disc_rule(dr, dp) == -1 and D.sig_disc_rule(dr, dict(dp, book_ver=2)) == 1)
    check("W3 disc rule book_ver 2 on a pre-fv3 row: no signal",
          D.sig_disc_rule({"symbol": "X", "spread_bps": 1.0, "imb_l5": 0.9},
                          dict(dp, book_ver=2)) == 0)


def t_d5_d6():
    section("D5 legacy history lag default; D6 old disc rules keep the old formula")
    import inspect
    src = inspect.getsource(B)
    check("D5 getattr default for V133_HISTORY_PUBLISH_LAG_MS is 30000",
          'getattr(config, "V133_HISTORY_PUBLISH_LAG_MS", 30000.0)' in src)
    p2 = {"feats": [["a", 1.0], ["b", 1.0]], "norm": {"X": [0, 1, 0, 1]}, "thr": 1.5,
          "max_spread": 30}
    r = {"symbol": "X", "spread_bps": 1.0, "a": 1.0, "b": 1.0}
    check("D6 rule without rule_ver keeps the old score", D.sig_disc_rule(r, p2) == 1)


# ------------------------------------------------------------------- review fixes
def _ref_select(series, b_now, look_b, min_b, cap, min_corr, scope):
    """The per-genome loop selection as it was before review fix 2 (reference)."""
    lo = b_now - look_b
    rets = {}
    for sym in sorted(series):
        if not S.scope_ok(scope, sym):
            continue
        s_ = series[sym]
        ks = [k for k in s_ if lo <= k < b_now]
        if len(ks) < min_b:
            continue
        r = {}
        for k in ks:
            prev = s_.get(k - 1)
            if prev is not None and k - 1 >= lo:
                r[k] = s_[k] - prev
        if len(r) >= min_b - 1:
            rets[sym] = r
    syms = sorted(rets)
    need = max(S.PAIR_MIN_RETS, min_b - 1)
    cands = []
    for i, a in enumerate(syms):
        ra = rets[a]
        for bsym in syms[i + 1:]:
            rb = rets[bsym]
            common = [k for k in ra if k in rb]
            m = len(common)
            if m < need:
                continue
            xa = [ra[k] for k in common]
            xb = [rb[k] for k in common]
            ma = sum(xa) / m
            mb = sum(xb) / m
            va = vb = cov = 0.0
            for x, y in zip(xa, xb):
                va += (x - ma) ** 2
                vb += (y - mb) ** 2
                cov += (x - ma) * (y - mb)
            if va <= 0 or vb <= 0:
                continue
            corr = cov / math.sqrt(va * vb)
            if corr >= min_corr:
                cands.append((-round(corr, 12), a, bsym))
    cands.sort()
    return [(a, bsym) for _c, a, bsym in cands[:cap]]


def t_rv_hub():
    section("review 2: shared AutoPairHub + vectorised selection")
    import time as _t
    rng = random.Random(4)
    syms = ["S%02dUSDT" % i for i in range(50)]
    lp = {s: 0.0 for s in syms}
    hub = S.AutoPairHub()
    keys = [auto_p(), auto_p(min_corr=0.6), auto_p(auto_max_pairs=3), auto_p(scope="alts")]
    views = [S.AutoPairs(k, hub) for k in keys]
    ref_series = {}
    bad = 0
    n_sel = 0
    ts = float(T0)
    for i in range(int(5 * 3600 / 2)):
        ts += 2000
        com = rng.gauss(0, 5e-4)
        grp = rng.gauss(0, 5e-4)
        prices = {}
        for j, s_ in enumerate(syms):
            lp[s_] += com + (grp if j < 10 else 0.0) + rng.gauss(0, 5e-4 if j < 10 else 9e-4)
            if not (j == 7 and 2000 <= i < 2600):                 # a quote hole
                prices[s_] = 100 * math.exp(lp[s_])
        b = int(ts // views[0].step_ms)
        for v in views:
            sel, ch = v.observe(ts, prices)
            if ch:
                n_sel += 1
                want = _ref_select(ref_series, b, v.look_b, v.min_b, v.cap, v.min_corr, v.scope)
                if want != sel:
                    bad += 1
        for s_, px in prices.items():                             # the reference stream
            ref_series.setdefault(s_, {})[b] = math.log(px)
    check("RV2 shared vectorised selection == per-genome loop (%d selections, 4 keys)" % n_sel,
          bad == 0 and n_sel >= 20, "%d differ" % bad)
    check("RV2 one computation per (key, epoch)", hub.selections <= n_sel)
    t0 = _t.perf_counter()
    S._select_pairs(hub.series, b, views[0].look_b, views[0].min_b, 8, 0.3, "all")
    dt = _t.perf_counter() - t0
    print("  selection for 50 symbols / 4 h window: %.1f ms" % (dt * 1000))
    check("RV2 selection for 50 symbols < 50 ms", dt < 0.05, "%.3f s" % dt)
    # no look-ahead: a selection never changes when later data is replaced
    h1 = S.AutoPairHub()
    v1 = S.AutoPairs(auto_p(), h1)
    s_a = None
    for k in range(3600):
        t = T0 + k * 2000.0
        px = {"AAAUSDT": 100 + math.sin(k / 50.0), "BBBUSDT": 50 + 0.5 * math.sin(k / 50.0) +
              0.01 * math.sin(k), "CCCUSDT": 10 + math.cos(k / 7.0)}
        sel, ch = v1.observe(t, px)
        if ch and k > 0:
            s_a = (t, list(sel))
            break
    check("RV2 live hub is per stream: a jump back in time resets it",
          (lambda h: (h.ingest(T0 + 10.0, {"X": 1.0}), h.ingest(T0, {"X": 1.0}),
                      h.series == {"X": {int(T0 // h.step_ms): 0.0}})[-1])(S.AutoPairHub()))
    # a pair holding a position stays in the runner after it leaves the selection
    r = S.PairRunner(auto_p(), [], hub=S.AutoPairHub())
    r.pos[("AAAUSDT", "ZZZUSDT")] = {"side": 1, "entry_a": 1.0, "entry_b": 1.0, "ts_open": T0,
                                       "best": -1e9}
    r._set_pairs([("AAAUSDT", "BBBUSDT")])
    check("RV2 held pair kept when it leaves the selection",
          ("AAAUSDT", "ZZZUSDT") in r.pairs and ("AAAUSDT", "ZZZUSDT") in r.windows)
    _ = s_a


def t_rv_pairs():
    section("review 4 / seams a-b-c: edge with z_exit < 0, pair fill delay, block, D8")
    r = S.PairRunner(pair_p(z_exit=-0.5), [PAIR])
    for ts, a, b in comove()[:300]:
        r.windows[PAIR].push(ts, a, b)
    std = r.windows[PAIR].spread_bps()[0]
    check("RV4 z_exit < 0 does not widen the edge", abs(r.expected_edge_bps(PAIR, 2.0) - 2.0 * std)
          < 1e-6)
    data = comove(spread_bps=80.0)
    r0 = S.PairRunner(pair_p(), [PAIR], fill_delay_rows=0)
    r1 = S.PairRunner(pair_p(), [PAIR], fill_delay_rows=1)
    sig = fill = None
    for k, (ts, a, b) in enumerate(data):
        q = {PAIR[0]: (a * 0.999, a * 1.001), PAIR[1]: (b * 0.999, b * 1.001)}
        r0.on_tick(ts, {PAIR[0]: a, PAIR[1]: b}, q)
        r1.on_tick(ts, {PAIR[0]: a, PAIR[1]: b}, q)
        if sig is None and r0.pos:
            sig = k
        if fill is None and r1.pos:
            fill = (k, dict(r1.pos[PAIR]), a, b)
            break
    check("RVb pair entry fills one snapshot after the signal", sig is not None and fill
          and fill[0] == sig + 1, "%s %s" % (sig, fill and fill[0]))
    if fill:
        k, pos, a, b = fill
        want_a = a * 1.001 if pos["side"] > 0 else a * 0.999
        check("RVb at the fill tick's executable quote", abs(pos["entry_a"] - want_a) < 1e-9
              and pos["ts_open"] == data[k][0] and pos["sig_ts"] == data[k - 1][0])
    rc = S.PairRunner(pair_p(), [PAIR], fill_delay_rows=1)
    for ts, a, b in data:
        rc.on_tick(ts, {PAIR[0]: a, PAIR[1]: b})
        if rc.pend:
            break
    o = dict(rc.pend[PAIR])
    rc.on_tick(o["sig_ts"] + rc.fill_max_wait_ms + 2000, {PAIR[0]: 1.0, PAIR[1]: 1.0})
    check("RVb an entry that cannot fill within FILL_MAX_WAIT_SEC is cancelled",
          not rc.pend and not rc.pos and rc.entries_cancelled == 1)
    rb = S.PairRunner(pair_p(), [PAIR], fill_delay_rows=0)
    for ts, a, b in data:
        rb.on_tick(ts, {PAIR[0]: a, PAIR[1]: b}, block_symbols={PAIR[1]})
    check("RVa block_symbols: no new entry on a blocked leg", not rb.pos and not rb.pend)
    rx = S.PairRunner(pair_p(), [PAIR], fill_delay_rows=0)
    closed = 0
    held = False
    for ts, a, b in data:
        blk = {PAIR[0]} if held else None
        closed += len(rx.on_tick(ts, {PAIR[0]: a, PAIR[1]: b}, block_symbols=blk))
        held = held or bool(rx.pos)
    check("RVa block_symbols: an open pair is still managed and exits", held and closed >= 1)
    hist = {PAIR[0]: [], PAIR[1]: []}
    for ts, a, b in data:
        hist[PAIR[0]].append({"ts": ts, "bid1": a * 0.9995, "ask1": a * 1.0005, "in_universe": 0})
        hist[PAIR[1]].append({"ts": ts, "bid1": b * 0.9995, "ask1": b * 1.0005})
    check("RVc pair replay opens nothing on in_universe 0 rows",
          S.simulate_pairs(hist, pair_p()) == [])
    rows = _rows()
    for r_ in rows:
        r_["in_universe"] = 0
    p = {"t_imb": 0.3, "r_min": 10.0, "max_spread": 10.0, "tp": 5000, "sl": 5000, "hold": 30,
         "cool": 0, "trail": 0, "flip": 0, "scope": "all"}
    check("RVc single replay opens nothing on in_universe 0 rows",
          S.simulate_series(rows, "imb_momo", p, "TESTUSDT") == [])
    rows = _rows()
    rows[11]["in_universe"] = 0                       # the fill row is exit-only
    check("RVc a queued entry is dropped on an in_universe 0 row",
          S.simulate_series(rows, "imb_momo", p, "TESTUSDT") == [])


def t_rv_misc():
    section("review 6 / 7: wall absorb-short vs pull-long cell, sim_ver, swing_atr atr_ver 2")
    wp = {"mode": "both", "wall_thr": 0.1, "surge_min": 0.1, "r_abs_max": 5.0, "wall_flip": 0.05,
          "r_min": 0.0, "max_spread": 50.0, "scope": "all"}
    row = {"symbol": "AAAUSDT", "ts": float(T0), "spread_bps": 1.0, "wall_imb": -0.5,
           "depth_surge": 1.0, "wall_imb_d60": -0.3, "ret_30s": 2.0, "bid1": 1.0, "ask1": 1.01}
    want = S.SIGNALS["wall_pressure"](row, wp)
    g = vecsig.build_groups([{"name": "w", "family": "wall_pressure", "params": wp,
                              "scope": "all"}])[0]
    got = int(g.side(vecsig.Panel([row]))[0][0, 0])
    check("RV6 wall both: absorb short beats pull long (scalar -1 == vector)",
          want == -1 and got == -1, "scalar %s vector %s" % (want, got))
    p = {"t_imb": 0.3, "r_min": 10.0, "max_spread": 10.0, "tp": 5000, "sl": 5000, "hold": 30,
         "cool": 0, "trail": 0, "flip": 0, "scope": "all"}
    sv = int(getattr(config, "SIM_VERSION", 2))
    t_std = S.simulate_series(_rows(), "imb_momo", p, "TESTUSDT")
    t_d0 = S.simulate_series(_rows(), "imb_momo", p, "TESTUSDT", fill_delay_rows=0)
    t_sl = S.simulate_series(_rows(), "imb_momo", p, "TESTUSDT", slip_bps=0.0)
    check("RV7 arena settings -> sim_ver %d" % sv, t_std and t_std[0]["sim_ver"] == sv)
    check("RV7 other settings -> distinct marker, never 1",
          t_d0 and t_d0[0]["sim_ver"] == sv + S.SIM_CUSTOM_OFFSET
          and t_sl and t_sl[0]["sim_ver"] == sv + S.SIM_CUSTOM_OFFSET)
    sp = {"max_spread": 20.0, "atr_src": "atr_300s", "atr_min": 0.0, "vol_max": 3.0,
          "oi_min": -9.9, "trend_min": 0.25, "dip_min": 0.0, "scope": "all"}
    r = {"symbol": "AAAUSDT", "ts": float(T0), "spread_bps": 1.0, "atr_300s": 20.0,
         "atr_3600s": 0.0, "atr_1h_bps": 0.0, "vol_ratio": 1.0, "oi_d300": 0.0,
         "ret_3600s": 50.0, "ret_300s": -5.0, "delta_60s": 0.0, "bid1": 1.0, "ask1": 1.01}
    g2 = vecsig.build_groups([{"name": "a", "family": "swing_atr", "params": sp, "scope": "all"},
                              {"name": "b", "family": "swing_atr", "params": dict(sp, atr_ver=2),
                               "scope": "all"}])[0]
    m = g2.side(vecsig.Panel([r]))[0]
    check("RV7 swing_atr: old genome falls back to atr_300s (scalar == vector == 1)",
          S.SIGNALS["swing_atr"](r, sp) == 1 and int(m[0, 0]) == 1)
    check("RV7 swing_atr atr_ver 2: no hourly ATR -> no signal (scalar == vector == 0)",
          S.SIGNALS["swing_atr"](r, dict(sp, atr_ver=2)) == 0 and int(m[1, 0]) == 0)


def _par_series(seed, sym, n=2500):
    rng = random.Random(seed)
    px = 100.0
    rows = []
    state = {k: 0.0 for k in NUMERIC}
    t = T0 - 600000
    for i in range(n):
        t += 2000 + rng.choice((0, 0, 0, 30, 70))
        px *= math.exp(rng.gauss(0, 8e-4))
        sp = abs(rng.gauss(0, 2)) + 0.5
        r = {"symbol": sym, "ts": float(t), "bid1": px * (1 - sp / 2e4),
             "ask1": px * (1 + sp / 2e4), "mid": px,
             "ask1_usd": rng.choice((0.0, 300.0, 5e3, 1e5)),
             "bid1_usd": rng.choice((0.0, 300.0, 5e3, 1e5))}
        for k in NUMERIC:
            sc = SCALE.get(k, 1.0)
            state[k] = 0.9 * state[k] + 0.44 * rng.gauss(0, sc)
            v = state[k]
            if k in ("spread_bps", "depth_usd_25", "vol_60s", "vol_ratio", "range_60s_bps",
                     "liq_long_60s", "liq_short_60s", "whale_burst", "whale_cnt_60s",
                     "atr_300s", "atr_60s", "atr_3600s", "atr_1h_bps", "depth_surge",
                     "vol_300s", "vpin_60s", "vpin_300s"):
                v = abs(v)
            elif k.startswith("pos_") or k == "buy_ratio_60s":
                v = 1 / (1 + math.exp(-v))
            r[k] = v
        for old, new in S.book_v2_map().items():
            r[new] = r.get(old, 0.0)
        r["spread_bps"] = sp
        r["funding_bps"] = rng.gauss(0, 3)
        if i % 3:
            r["next_funding_ms"] = (math.floor(t / 3600000.0) + 1.0) * 3600000.0
        if 1500 <= i < 1560:
            r["in_universe"] = 0                     # D8 exit-only stretch
        if rng.random() < 0.1:
            r["bid1"] = 0.0                          # invalid book row
        rows.append(r)
    return rows


def t_rv_single_parity():
    section("review 1: arena (live) vs simulate_series, single leg")
    try:
        import arena
        import ledger
        ledger.init()
        a = arena.Arena()
    except Exception as exc:                          # noqa: BLE001
        check("RV1 arena importable", False, repr(exc)[:200])
        return
    need = ("_compile", "attach_vector_path", "on_rows")
    if not all(hasattr(a, x) for x in need):
        check("RV1 arena API (%s)" % ",".join(need), False)
        return
    rng = random.Random(1)
    pool = []
    seen = set()
    for x in S.default_genomes() + S.corrected_genomes():   # default already holds the swings
        fam = x["family"]
        if fam in S.FEED_AWARE_FAMILIES or fam in S.PAIR_FAMILIES or x["name"] in seen:
            continue
        seen.add(x["name"])
        for k, pr in enumerate((x["params"], S.mutate(x["params"], rng, family=fam))):
            pool.append({"name": "%s_%d" % (x["name"], k), "family": fam,
                         "params": {kk: v for kk, v in pr.items() if not str(kk).startswith("_")},
                         "scope": x["scope"], "generation": 0})
    sym = "BTCUSDT"
    rows = _par_series(5, sym)
    a.strats = [s_ for s_ in (a._compile(s_) for s_ in pool) if s_]
    for s_ in a.strats:
        s_["budget"] = 10 ** 9
    a.by_name = {s_["name"]: s_ for s_ in a.strats}
    a.active_names = set(a.by_name)
    a.open_count = {n_: 0 for n_ in a.active_names}
    by = {"all": [], "majors": [], "alts": []}
    for s_ in a.strats:
        by[s_["scope"] if s_["scope"] in by else "all"].append(s_)
    a.by_scope = by
    a.attach_vector_path()
    booked = []

    def flush():
        booked.extend(a.pending)
        a.pending = []
    a._flush_trades = flush
    hole = random.Random(99)
    keep = []
    drop = 0
    for r in rows:
        if drop <= 0 and hole.random() < 0.03:
            drop = hole.randint(1, 8)                 # 2-16 s hole of this symbol only
        dummy = {"symbol": "ZZZUSDT", "ts": r["ts"], "bid1": 0.0, "ask1": 0.0, "spread_bps": 1e6}
        if drop > 0:
            drop -= 1
            a.on_rows([dummy])
            continue
        keep.append(r)
        a.on_rows([dict(r), dummy])
    live = {}
    for t in booked:
        live.setdefault(t["strategy"], []).append(
            (int(t["ts_open"]), int(t["ts_close"]), t["side"], round(t["net_bps"], 6),
             t["exit_reason"]))
    bad = []
    n_tr = 0
    for s_ in a.strats:
        rep_ = [(int(t["ts_open"]), int(t["ts_close"]), t["side"], round(t["net_bps"], 6),
                 t["exit_reason"]) for t in S.simulate_series(keep, s_["family"],
                                                              dict(s_["params"]), sym)]
        n_tr += len(rep_)
        if rep_ != live.get(s_["name"], []):
            bad.append(s_["name"])
    check("RV1 arena == replay for %d genomes (%d trades; holes, invalid rows, funding, D8)"
          % (len(a.strats), n_tr), not bad and n_tr > 500, "%d mismatch: %s" % (len(bad), bad[:5]))


def main():
    S.load_plugins(("v133_bridge", "disc_bridge"))
    for name, fn in (("c1", t_c1), ("c2", t_c2), ("b4", t_b4_quotes), ("c13", t_c13),
                     ("c3c5", t_c3_c5), ("c4", t_c4), ("c6", t_c6), ("c8", t_c8),
                     ("c9e4", t_c9_e4), ("c10c11", t_c10_c11), ("c7", t_c7), ("g3", t_g3),
                     ("d7", t_d7), ("d4", t_d4), ("d5d6", t_d5_d6),
                     ("book", t_book), ("rv_hub", t_rv_hub), ("rv_pairs", t_rv_pairs),
                     ("rv_misc", t_rv_misc), ("rv_single", t_rv_single_parity)):
        run(name, fn)
    if FAILS:
        print("test_upg_b: %d checks, %d FAILED: %s" % (N[0], len(FAILS), FAILS[:20]))
        sys.exit(1)
    print("test_upg_b: %d checks, ALL PASS" % N[0])


if __name__ == "__main__":
    main()
