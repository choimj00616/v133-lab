#!/usr/bin/env python3
"""축 3 검증: 벡터 틱 경로 == 기존 스칼라 틱 경로 (아레나 통합 동등성).

두 개의 Arena 를 같은 전략 세트·같은 피드로 돌린다.
  * A(스칼라): groups=[] → 예전 on_rows 루프 그대로
  * B(벡터):  groups=vecsig.build_groups(...) → 새 경로
매 틱마다 열린 포지션(symbol, strategy, side, entry_px, tp/sl)과 청산 거래
(strategy, symbol, ts_close, exit_reason, net_bps)를 대조한다. 쿨다운,
전략당 동시 포지션 상한, 24 h 예산, flip/트레일/시간 청산, 다이나믹 ATR
손익절, 피드 신호까지 같은 상태 기계를 지나야 통과한다.

실행 (서버 venv):
    /opt/v133_evo/venv/bin/python /opt/v133_evo/src/test_arena_vec_equiv.py
"""
import glob
import json
import os
import random
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("EVO_BASE", "/opt/v133_evo")

import config  # noqa: E402

FILES = int(os.environ.get("EQUIV_FILES", "4"))
MAX_STRATS = int(os.environ.get("EQUIV_STRATS", "160"))
FAILS = []


def batch_rows(nfiles):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(config.TICKS, "2026-11-15", "*.parquet")))[-nfiles:]
    rows, cur_ts = [], None
    for f in files:
        for r in pq.read_table(f).to_pylist():
            ts = r.get("ts")
            if cur_ts is not None and ts != cur_ts:
                yield rows
                rows = []
            cur_ts = ts
            if r.get("bid1") and r.get("ask1"):
                rows.append(r)
    if rows:
        yield rows


def fake_feed(ts, symbols, seed):
    rnd = random.Random(seed)
    srcs = list(config.V133_SOURCES)
    sigs = {}
    for sym in symbols:
        votes = {s: round(rnd.choice([-0.8, -0.4, 0.3, 0.7]), 3)
                 for s in srcs if rnd.random() < 0.6}
        ages = {s: round(rnd.uniform(0, 300), 1) for s in votes}
        sigs[sym] = {"side": rnd.choice([1, -1]), "ttl_sec": 300,
                     "conf": round(rnd.uniform(0.2, 1.0), 3),
                     "votes": votes, "ages": ages, "ts": ts - rnd.choice([0, 2000, 60000])}
    return {"ts": ts, "signals": sigs}


def setup(a, strats, vec=True):
    import strategies
    import vecsig
    buckets = {"all": [], "majors": [], "alts": []}
    pairs = []
    for st in strats:
        if st["family"] in strategies.PAIR_FAMILIES:
            pairs.append(st)
        else:
            buckets[st["scope"] if st["scope"] in buckets else "all"].append(st)
    a.strats = strats
    a.by_scope = buckets
    a.pair_strats = pairs
    a.by_name = {s["name"]: s for s in strats}
    a.active_names = set(a.by_name)
    a.open_count = {n: 0 for n in a.active_names}
    a.idx_of = {s["name"]: i for i, s in enumerate(strats)}
    a._pair_runners(pairs)
    a.scalar_by_scope = {"all": [], "majors": [], "alts": []}
    if vec:
        a.groups = vecsig.build_groups(strats)
        vecn = set()
        for g in a.groups:
            vecn.update(g.names)
        for st in strats:
            if st["name"] in vecn or st["family"] in strategies.PAIR_FAMILIES:
                continue
            sc = st["scope"] if st["scope"] in a.scalar_by_scope else "all"
            a.scalar_by_scope[sc].append(st)
    else:
        a.groups = []


def state_of(a):
    pos = {}
    for sym, d in a.pos.items():
        for nm, p in d.items():
            pos[(sym, nm)] = (int(p["side"]), round(float(p["entry_px"]), 9),
                              round(float(p.get("tp") or 0.0), 6),
                              round(float(p.get("sl") or 0.0), 6))
    return pos


def trades_of(a):
    return sorted((t["strategy"], t["symbol"], int(t["ts_close"]), t["exit_reason"],
                   round(float(t["net_bps"]), 6)) for t in a.pending)


def run():
    import arena
    import ledger
    import strategies
    import v133_bridge

    strategies.load_plugins()
    tmpdir = tempfile.mkdtemp(prefix="vecequiv_")
    tmpdb = os.path.join(tmpdir, "arena.sqlite")
    shutil.copy(config.DB_PATH, tmpdb)
    config.DB_PATH = tmpdb

    base = ledger.load_strategies(("active", "candidate"))
    rnd = random.Random(20261115)
    feed_fams = set(strategies.FEED_AWARE_FAMILIES) | {"v133_swing", "v133_swing_mtf",
                                                       "v133_hybrid"}
    picks = [s for s in base if s["family"] in feed_fams]
    pairs = [s for s in base if s["family"] in strategies.PAIR_FAMILIES]
    rest = [s for s in base if s["family"] not in feed_fams
            and s["family"] not in strategies.PAIR_FAMILIES]
    rnd.shuffle(picks)
    rnd.shuffle(rest)
    sel = picks[:40] + rest[:MAX_STRATS - 45] + pairs[:5]

    def compile_one(s):
        p = dict(s["params"])
        p.setdefault("scope", s["scope"])
        return {"name": s["name"], "family": s["family"],
                "fn": strategies.SIGNALS.get(s["family"]), "params": p,
                "scope": p.get("scope", s["scope"]),
                "tp": float(p.get("tp", 45)), "sl": float(p.get("sl", 40)),
                "hold_ms": float(p.get("hold", 300)) * 1000.0,
                "trail": int(p.get("trail", 0) or 0),
                "trail_give": float(p.get("trail_give", 20)),
                "flip": int(p.get("flip", 0) or 0),
                "cool_ms": float(p.get("cool", 30)) * 1000.0,
                "budget": int(p.get("max_trades_per_day", config.MAX_TRADES_PER_STRATEGY_DAY)),
                "generation": int(s.get("generation") or 0)}

    strats_a = [compile_one(s) for s in sel]
    strats_b = [compile_one(s) for s in sel]
    A, B = arena.Arena(), arena.Arena()
    setup(A, strats_a, vec=False)
    setup(B, strats_b, vec=True)
    print("strategies: %d (feed %d, pairs %d) | vector groups: %d"
          % (len(strats_a), len(picks[:40]), len(pairs[:5]), len(B.groups)))

    captured = {"a": [], "b": []}
    real_insert = ledger.insert_trades
    ledger.insert_trades = lambda rows: captured["_"].extend(rows) or len(rows)

    feed_state = {"ts": 0}

    def fake_load():
        v133_bridge._cache["checked"] = 1e18
        return v133_bridge._cache

    orig_load = v133_bridge._load
    v133_bridge._load = fake_load
    v133_bridge.REPLAY_ACTIVE = False

    n_ticks = 0
    cycle = -1
    doc = None
    t0 = time.time()
    try:
        for rows in batch_rows(FILES):
            if not rows:
                continue
            ts = rows[0]["ts"]
            # a feed cycle lasts 5 ticks here, so the vector path's per-cycle
            # cache is exercised the same way the live feed exercises it
            if n_ticks // 5 != cycle:
                cycle = n_ticks // 5
                doc = fake_feed(ts, [r["symbol"] for r in rows], seed=cycle)
                v133_bridge._cache["signals"] = doc["signals"]
                v133_bridge._cache["ts"] = doc["ts"]
                v133_bridge._cache["gen"] = cycle + 1
            captured["a"], captured["b"] = [], []
            captured["_"] = captured["a"]
            A.on_rows(rows)
            captured["_"] = captured["b"]
            B.on_rows(rows)
            n_ticks += 1
            ta, tb = trades_of_a(captured["a"]), trades_of(captured["b"])
            if len(ta) != len(tb) or ta != tb:
                FAILS.append("tick %d ts=%d trades differ: A=%s B=%s"
                             % (n_ticks, ts, ta[:4], tb[:4]))
            sa, sb = state_of(A), state_of(B)
            if sa != sb:
                only_a = {k: v for k, v in sa.items() if sb.get(k) != v}
                only_b = {k: v for k, v in sb.items() if sa.get(k) != v}
                FAILS.append("tick %d ts=%d positions differ: A-only %s | B-only %s"
                             % (n_ticks, ts, list(only_a.items())[:3],
                                list(only_b.items())[:3]))
            if FAILS and len(FAILS) > 6:
                break
    finally:
        ledger.insert_trades = real_insert
        v133_bridge._load = orig_load
        v133_bridge._cache["checked"] = 0.0

    print("ticks compared: %d in %.1fs | open positions A=%d B=%d | closed A=%d B=%d"
          % (n_ticks, time.time() - t0, sum(len(v) for v in A.pos.values()),
             sum(len(v) for v in B.pos.values()), A.trades_closed, B.trades_closed))
    print("exits A:", _reasons(A), "| B:", _reasons(B))
    if FAILS:
        print("\nEQUIVALENCE FAILED:")
        for f in FAILS[:8]:
            print("  -", f)
        return 1
    print("EQUIVALENCE OK: vector tick path is identical to the scalar tick path")
    return 0


def trades_of_a(x):
    return sorted((t["strategy"], t["symbol"], int(t["ts_close"]), t["exit_reason"],
                   round(float(t["net_bps"]), 6)) for t in x)


def _reasons(a):
    c = {}
    for t in a.pending:
        c[t["exit_reason"]] = c.get(t["exit_reason"], 0) + 1
    return c


def trades_of(a):
    return trades_of_a(a)


if __name__ == "__main__":
    sys.exit(run())
