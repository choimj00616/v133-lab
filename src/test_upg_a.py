#!/usr/bin/env python3
"""WP-A upgrade tests (2026-11-21): arena fill model, feed integrity, ledger.

    EVO_BASE=<empty tmp dir> python test_upg_a.py      (exit 0 = pass)

Synthetic data only: no network, no server data.  Each section fails on the
pre-upgrade code (HEAD 987fa95) and passes on the upgraded one.
"""
import asyncio
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import deque

BASE = os.environ.get("EVO_BASE") or tempfile.mkdtemp(prefix="evo_upg_a_")
os.environ["EVO_BASE"] = BASE
for d in ("state", "db", "data", "logs"):
    os.makedirs(os.path.join(BASE, d), exist_ok=True)
os.environ.setdefault("V133_SIGNAL_FEED", os.path.join(BASE, "state", "v133_signals.json"))
os.environ.setdefault("V133_SIGNAL_HISTORY", os.path.join(BASE, "state", "v133_signal_history.jsonl"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config      # noqa: E402
import features    # noqa: E402
import ledger      # noqa: E402

FAILS = []
N = [0]
T0 = 1794700800000          # 2026-11-15 00:00:00 UTC, an 8 h funding boundary
SLIP = config.SLIP_BPS_FIXED / 1e4


def check(name, cond, detail=""):
    N[0] += 1
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILS.append(name)


def section(name, fn):
    print("[%s]" % name)
    try:
        fn()
    except Exception as exc:                       # an old-code AttributeError is a FAIL
        import traceback
        traceback.print_exc()
        check(name + " ran", False, repr(exc)[:200])


def frow(sym, ts, bid, ask, **kw):
    r = {c: 0.0 for c in features.FEATURE_COLUMNS}
    r.update({"symbol": sym, "ts": float(ts), "bid1": bid, "ask1": ask,
              "mid": (bid + ask) / 2.0, "regime": "normal"})
    r.update(kw)
    return r


# ------------------------------------------------------------------ features
def t_liq_sign():
    st = features.SymbolState("AAAUSDT")
    st.on_liquidation({"T": T0, "s": "AAAUSDT", "S": "Buy", "v": "2", "p": "100"})
    st.on_liquidation({"T": T0, "s": "AAAUSDT", "S": "Sell", "v": "1", "p": "100"})
    long_usd, short_usd = st._liq_window(T0 + 1000, 60)
    check("E2 Buy liquidation counted as LONG liquidated", long_usd == 200.0 and short_usd == 100.0,
          (long_usd, short_usd))
    check("E2 schema version >= 2 (liq sides corrected)",
          getattr(features, "FEATURE_SCHEMA_VERSION", 0) >= 2)
    check("E2 no sign-flipped liq column (both are USD sums)",
          getattr(features, "LIQ_SIGNED_COLUMNS", None) == ())
    check("E2 fv/next_funding_ms are stored columns",
          "fv" in features.FEATURE_COLUMNS and "next_funding_ms" in features.FEATURE_COLUMNS)
    old = {"liq_long_60s": 5.0, "liq_short_60s": 9.0}
    features.fix_legacy_liq(old)
    new = {"liq_long_60s": 5.0, "liq_short_60s": 9.0, "fv": 2}
    features.fix_legacy_liq(new)
    check("E2 legacy rows swapped, fv>=2 rows untouched",
          old == {"liq_long_60s": 9.0, "liq_short_60s": 5.0}
          and new["liq_long_60s"] == 5.0, (old, new))


def _snap(st, u=10, now=T0):
    return st.on_orderbook({"b": [["100.0", "5"], ["99.9", "3"]],
                            "a": [["100.1", "4"], ["100.2", "2"]], "u": u},
                           "snapshot", now_ms=now)


def t_book_integrity():
    st = features.SymbolState("AAAUSDT")
    check("B2 snapshot applied", _snap(st) == "snapshot" and st.book_ready)
    check("B2 in-sequence delta ok",
          st.on_orderbook({"b": [["100.0", "6"]], "a": [], "u": 11}, "delta", now_ms=T0) == "ok")
    res = st.on_orderbook({"b": [["100.05", "1"]], "a": [], "u": 13}, "delta", now_ms=T0)
    check("B2 sequence gap invalidates the book",
          res == "gap" and not st.book_ready and st.resync_needed and 100.05 not in st.bids, res)
    _snap(st, u=20)
    res = st.on_orderbook({"b": [["100.3", "1"]], "a": [], "u": 21}, "delta", now_ms=T0)
    check("B2 crossed book invalidates", res == "crossed" and not st.book_ready, res)
    _snap(st, u=30)
    res = st.on_orderbook({"b": [], "a": [["100.1", "0"], ["100.2", "0"]], "u": 31}, "delta",
                          now_ms=T0)
    check("B2 emptied side -> no phantom ask", res == "empty" and st.ask1 == 0.0
          and not st.book_ready, (res, st.ask1))
    res = st.on_orderbook({"b": [["99.0", "1"]], "a": [["99.5", "1"]], "u": 1}, "delta", now_ms=T0)
    check("B2 u == 1 replaces the book", res == "snapshot" and st.bids == {99.0: 1.0}, res)
    st.reset_book()
    check("B2 reset on reconnect", not st.book_ready and not st.bids and st.bid1 == 0.0)


def t_book_fresh():
    import collector
    fresh = features.SymbolState("AAAUSDT")
    stale = features.SymbolState("BBBUSDT")
    now = T0 + 60000
    _snap(fresh, now=now - 1000)
    _snap(stale, now=now - int(config.BOOK_STALE_SEC * 1000) - 5000)
    check("B1 book_fresh", fresh.book_fresh(now) and not stale.book_fresh(now))
    saved = (collector.universe, dict(collector.state))
    try:
        collector.universe = ["AAAUSDT", "BBBUSDT"]
        collector.state.clear()
        collector.state.update({"AAAUSDT": fresh, "BBBUSDT": stale})
        rows = collector.snapshot_rows(now)
        check("B1 stale book is not published with a fresh ts",
              [r["symbol"] for r in rows] == ["AAAUSDT"], [r["symbol"] for r in rows])
        check("B1 published row carries the current fv",
              rows and rows[0].get("fv") == features.FEATURE_SCHEMA_VERSION)
        collector._resync_at.clear()
        check("B1 a valid but silent book is resubscribed (dead topic)",
              collector._needs_resync("BBBUSDT", now=now / 1000.0)
              and not collector._needs_resync("AAAUSDT", now=now / 1000.0))
        collector.reset_books()
        check("B2 reset_books clears every book",
              not fresh.book_ready and not stale.book_ready)
    finally:
        collector.universe = saved[0]
        collector.state.clear()
        collector.state.update(saved[1])


def t_roll_gap():
    st = features.SymbolState("AAAUSDT")
    _snap(st, now=T0)
    for i in range(40):
        st.build_row(T0 + i * 2000)
    st.build_row(T0 + 40 * 2000 + 120000)        # 2 min pause in this symbol's rows
    check("B1 rolling 2 s windows restart after a pause", len(st.px) == 1, len(st.px))


# ------------------------------------------------------------------ collector
def t_flush_per_day():
    import collector
    import pyarrow.parquet as pq
    ticks = os.path.join(BASE, "ticks_flush")
    shutil.rmtree(ticks, ignore_errors=True)
    saved = (config.TICKS, collector.buffers)
    try:
        config.TICKS = ticks
        midnight = T0 + 86400000
        collector.buffers = [frow("AAAUSDT", midnight - 2000, 1.0, 1.1),
                             frow("AAAUSDT", midnight + 2000, 1.0, 1.1)]
        collector.flush_buffer(force=True)
        days = sorted(os.listdir(ticks))
        check("B16 rows before midnight stay in their own day", days == ["2026-11-15", "2026-11-16"],
              days)
        n = sum(pq.read_table(os.path.join(ticks, d, f)).num_rows
                for d in days for f in os.listdir(os.path.join(ticks, d)))
        check("B16 no row lost", n == 2, n)
    finally:
        config.TICKS, collector.buffers = saved[0], []


def t_cadence():
    import collector
    check("B15 fixed-rate deadline (no drift)", collector.next_deadline(10.0, 10.3, 2.0) == 12.0)
    check("B15 far behind -> restart from now", collector.next_deadline(10.0, 20.0, 2.0) == 22.0)


def t_universe():
    import bybit
    import collector
    rows = [{"symbol": "S%02dUSDT" % i, "turnover24h": str(1e9 - i * 1e6), "lastPrice": "1"}
            for i in range(70)]
    cur = ["S%02dUSDT" % i for i in range(49)] + ["S54USDT"]
    saved_prefer = config.PREFER
    try:
        config.PREFER = []
        plain = bybit.rank_universe(rows, None)
        hyst = bybit.rank_universe(rows, None, current=cur)
        check("B13 hysteresis keeps rank-55 incumbent", "S54USDT" in hyst and "S54USDT" not in plain)
        check("B13 hysteresis never grows the universe", len(hyst) == config.MAX_SYMBOLS, len(hyst))
        far = bybit.rank_universe(rows, None, current=["S69USDT"] + cur[:49])
        check("B13 incumbent far outside the band is dropped", "S69USDT" not in far)
        inst = [{"symbol": "S00USDT", "status": "Settling"},
                {"symbol": "S01USDT", "status": "Trading", "launchTime": str(T0 - 86400000)},
                {"symbol": "S02USDT", "status": "Trading", "launchTime": str(T0 - 30 * 86400000)}]
        u = bybit.rank_universe(rows, inst, now_ms=T0)
        check("B14 non-trading and newly listed instruments skipped",
              "S00USDT" not in u and "S01USDT" not in u and "S02USDT" in u)
    finally:
        config.PREFER = saved_prefer

    async def empty(*_a, **_k):
        return []

    saved = (bybit.tickers, bybit.instruments, collector.universe, dict(collector.state))
    try:
        bybit.tickers = empty
        bybit.instruments = empty
        collector.universe = list(cur)
        collector.state.clear()
        for s in cur:
            collector.state[s] = features.SymbolState(s)
        asyncio.run(collector.refresh_universe(None))
        check("B13 empty ticker answer keeps the universe and its state",
              collector.universe == cur and len(collector.state) == len(cur),
              (len(collector.universe), len(collector.state)))
    finally:
        bybit.tickers, bybit.instruments, collector.universe = saved[:3]
        collector.state.clear()
        collector.state.update(saved[3])


def t_sub_reject():
    import collector
    w = collector.WsWorker("orderbook", lambda: [])
    w.subscribed = {"orderbook.50.AAAUSDT", "orderbook.50.BBBUSDT"}
    w.req_topics = {"sub-7": ["orderbook.50.AAAUSDT"]}
    w.handle({"op": "subscribe", "success": False, "ret_msg": "bad topic", "req_id": "sub-7"})
    check("B16 rejected topic leaves the subscribed set (retried later)",
          "orderbook.50.AAAUSDT" not in w.subscribed and "orderbook.50.BBBUSDT" in w.subscribed)
    check("B16 retry is paced", not w._retry_ok("orderbook.50.AAAUSDT")
          and w._retry_ok("orderbook.50.AAAUSDT", now=1e12))


# ------------------------------------------------------------------ bybit E17
class _Resp:
    def __init__(self, status, body=None):
        self.status = status
        self.body = body or {"retCode": 0, "result": {"ok": 1}}

    async def json(self):
        return self.body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _Sess:
    def __init__(self, resp):
        self.resp = resp
        self.calls = 0

    def get(self, *_a, **_k):
        self.calls += 1
        return self.resp


def t_bybit_retries():
    import bybit

    async def nosleep(_s):
        return None

    def run(resp):
        bybit._breaker.update({"until": 0.0, "why": ""})
        s = _Sess(resp)
        try:
            asyncio.run(bybit._get(s, "/x", sleep=nosleep))
            return s.calls, None
        except RuntimeError as exc:
            return s.calls, exc

    c, e = run(_Resp(400))
    check("E17 HTTP 400 not retried", c == 1 and e is not None, c)
    c, e = run(_Resp(200, {"retCode": 10001, "retMsg": "params error"}))
    check("E17 retCode 10001 (bad symbol) not retried", c == 1 and e is not None, c)
    c, e = run(_Resp(502))
    check("E17 5xx still retried 3x", c == 3 and e is not None, c)
    c, e = run(_Resp(403))
    check("E17 403 trips the breaker", c == 1 and bybit.breaker_open())
    s = _Sess(_Resp(200))
    try:
        asyncio.run(bybit._get(s, "/x", sleep=nosleep))
        blocked = False
    except RuntimeError:
        blocked = True
    check("E17 open breaker blocks further calls without a request", blocked and s.calls == 0)
    bybit._breaker.update({"until": 0.0, "why": ""})


# ------------------------------------------------------------------ ledger
def t_ledger():
    path = os.path.join(BASE, "db", "old_schema.sqlite")
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(path + suf):
            os.remove(path + suf)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY AUTOINCREMENT, ts_open INTEGER NOT NULL,"
                " ts_close INTEGER, strategy TEXT NOT NULL, symbol TEXT NOT NULL, side INTEGER NOT NULL,"
                " notional_usd REAL, entry_px REAL, exit_px REAL, gross_bps REAL, fee_bps REAL,"
                " slip_bps REAL, net_bps REAL, net_usd REAL, hold_sec REAL, exit_reason TEXT,"
                " generation INTEGER DEFAULT 0, features TEXT, meta_prob REAL, day TEXT)")
    con.execute("INSERT INTO trades(ts_open,strategy,symbol,side) VALUES(1,'old','X',1)")
    con.execute("CREATE TABLE champions (strategy TEXT PRIMARY KEY, since TEXT, expectancy_bps REAL,"
                " sharpe REAL, profit_factor REAL, trades INTEGER, days INTEGER, tstat REAL,"
                " updated_at TEXT)")
    con.execute("CREATE TABLE strategy_scores (strategy TEXT PRIMARY KEY, ts INTEGER, trades INTEGER,"
                " expectancy_bps REAL, win_rate REAL, sharpe REAL, profit_factor REAL,"
                " max_dd_bps REAL, tstat REAL, days INTEGER, status TEXT)")
    con.commit()
    con.close()
    saved = config.DB_PATH
    try:
        config.DB_PATH = path
        ledger._MIGRATED.discard(os.path.abspath(path))
        ledger.init()
        ledger.init()                                  # idempotent
        con = sqlite3.connect(path)
        cols = {r[1] for r in con.execute("PRAGMA table_info(trades)")}
        old_ver = con.execute("SELECT sim_ver FROM trades WHERE strategy='old'").fetchone()[0]
        uv = con.execute("PRAGMA user_version").fetchone()[0]
        con.close()
        check("I16 migration adds sim_ver + funding_bps (+ funding_src)",
              {"sim_ver", "funding_bps", "funding_src"} <= cols, cols)
        con = sqlite3.connect(path)
        sc = {r[1] for r in con.execute("PRAGMA table_info(strategy_scores)")}
        ch = {r[1] for r in con.execute("PRAGMA table_info(champions)")}
        con.close()
        check("WP-C strategy_scores.sim_ver, champions.span_days/t_cl migrated",
              "sim_ver" in sc and {"span_days", "t_cl"} <= ch, (sc, ch))
        check("I16 old rows read as sim_ver 1", old_ver == 1, old_ver)
        check("I16 schema user_version current", uv == ledger.LEDGER_SCHEMA_VERSION, uv)
        t = {"ts_open": 5, "ts_close": 6, "strategy": "new", "symbol": "X", "side": 1,
             "notional_usd": 100.0, "entry_px": 1.0, "exit_px": 1.0, "gross_bps": 0.0,
             "fee_bps": 11.0, "slip_bps": 2.0, "net_bps": -12.0, "net_usd": -0.12,
             "hold_sec": 1.0, "exit_reason": "time", "features": {}, "day": "2026-11-14",
             "sim_ver": 2, "funding_bps": 1.0}
        ledger.insert_trades([t])
        con = sqlite3.connect(path)
        got = con.execute("SELECT sim_ver, funding_bps FROM trades WHERE strategy='new'").fetchone()
        con.close()
        check("I16 sim_ver/funding_bps stored", tuple(got) == (2, 1.0), got)
        check("I16 WAL checkpoint callable", ledger.checkpoint() is not None)
    finally:
        config.DB_PATH = saved


# ------------------------------------------------------------------ arena
import arena  # noqa: E402


class Capture:
    def __init__(self):
        self.rows = []

    def __enter__(self):
        self.real = ledger.insert_trades
        ledger.insert_trades = lambda rows, timeout=None: self.rows.extend(rows) or len(rows)
        return self

    def __exit__(self, *a):
        ledger.insert_trades = self.real


def strat(name, fn, hold=4.0, tp=1e4, sl=1e4, flip=0):
    return {"name": name, "family": "unit_fam", "fn": fn, "params": {}, "scope": "all",
            "tp": tp, "sl": sl, "hold_ms": hold * 1000.0, "trail": 0, "trail_give": 20.0,
            "flip": flip, "cool_ms": 0.0, "budget": 250, "generation": 4}


def mk_arena(strats=(), pairs=()):
    a = arena.Arena()
    a.strats = list(strats) + list(pairs)
    a.by_scope = {"all": list(strats), "majors": [], "alts": []}
    a.by_name = {s["name"]: s for s in a.strats}
    a.active_names = set(a.by_name)
    a.open_count = {}
    a.groups = []
    a.pair_strats = list(pairs)
    a.pair_runners = {}
    return a


def t_delayed_fill_and_exit_slip():
    once = lambda r, p: 1 if r["ts"] == T0 else 0           # noqa: E731
    a = mk_arena([strat("s_long", once)])
    with Capture() as cap:
        a.on_rows([frow("AAAUSDT", T0, 99.99, 100.01, ret_5s=7.0)])
        check("B3 no fill on the signal snapshot", not a.pos.get("AAAUSDT"), a.pos)
        a.on_rows([frow("AAAUSDT", T0 + 2000, 100.99, 101.01)])
        pos = (a.pos.get("AAAUSDT") or {}).get("s_long")
        check("B3 fill on the next snapshot's ask (+slip)",
              pos is not None and abs(pos["entry_px"] - 101.01 * (1 + SLIP)) < 1e-9
              and pos["ts_open"] == T0 + 2000, pos and (pos["entry_px"], pos["ts_open"]))
        check("B3 entry features are the signal row's", pos and pos["features"]["ret_5s"] == 7.0)
        a.on_rows([frow("AAAUSDT", T0 + 4000, 101.0, 101.02)])
        a.on_rows([frow("AAAUSDT", T0 + 6000, 101.49, 101.51)])
    t = [r for r in cap.rows if r["strategy"] == "s_long"]
    want_exit = 101.49 * (1 - SLIP)
    want_gross = (want_exit / (101.01 * (1 + SLIP)) - 1.0) * 1e4
    check("B6 exit pays slippage too", t and abs(t[0]["exit_px"] - want_exit) < 1e-9,
          t and t[0]["exit_px"])
    check("B6 gross includes both slips; recorded slip == charged",
          t and abs(t[0]["gross_bps"] - want_gross) < 1e-6
          and t[0]["slip_bps"] == 2 * config.SLIP_BPS_FIXED, t and (t[0]["gross_bps"], want_gross))
    check("B3 sim_ver 2 stamped", t and t[0].get("sim_ver") == 2, t and t[0].get("sim_ver"))
    check("B3 hold measured from the fill", t and abs(t[0]["hold_sec"] - 4.0) < 1e-9,
          t and t[0]["hold_sec"])


def t_pending_slots():
    always = lambda r, p: 1                                   # noqa: E731
    a = mk_arena([strat("s_pend", always, hold=1e6)])
    with Capture():
        a.on_rows([frow("AAAUSDT", T0, 99.99, 100.01), frow("BBBUSDT", T0, 9.99, 10.01),
                   frow("CCCUSDT", T0, 4.99, 5.01)])
        check("B3 queued entries hold max_open slots",
              a.open_count.get("s_pend") == config.MAX_OPEN_PER_STRATEGY
              and sum(len(v) for v in a.pend.values()) == config.MAX_OPEN_PER_STRATEGY,
              (a.open_count, a.pend.keys()))
        a.on_rows([frow("AAAUSDT", T0 + 30000, 99.99, 100.01)])
        check("B3 unfilled order expires without a trade",
              not a.pend.get("BBBUSDT") and a.entries_cancelled >= 1, a.pend.keys())
    b = mk_arena([strat("s_now", lambda r, p: 1 if r["ts"] == T0 else 0)])
    b.fill_delay = 0
    with Capture():
        b.on_rows([frow("AAAUSDT", T0, 99.99, 100.01)])
    p = (b.pos.get("AAAUSDT") or {}).get("s_now")
    check("B3 FILL_DELAY_ROWS=0 reproduces the old same-row fill (stamped sim_ver 1)",
          p is not None and abs(p["entry_px"] - 100.01 * (1 + SLIP)) < 1e-9 and p["sim_ver"] == 1)


class _NoopGroup:
    """A vector group that produces no signal: forces on_rows down the vec path."""
    n = 0
    names = ()
    idx = []

    def side(self, _panel):
        return None


def t_vec_no_exit_on_fill_row():
    # flip strategy: +1 on the signal row, -1 on the fill row.  The position filled
    # on row 2 must NOT be flipped out on row 2 (first exit check = next row)
    fn = lambda r, p: 1 if r["ts"] == T0 else -1               # noqa: E731
    s = strat("v_flip", fn, hold=1e6, flip=1)
    for vec in (False, True):
        a = mk_arena([s])
        if vec:
            a.groups = [_NoopGroup()]
            a.scalar_by_scope = {"all": [s], "majors": [], "alts": []}
            a.idx_of = {}
        with Capture() as cap:
            a.on_rows([frow("AAAUSDT", T0, 99.99, 100.01)])
            a.on_rows([frow("AAAUSDT", T0 + 2000, 99.99, 100.01)])
            open_after_fill = "v_flip" in (a.pos.get("AAAUSDT") or {})
            a.on_rows([frow("AAAUSDT", T0 + 4000, 99.99, 100.01)])
        label = "vec" if vec else "scalar"
        check("B3 [%s] no exit check on the fill row" % label, open_after_fill, a.pos)
        check("B3 [%s] flip exit on the next row" % label,
              [t["exit_reason"] for t in cap.rows if t["strategy"] == "v_flip"] == ["flip"],
              [t["exit_reason"] for t in cap.rows])


def t_trail_hook():
    # (1) old genomes (no trail_act): the hook decides exactly like the old inline test
    diff = []
    for give in (5, 20.0, 37.5):
        s = strat("tr", lambda r, p: 0)
        s.update(trail=1, trail_give=float(give))
        s["params"] = {"trail": 1, "trail_give": give}
        for best in range(-50, 150, 7):
            for gross in range(-80, 150, 9):
                old = bool(s["trail"] and best > 0 and best - gross >= s["trail_give"])
                new = bool(s["trail"] and arena._trail_hit(s, float(best), float(gross)))
                if old != new:
                    diff.append((give, best, gross))
    check("follow-up trail: old genomes decide exactly as before", not diff, diff[:3])

    # (2) end to end: up 60 bps then back 30 -> trail without trail_act, none with trail_act=100
    def run(params):
        s = strat("tr2", lambda r, p: 1 if r["ts"] == T0 else 0, hold=10.0)
        s.update(trail=1, trail_give=20.0)
        s["params"] = params
        a = mk_arena([s])
        path = [(T0, 100.0), (T0 + 2000, 100.0), (T0 + 4000, 100.6), (T0 + 6000, 100.3),
                (T0 + 14000, 100.3)]
        with Capture() as cap:
            for ts, m in path:
                a.on_rows([frow("AAAUSDT", ts, m - 0.005, m + 0.005)])
        return [t["exit_reason"] for t in cap.rows if t["strategy"] == "tr2"]
    r_old = run({"trail": 1, "trail_give": 20.0})
    r_act = run({"trail": 1, "trail_give": 20.0, "trail_act": 100.0})
    check("follow-up trail: genome without trail_act trails out", r_old == ["trail"], r_old)
    check("follow-up trail: trail_act=100 not armed at +60 bps", r_act == ["time"], r_act)


class _FakeBridge:
    def __init__(self):
        self.calls = []

    def stale_reentry(self, row, p, last_exit_ts):
        self.calls.append(last_exit_ts)
        return True                                   # every vote already traded


class _OneGroup:
    """Vector group: strategy 0 signals +1 on every symbol column."""
    n = 1

    def __init__(self, name):
        import numpy as np
        self.names = [name]
        self.idx = np.array([0])
        self._np = np

    def side(self, panel):
        S = panel.S
        return (self._np.ones((1, S), dtype=self._np.int8), self._np.arange(S))


def t_stale_reentry_hook():
    fam = next(iter(sorted(getattr(arena.strategies, "STALE_GUARD_FAMILIES", ()) or ["v133_ext"])))
    saved = dict(arena._BRIDGE)
    try:
        for vec in (False, True):
            for family, guarded in ((fam, True), ("unit_fam", False)):
                fb = _FakeBridge()
                arena._BRIDGE.update(mod=fb, tried=True)
                s = strat("sg", lambda r, p: 1, hold=2.0)
                s["family"] = family
                a = mk_arena([s])
                if vec:
                    a.groups = [_OneGroup("sg")]
                    a.scalar_by_scope = {"all": [], "majors": [], "alts": []}
                    a.idx_of = {"sg": 0}
                with Capture() as cap:
                    for k in range(4):                    # signal, fill, time exit, signal
                        a.on_rows([frow("AAAUSDT", T0 + 2000 * k, 99.99, 100.01)])
                reentered = bool(a.pend.get("AAAUSDT") or a.pos.get("AAAUSDT"))
                label = "%s/%s" % ("vec" if vec else "scalar", "guard" if guarded else "other")
                exits = [t["ts_close"] for t in cap.rows if t["strategy"] == "sg"]
                if guarded:
                    check("follow-up stale [%s] re-entry on the traded vote refused" % label,
                          exits and not reentered and fb.calls == [exits[0]],
                          (exits, reentered, fb.calls))
                else:
                    check("follow-up stale [%s] other families unaffected" % label,
                          exits and reentered and not fb.calls, (exits, reentered, fb.calls))
        # the real bridge, through the replay entry hook (no live feed file needed)
        import v133_bridge as vb
        arena._BRIDGE.update(mod=vb, tried=True)
        s = strat("sg2", lambda r, p: 1)
        s["family"] = fam
        s["params"] = {"sources": ["prism"]}
        saved_rep = (vb.REPLAY_ACTIVE, getattr(vb, "_REPLAY_ENTRY", None))
        try:
            row = frow("AAAUSDT", T0 + 30000, 99.99, 100.01)
            vb.push_replay_entry({"ts": T0 + 20000, "votes": {"prism": 1.0}, "ages": {"prism": 25}})
            old_vote = arena.stale_reentry(s, row, T0 + 4000)       # vote fired T0-5000
            vb.push_replay_entry({"ts": T0 + 20000, "votes": {"prism": 1.0}, "ages": {"prism": 5}})
            new_vote = arena.stale_reentry(s, row, T0 + 4000)       # vote fired T0+15000
            never = arena.stale_reentry(s, row, None)
        finally:
            vb.REPLAY_ACTIVE, vb._REPLAY_ENTRY = saved_rep
        check("follow-up stale: real bridge refuses a vote older than the last exit",
              old_vote is True and new_vote is False and never is False,
              (old_vote, new_vote, never))
    finally:
        arena._BRIDGE.clear()
        arena._BRIDGE.update(saved)


def t_funding_resync():
    p = {"side": 1, "fund_next": arena.next_funding_ts(T0 + 10), "fund_rate_bps": 3.0}
    arena.accrue_funding(p, T0 + 10, {"funding_bps": 3.0, "next_funding_ms": T0 + 3600000})
    check("B7 1 h settlement pulled in when the ticker rolls", p["fund_next"] == T0 + 3600000,
          p["fund_next"])
    arena.accrue_funding(p, T0 + 3600000 + 5, {"funding_bps": 3.0, "next_funding_ms": T0 + 3600000})
    arena.accrue_funding(p, T0 + 3600000 + 2005, {"funding_bps": 3.0,
                                                  "next_funding_ms": T0 + 7200000})
    check("B7 stale ticker on the crossing row does not skip the next 1 h settlement",
          abs(p.get("funding_bps", 0) - 3.0) < 1e-9 and p["fund_next"] == T0 + 7200000, p)


def t_funding():
    sig = lambda r, p: 1 if r["ts"] == T0 else 0             # noqa: E731
    sig_s = lambda r, p: -1 if r["ts"] == T0 else 0          # noqa: E731
    a = mk_arena([strat("f_long", sig), strat("f_short", sig_s)])
    nf = T0 + 3000
    with Capture() as cap:
        for i, ts in enumerate((T0, T0 + 2000, T0 + 4000, T0 + 6000)):
            a.on_rows([frow("AAAUSDT", ts, 99.99, 100.01, funding_bps=1.0,
                            next_funding_ms=float(nf if ts < nf else nf + 8 * 3600000))])
    by = {r["strategy"]: r for r in cap.rows}
    lo, sh = by.get("f_long"), by.get("f_short")
    check("B7 long pays positive funding at the crossed settlement",
          lo and abs(lo["funding_bps"] - 1.0) < 1e-9
          and abs(lo["net_bps"] - (lo["gross_bps"] - 11.0 - 1.0)) < 1e-9,
          lo and (lo.get("funding_bps"), lo["net_bps"], lo["gross_bps"]))
    check("D4 feed-sourced settlement: received funding credited",
          sh and abs(sh["funding_bps"] + 1.0) < 1e-9
          and abs(sh["net_bps"] - (sh["gross_bps"] - 11.0 + 1.0)) < 1e-9,
          sh and sh.get("funding_bps"))
    check("D4 trade records the funding source", lo and lo.get("funding_src") == "feed"
          and sh and sh.get("funding_src") == "feed", (lo and lo.get("funding_src")))
    p = {"side": 1, "fund_next": arena.next_funding_ts(T0 + 1), "fund_rate_bps": 2.0}
    arena.accrue_funding(p, T0 + 8 * 3600000 + 5)
    check("B7 grid fallback (no nextFundingTime) charges 00/08/16 UTC",
          abs(p.get("funding_bps", 0) - 2.0) < 1e-9, p)
    q = arena.open_funding(-1, T0 + 1, {"funding_bps": 2.0})      # no feed time -> grid
    arena.accrue_funding(q, T0 + 8 * 3600000 + 5)
    check("D4 grid-sourced settlement: received funding NOT credited",
          q["funding_bps"] == 0.0 and q["fund_grid_n"] == 1 and arena.funding_source_label(q) == "grid",
          q)
    saved = config.FUNDING_CREDIT_RECEIVED
    try:
        config.FUNDING_CREDIT_RECEIVED = False                    # legacy explicit override
        r = arena.open_funding(-1, T0 + 1, {"funding_bps": 2.0, "next_funding_ms": T0 + 3000})
        arena.accrue_funding(r, T0 + 4000)
        check("D4 explicit FUNDING_CREDIT_RECEIVED=False still means never credit",
              r["funding_bps"] == 0.0 and r["fund_feed_n"] == 1, r)
    finally:
        config.FUNDING_CREDIT_RECEIVED = saved


class SeamRunner:
    def __init__(self):
        self.pos, self.calls, self.max_open, self.windows, self.last_exit = {}, [], 1, {}, {}

    def open_positions(self):
        return len(self.pos)

    def on_tick(self, ts, prices, quotes=None, allow_entry=True):
        self.calls.append((dict(quotes or {}), allow_entry))
        return [_pair_trade(ts)]


class LegacyRunner(SeamRunner):
    def on_tick(self, ts, prices):
        self.calls.append(self.max_open)
        return [_pair_trade(ts)]


def _pair_trade(ts):
    return {"pair": "AAAUSDT|BBBUSDT", "a": "AAAUSDT", "b": "BBBUSDT", "side": 1,
            "ts_open": ts - 60000, "ts_close": ts, "entry_a": 100.0, "exit_a": 101.0,
            "entry_b": 100.0, "exit_b": 100.0, "gross_bps": 100.0, "net_bps": 76.0,
            "hold_sec": 60.0, "exit_reason": "z_exit", "cost_bps": 24.0}


def t_pair_budget_and_quotes():
    ts = T0 + 100000
    for cls, label in ((SeamRunner, "seam"), (LegacyRunner, "legacy")):
        r = cls()
        st = {"name": "p_" + label, "family": "pair_arb", "params": {}, "runner": r,
              "generation": 1, "scope": "all"}
        a = mk_arena(pairs=[st])
        for s, (b, k) in (("AAAUSDT", (99.9, 100.1)), ("BBBUSDT", (49.9, 50.1))):
            a.last_px[s] = (b + k) / 2.0
            a.last_quote[s] = (b, k, ts)
            a.sym_last_ts[s] = ts
        a.recent[st["name"]] = deque([ts - 1000] * config.MAX_TRADES_PER_STRATEGY_DAY)
        a._pair_step(ts)
        check("B8 [%s] budget-capped pair still runs its exits" % label,
              len(r.calls) == 1 and any(t["strategy"] == st["name"] for t in a.pending),
              (r.calls, len(a.pending)))
        if label == "seam":
            check("B8 [seam] allow_entry=False when the budget is hit",
                  r.calls and r.calls[0][1] is False, r.calls)
            check("B4 [seam] legs get the bid/ask quotes",
                  r.calls and r.calls[0][0].get("AAAUSDT") == (99.9, 100.1), r.calls)
            check("B4 [seam] trade stamped sim_ver 2", a.pending and a.pending[0]["sim_ver"] == 2)
        else:
            check("B8 [legacy] entries blocked via max_open=0, restored after",
                  r.calls == [0] and r.max_open == 1, (r.calls, r.max_open))
            check("B4 [legacy] mid-priced trade stamped sim_ver 1",
                  a.pending and a.pending[0]["sim_ver"] == 1)
        rec = a.pending[0] if a.pending else {}
        check("B6 [%s] pair fee+slip == charged cost" % label,
              abs(rec.get("fee_bps", 0) + rec.get("slip_bps", 0) - 24.0) < 1e-9, rec)
    r = SeamRunner()
    r.on_tick = lambda ts, prices, quotes=None, allow_entry=True: [
        dict(_pair_trade(ts), px_mode_open="quote", px_mode_close="mixed")]
    out = arena.Arena._runner_tick(r, ts, {}, None, True)
    check("B4 [seam] a leg priced at mid -> sim_ver 1", out and out[0]["sim_ver"] == 1, out)


def t_restart_persistence():
    ledger.init()
    con = ledger.connect()
    con.execute("DELETE FROM trades")
    con.commit()
    con.close()
    path = os.path.join(BASE, "state", "pos_test.json")
    a = mk_arena([strat("r1", lambda r, p: 0), strat("r2", lambda r, p: 0)])
    a.seen_ts = T0 + 10000
    a.pos["AAAUSDT"] = {
        "r1": {"side": 1, "entry_px": 100.0, "ts_open": T0, "best": -1e9, "generation": 4,
               "features": {}, "sim_ver": 2, "fund_next": T0 + 8 * 3600000,
               "fund_rate_bps": 0.0, "funding_bps": 0.0},
        "r2": {"side": -1, "entry_px": 100.0, "ts_open": T0 + 1, "best": -1e9, "generation": 4,
               "features": {}, "sim_ver": 2}}
    a.last_quote["AAAUSDT"] = (98.0, 98.2, T0 + 10000)
    a.last_px["AAAUSDT"] = 98.1
    a.pending = [{"ts_open": T0 - 5, "ts_close": T0, "strategy": "r9", "symbol": "AAAUSDT",
                  "side": 1, "notional_usd": 100.0, "entry_px": 1.0, "exit_px": 1.0,
                  "gross_bps": 0.0, "fee_bps": 11.0, "slip_bps": 2.0, "net_bps": -11.0,
                  "net_usd": -0.11, "hold_sec": 0.005, "exit_reason": "time", "features": {},
                  "day": "2026-11-14", "sim_ver": 2, "funding_bps": 0.0}]
    pr = SeamRunner()
    pr.pos[("AAAUSDT", "BBBUSDT")] = {"side": 1, "entry_a": 100.0, "entry_b": 50.0,
                                      "ts_open": T0 + 2, "best": -1e9}
    a.pair_runners = {"pp": ("sig", pr)}
    a.last_quote["BBBUSDT"] = (49.0, 49.1, T0 + 10000)
    check("B5 snapshot written", a.save_positions(path))
    snap_wall = json.load(open(path))["ts"]

    b = mk_arena([strat("r1", lambda r, p: 0), strat("r2", lambda r, p: 0)])
    out = b.restore_positions(path, now_ms=snap_wall + 5000)
    check("B5 young snapshot: positions resumed",
          set((b.pos.get("AAAUSDT") or {})) == {"r1", "r2"} and out.get("resumed") == 2, out)
    check("B5 resumed symbol's stale clock armed", b.sym_last_ts.get("AAAUSDT") == snap_wall + 5000)
    # unbooked trades now reach the next process through the append-only spill file
    # (review minor 4), not through the snapshot; see t_review_spill_incremental
    check("B5 snapshot carries no unbooked trades (spill file does)",
          [t["strategy"] for t in b.pending].count("r9") == 0, [t["strategy"] for t in b.pending])
    check("B5 pairs booked as restart", any(t["exit_reason"] == "restart" and "|" in t["symbol"]
                                           for t in b.pending))
    check("B5 open counts rebuilt", b.open_count.get("r1") == 1 and b.open_count.get("r2") == 1,
          b.open_count)

    # the ledger already holds r1 (closed after the snapshot, before the crash)
    con = ledger.connect()
    con.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,day) "
                "VALUES(?,?,?,?,?,?)", (T0, T0 + 20000, "r1", "AAAUSDT", 1, "2026-11-14"))
    con.commit()
    con.close()
    c = mk_arena([strat("r1", lambda r, p: 0), strat("r2", lambda r, p: 0)])
    c.restore_positions(path, now_ms=snap_wall + 5000)
    check("B5 position already in the ledger is not resumed twice",
          set((c.pos.get("AAAUSDT") or {})) == {"r2"}, c.pos)

    d = mk_arena([strat("r1", lambda r, p: 0), strat("r2", lambda r, p: 0)])
    out = d.restore_positions(path, now_ms=snap_wall + 2 * 3600 * 1000)
    rs = [t for t in d.pending if t["exit_reason"] == "restart" and t["strategy"] == "r2"]
    check("B5 old snapshot: booked as restart at the last book (+slip)",
          not d.pos.get("AAAUSDT") and rs and abs(rs[0]["exit_px"] - 98.2 * (1 + SLIP)) < 1e-9,
          (out, rs[:1]))


def t_close_path_isolation():
    a = mk_arena([strat("ok_s", lambda r, p: 0, hold=1.0)])
    a.pos["AAAUSDT"] = {"broken_retired": {"side": 1}}          # malformed: no entry_px
    a.pos["BBBUSDT"] = {"ok_s": {"side": 1, "entry_px": 10.0, "ts_open": T0, "best": -1e9,
                                 "generation": 0, "features": {}, "sim_ver": 2}}
    with Capture() as cap:
        a.on_rows([frow("AAAUSDT", T0 + 5000, 9.99, 10.01), frow("BBBUSDT", T0 + 5000, 9.99, 10.01)])
    check("B12 one bad position does not skip the rest of the tick",
          any(t["strategy"] == "ok_s" for t in cap.rows), [t["strategy"] for t in cap.rows])
    check("B12 feed-age guard", arena.feed_too_old(T0, T0 + 11000, 10000)
          and not arena.feed_too_old(T0, T0 + 3000, 10000))


def t_unbooked_not_dropped():
    a = mk_arena()
    real = ledger.insert_trades

    def down(rows, timeout=None):
        raise sqlite3.OperationalError("database is locked")

    saved_cap = getattr(config, "PENDING_TRADES_MAX", None)
    try:
        if os.path.exists(arena.SPILL_PATH):
            os.remove(arena.SPILL_PATH)
        ledger.insert_trades = down
        a.pending = [{"ts_open": i, "strategy": "x", "symbol": "S"} for i in range(3000)]
        a._flush_trades()
        check("B16 failed insert keeps every trade (old: newest 2,000)", len(a.pending) == 3000,
              len(a.pending))
        config.PENDING_TRADES_MAX = 1000
        a._flush_trades()
        with open(arena.SPILL_PATH) as f:
            spilled = sum(1 for _ in f)
        check("B16 overflow spilled to disk, not dropped",
              len(a.pending) == 1000 and spilled == 3000, (len(a.pending), spilled))
    finally:
        ledger.insert_trades = real
        if saved_cap is not None:
            config.PENDING_TRADES_MAX = saved_cap
        try:
            os.remove(arena.SPILL_PATH)
        except OSError:
            pass


def t_prune():
    a = mk_arena([strat("alive", lambda r, p: 0)])
    a.recent = {"alive": deque([1]), "gone": deque([1])}
    a.daily_count = {"alive": 1, "gone": 3}
    a.last_exit = {"AAAUSDT": {"alive": 1, "gone": 2}, "BBBUSDT": {"gone": 2}}
    a._prune_name_dicts()
    check("B14 per-name dicts pruned of departed genomes",
          set(a.recent) == {"alive"} and set(a.daily_count) == {"alive"}
          and a.last_exit == {"AAAUSDT": {"alive": 1}}, (a.recent, a.last_exit))



# ------------------------------------------------------------------ wave 2
class FundPairRunner(SeamRunner):
    """Opens AAA|BBB (long A / short B) on the first tick, closes it at ``close_ts``."""
    pairs = [("AAAUSDT", "BBBUSDT")]

    def __init__(self, close_ts):
        super().__init__()
        self.close_ts = close_ts

    def on_tick(self, ts, prices, quotes=None, allow_entry=True):
        pair = ("AAAUSDT", "BBBUSDT")
        if pair not in self.pos and allow_entry and ts < self.close_ts:
            self.pos[pair] = {"side": 1, "entry_a": 100.0, "entry_b": 50.0, "ts_open": ts,
                              "best": -1e9}
            return []
        if pair in self.pos and ts >= self.close_ts:
            pos = self.pos.pop(pair)
            t = _pair_trade(ts)
            t["ts_open"] = pos["ts_open"]
            return [t]
        return []


def t_pair_funding():
    nf = T0 + 3000
    r = FundPairRunner(close_ts=T0 + 6000)
    st = {"name": "pf", "family": "pair_arb", "params": {}, "runner": r, "generation": 1,
          "scope": "all"}
    a = mk_arena(pairs=[st])
    for ts in (T0, T0 + 2000, T0 + 4000, T0 + 6000):
        nxt = float(nf if ts < nf else nf + 8 * 3600000)
        for sym, b, k, rate in (("AAAUSDT", 99.9, 100.1, 2.0), ("BBBUSDT", 49.9, 50.1, 1.0)):
            a._last_row[sym] = frow(sym, ts, b, k, funding_bps=rate, next_funding_ms=nxt)
            a.last_px[sym] = (b + k) / 2.0
            a.last_quote[sym] = (b, k, ts)
            a.sym_last_ts[sym] = ts
        a._pair_step(ts)
    t = [x for x in a.pending if x["strategy"] == "pf"]
    # leg A long pays +2, leg B short receives 1 (feed-sourced -> credited): net 1 bps
    check("D4 pair legs: funding charged/credited per leg",
          t and abs(t[0]["funding_bps"] - 1.0) < 1e-9 and t[0]["funding_src"] == "feed"
          and abs(t[0]["net_bps"] - (76.0 - 1.0)) < 1e-9, t[:1])
    check("D4 pair funding state released after the close", not a.pair_fund, a.pair_fund)


def t_universe_keep_arena():
    sig = lambda r, p: 1                                     # noqa: E731
    a = mk_arena([strat("k1", sig, hold=4.0)])
    path = os.path.join(BASE, "state", "held_test.json")
    with Capture() as cap:
        a.on_rows([frow("AAAUSDT", T0, 99.99, 100.01)])
        a.on_rows([frow("AAAUSDT", T0 + 2000, 99.99, 100.01)])          # fill
        check("D8 held symbols include the open position", a.held_symbols() == {"AAAUSDT"})
        a.save_held(path, force=True)
        with open(path) as f:
            doc = json.load(f)
        check("D8 held-symbols file written", doc.get("symbols") == ["AAAUSDT"], doc)
        # the symbol leaves the top-N: rows keep coming, flagged in_universe 0
        a.on_rows([frow("AAAUSDT", T0 + 4000, 99.99, 100.01, in_universe=0),
                   frow("BBBUSDT", T0 + 4000, 9.99, 10.01, in_universe=0)])
        a.on_rows([frow("AAAUSDT", T0 + 6000, 100.49, 100.51, in_universe=0)])
    t = [x for x in cap.rows if x["strategy"] == "k1"]
    check("D8 position closed at the LIVE quote of a kept symbol",
          t and t[0]["exit_reason"] == "time" and abs(t[0]["exit_px"] - 100.49 * (1 - SLIP)) < 1e-9,
          t[:1])
    check("D8 no new entry or pending order on a kept-only symbol",
          not a.pos.get("AAAUSDT") and not a.pend.get("AAAUSDT") and not a.pend.get("BBBUSDT")
          and not a.pos.get("BBBUSDT"), (a.pos, a.pend))


def t_universe_keep_collector():
    import collector
    path = collector.HELD_PATH
    saved = (collector.universe, dict(collector.state), list(collector.kept),
             dict(collector.kept_since))
    try:
        collector.universe = ["AAAUSDT"]
        collector.state.clear()
        for sym in ("AAAUSDT", "OLDUSDT", "GONEUSDT"):
            collector.state[sym] = features.SymbolState(sym)
        now = T0 / 1000.0

        def held(ts_ms, syms):
            with open(path, "w") as f:
                json.dump({"ts": ts_ms, "symbols": syms}, f)
            collector._held_cache["mtime"] = None

        held(T0, ["OLDUSDT"])
        kept = collector.refresh_kept(now=now)
        check("D8 held symbol outside the universe kept alive", kept == ["OLDUSDT"], kept)
        check("D8 state of an unheld departed symbol pruned",
              set(collector.state) == {"AAAUSDT", "OLDUSDT"}, set(collector.state))
        check("D8 kept symbol is subscribed", collector.live_symbols() == ["AAAUSDT", "OLDUSDT"])
        _snap(collector.state["OLDUSDT"], now=T0)
        _snap(collector.state["AAAUSDT"], now=T0)
        rows = {r["symbol"]: r for r in collector.snapshot_rows(T0 + 1000)}
        check("D8 kept symbol's rows flagged in_universe 0",
              rows.get("OLDUSDT", {}).get("in_universe") == 0
              and rows.get("AAAUSDT", {}).get("in_universe") == 1,
              {k: v.get("in_universe") for k, v in rows.items()})
        late = now + config.KEEP_HELD_MAX_SEC + 1
        held(late * 1000.0, ["OLDUSDT"])
        check("D8 keep-alive ends after KEEP_HELD_MAX_SEC (stale-close applies)",
              collector.refresh_kept(now=late) == [] and "OLDUSDT" not in collector.state)
        collector.kept_since.clear()
        many = ["K%02dUSDT" % i for i in range(config.KEEP_HELD_MAX_SYMBOLS + 7)]
        held(late * 1000.0, many)
        check("D8 kept set capped", len(collector.refresh_kept(now=late)) ==
              config.KEEP_HELD_MAX_SYMBOLS)
        check("D8 stale held file ignored (arena down)",
              collector.refresh_kept(now=late + config.HELD_SYMBOLS_FILE_MAX_AGE_SEC + 5) == [])
    finally:
        collector.universe = saved[0]
        collector.state.clear()
        collector.state.update(saved[1])
        collector.kept = saved[2]
        collector.kept_since.clear()
        collector.kept_since.update(saved[3])
        try:
            os.remove(path)
        except OSError:
            pass


def t_slippage_d9():
    base = frow("AAAUSDT", T0, 99.99, 100.01)
    check("D9 no depth, no table -> exactly the fixed slip",
          arena.fill_slip_bps(base, True) == config.SLIP_BPS_FIXED)
    deep = dict(base, ask1_usd=1e9, bid1_usd=1e9)
    thin = dict(base, ask1_usd=200.0, bid1_usd=1000.0)
    sb, ss = arena.fill_slip_bps(thin, True), arena.fill_slip_bps(thin, False)
    k = config.SLIP_IMPACT_BPS_PER_DEPTH
    check("D9 impact grows with notional / same-side depth",
          abs(sb - (config.SLIP_BPS_FIXED + k * 100.0 / 200.0)) < 1e-9
          and abs(ss - (config.SLIP_BPS_FIXED + k * 0.1)) < 1e-9, (sb, ss))
    tiny = dict(base, ask1_usd=1.0)
    check("D9 impact capped", abs(arena.fill_slip_bps(tiny, True)
                                  - (config.SLIP_BPS_FIXED + config.SLIP_IMPACT_MAX_BPS)) < 1e-9)
    check("D9 never below the fixed slip (deep book, cheap table)",
          arena.fill_slip_bps(deep, True, table_bps=0.5) >= config.SLIP_BPS_FIXED)
    # table 10 bps one-way: floor = 10 - 5.5 fee - 1 bp half spread = 3.5
    check("D9 cost-table floor", abs(arena.fill_slip_bps(deep, True, table_bps=10.0) - 3.5) < 1e-3,
          arena.fill_slip_bps(deep, True, table_bps=10.0))
    tpath = config.SLIP_COST_TABLE_PATH
    with open(tpath, "w") as f:
        json.dump({"by_symbol": {"AAAUSDT": 10.0}}, f)
    try:
        a = mk_arena([strat("sl9", lambda r, p: 1 if r["ts"] == T0 else 0, hold=2.0)])
        a._load_cost_table()
        with Capture() as cap:
            a.on_rows([dict(thin, ts=float(T0))])
            a.on_rows([dict(thin, ts=float(T0 + 2000))])
            a.on_rows([dict(thin, ts=float(T0 + 4000))])
        t = [x for x in cap.rows if x["strategy"] == "sl9"]
        e_slip = 3.5 + k * 0.5         # buy eats ask1_usd = 200
        x_slip = 3.5 + k * 0.1         # sell eats bid1_usd = 1000
        want_e = 100.01 * (1 + e_slip / 1e4)
        want_x = 99.99 * (1 - x_slip / 1e4)
        check("D9 arena charges and records the per-fill slip",
              t and abs(t[0]["entry_px"] - want_e) < 1e-6 and abs(t[0]["exit_px"] - want_x) < 1e-6
              and abs(t[0]["slip_bps"] - (e_slip + x_slip)) < 1e-6, t[:1])
    finally:
        os.remove(tpath)


class _StubBooster:
    def __init__(self):
        self.last = None

    def predict(self, x):
        self.last = x
        return [0.42]


def t_meta_filter():
    import hashlib
    import evolve
    mf = arena.MetaFilter()
    mf.booster = _StubBooster()
    mf.columns = ["ret_5s", "ctx_side", "ctx_tp", "ctx_family"]
    mf.schema = 2
    mf.family_codes = {"momo_1m": 3}
    mf.ctx_fn = evolve.meta_context_features
    p = mf.prob({"ret_5s": 1.5}, -1, "momo_1m", {"tp": 40})
    x = list(mf.booster.last[0])
    check("WP-C schema-2 meta gets the trade context columns",
          p == 0.42 and x[0] == 1.5 and x[1] == -1.0 and x[2] == 40.0 and x[3] == 3.0, x)
    mf.ctx_fn = None
    check("WP-C schema-2 meta without its context function predicts nothing",
          mf.prob({"ret_5s": 1.5}, 1, "momo_1m", {}) is None)
    with open(arena.MODEL_PATH, "w") as f:
        f.write("tree\n")
    with open(arena.MODEL_META, "w") as f:
        json.dump({"columns": ["ret_5s"], "schema": 2, "model_sha256": "0" * 64}, f)
    mf2 = arena.MetaFilter()
    check("WP-C model whose sha256 does not match the meta is refused",
          mf2.booster is None and mf2.rejected_sha >= 1, (mf2.booster, mf2.rejected_sha))
    try:
        import lightgbm as lgb
        import numpy as np
        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 2))
        y = (X[:, 0] > 0).astype(int)
        bst = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4},
                        lgb.Dataset(X, y), num_boost_round=3)
        bst.save_model(arena.MODEL_PATH)
        with open(arena.MODEL_PATH, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        with open(arena.MODEL_META, "w") as f:
            json.dump({"columns": ["ret_5s", "ctx_side"], "schema": 2, "model_sha256": sha,
                       "family_codes": {}}, f)
        mf3 = arena.MetaFilter()
        pr = mf3.prob({"ret_5s": 1.0}, 1, "x", {})
        check("WP-C matching sha256 loads; shadow prob computed",
              mf3.booster is not None and mf3.ctx_fn is not None and pr is not None
              and 0 <= pr <= 1, (mf3.booster, pr))
    except ImportError:
        print("  (lightgbm missing: real-model load not exercised)")
    finally:
        for pth in (arena.MODEL_PATH, arena.MODEL_META):
            try:
                os.remove(pth)
            except OSError:
                pass


def t_config_wave2():
    check("D5 legacy history publish lag 30 s", config.V133_HISTORY_PUBLISH_LAG_MS == 30000)
    want = {"PROMOTE_FDR_Q": 0.05, "PROMOTE_FDR_MIN_TESTS": 20, "PROMOTE_MIN_TSTAT": 2.0,
            "PROMOTE_MIN_SPAN_HOURS": 24.0, "PROMOTE_MIN_CLUSTERS": 8,
            "PROMOTE_CLUSTER_MIN_HOURS": 4.0, "PROMOTE_CLUSTER_HOLD_MULT": 2.0,
            "ACTIVE_KEEP_MIN_TSTAT": 1.0, "ACTIVE_DEMOTE_MIN_TRADES": 20, "EB_MIN_TRADES": 5,
            "EB_MIN_STRATEGIES": 20, "SHRINK_K_MIN": 30.0, "SHRINK_K_MAX": 1000.0,
            "SHRINK_K_FALLBACK": 300.0, "SHRINK_PRIOR_MAX_BPS": -11.0, "CHAMPION_FDR_Q": 0.05,
            "CHAMPION_FDR_MIN_TESTS": 20, "EVOLVE_HOLDOUT_FRAC": 1.0 / 3.0,
            "EVOLVE_HOLDOUT_MIN_HOURS": 2.0, "EVOLVE_HOLDOUT_EMBARGO_MIN": 0.0,
            "META_MAX_FOLDS": 24, "META_MAX_TRAIN_ROWS": 300000, "EXIT_TUNE_TRAIN_FRAC": 0.6,
            "EXIT_TUNE_MIN_VAL_TRADES": 5, "EXIT_TUNE_EXCLUDE_RECENT_HOURS": 5.0,
            "DISCOVER_SPLIT_FRACS": (0.5, 0.75), "DISCOVER_TEST_FDR_Q": 0.05,
            "DISCOVER_TEST_FDR_MIN_TESTS": 10}
    bad = {k: getattr(config, k, None) for k, v in want.items() if getattr(config, k, None) != v}
    check("WP-C constants present (coordinator values for PROMOTE_CLUSTER_MIN_HOURS=4, SHRINK_K_MAX=1000)", not bad, bad)
    import discover
    bar = 60
    T = int(config.DISCOVER_HOURS * 3600 / bar)
    sl = discover.split_slices(T, bar)
    empty = []
    for h in config.DISCOVER_HORIZONS_SEC:
        hb = int(h / bar)
        va = (sl["va_end"] - hb - sl["embargo_bars"]) - sl["va_start"]
        te = (T - hb) - sl["te_start"]
        if va <= 0 or te <= 0:
            empty.append((h, va, te))
    check("DISCOVER_HOURS gives every horizon validation + test rows", not empty, empty)



# ------------------------------------------------------------------ wave 3
def t_book_v2():
    st = features.SymbolState("AAAUSDT")
    # best bid 100 x 1, deeper bid 99 x 50; best ask 101 x 2, then 102 x 3,
    # and a far ask 150 x 70 (the legacy _sums reads the far end first)
    st.on_orderbook({"b": [["100", "1"], ["99", "50"]],
                     "a": [["101", "2"], ["102", "3"], ["150", "70"]], "u": 5},
                    "snapshot", now_ms=T0)
    r = st.build_row(T0)
    check("wave3 fv = 3", r["fv"] == 3 and features.FEATURE_SCHEMA_VERSION == 3)
    want_v2 = (1.0 - 2.0) / (1.0 + 2.0)                       # best bid vs best ask size
    check("wave3 imb_l1_v2 = hand-computed best-level imbalance",
          abs(r["imb_l1_v2"] - want_v2) < 1e-12, r["imb_l1_v2"])
    check("wave3 legacy imb_l1 unchanged (farthest ask, as before)",
          abs(r["imb_l1"] - (1.0 - 70.0) / (1.0 + 70.0)) < 1e-12, r["imb_l1"])
    want_l5 = (51.0 - 75.0) / (51.0 + 75.0)                   # all levels (< 5 each side)
    check("wave3 imb_l5_v2 / legacy imb_l5", abs(r["imb_l5_v2"] - want_l5) < 1e-12
          and abs(r["imb_l5"] - want_l5) < 1e-12, (r["imb_l5_v2"], r["imb_l5"]))
    # 30 ask levels: the best 25 differ from the farthest 25
    st2 = features.SymbolState("BBBUSDT")
    asks = [[str(101 + i), "1"] for i in range(30)]
    st2.on_orderbook({"b": [["100", "10"]], "a": asks, "u": 1}, "snapshot", now_ms=T0)
    r2 = st2.build_row(T0)
    best25 = sum(101 + i for i in range(25))
    far25 = sum(101 + i for i in range(5, 30))
    check("wave3 ask_depth_usd_25_v2 = best 25 asks; legacy = farthest 25",
          abs(r2["ask_depth_usd_25_v2"] - best25) < 1e-9 and abs(r2["ask_depth_usd_25"] - far25) < 1e-9,
          (r2["ask_depth_usd_25_v2"], r2["ask_depth_usd_25"]))
    check("wave3 depth_usd_25_v2 = bid25 + best ask25",
          abs(r2["depth_usd_25_v2"] - (1000.0 + best25)) < 1e-9, r2["depth_usd_25_v2"])
    check("wave3 depth_surge_v2 neutral without history", r2["depth_surge_v2"] == 1.0)
    for i in range(1, 6):
        st2.build_row(T0 + i * 2000)
    st2.on_orderbook({"b": [["100", "20"]], "a": [], "u": 2}, "delta", now_ms=T0 + 12000)
    r3 = st2.build_row(T0 + 12000)
    check("wave3 depth_surge_v2 tracks the best-level depth",
          abs(r3["depth_surge_v2"] - round((2000.0 + best25) / (1000.0 + best25), 3)) < 1e-9,
          r3["depth_surge_v2"])
    check("wave3 BOOK_V2_COLUMNS map + stored in parquet schema",
          features.BOOK_V2_COLUMNS == {"imb_l1": "imb_l1_v2", "imb_l5": "imb_l5_v2",
                                       "imb_l25": "imb_l25_v2",
                                       "ask_depth_usd_25": "ask_depth_usd_25_v2",
                                       "depth_usd_25": "depth_usd_25_v2",
                                       "depth_surge": "depth_surge_v2"}
          and all(c in features.FEATURE_COLUMNS and c in features.PARQUET_SCHEMA.names
                  for c in features.BOOK_V2_COLUMNS.values()))
    # D9 depth inputs are the BEST level on each side (not hit by the legacy sort)
    check("wave3 bid1_usd / ask1_usd are the best levels",
          r["bid1_usd"] == 100.0 * 1.0 and r["ask1_usd"] == 101.0 * 2.0,
          (r["bid1_usd"], r["ask1_usd"]))
    check("wave3 parity: fix_legacy_liq still treats fv 3 as corrected",
          features.fix_legacy_liq({"liq_long_60s": 1.0, "liq_short_60s": 2.0, "fv": 3})
          == {"liq_long_60s": 1.0, "liq_short_60s": 2.0, "fv": 3})


def t_pair_stale_guard():
    check("wave3 PAIR_STALE_SEC == arena.STALE_POS_SEC",
          float(config.PAIR_STALE_SEC) == arena.STALE_POS_SEC)
    want = {"PAIR_AUTO_LOOKBACK_SEC": 14400, "PAIR_AUTO_MIN_WINDOW_SEC": 3600,
            "PAIR_AUTO_RESELECT_SEC": 3600, "PAIR_AUTO_MAX_PAIRS": 8, "PAIR_AUTO_MIN_CORR": 0.3}
    bad = {k: getattr(config, k, None) for k, v in want.items() if getattr(config, k, None) != v}
    check("wave3 WP-B pair-auto constants", not bad, bad)
    import importlib
    saved = config.PAIR_STALE_SEC
    try:
        config.PAIR_STALE_SEC = 999
        try:
            importlib.reload(arena)
            refused = False
        except RuntimeError:
            refused = True
        check("wave3 arena refuses to import with a mismatched PAIR_STALE_SEC", refused)
    finally:
        config.PAIR_STALE_SEC = saved
        importlib.reload(arena)



def t_entry_features_v2():
    v2 = {"imb_l1_v2": -0.33, "imb_l5_v2": 0.1, "imb_l25_v2": 0.2, "ask_depth_usd_25_v2": 5e4,
          "depth_usd_25_v2": 9e4, "depth_surge_v2": 1.1}
    check("wave3b arena v2 list == features.BOOK_V2_COLUMNS",
          set(arena.ENTRY_FEATURES_V2) == set(features.BOOK_V2_COLUMNS.values()))
    sig = lambda r, p: 1 if r["ts"] == T0 else 0             # noqa: E731
    a = mk_arena([strat("ef_new", sig, hold=2.0)])
    b = mk_arena([strat("ef_old", sig, hold=2.0)])
    with Capture() as cap:
        for k in range(3):
            a.on_rows([frow("AAAUSDT", T0 + 2000 * k, 99.99, 100.01, imb_l1=-0.97, **v2)])
            old_row = frow("AAAUSDT", T0 + 2000 * k, 99.99, 100.01, imb_l1=-0.97)
            for c in v2:
                old_row.pop(c, None)                          # a pre-fv-3 row
            b.on_rows([old_row])
    tn = [t for t in cap.rows if t["strategy"] == "ef_new"]
    to = [t for t in cap.rows if t["strategy"] == "ef_old"]
    fn = tn[0]["features"] if tn else {}
    fo = to[0]["features"] if to else {}
    check("wave3b trade features carry the v2 book columns AND the legacy ones",
          all(abs(fn.get(c, 1e9) - v) < 1e-12 for c, v in v2.items())
          and fn.get("imb_l1") == -0.97 and set(arena.ENTRY_FEATURES) <= set(fn), fn)
    check("wave3b row without v2 columns: v2 absent (not 0.0, not the legacy value)",
          fo and not any(c in fo for c in v2) and fo.get("imb_l1") == -0.97, fo)

    mf = arena.MetaFilter()
    mf.booster = _StubBooster()
    feats = {"imb_l1": -0.97, "imb_l1_v2": -0.33, "ret_5s": 2.0}
    mf.columns, mf.schema, mf.ctx_fn = ["imb_l1", "ret_5s"], 1, None
    mf.prob(feats)
    check("wave3b old model gets the legacy book column", list(mf.booster.last[0]) == [-0.97, 2.0],
          list(mf.booster.last[0]))
    import evolve
    mf.columns, mf.schema, mf.ctx_fn = ["imb_l1_v2", "ret_5s", "ctx_side"], 2, \
        evolve.meta_context_features
    mf.prob(feats, 1, "x", {})
    check("wave3b v2 model gets the v2 value", list(mf.booster.last[0]) == [-0.33, 2.0, 1.0],
          list(mf.booster.last[0]))
    mf.prob({"imb_l1": -0.97, "ret_5s": 2.0}, 1, "x", {})
    x = list(mf.booster.last[0])
    check("wave3b v2 model, trade without v2: training's missing value (0.0), never the legacy one",
          x[0] == 0.0 and x[0] != -0.97, x)



# ------------------------------------------------------------------ review fixes
def _mk_trade(i, strategy="x"):
    return {"ts_open": T0 + i, "ts_close": T0 + i + 1, "strategy": strategy, "symbol": "SPLUSDT",
            "side": 1, "notional_usd": 100.0, "entry_px": 1.0, "exit_px": 1.0, "gross_bps": 0.0,
            "fee_bps": 11.0, "slip_bps": 2.0, "net_bps": -11.0, "net_usd": -0.11, "hold_sec": 0.001,
            "exit_reason": "time", "features": {}, "day": "2026-11-15", "sim_ver": 2,
            "funding_bps": 0.0}


def _clean_ledger():
    ledger.init()
    con = ledger.connect()
    con.execute("DELETE FROM trades")
    con.execute("DELETE FROM strategies")
    con.commit()
    con.close()


def t_review_m1_prune():
    import strategies as S
    _clean_ledger()
    g = [g for g in S.default_genomes() if g["family"] in S.PAIR_FAMILIES][0]
    ledger.upsert_strategy(g["name"], g["family"], g["params"], g["scope"], generation=0,
                           status="active", parent=None, note="review")
    a = arena.Arena()
    a._seeded_at = time.time()                       # no seeding
    a.reload()
    name = g["name"]
    runner = a.pair_runners[name][1]
    pair = runner.pairs[0]
    runner.pos[pair] = {"side": 1, "entry_a": 100.0, "entry_b": 50.0, "ts_open": T0, "best": -1e9}
    k = a._pf_key(name, pair, T0)
    gone = a._pf_key(name, pair, T0 - 1)             # a pair that is no longer open
    leg = {"side": 1, "fund_next": T0 + 16 * 3600000, "fund_src": "feed", "fund_rate_bps": 1.0,
           "funding_bps": 7.5, "fund_n": 1, "fund_feed_n": 1, "fund_grid_n": 0}
    a.pair_fund[k] = {"a": dict(leg), "b": dict(leg, side=-1, funding_bps=0.0)}
    a.pair_fund[gone] = {"a": dict(leg), "b": dict(leg)}
    a._pruned_at = 0                                 # the 30-min prune is due at this reload
    a.reload()
    st = a.pair_fund.get(k)
    check("review M1 real reload + prune keeps an open pair's accrued leg funding",
          pair in a.pair_runners[name][1].pos and st is not None
          and st["a"]["funding_bps"] == 7.5, st)
    check("review M1 prune still drops the funding state of a closed pair", gone not in a.pair_fund)


class _OffRunner:
    pairs = [("AAAUSDT", "BBBUSDT"), ("CCCUSDT", "DDDUSDT")]
    max_open = 1

    def __init__(self):
        self.pos, self.calls, self.windows, self.last_exit = {}, [], {}, {}
        self.blocked, self.last_edge_bps = 0, {}

    def open_positions(self):
        return len(self.pos)

    def on_tick(self, ts, prices, quotes=None, allow_entry=True):
        self.calls.append((ts, allow_entry, None))
        return []


class _BlockRunner(_OffRunner):
    def on_tick(self, ts, prices, quotes=None, allow_entry=True, block_symbols=None):
        self.calls.append((ts, allow_entry, set(block_symbols) if block_symbols else None))
        return []


def t_review_m2_off_universe():
    for cls, label in ((_OffRunner, "runner-level"), (_BlockRunner, "block_symbols seam")):
        r = cls()
        st = {"name": "pp", "family": "pair_arb", "params": {}, "runner": r, "generation": 1,
              "scope": "all"}
        a = mk_arena(pairs=[st])
        a.pair_runners = {"pp": ("s", r)}
        a.on_rows([frow("AAAUSDT", T0, 99.9, 100.1), frow("BBBUSDT", T0, 49.9, 50.1),
                   frow("CCCUSDT", T0, 9.9, 10.1, in_universe=0)])
        first = r.calls[-1]
        for i in range(1, 120):                       # CCC never quoted again (4 min)
            ts = T0 + i * 2000
            a.on_rows([frow("AAAUSDT", ts, 99.9, 100.1), frow("BBBUSDT", ts, 49.9, 50.1)])
        last = r.calls[-1]
        if cls is _OffRunner:
            check("review M2 [%s] blocked while the kept symbol is quoted" % label,
                  first[1] is False, first)
        else:
            check("review M2 [%s] only the touching symbol is blocked, runner may open" % label,
                  first[1] is True and first[2] == {"CCCUSDT"}, first)
        check("review M2 [%s] block expires once the symbol stops being quoted" % label,
              last[1] is True and not last[2] and not a.off_universe, (last, a.off_universe))


def t_review_sub_ack_race():
    import collector
    w = collector.WsWorker("orderbook", lambda: ["orderbook.50.BADUSDT"])

    class WS:
        async def send_str(self, s):
            m = json.loads(s)

            async def ack():
                await asyncio.sleep(0.02)            # ack arrives while _send sleeps
                w.handle({"op": "subscribe", "success": False, "ret_msg": "bad",
                          "req_id": m["req_id"]})
            asyncio.get_running_loop().create_task(ack())

    async def main():
        await w._send(WS(), "subscribe", ["orderbook.50.BADUSDT"])
        await asyncio.sleep(0.1)
    asyncio.run(main())
    check("review minor1 rejection acked during the send pause is not undone",
          "orderbook.50.BADUSDT" in w.rejected and "orderbook.50.BADUSDT" not in w.subscribed,
          (w.rejected, w.subscribed))


def t_review_in_universe_stored():
    import collector
    import pyarrow.parquet as pq
    check("review minor2 in_universe stored (int8) but not a feature column",
          "in_universe" in features.PARQUET_SCHEMA.names
          and str(features.column_type("in_universe")) == "int8"
          and "in_universe" not in features.FEATURE_COLUMNS)
    ticks = os.path.join(BASE, "ticks_inuni")
    shutil.rmtree(ticks, ignore_errors=True)
    saved = (config.TICKS, collector.buffers)
    try:
        config.TICKS = ticks
        collector.buffers = [dict(frow("AAAUSDT", T0, 1.0, 1.1), in_universe=1),
                             dict(frow("OLDUSDT", T0, 1.0, 1.1), in_universe=0),
                             frow("NEWUSDT", T0, 1.0, 1.1)]      # no flag -> null
        collector.flush_buffer(force=True)
        d = os.path.join(ticks, os.listdir(ticks)[0])
        t = pq.read_table(os.path.join(d, os.listdir(d)[0]))
        got = dict(zip(t.column("symbol").to_pylist(), t.column("in_universe").to_pylist()))
        check("review minor2 parquet keeps 1 / 0 / null", got == {"AAAUSDT": 1, "OLDUSDT": 0,
                                                                  "NEWUSDT": None}, got)
    finally:
        config.TICKS, collector.buffers = saved[0], []
    n = features.null_column("fv", 3)
    check("review minor6 typed null helper", str(n.type) == "int16" and n.null_count == 3
          and str(features.column_type("imb_l1_v2")) == "double"
          and str(features.column_type("no_such_col")) == "double")


def t_review_restart_slip():
    _clean_ledger()
    path = os.path.join(BASE, "state", "pos_slip.json")
    a = mk_arena([strat("q1", lambda r, p: 0), strat("q2", lambda r, p: 0)])
    a.seen_ts = T0 + 10000
    base_pos = {"entry_px": 100.0, "ts_open": T0, "best": -1e9, "generation": 1, "features": {},
                "sim_ver": 2, "slip_entry_bps": 1.0}
    a.pos["AAAUSDT"] = {"q1": dict(base_pos, side=1)}
    a.pos["NOQUSDT"] = {"q2": dict(base_pos, side=1)}
    a.last_quote["AAAUSDT"] = (99.0, 99.2, T0 + 10000)
    a._last_row["AAAUSDT"] = frow("AAAUSDT", T0 + 10000, 99.0, 99.2, bid1_usd=500.0, ask1_usd=500.0)
    a.last_px["NOQUSDT"] = 98.0                       # mid only, no book
    a.save_positions(path)
    with open(path) as f:
        snap = json.load(f)
    check("review minor4 snapshot no longer carries unbooked trades", "unbooked" not in snap)
    b = mk_arena([strat("q1", lambda r, p: 0), strat("q2", lambda r, p: 0)])
    b.restore_positions(path, now_ms=snap["ts"] + 2 * 3600 * 1000)
    by = {t["strategy"]: t for t in b.pending}
    s_q = config.SLIP_BPS_FIXED + config.SLIP_IMPACT_BPS_PER_DEPTH * 100.0 / 500.0
    q1, q2 = by.get("q1"), by.get("q2")
    check("review minor3 restart exit with a quote pays the live D9 slip",
          q1 and abs(q1["exit_px"] - 99.0 * (1 - s_q / 1e4)) < 1e-9
          and abs(q1["slip_bps"] - (1.0 + s_q)) < 1e-9, q1)
    check("review minor3 restart exit without a quote: fixed slip charged == recorded",
          q2 and abs(q2["exit_px"] - 98.0 * (1 - config.SLIP_BPS_FIXED / 1e4)) < 1e-9
          and abs(q2["slip_bps"] - (1.0 + config.SLIP_BPS_FIXED)) < 1e-9, q2)


def t_review_spill_incremental():
    _clean_ledger()
    a = mk_arena()
    real = ledger.insert_trades

    def down(rows, timeout=None):
        raise sqlite3.OperationalError("database is locked")

    def lines():
        if not os.path.exists(arena.SPILL_PATH):
            return 0
        with open(arena.SPILL_PATH) as f:
            return sum(1 for _ in f)

    saved_cap = config.PENDING_TRADES_MAX
    try:
        if os.path.exists(arena.SPILL_PATH):
            os.remove(arena.SPILL_PATH)
        ledger.insert_trades = down
        a.pending = [_mk_trade(i) for i in range(3000)]
        a._flush_trades()
        check("review minor4 failed insert keeps every trade and appends them once to disk",
              len(a.pending) == 3000 and lines() == 3000, (len(a.pending), lines()))
        a._flush_trades()
        check("review minor4 a repeated failure does not re-append", lines() == 3000, lines())
        config.PENDING_TRADES_MAX = 1000
        a.pending += [_mk_trade(5000 + i) for i in range(10)]
        a._flush_trades()
        check("review minor4 only new rows appended; memory capped to rows already on disk",
              lines() == 3010 and len(a.pending) == 1000, (lines(), len(a.pending)))
        ledger.insert_trades = real                   # the ledger is back
        a._flush_trades()
        con = ledger.connect()
        n = con.execute("SELECT COUNT(*) FROM trades WHERE strategy='x'").fetchone()[0]
        con.close()
        check("review minor4 recovery books every trade exactly once (incl. dropped ones)",
              n == 3010 and not a.pending and not os.path.exists(arena.SPILL_PATH), n)
    finally:
        ledger.insert_trades = real
        config.PENDING_TRADES_MAX = saved_cap


def t_review_index_and_migration():
    path = os.path.join(BASE, "db", "old_noinit.sqlite")
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(path + suf):
            os.remove(path + suf)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY AUTOINCREMENT, ts_open INTEGER NOT NULL,"
                " ts_close INTEGER, strategy TEXT NOT NULL, symbol TEXT NOT NULL, side INTEGER NOT NULL,"
                " notional_usd REAL, entry_px REAL, exit_px REAL, gross_bps REAL, fee_bps REAL,"
                " slip_bps REAL, net_bps REAL, net_usd REAL, hold_sec REAL, exit_reason TEXT,"
                " generation INTEGER DEFAULT 0, features TEXT, meta_prob REAL, day TEXT)")
    con.commit()
    con.close()
    saved = config.DB_PATH
    try:
        config.DB_PATH = path
        ledger._MIGRATED.discard(os.path.abspath(path))
        ok = True
        try:
            ledger.insert_trades([_mk_trade(1, "nomig")])      # no init() in this process
        except Exception as exc:                                 # noqa: BLE001
            ok = repr(exc)
        con = sqlite3.connect(path)
        got = con.execute("SELECT sim_ver, funding_src FROM trades WHERE strategy='nomig'").fetchall()
        idx = {r[1] for r in con.execute("PRAGMA index_list(trades)")}
        con.close()
        check("review minor5 insert_trades migrates an old ledger it was never init()-ed on",
              ok is True and got == [(2, None)], (ok, got))
        check("review minor4 ts_open index created by the guarded migration",
              "idx_trades_open" in idx, idx)
    finally:
        config.DB_PATH = saved


def t_review_reload_pend_count():
    import strategies as S
    _clean_ledger()
    g = [g for g in S.default_genomes() if g["family"] in S.SIGNALS][0]
    ledger.upsert_strategy(g["name"], g["family"], g["params"], g["scope"], generation=0,
                           status="active", parent=None, note="review")
    a = arena.Arena()
    a._seeded_at = time.time()
    a.reload()
    a.pend["AAAUSDT"] = {g["name"]: {"side": 1, "sig_ts": T0, "rows_left": 1, "generation": 0,
                                     "features": {}, "levels": None}}
    a.reload()
    check("review minor5 reload counts a queued entry in open_count",
          a.open_count.get(g["name"]) == 1, a.open_count.get(g["name"]))



def t_review_pair_entry_features():
    def run(close_ts, snapshot_restart=False):
        r = FundPairRunner(close_ts=close_ts)
        st = {"name": "pfe", "family": "pair_arb", "params": {}, "runner": r, "generation": 1,
              "scope": "all"}
        a = mk_arena(pairs=[st])
        a.pair_runners = {"pfe": ("s", r)}
        last = T0 + 2000 * 3
        for k, ts in enumerate((T0, T0 + 2000, T0 + 4000, T0 + 6000)):
            if snapshot_restart and ts > T0 + 2000:
                break
            imb = 0.5 if k == 0 else -0.9                 # entry row vs later rows
            for sym, b, kk in (("AAAUSDT", 99.9, 100.1), ("BBBUSDT", 49.9, 50.1)):
                a._last_row[sym] = frow(sym, ts, b, kk, imb_l1=imb, ret_5s=1.0 + k)
                a.last_px[sym] = (b + kk) / 2.0
                a.last_quote[sym] = (b, kk, ts)
                a.sym_last_ts[sym] = ts
            a._pair_step(ts)
        if not snapshot_restart:
            return [t for t in a.pending if t["strategy"] == "pfe"]
        path = os.path.join(BASE, "state", "pos_pairfeat.json")
        a.seen_ts = last
        a.save_positions(path)
        b = mk_arena()
        b.restore_positions(path, now_ms=json.load(open(path))["ts"] + 1000)
        return [t for t in b.pending if t["strategy"] == "pfe"]
    t = run(T0 + 6000)
    f = t[0]["features"] if t else {}
    check("review pair trade stores the ENTRY row's features (no outcome leak)",
          t and f.get("imb_l1") == 0.5 and f.get("ret_5s") == 1.0, f)
    t2 = run(T0 + 10 ** 9, snapshot_restart=True)
    f2 = t2[0]["features"] if t2 else {}
    check("review pair entry features survive the position snapshot (restart exit)",
          t2 and t2[0]["exit_reason"] == "restart" and f2.get("imb_l1") == 0.5, (t2[:1], f2))


def t_review_stale_fill_after_stall():
    sig = lambda r, p: 1 if r["ts"] == T0 else 0             # noqa: E731
    a = mk_arena([strat("stall", sig, hold=1e6)])
    with Capture():
        a.on_rows([frow("AAAUSDT", T0, 99.99, 100.01)])
        # the whole feed stalls 60 s: no tick in between, so _expire_pending never ran
        a.on_rows([frow("AAAUSDT", T0 + 60000, 99.99, 100.01)])
    check("review stale pending order after a feed stall is cancelled, not filled",
          not a.pos.get("AAAUSDT") and not a.pend.get("AAAUSDT")
          and a.open_count.get("stall", 0) == 0 and a.entries_cancelled == 1,
          (a.pos, a.pend, a.open_count, a.entries_cancelled))
    b = mk_arena([strat("edge", sig, hold=1e6)])
    wait = config.FILL_MAX_WAIT_SEC * 1000.0 + config.SNAPSHOT_SEC * 1000.0
    with Capture():
        b.on_rows([frow("AAAUSDT", T0, 99.99, 100.01)])
        b.on_rows([frow("AAAUSDT", T0 + wait, 99.99, 100.01)])     # exactly at the limit
    check("review fill at exactly max_wait + one snapshot still fills (replay rule)",
          "edge" in (b.pos.get("AAAUSDT") or {}), b.pos)
    c = mk_arena([strat("again", lambda r, p: 1, hold=1e6)])
    with Capture():
        c.on_rows([frow("AAAUSDT", T0, 99.99, 100.01)])
        c.on_rows([frow("AAAUSDT", T0 + 60000, 99.99, 100.01)])
    o = (c.pend.get("AAAUSDT") or {}).get("again")
    check("review cancelled-stale row may signal a new entry (replay falls through)",
          o is not None and o["sig_ts"] == T0 + 60000 and not c.pos.get("AAAUSDT")
          and c.open_count.get("again") == 1, (o, c.pos, c.open_count))


def main():
    for name, fn in (("E2 liquidation side", t_liq_sign), ("B2 book integrity", t_book_integrity),
                     ("B1 stale book", t_book_fresh), ("B1 rolling gap", t_roll_gap),
                     ("B16 per-day flush", t_flush_per_day), ("B15 cadence", t_cadence),
                     ("B13/B14 universe", t_universe), ("B16 subscribe reject", t_sub_reject),
                     ("E17 bybit retries", t_bybit_retries), ("I16 ledger", t_ledger),
                     ("B3/B6 delayed fill + exit slip", t_delayed_fill_and_exit_slip),
                     ("B3 pending slots", t_pending_slots),
                     ("B3 no exit on fill row", t_vec_no_exit_on_fill_row),
                     ("B7 funding", t_funding), ("B7 funding resync", t_funding_resync),
                     ("follow-up trail_hit", t_trail_hook),
                     ("follow-up stale re-entry", t_stale_reentry_hook),
                     ("D4 pair funding", t_pair_funding),
                     ("D8 keep held (arena)", t_universe_keep_arena),
                     ("D8 keep held (collector)", t_universe_keep_collector),
                     ("D9 slippage", t_slippage_d9), ("WP-C meta filter", t_meta_filter),
                     ("D5/WP-C config", t_config_wave2),
                     ("wave3 book v2 columns", t_book_v2),
                     ("wave3b entry features v2", t_entry_features_v2),
                     ("review M1 prune", t_review_m1_prune),
                     ("review M2 off-universe", t_review_m2_off_universe),
                     ("review minor1 ack race", t_review_sub_ack_race),
                     ("review minor2/6 in_universe + nulls", t_review_in_universe_stored),
                     ("review minor3 restart slip", t_review_restart_slip),
                     ("review minor4 spill", t_review_spill_incremental),
                     ("review minor4/5 index + migration", t_review_index_and_migration),
                     ("review minor5 reload pend", t_review_reload_pend_count),
                     ("review pair entry features", t_review_pair_entry_features),
                     ("review stale fill after stall", t_review_stale_fill_after_stall),
                     ("wave3 pair stale guard", t_pair_stale_guard),
                     ("B4/B8 pair seam", t_pair_budget_and_quotes),
                     ("B5 restart persistence", t_restart_persistence),
                     ("B12 isolation", t_close_path_isolation),
                     ("B16 unbooked trades", t_unbooked_not_dropped), ("B14 prune", t_prune)):
        section(name, fn)
    print("\n%d checks, %d failed" % (N[0], len(FAILS)))
    if FAILS:
        print("FAILED:", FAILS)
        return 1
    print("test_upg_a: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
