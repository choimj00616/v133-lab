#!/usr/bin/env python3
"""WP-D upgrade tests (audit section 8: feeder / recorders), synthetic data only.

No network, no server data and no V133 checkout: the ``ind_local`` modules the
feeder imports are replaced by small stubs before ``v133_feeder`` is imported.

    cd src && python test_upg_d.py          # exit 0 = all pass

``UPG_D_SRC=<dir>`` puts another copy of the WP-D files first on sys.path (used
to show that the tests fail on the pre-fix code).
"""
import asyncio
import datetime as dt
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="upg_d_")
os.environ.setdefault("EVO_BASE", os.path.join(TMP, "base"))
os.environ.setdefault("V133_BASE", os.environ["EVO_BASE"])
os.environ["V133_LOCAL_DIR"] = os.path.join(TMP, "local")
os.environ["V133_G3_CACHE"] = os.path.join(TMP, "cache_g3")
os.environ["V133_KLINE_DIR"] = os.path.join(TMP, "klines")
os.environ["V133_REPO_SERVER"] = os.path.join(TMP, "v133_repo", "server")
sys.path.insert(0, HERE)
if os.environ.get("UPG_D_SRC"):
    sys.path.insert(0, os.environ["UPG_D_SRC"])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ------------------------------------------------------------- ind_local stubs
_TF = {"1": 60_000, "3": 180_000, "5": 300_000, "15": 900_000, "30": 1_800_000, "60": 3_600_000,
       "120": 7_200_000, "240": 14_400_000, "360": 21_600_000, "720": 43_200_000,
       "D": 86_400_000, "W": 604_800_000, "3D": 259_200_000}
_SRC = {"1": "1", "3": "1", "5": "5", "15": "15", "30": "15", "60": "60", "120": "60", "240": "240",
        "360": "60", "720": "240", "D": "D", "W": "D", "3D": "D"}


def _resample(df, res):
    p = _TF[res]
    off = 4 * 86_400_000 if res == "W" else 0
    k = (df.t.values - off) // p * p + off
    g = df.assign(k=k).groupby("k", sort=True)
    out = g.agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"),
                turnover=("turnover", "sum")).reset_index().rename(columns={"k": "t"})
    return out[["t", "o", "h", "l", "c", "v", "turnover"]]


def _mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


FAKE = {}                         # indicator id -> stub module (filled per test)
_pkg = _mod("ind_local")
_pkg.__path__ = []
_mod("ind_local.g1_common", resample=_resample, decode_series=lambda s: (None, {}, {}), SRC=_SRC, TF_MS=_TF)
_mod("ind_local._common", load_bars=None, LM="", to_full=lambda s: s, to_base=lambda s: s[:-4])
_mod("ind_local.g3lib_common", CACHE="", LIQ_DIR="", FLOW_WS_DIR="", _alive=None, spawn_worker=None)
_mod("ind_local.g3lib_flow", FLOW_DIR="", load_ws=None)
_mod("ind_local.registry_g1", REGISTRY=FAKE)
_mod("ind_local.registry_g2", REGISTRY={})
_mod("ind_local.registry_g3", REGISTRY={})

import config  # noqa: E402
config.ensure_dirs()
import v133_feeder as VF  # noqa: E402
import feedrec as FR  # noqa: E402
import flowbackfill as FB  # noqa: E402
from mh import l2rec as L2  # noqa: E402

VF.MODULES = FAKE                 # the module-level copy was built from the (empty) registries
logging.getLogger("v133_feeder").setLevel(logging.ERROR)
logging.getLogger("feedrec").setLevel(logging.ERROR)
logging.getLogger("l2rec").setLevel(logging.CRITICAL)

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  -- %s" % (detail,)))


def run(fn):
    try:
        fn()
    except Exception as exc:                                       # noqa: BLE001
        import traceback
        traceback.print_exc()
        check(fn.__name__ + " (crashed)", False, repr(exc))


# ------------------------------------------------------------- helpers
P5 = 300_000


def bars_until(last_t, n=40, period=P5, close=100.0):
    t = [last_t - (n - 1 - i) * period for i in range(n)]
    return pd.DataFrame({"t": np.array(t, "int64"), "o": close, "h": close * 1.001, "l": close * 0.999,
                         "c": close, "v": 1.0, "turnover": 1e6})


class StubMod:
    def __init__(self, res, fn):
        self.RES = list(res)
        self.fn = fn
        self.calls = 0

    def compute(self, sym, res, bars, ctx):
        self.calls += 1
        return self.fn(sym, res, ctx)


def bare_feeder(loader=None, store=None):
    f = object.__new__(VF.Feeder)
    f.last_bar, f.failed_bar, f.events = {}, {}, {}
    f.stats = {"errors": {}, "events": {}}
    f.symbols = ["BTCUSDT"]
    f.loader = loader
    if store is not None:
        f.store = store
    f.cycle_n = 0
    f.started = time.time()
    f.last_walls = time.time()
    return f


def live_votes(f, sym, src):
    return [v for v in f.events.get(sym, []) if v["src"] == src]


# ======================================================== feeder E1 / restart
def test_e1_marker_time_and_dedupe():
    """One marker seen on three consecutive bars -> one vote, timed by its own bar."""
    FAKE.clear()
    now = time.time()
    bar0 = (int(now * 1000) // P5 - 1) * P5                # last closed 5m bar
    mk_t = bar0 - P5                                       # marker on the bar before
    state = {"last": bar0}
    FAKE["ult_beam"] = StubMod(["5"], lambda s, r, c: {"markers": [{"time": mk_t // 1000, "plot": "blue"}]})
    f = bare_feeder(loader=lambda full, res, end_ms=None: bars_until(state["last"]))
    VF.FEEDREC_STATUS_PATH = os.path.join(TMP, "no_feedrec_status.json")
    for k in range(3):
        f.compute_res("5", now + k * 300)
        state["last"] = bar0 + (k + 1) * P5
    vs = live_votes(f, "BTCUSDT", "ult_beam")
    check("E1 one vote for a marker seen on 3 bars", len(vs) == 1, [(v.get("t0"), v.get("exp")) for v in vs])
    if vs:
        v = vs[0]
        check("E1 vote t0 = close of the marker's bar", v["t0"] == mk_t + P5, (v["t0"], mk_t + P5))
        check("E1 expiry relative to the marker bar", abs(v["exp"] - (mk_t + P5 + v["ttl"] * 1000)) < 1,
              v["exp"])
    check("E1 events_by_source counts the marker once", f.stats["events"].get("ult_beam") == 1,
          f.stats["events"])


def test_e1_restart_old_marker_not_fresh():
    """After a restart a marker older than its ttl must not be published as a fresh vote."""
    FAKE.clear()
    now = time.time()
    old_last = (int(now * 1000) // P5 - 1) * P5 - 24 * 12 * P5     # a day old
    FAKE["ult_beam"] = StubMod(["5"], lambda s, r, c: {"markers": [{"time": old_last // 1000, "plot": "yellow"}]})
    f = bare_feeder(loader=lambda full, res, end_ms=None: bars_until(old_last))
    f.compute_res("5", now)
    vs = live_votes(f, "BTCUSDT", "ult_beam")
    check("E1 day-old marker is not re-stamped as fresh", not vs, [(v.get("t0"), v.get("exp")) for v in vs])
    doc = f.build_feed(int(time.time() * 1000))
    check("E1 no feed entry from the stale marker", "BTCUSDT" not in doc["signals"], doc["signals"])


def test_e1_future_marker_ignored():
    b = bars_until(1_794_640_000_000)
    last_s = int(b.t.iloc[-1]) // 1000
    p = {"markers": [{"time": last_s, "plot": "buy"}, {"time": last_s + 1200, "plot": "buy_in"}]}
    v = VF.ex_alt_hexagon(p, b, "5")
    check("E1 alt_hexagon: the +1200 s '_in' copy does not replace the event marker",
          len(v) == 1 and v[0]["w"] == 0.46 and v[0]["why"].startswith("buy@"), v)


def test_bubble_event_time():
    b = bars_until(1_794_640_200_000)                     # 5m-aligned like real bars
    te_s = int(b.t.iloc[-1]) // 1000 + 17.5
    v = VF.ex_bubble({"bubbles": {"list": [[te_s, 100.0, 1, 8_000_000, 5, 90]]}}, b, "5")
    st = VF.Feeder.stamp_votes(v, "bubble", "5", int(b.t.iloc[-1]), b) if hasattr(VF.Feeder, "stamp_votes") else v
    bar = int(b.t.iloc[-1])
    check("E1 bubble vote timed by the close of the cluster's bar", st and st[0].get("t0") == bar + P5
          and st[0].get("te") == int(te_s * 1000), st)
    # 15m: a cluster in the first second of the bar must still be alive after the bar closes
    b15 = bars_until(1_794_640_000_000 // 900_000 * 900_000, period=900_000)
    t15 = int(b15.t.iloc[-1])
    v = VF.ex_bubble({"bubbles": {"list": [[t15 / 1000 + 1, 100.0, 1, 8_000_000, 5, 90]]}}, b15, "15")
    st = VF.Feeder.stamp_votes(v, "bubble", "15", t15, b15) if hasattr(VF.Feeder, "stamp_votes") else v
    check("E1 early-in-bar 15m bubble not dead on arrival", st and st[0].get("exp", 0) >= t15 + 900_000 + 600_000,
          st)


# ======================================================== feeder E4 / E9
def _cycle_harness(compute_delay=0.25):
    d = os.path.join(TMP, "cyc_%d" % int(time.time() * 1e6))
    os.makedirs(d)
    VF.FEED_PATH = os.path.join(d, "feed.json")
    VF.STATUS_PATH = os.path.join(d, "status.json")
    VF.HISTORY_PATH = os.path.join(d, "hist.jsonl")
    f = bare_feeder(loader=lambda *a, **k: bars_until(1_794_640_000_000))
    f.store = types.SimpleNamespace(bars={}, flush=lambda: None, get=lambda *a: None)
    f.universe = lambda: ["BTCUSDT"]
    f.refresh_klines = lambda tfs, now_ms: 0

    def slow(res, now):
        time.sleep(compute_delay / 7.0)
        return 0
    f.compute_res = slow
    f.compute_walls = lambda now: 0
    return f, d


def test_e4_publish_timestamp():
    f, d = _cycle_harness(0.35)
    t_start = int(time.time() * 1000)
    f.cycle()
    doc = json.load(open(VF.FEED_PATH, encoding="utf-8"))
    check("E4 feed ts stamped after compute (not at cycle start)", doc["ts"] - t_start >= 300,
          doc["ts"] - t_start)
    line = json.loads(open(VF.HISTORY_PATH, encoding="utf-8").readline())
    check("E4/rule7 history line carries vote-time version vt=2", line.get("vt") == 2, line)


def test_e9_history_retention_and_warning():
    f, d = _cycle_harness(0.0)
    old = int((time.time() - 100 * 3600) * 1000)
    with open(VF.HISTORY_PATH, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": old, "signals": {}}) + "\n")
    f.last_history_prune = time.time() - 2 * 3600          # process has been up for a while
    f.started = time.time() - 2 * 3600
    f.cycle()
    lines = [json.loads(x) for x in open(VF.HISTORY_PATH, encoding="utf-8") if x.strip()]
    check("E9 72 h retention enforced while running", all(x["ts"] != old for x in lines), lines[:2])

    caught = []

    class H(logging.Handler):
        def emit(self, rec):
            caught.append(rec)
    h = H(level=logging.WARNING)
    VF.log.addHandler(h)
    lvl = VF.log.level
    VF.log.setLevel(logging.WARNING)
    VF.log.propagate = False
    VF.HISTORY_PATH = os.path.join(d, "no_such_dir", "hist.jsonl")
    f.append_history({"ts": 1, "signals": {}})
    VF.log.removeHandler(h)
    VF.log.setLevel(lvl)
    VF.log.propagate = True
    check("E9 history append failure logged at WARNING", any(r.levelno >= logging.WARNING for r in caught),
          [r.getMessage() for r in caught])


# ======================================================== feeder E8 / E14
def test_e8_store_must_have_bar():
    store = VF.KlineStore()
    now = time.time()
    want = (int(now * 1000) // P5 - 1) * P5
    store.bars[("BTCUSDT", "5")] = bars_until(want - P5)          # refresh failed: one bar behind
    f = bare_feeder(loader=lambda *a, **k: bars_until(want - P5), store=store)
    FAKE.clear()
    FAKE["ult_beam"] = StubMod(["5"], lambda s, r, c: {"markers": []})
    f.compute_res("5", now)
    check("E8 bar not marked computed when the store lacks it", ("BTCUSDT", "5") not in f.last_bar,
          f.last_bar)
    check("E8 indicator not run on stale bars", FAKE["ult_beam"].calls == 0, FAKE["ult_beam"].calls)
    store.bars[("BTCUSDT", "5")] = bars_until(want)
    f.compute_res("5", now)
    check("E8 bar computed once the store has it", f.last_bar.get(("BTCUSDT", "5")) == want, f.last_bar)


def test_e8_clock_skew():
    period = 60_000
    t0 = 1_794_640_020_000 // period * period
    server = t0 + 45_000                       # exchange: bar t0 still forming
    local = t0 + 61_000                        # local clock 16 s fast
    rows = np.array([[t0 - period, 1, 1, 1, 1, 1, 1], [t0, 1, 1, 1, 1, 1, 1]], dtype="float64")

    def fake_fetch(full, tf, limit=1000, end=None, meta=None):
        if meta is not None:
            meta["server_ms"] = server
        return rows.copy()
    saved = VF.fetch_page
    VF.fetch_page = fake_fetch
    try:
        st = VF.KlineStore()
        st.bars[("XUSDT", "1")] = pd.DataFrame(rows[:1], columns=VF.COLS).astype({"t": "int64"})
        st.bars[("XUSDT", "1")].loc[0, "t"] = t0 - 2 * period
        st.refresh("XUSDT", "1", local)
        last = int(st.bars[("XUSDT", "1")].t.iloc[-1])
    finally:
        VF.fetch_page = saved
    check("E8 forming bar rejected when the local clock runs ahead", last == t0 - period, (last, t0))


def test_e14_weekly_alignment_and_resolutions():
    f = bare_feeder()
    now = dt.datetime(2026, 11, 19, 12, tzinfo=dt.timezone.utc).timestamp()     # a Thursday
    due = f.due("W", now)
    ok = bool(due) and dt.datetime.fromtimestamp(due[0][1] / 1000, dt.timezone.utc).weekday() == 0
    check("E14 weekly bar is Monday-aligned (as g1_common.resample)", ok, due)
    store = VF.KlineStore()
    store.bars[("BTCUSDT", "15")] = bars_until(1_794_640_200_000 // 900_000 * 900_000, n=20, period=900_000)
    out = VF.Loader(store)("BTCUSDT", "30")
    check("E14 derived resolution 30 served (was empty)", len(out) > 0, len(out))


# ======================================================== feeder E5 / E16
def test_e5_flow_waits_for_recorder():
    FAKE.clear()
    now = time.time() // 300 * 300 + 5            # 5 s into a 5m bar: now+40 stays in it
    bar = (int(now * 1000) // P5 - 1) * P5
    FAKE["delta"] = StubMod(["5"], lambda s, r, c: {"series": {}})
    FAKE["ult_beam"] = StubMod(["5"], lambda s, r, c: {"markers": []})
    st_path = os.path.join(TMP, "feedrec_status_e5.json")
    VF.FEEDREC_STATUS_PATH = st_path
    with open(st_path, "w") as fh:
        json.dump({"ts": int(time.time() * 1000), "flow_flushed_through_ms": bar + P5 - 30_000}, fh)
    f = bare_feeder(loader=lambda *a, **k: bars_until(bar))
    f.compute_res("5", now)
    check("E5 flow indicator not computed before the recorder flushed the bar",
          FAKE["delta"].calls == 0, FAKE["delta"].calls)
    check("E5 other indicators of the bar still computed", FAKE["ult_beam"].calls == 1, FAKE["ult_beam"].calls)
    with open(st_path, "w") as fh:
        json.dump({"ts": int(time.time() * 1000), "flow_flushed_through_ms": bar + P5 + 2_000}, fh)
    f.flow_state["read"] = 0.0
    f.compute_res("5", now + 20)
    check("E5 flow indicator computed once the bar is on disk", FAKE["delta"].calls == 1, FAKE["delta"].calls)
    f.compute_res("5", now + 40)
    check("E5 ... and only once", FAKE["delta"].calls == 1, FAKE["delta"].calls)


def test_e16_failing_indicator_surfaced():
    FAKE.clear()

    def boom(s, r, c):
        raise IndexError("synthetic")
    FAKE["ult_beam"] = StubMod(["5"], boom)
    FAKE["prism"] = StubMod(["5"], lambda s, r, c: {"markers": []})
    f = bare_feeder(loader=lambda *a, **k: bars_until(1_794_640_000_000))
    f.symbols = ["BTCUSDT"]
    VF.FEEDREC_STATUS_PATH = os.path.join(TMP, "no_status.json")
    base = time.time() // 300 * 300 + 5
    f.compute_res("5", base)
    f.compute_res("5", base + 30)                         # same bar, next cycle
    check("E16 failed indicator retried alone on the same bar", FAKE["ult_beam"].calls == 2
          and FAKE["prism"].calls == 1, (FAKE["ult_beam"].calls, FAKE["prism"].calls))
    for k in range(1, 6):
        f.compute_res("5", base + k * 300)
    deg, pairs = f.degraded() if hasattr(f, "degraded") else ([], {})
    check("E16 persistently failing indicator listed as degraded", "ult_beam" in deg, (deg, pairs))
    n = FAKE["ult_beam"].calls
    f.compute_res("5", base + 5 * 300 + 30)
    check("E16 degraded pair not retried within the bar", FAKE["ult_beam"].calls == n, (FAKE["ult_beam"].calls, n))


# ======================================================== feeder E15
def test_e15_dependency_check():
    ok = hasattr(VF, "check_dependency")
    check("E15 check_dependency exists", ok)
    if not ok:
        return
    FAKE.clear()
    dep = VF.check_dependency(modules={}, commit="0000000")
    check("E15 missing indicators reported (warning)",
          any("not in the registries" in p for p in dep.get("warnings", dep["problems"])), dep)
    dep = dict(dep, problems=["ind_local.g3lib_flow.load_ws missing"])
    check("E15 commit mismatch flagged", dep["commit_ok"] is False, dep)
    saved = VF.check_dependency
    VF.check_dependency = lambda: dep
    try:
        try:
            VF.assert_dependency()
            raised = False
        except SystemExit as e:
            raised = "not usable" in str(e)
    finally:
        VF.check_dependency = saved
    check("E15 start-up refuses an unusable checkout with a clear error", raised)
    g = os.path.join(TMP, "v133_repo", ".git")
    os.makedirs(os.path.join(g, "refs", "heads"), exist_ok=True)
    open(os.path.join(g, "HEAD"), "w").write("ref: refs/heads/main\n")
    open(os.path.join(g, "refs", "heads", "main"), "w").write("d159026abcdef\n")
    check("E15 commit read from the checkout's .git", VF.repo_commit() == "d159026abcdef", VF.repo_commit())


# ======================================================== feedrec
def _fr_dirs(tag):
    d = os.path.join(TMP, "fr_" + tag)
    FR.FLOW_DIR = os.path.join(d, "engine", "flow", "data")
    FR.LIQ_DIR = os.path.join(d, "engine", "liq", "data")
    FR.SYMS_PATH = os.path.join(d, "engine", "flow", "syms.txt")
    FR.GAPS_PATH = os.path.join(d, "engine", "flow", "rec_gaps.jsonl")
    FR.ARCHIVE_DIR = os.path.join(d, "cache_g3", "flow")
    FR.UNIVERSE_PATH = os.path.join(d, "universe.json")
    for p in (FR.FLOW_DIR, FR.LIQ_DIR, FR.ARCHIVE_DIR):
        os.makedirs(p, exist_ok=True)
    FR.state.clear()
    if hasattr(FR, "pending"):
        FR.pending[:] = []
    if hasattr(FR, "retained"):
        FR.retained.clear()
    FR.universe = []
    return d


def _trade(agg, ts, px=100.0, q=1.0, side="Buy"):
    agg.on_trade({"T": ts, "v": str(q), "p": str(px), "S": side})


def test_e3_universe_follow():
    _fr_dirs("e3")
    json.dump({"symbols": ["AUSDT", "BUSDT"]}, open(FR.UNIVERSE_PATH, "w"))
    day1 = int(dt.datetime(2026, 11, 20, 10, tzinfo=dt.timezone.utc).timestamp() * 1000)
    FR.sync_universe(day1) if FR.sync_universe.__code__.co_argcount else FR.sync_universe()
    _trade(FR.state["BUSDT"], day1)
    json.dump({"symbols": ["AUSDT", "CUSDT"]}, open(FR.UNIVERSE_PATH, "w"))
    FR.sync_universe(day1 + 1000) if FR.sync_universe.__code__.co_argcount else FR.sync_universe()
    check("E3 new symbol gets an aggregator", "CUSDT" in FR.state, sorted(FR.state))
    syms = open(FR.SYMS_PATH, encoding="utf-8").read().split() if os.path.exists(FR.SYMS_PATH) else []
    check("E3 syms.txt rewritten on universe change", "C" in syms, syms)
    if hasattr(FR, "recorded_symbols"):
        try:
            rec = FR.recorded_symbols(day1 + 1000)
        except TypeError:
            rec = FR.recorded_symbols()
    else:
        rec = FR.universe
    check("E3 a leaving symbol is recorded until its UTC day ends", "BUSDT" in rec and "BUSDT" in FR.state, rec)
    FR.sync_universe(day1 + 86_400_000) if FR.sync_universe.__code__.co_argcount else FR.sync_universe()
    pend = getattr(FR, "pending", [])
    check("E3 ... then dropped with its unsaved data queued for writing",
          "BUSDT" not in FR.state and any(s["sym"] == "BUSDT" for s in pend), (sorted(FR.state), len(pend)))
    check("E3 periodic universe loop exists", hasattr(FR, "universe_loop"))
    topics = ["publicTrade.%s" % s for s in FR.universe]
    check("E3 trade topics follow the new universe", "publicTrade.CUSDT" in topics, topics)


def test_e10_offloop_write_and_gaps():
    _fr_dirs("e10")
    ok = hasattr(FR, "flush_parquet_once")
    check("E10 parquet flush round exists", ok)
    if not ok:
        return
    agg = FR.state.setdefault("AUSDT", FR.SymbolAgg("AUSDT"))
    _trade(agg, int(time.time() * 1000))
    seen = []
    saved = FR.write_many

    def spy(snaps):
        seen.append(threading.current_thread() is threading.main_thread())
        return saved(snaps)
    FR.write_many = spy
    try:
        okn, bad = asyncio.run(FR.flush_parquet_once())
    finally:
        FR.write_many = saved
    check("E10 parquet written outside the event-loop thread", seen == [False], seen)
    check("E10 file on disk", okn == 1 and os.path.exists(os.path.join(FR.FLOW_DIR, "floww_m_AUSDT_%s.parquet"
                                                                       % agg.day)), (okn, bad))
    check("E5 recorder publishes flushed-through time", FR.flushed_through_ms is not None
          and FR.flushed_through_ms > time.time() * 1000 - 10_000, FR.flushed_through_ms)
    w = FR.WsWorker("trade", lambda: [])
    w.note_data(1_000_000)
    w.mark_down("ConnectionResetError", now_ms=1_005_000)
    rec = w.note_up(now_ms=1_065_000)
    lines = [json.loads(x) for x in open(FR.GAPS_PATH, encoding="utf-8")]
    check("E10 disconnect gap recorded", rec is not None and lines and lines[-1]["from_ms"] == 1_000_000
          and lines[-1]["to_ms"] == 1_065_000, lines[-1:])


def test_e10_failed_write_keeps_dirty():
    _fr_dirs("e10b")
    agg = FR.state.setdefault("AUSDT", FR.SymbolAgg("AUSDT"))
    _trade(agg, int(time.time() * 1000))
    shutil.rmtree(FR.FLOW_DIR)
    open(FR.FLOW_DIR, "w").close()                          # a file where the directory should be
    agg.flush()
    check("E10/E11 failed parquet write leaves the symbol dirty (retried)", agg.dirty is True, agg.dirty)
    os.remove(FR.FLOW_DIR)
    os.makedirs(FR.FLOW_DIR)
    agg.flush()
    check("E10/E11 ... and the retry writes it", os.path.exists(os.path.join(
        FR.FLOW_DIR, "floww_m_AUSDT_%s.parquet" % agg.day)))


def test_e11_liq_buffer_kept():
    _fr_dirs("e11")
    lr = FR.LiqRec()
    real = FR.LIQ_DIR
    d1 = int(dt.datetime(2026, 11, 20, 23, 59, tzinfo=dt.timezone.utc).timestamp() * 1000)
    lr._open(FR.day_of(d1))
    lr.on_liq({"T": d1, "s": "AUSDT", "S": "Buy", "v": "1", "p": "10"})
    shutil.rmtree(real)
    open(real, "w").close()                                  # disk error: path not a directory
    lr.flush()
    n_kept = lr.pending_lines() if hasattr(lr, "pending_lines") else len(lr.buf)
    check("E11 liquidations kept after a failed write", n_kept == 1, n_kept)
    os.remove(real)
    os.makedirs(real)
    d2 = d1 + 120_000                                        # next UTC day
    lr.on_liq({"T": d2, "s": "AUSDT", "S": "Sell", "v": "2", "p": "11"})
    lr.flush()
    f1 = os.path.join(real, "liq_%s.jsonl" % FR.day_of(d1))
    f2 = os.path.join(real, "liq_%s.jsonl" % FR.day_of(d2))
    l1 = open(f1).read().split() if os.path.exists(f1) else []
    l2 = open(f2).read().split() if os.path.exists(f2) else []
    check("E11 kept line written to its own day's file", len(l1) == 1 and len(l2) == 1
          and json.loads(l1[0])[0] == d1, (l1, l2))


def test_e13_price_cap_existing_keys():
    saved = FR.PRICE_ROWS_MAX
    FR.PRICE_ROWS_MAX = 1
    try:
        _fr_dirs("e13")
        a = FR.SymbolAgg("AUSDT")
        ts = int(time.time() * 1000)
        _trade(a, ts, px=100.0, q=1.0)
        _trade(a, ts + 10, px=100.0, q=2.0)                  # same price row, cap already reached
        _trade(a, ts + 20, px=101.0, q=5.0)                  # new row: refused
        row = a.p.get((ts // 300000 * 300000 // 1000, 100.0))
    finally:
        FR.PRICE_ROWS_MAX = saved
    check("E13 cap blocks only new price rows", row is not None and row[0] == 3.0 and len(a.p) == 1,
          (row, len(a.p)))


def test_e18_prune_waits_for_archive():
    _fr_dirs("e18")
    now = time.time()
    old = time.strftime("%Y%m%d", time.gmtime(now - 9 * 86400))
    old2 = time.strftime("%Y%m%d", time.gmtime(now - 8 * 86400))
    for day in (old, old2):
        for k in "mbp":
            open(os.path.join(FR.FLOW_DIR, "floww_%s_AUSDT_%s.parquet" % (k, day)), "w").close()
    for k in ("fm", "fb", "fp"):                             # only `old` is in the archive cache
        open(os.path.join(FR.ARCHIVE_DIR, "%s_A_%s.parquet" % (k, old)), "w").close()
    FR.prune_old_days()
    left = sorted(os.listdir(FR.FLOW_DIR))
    check("E18 archived recorder day pruned", not any(old in x for x in left), left)
    check("E18 recorder day missing from the archive kept", sum(old2 in x for x in left) == 3, left)
    check("E18 periodic prune loop exists", hasattr(FR, "prune_loop"))


def test_e18_backfill_catchup():
    ok = hasattr(FB, "plan_days")
    check("E18 flowbackfill catch-up planner exists", ok)
    if not ok:
        return
    avail = ["2026-11-%02d" % d for d in range(5, 21)]
    todo = FB.plan_days(avail, 2, {"2026-11-12"}, lambda d: False)
    check("E18 recorder-only day older than --days is backfilled", "2026-11-12" in todo
          and "2026-11-20" in todo and len(todo) == 3, todo)
    todo = FB.plan_days(avail, 2, {"2026-11-12"}, lambda d: d == "2026-11-12")
    check("E18 already cached day skipped", "2026-11-12" not in todo, todo)


# ======================================================== l2rec E12
def test_e12_l2_partial_flush():
    out = os.path.join(TMP, "l2")
    rec = L2.Recorder(out, os.devnull, symbols=["TUSDT"])
    rec.set_symbols(["TUSDT"])
    rec.handle(L2._snap("TUSDT", 10, [(100.0, 1)], [(100.1, 1)]))
    t0 = 1_700_000_000_000 // 3_600_000 * 3_600_000 + 60_000
    for i in range(5):
        rec.sample(t0 + i * 1000)
    try:
        jobs = rec.take_flush(partial=True)
    except TypeError:
        jobs = []
    rec.write_jobs(jobs)
    path = L2.hour_path(out, "TUSDT", L2.utc_key(t0))
    n1 = L2.pq.read_table(path).num_rows if os.path.exists(path) else 0
    check("E12 partial flush writes the current hour before it ends", n1 == 5, n1)
    check("E12 buffer keeps filling after a partial flush", "TUSDT" in rec.bufs and rec.bufs["TUSDT"].n == 5)
    for i in range(5, 8):
        rec.sample(t0 + i * 1000)
    try:
        rec.write_jobs(rec.take_flush(partial=True))
    except TypeError:
        pass
    rec.write_jobs(rec.take_flush(everything=True))
    n2 = L2.pq.read_table(path).num_rows if os.path.exists(path) else 0
    check("E12 later flushes append without duplicates", n2 == 8, n2)
    check("E12 flush cadence <= 5 min", getattr(L2, "FLUSH_EVERY_S", 3600) <= 300)



# ======================================================== review fixes (2026-11-22)
def test_rv1a_retained_symbol_stops_at_midnight():
    _fr_dirs("rv1a")
    json.dump({"symbols": ["AUSDT", "BUSDT"]}, open(FR.UNIVERSE_PATH, "w"))
    day1 = int(dt.datetime(2026, 11, 20, 23, 50, tzinfo=dt.timezone.utc).timestamp() * 1000)
    FR.sync_universe(day1)
    json.dump({"symbols": ["AUSDT"]}, open(FR.UNIVERSE_PATH, "w"))
    FR.sync_universe(day1 + 1000)                          # BUSDT leaves: retained for 11-20
    w = FR.WsWorker("trade", lambda: [])
    after = day1 + 20 * 60_000                             # 00:10 UTC next day, before the next sync
    w.handle({"topic": "publicTrade.BUSDT", "data": [{"T": day1 + 5000, "v": "1", "p": "10", "S": "Buy"},
                                                       {"T": after, "v": "1", "p": "10", "S": "Buy"}]})
    agg = FR.state.get("BUSDT")
    check("R1a retained symbol: same-day trade still recorded", agg is not None and agg.trades == 1,
          getattr(agg, "trades", None))
    check("R1a retained symbol: trade after its retained day ignored (no next-day file)",
          agg is not None and agg.day == "20261120", getattr(agg, "day", None))
    try:
        rs = FR.recorded_symbols(after)
    except TypeError:
        rs = FR.recorded_symbols()
    check("R1a retained symbol unsubscribed after its day", "BUSDT" not in rs, rs)


def test_rv1b_restart_gap():
    _fr_dirs("rv1b")
    now = int(time.time() * 1000)
    t_last = (now - 3_600_000) // 60_000 * 60_000
    if t_last // 86_400_000 != now // 86_400_000:             # keep the minute inside today
        t_last = now // 86_400_000 * 86_400_000
    pd.DataFrame({"t": pd.Series([t_last - 60_000, t_last], dtype="int64"), "bq": 1.0, "sq": 1.0,
                  "bu": 1.0, "su": 1.0, "n": pd.Series([1, 1], dtype="int64")}).to_parquet(
        os.path.join(FR.FLOW_DIR, "floww_m_AUSDT_%s.parquet" % FR.day_of(now)), index=False)
    ok = hasattr(FR, "last_recorded_ms")
    r = FR.last_recorded_ms(now) if ok else None
    check("R1b restart outage starts at the newest recorded minute", r == t_last, (r, t_last))
    st = os.path.join(TMP, "rv1b_status.json")
    json.dump({"ts": now - 5000}, open(st, "w"))
    r2 = FR.last_recorded_ms(now, flow_dir=os.path.join(TMP, "empty_dir_rv1b"), status_path=st) if ok else None
    check("R1b ... or at the last status ts when today has no file", r2 == now - 5000, r2)
    w = FR.WsWorker("trade", lambda: [])
    w.down_since_ms, w.down_reason = r, "restart"          # what main() does at start-up
    w.note_up(now_ms=now)
    import g3_adapter
    gaps = g3_adapter.load_rec_gaps(FR.GAPS_PATH) if hasattr(g3_adapter, "load_rec_gaps") else []
    check("R1b restart gap readable by g3_adapter.load_rec_gaps",
          any(a <= t_last and b >= now for a, b in gaps), gaps)
    src = open(FR.__file__, encoding="utf-8").read()
    check("R1b main() opens the restart outage on both workers", "restart_from = last_recorded_ms()" in src
          and 'w.down_reason = "restart"' in src)


def test_rv2_no_stale_overwrite():
    _fr_dirs("rv2")
    if not hasattr(FR, "queue_pending"):
        check("R2 queue_pending exists", False)
        return
    a = FR.SymbolAgg("AUSDT")
    ts = int(dt.datetime(2026, 11, 20, 12, tzinfo=dt.timezone.utc).timestamp() * 1000)
    _trade(a, ts, q=1.0)
    old = a.snapshot(full=True)
    _trade(a, ts + 60_000, q=2.0)
    new = a.snapshot()
    FR.write_snapshot(old)
    FR.write_snapshot(new)
    FR.write_snapshot(old)                                 # stale snapshot arriving late
    df = pd.read_parquet(os.path.join(FR.FLOW_DIR, "floww_m_AUSDT_20261120.parquet"))
    check("R2 a stale snapshot cannot overwrite a newer state", len(df) == 2, df.to_dict("list"))
    FR.pending[:] = []
    FR.queue_pending({"sym": "AUSDT", "day": "20261120", "rewrite": True, "final": True, "seq": 1, "tries": 1})
    FR.queue_pending({"sym": "AUSDT", "day": "20261120", "rewrite": True, "final": True, "seq": 2, "tries": 2})
    check("R2 one pending entry per (sym, day)", len(FR.pending) == 1, FR.pending)


def test_rv3_incremental_snapshot():
    _fr_dirs("rv3")
    a = FR.SymbolAgg("AUSDT")
    ts = int(dt.datetime(2026, 11, 20, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
    for i in range(2000):
        _trade(a, ts + i * 30, px=100.0 + i * 0.01)
    first = a.take_snapshot()
    FR.write_snapshot(first)
    _trade(a, ts + 2000 * 30, px=50.0)
    second = a.take_snapshot()
    check("R3 per-flush copy holds only the changed rows", len(second["p"]) == 1 and len(second["m"]) == 1,
          (len(second["p"]), len(second["m"])))
    FR.write_snapshot(second)
    pv = pd.read_parquet(os.path.join(FR.FLOW_DIR, "floww_p_AUSDT_20261120.parquet"))
    check("R3 ... and the day file is still complete", len(pv) == 2001, len(pv))


def test_rv4_retro_dated_marker():
    FAKE.clear()
    now = time.time() // 300 * 300 - 295            # keep every simulated bar closed in real time
    bar0 = (int(now * 1000) // P5 - 1) * P5
    state = {"last": bar0, "mk": []}
    FAKE["ult_beam"] = StubMod(["5"], lambda s, r, c: {"markers": list(state["mk"])})
    f = bare_feeder(loader=lambda full, res, end_ms=None: bars_until(state["last"]))
    VF.FEEDREC_STATUS_PATH = os.path.join(TMP, "no_feedrec_status.json")
    f.compute_res("5", now)                                 # bar0: no marker
    state["last"] = bar0 + P5
    state["mk"] = [{"time": (bar0 - P5) // 1000, "plot": "blue"}]   # appears at bar0+P5, dated bar0-P5
    f.compute_res("5", now + 300)
    vs = live_votes(f, "BTCUSDT", "ult_beam")
    t0 = vs[0]["t0"] if vs else None
    check("R4 retro-dated marker timed by the bar it first appeared at", t0 == bar0 + 2 * P5, (t0, bar0 + 2 * P5))
    check("R4 ... never in the future", t0 is not None and t0 <= time.time() * 1000 + 1000, t0)
    state["last"] = bar0 + 2 * P5
    f.compute_res("5", now + 600)
    vs = live_votes(f, "BTCUSDT", "ult_beam")
    check("R4 first-seen time kept on later bars", len(vs) == 1 and vs[0]["t0"] == bar0 + 2 * P5,
          [(v["t0"], v["tb"]) for v in vs])


def test_rv5_walkback_exactly_1000():
    P = 60_000
    L = 1_794_000_000_000 // P * P
    server = L + 1001 * P + 30_000                          # last closed bar = L + 1000 P

    def fake_fetch(full, tf, limit=1000, end=None, meta=None):
        if meta is not None:
            meta["server_ms"] = server
        top = server // P * P                               # forming bar
        if end is not None:
            top = min(top, end // P * P)
        ts = [top - k * P for k in range(limit)][::-1]
        return np.array([[t, 1, 1, 1, 1, 1, 1] for t in ts], dtype="float64")
    saved = VF.fetch_page
    VF.fetch_page = fake_fetch
    try:
        st = VF.KlineStore(depth={"1": 5000})
        st.bars[("XUSDT", "1")] = pd.DataFrame([[L - k * P, 1, 1, 1, 1, 1, 1] for k in range(5)][::-1],
                                               columns=VF.COLS).astype({"t": "int64"})
        st.refresh("XUSDT", "1", server)
        t = st.bars[("XUSDT", "1")].t.values
    finally:
        VF.fetch_page = saved
    d = np.diff(t)
    check("R5 no one-bar hole with exactly 1000 bars missing", len(d) and (d == P).all() and t[-1] == L + 1000 * P,
          (int(d.max()) if len(d) else None, int(t[-1]) - L))


def test_rv6_flushed_through_not_advanced_on_failure():
    _fr_dirs("rv6")
    if not hasattr(FR, "flush_parquet_once"):
        check("R6 flush round exists", False)
        return
    agg = FR.state.setdefault("AUSDT", FR.SymbolAgg("AUSDT"))
    _trade(agg, int(time.time() * 1000))
    FR.flushed_through_ms = 12345
    shutil.rmtree(FR.FLOW_DIR)
    open(FR.FLOW_DIR, "w").close()
    okn, bad = asyncio.run(FR.flush_parquet_once())
    check("R6 flushed_through_ms does not advance after a failed write", bad == 1 and FR.flushed_through_ms == 12345,
          (okn, bad, FR.flushed_through_ms))
    os.remove(FR.FLOW_DIR)
    os.makedirs(FR.FLOW_DIR)


def test_rv7_dependency_attrs():
    dep = VF.check_dependency() if hasattr(VF, "check_dependency") else {"problems": []}
    probs = " ".join(dep["problems"])
    check("R7 adapter-rebound attributes checked at start-up",
          all(x in probs for x in ("g3lib_flow.exact_cover", "g3lib_flow.archive_days_cached",
                                   "g3lib_flow.load_minutes", "_common.STORE_DIR")), dep["problems"])


def test_rv8_settle_failure_retried():
    FAKE.clear()
    now = time.time() // 300 * 300 + 5
    bar = (int(now * 1000) // P5 - 1) * P5
    calls = {"n": 0}

    def flaky(s, r, c):
        calls["n"] += 1
        if calls["n"] == 1:
            raise IndexError("transient")
        return {"series": {}}
    FAKE["delta"] = StubMod(["5"], flaky)
    FAKE["ult_beam"] = StubMod(["5"], lambda s, r, c: {"markers": []})
    st_path = os.path.join(TMP, "feedrec_status_rv8.json")
    VF.FEEDREC_STATUS_PATH = st_path
    json.dump({"ts": int(time.time() * 1000), "flow_flushed_through_ms": bar}, open(st_path, "w"))
    f = bare_feeder(loader=lambda *a, **k: bars_until(bar))
    f.compute_res("5", now)                                 # deferred (not flushed yet)
    json.dump({"ts": int(time.time() * 1000), "flow_flushed_through_ms": bar + P5 + 2000}, open(st_path, "w"))
    f.flow_state["read"] = 0.0
    f.compute_res("5", now + 20)                            # settle run: fails
    f.compute_res("5", now + 40)                            # must be retried
    check("R8 flow indicator failing in its settle run is retried", calls["n"] == 2, calls["n"])


def test_rv8_l2rec_requeue_in_loop_thread():
    out = os.path.join(TMP, "l2_rv8")
    rec = L2.Recorder(out, os.devnull, symbols=["TUSDT"])
    rec.set_symbols(["TUSDT"])
    rec.handle(L2._snap("TUSDT", 10, [(100.0, 1)], [(100.1, 1)]))
    t0 = 1_700_000_000_000 // 3_600_000 * 3_600_000 + 60_000
    for i in range(3):
        rec.sample(t0 + i * 1000)
    jobs = rec.take_flush(partial=True) if "partial" in rec.take_flush.__code__.co_varnames else []
    rec.write_jobs(jobs)
    hb = rec.bufs.get("TUSDT")
    check("R6 l2rec partial flush marks rows written", hb is not None and getattr(hb, "written", -1) == hb.n == 3,
          (getattr(hb, "written", None), getattr(hb, "n", None)))
    rec.sample(t0 + 3000)                                   # one unwritten row
    rec.sample(t0 + 3_600_000)                              # hour rolls: old buffer goes to _pending
    jobs = rec.take_flush()
    os.makedirs(out, exist_ok=True)
    saved = L2.write_hour
    L2.write_hour = lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))
    failed = []
    try:
        try:
            rec.write_jobs(jobs, failed)
            took = True
        except TypeError:
            took = False
    finally:
        L2.write_hour = saved
    check("R8 l2rec failed jobs handed back to the caller, not appended from the worker thread",
          took and len(failed) == 1 and not rec._pending, (took, len(failed), len(rec._pending)))

def main():
    tests = [test_e1_marker_time_and_dedupe, test_e1_restart_old_marker_not_fresh, test_e1_future_marker_ignored,
             test_bubble_event_time, test_e4_publish_timestamp, test_e9_history_retention_and_warning,
             test_e8_store_must_have_bar, test_e8_clock_skew, test_e14_weekly_alignment_and_resolutions,
             test_e5_flow_waits_for_recorder, test_e16_failing_indicator_surfaced, test_e15_dependency_check,
             test_e3_universe_follow, test_e10_offloop_write_and_gaps, test_e10_failed_write_keeps_dirty,
             test_e11_liq_buffer_kept, test_e13_price_cap_existing_keys, test_e18_prune_waits_for_archive,
             test_e18_backfill_catchup, test_e12_l2_partial_flush,
             test_rv1a_retained_symbol_stops_at_midnight, test_rv1b_restart_gap, test_rv2_no_stale_overwrite,
             test_rv3_incremental_snapshot, test_rv4_retro_dated_marker, test_rv5_walkback_exactly_1000,
             test_rv6_flushed_through_not_advanced_on_failure, test_rv7_dependency_attrs,
             test_rv8_settle_failure_retried, test_rv8_l2rec_requeue_in_loop_thread]
    for t in tests:
        run(t)
    bad = [n for n, ok in RESULTS if not ok]
    print("test_upg_d: %d checks, %d failed%s" % (len(RESULTS), len(bad), (": " + ", ".join(bad)) if bad else ""))
    shutil.rmtree(TMP, ignore_errors=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
