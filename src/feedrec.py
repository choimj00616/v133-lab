#!/usr/bin/env python3
"""V133 EVO public feed recorder (paper only, public Bybit market data only).

The group-3 indicators of V133 ``server/ind_local`` (liq, bubble, vp, delta,
cvd) need two data sets that the 2-second microstructure collector does not
keep at event level:

* **liquidations** - ``engine/liq/data/liq_YYYYMMDD.jsonl`` (V133 ``g3_liq``
  reads exactly this file layout: ``[T_ms, "BTCUSDT", "B"|"S", qty, price]``,
  side B = a LONG position was liquidated).
* **taker flow / big orders / volume-by-price** - the trade archive format that
  ``g3lib_flow`` consumes for bubble + vp + delta + cvd.  The official archive
  (public.bybit.com) publishes a UTC day ~01:15 the next day, so this process
  records *today* in the same three aggregates (per-minute flow, >=50k USDT
  same-side order clusters, 5m x price volume table) and ``flowbackfill.py``
  replaces the recorded day with the official archive once it is published.

Output (read by ``g3lib_flow.load_ws`` via the override in ``g3_adapter.py``):

    <LOCAL>/engine/flow/data/floww_m_<SYM>_<YYYYMMDD>.parquet   t(ms) bq sq bu su n
    <LOCAL>/engine/flow/data/floww_b_<SYM>_<YYYYMMDD>.parquet   t(ms) side usd q n vwap pmin pmax t1(ms)
    <LOCAL>/engine/flow/data/floww_p_<SYM>_<YYYYMMDD>.parquet   t5(s) px bq sq
    <LOCAL>/engine/liq/data/liq_YYYYMMDD.jsonl                  [T, SYM, "B"|"S", v, p]
    <LOCAL>/engine/liq/data/liq_rec.log                         "<UTC time> start pid <pid>"
    <LOCAL>/engine/flow/rec_gaps.jsonl                          recorder outages (see below)

One WebSocket connection carries ``publicTrade`` for the universe and a second
one carries ``allLiquidation``; nothing else is subscribed.  No API key, no
account, no order endpoint anywhere in this file.

2026-11-21 hardening (audit E3/E5/E10/E11/E13/E18):

* the universe is re-read every ``UNIVERSE_SEC``; new symbols are subscribed,
  ``syms.txt`` is rewritten, and a symbol that leaves keeps being recorded
  until its UTC day ends (a leave/re-enter hole inside one day would otherwise
  be counted as exact coverage by ``g3lib_flow.exact_cover``);
* parquet files are written off the event loop (snapshot in the loop thread,
  write in a worker thread) right after every minute boundary, and the status
  file publishes ``flow_flushed_through_ms`` so the feeder can wait for the
  just-closed bar to be on disk;
* WebSocket outages are appended to ``rec_gaps.jsonl``;
* a failed liquidation / parquet write keeps its data for the next try;
* recorder-day files are pruned only after the official archive has that day.
"""
import asyncio
import json
import logging
import logging.handlers
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone

import aiohttp
import pandas as pd

import config

log = logging.getLogger("feedrec")

BASE_DIR = os.environ.get("EVO_BASE", "/opt/v133_evo")
LOCAL = os.environ.get("V133_LOCAL_DIR", os.path.join(BASE_DIR, "data", "v133_local", "live_monitor"))
LIQ_DIR = os.path.join(LOCAL, "engine", "liq", "data")
FLOW_DIR = os.path.join(LOCAL, "engine", "flow", "data")
SYMS_PATH = os.path.join(LOCAL, "engine", "flow", "syms.txt")
GAPS_PATH = os.path.join(LOCAL, "engine", "flow", "rec_gaps.jsonl")     # not matched by floww_* / liq_* globs
# official archive cache written by flowbackfill (same rule as g3_adapter.FLOW_DIR)
ARCHIVE_DIR = os.path.join(os.environ.get("V133_G3_CACHE", os.path.join(BASE_DIR, "data", "v133_local", "cache_g3")),
                           "flow")
STATUS_PATH = os.path.join(config.STATE, "feedrec_status.json")
UNIVERSE_PATH = os.path.join(config.STATE, "universe.json")

BIG_MIN = 50_000.0          # USDT; same floor as g3lib_flow.BIG_MIN
CLUSTER_GAP = 0.25          # s; same-side fills closer than this form one order
MIN_FLUSH_SEC = 20.0        # minute rows / liq jsonl flush
PARQUET_FLUSH_SEC = 60.0    # rolling day parquet rewrite cadence
MINUTE_FLUSH_LAG_S = 3.0    # flush this long after each minute boundary (late trades of the minute)
WS_LAG_MS = 1500            # trades older than flush time - this are assumed received
PRICE_ROWS_MAX = 600_000    # safety cap per symbol/day on the 5m x price table (new price keys only)
TOPIC_BATCH = 10
SUB_GAP = 0.25
UNIVERSE_SEC = 30.0         # universe.json re-read cadence (E3)
PRUNE_SEC = 6 * 3600.0      # recorder-day pruning cadence (E18)
PRUNE_KEEP_DAYS = 5         # keep recorder days at least this long ...
PRUNE_HARD_DAYS = 45        # ... and delete un-archived days only after this long
LIQ_BUF_MAX = 200_000       # liquidation lines kept in memory while the disk refuses writes
PENDING_MAX_TRIES = 30      # finished-day snapshots retried this often before they are dropped

state = {}                  # symbol -> SymbolAgg
universe = []
retained = {}               # symbol -> UTC day it left the universe (still recorded that day)
liq = None
ws_status = {}
errors = 0
msg_count = 0
trade_count = 0
liq_count = 0
last_msg = 0.0
pending = []                # finished-day / removed-symbol snapshots waiting for an off-loop write
flushed_through_ms = None   # all trades before this are in the floww_* files (E5)
write_fail = 0
pq_seconds = 0.0            # cumulative time spent writing parquet (off the loop)
gaps_logged = 0
_tmp_lock = threading.Lock()
_tmp_n = [0]
# serialises parquet batches: the shutdown flush must not be overtaken by an
# older snapshot that a cancelled to_thread() worker is still writing
_write_lock = threading.RLock()


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"), default=float)
    os.replace(tmp, path)


def day_of(ms):
    return datetime.fromtimestamp(ms / 1000.0, timezone.utc).strftime("%Y%m%d")


def _f(v, d=0.0):
    try:
        x = float(v)
        if x != x or x in (float("inf"), float("-inf")):
            return d
        return x
    except (TypeError, ValueError):
        return d


def _tmp_name(path):
    """Unique temp name: a shutdown flush may overlap a still-running worker-thread write."""
    with _tmp_lock:
        _tmp_n[0] += 1
        n = _tmp_n[0]
    return "%s.%d.%d.tmp" % (path, os.getpid(), n)


# ------------------------------------------------------------------ parquet io
def _write_df(path, df):
    tmp = _tmp_name(path)
    try:
        df.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, path)
        return True
    except Exception as exc:                                      # noqa: BLE001
        log.warning("parquet write %s failed: %r", path, exc)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


# Writer-side mirror of every open symbol-day (review fix 3).  The event loop
# only copies the rows that changed since the previous flush (a "delta"); the
# writer thread folds the delta into its mirror and rebuilds the day files from
# it.  Loop time and the size of each copy therefore follow the trades of the
# last minute, not the size of the whole day.  A failed write keeps the mirror,
# so a retry is a plain "rewrite from the mirror" request and can never put an
# older state on disk (review fix 2).
_mirror = {}                # (sym, day) -> {"seq", "m": {t: row}, "b": [..], "p": {(t5, px): (bq, sq)}}
_need_full = set()          # (sym, day) whose mirror is missing: next snapshot must be full
_seq = [0]


def _next_seq():
    _seq[0] += 1
    return _seq[0]


def _apply(snap):
    """Fold a snapshot into the mirror; returns the mirror or None (delta without a base)."""
    key = (snap["sym"], snap["day"])
    mi = _mirror.get(key)
    if snap.get("rewrite"):
        return mi
    if snap.get("full"):
        if mi is not None and mi["seq"] > snap["seq"]:
            return mi                                  # a newer full state is already there
        mi = _mirror[key] = {"seq": snap["seq"], "m": {r[0]: tuple(r[1:]) for r in snap["m"]},
                             "b": [list(x) for x in snap["b"]],
                             "p": {(r[0], r[1]): tuple(r[2:]) for r in snap["p"]}}
        _need_full.discard(key)
        return mi
    if mi is None:
        _need_full.add(key)
        return None
    if snap["seq"] <= mi["seq"]:
        return mi                                      # older than the state already folded in
    for r in snap["m"]:
        mi["m"][r[0]] = tuple(r[1:])
    mi["b"].extend(list(x) for x in snap["b"])
    for r in snap["p"]:
        mi["p"][(r[0], r[1])] = tuple(r[2:])
    mi["seq"] = snap["seq"]
    return mi


def write_snapshot(snap):
    """Fold one snapshot into the mirror and rewrite that symbol-day's files. -> bool"""
    with _write_lock:
        return _write_snapshot(snap)


def _write_snapshot(snap):
    global pq_seconds
    t0 = time.time()
    sym, day = snap["sym"], snap["day"]
    mi = _apply(snap)
    if mi is None:
        log.warning("no base state for %s %s; a full snapshot is requested", sym, day)
        return False
    ok = True
    if mi["m"]:
        ts = sorted(mi["m"])
        df = pd.DataFrame([mi["m"][t] for t in ts], columns=["bq", "sq", "bu", "su", "n"])
        df.insert(0, "t", pd.Series(ts, dtype="int64"))
        df["n"] = df["n"].astype("int64")
        ok &= _write_df(os.path.join(FLOW_DIR, "floww_m_%s_%s.parquet" % (sym, day)), df)
    if mi["b"]:
        df = pd.DataFrame(mi["b"], columns=["t", "side", "usd", "q", "n", "vwap", "pmin", "pmax", "t1"])
        df["t"] = df["t"].astype("int64")
        df["t1"] = df["t1"].astype("int64")
        df["side"] = df["side"].astype("int8")
        df["n"] = df["n"].astype("int64")
        ok &= _write_df(os.path.join(FLOW_DIR, "floww_b_%s_%s.parquet" % (sym, day)), df.sort_values("t"))
    if mi["p"]:
        ks = list(mi["p"])
        df = pd.DataFrame([mi["p"][k] for k in ks], columns=["bq", "sq"])
        df.insert(0, "t5", pd.Series([k[0] for k in ks], dtype="int64"))
        df.insert(1, "px", pd.Series([k[1] for k in ks], dtype="float64"))
        ok &= _write_df(os.path.join(FLOW_DIR, "floww_p_%s_%s.parquet" % (sym, day)), df)
    pq_seconds += time.time() - t0
    if ok and snap.get("final"):
        _mirror.pop((sym, day), None)                  # finished day is on disk: free the mirror
    return bool(ok)


def write_many(snaps):
    """Symbol by symbol: only one day's DataFrames exist at a time."""
    with _write_lock:
        return [_write_snapshot(s) for s in snaps]


def _merge_snap(old, new):
    """Combine two not-yet-applied snapshots of one symbol-day (newer values win)."""
    fin = bool(old.get("final") or new.get("final"))
    tries = max(old.get("tries", 0), new.get("tries", 0))
    if new.get("full") or old.get("rewrite"):
        return dict(new, final=fin, tries=tries)
    if new.get("rewrite"):
        return dict(old, final=fin, tries=tries)
    m = {r[0]: r for r in old["m"]}
    m.update({r[0]: r for r in new["m"]})
    pv = {(r[0], r[1]): r for r in old["p"]}
    pv.update({(r[0], r[1]): r for r in new["p"]})
    return {"sym": old["sym"], "day": old["day"], "seq": new["seq"], "full": bool(old.get("full")),
            "final": fin, "tries": tries, "m": [m[k] for k in sorted(m)],
            "b": list(old["b"]) + list(new["b"]), "p": list(pv.values())}


def queue_pending(snap):
    """One pending entry per (sym, day): a second one is merged into the first (review fix 2)."""
    for i, old in enumerate(pending):
        if old["sym"] == snap["sym"] and old["day"] == snap["day"]:
            pending[i] = _merge_snap(old, snap)
            return pending[i]
    pending.append(snap)
    return snap


# ------------------------------------------------------------------ trade agg
class SymbolAgg:
    """Rolling per-day taker-flow aggregates for one symbol."""

    __slots__ = ("sym", "day", "m", "b", "p", "cur", "dirty", "trades", "big_n", "pv_rows", "_last_flush",
                 "pv_capped", "m_chg", "p_chg", "b_sent", "full_next")

    def __init__(self, sym):
        self.sym = sym
        self.day = None
        self.m = {}          # t_ms -> [bq, sq, bu, su, n]
        self.b = []          # [t_ms, side, usd, q, n, vwap, pmin, pmax, t1_ms]
        self.p = {}          # (t5_s, px) -> [bq, sq]
        self.cur = None      # [t_first, side, usd, q, n, pmin, pmax, t_last]
        self.dirty = False
        self.trades = 0
        self.big_n = 0
        self.pv_rows = 0
        self.pv_capped = 0   # trades whose NEW price key was refused by the cap
        self._last_flush = 0.0
        self.m_chg = set()   # minute keys changed since the last snapshot
        self.p_chg = set()   # price keys changed since the last snapshot
        self.b_sent = 0      # big orders already handed to the writer
        self.full_next = True

    def _close(self):
        c = self.cur
        self.cur = None
        if c is None or c[2] < BIG_MIN:
            return
        self.b.append([c[0], c[1], c[2], c[3], c[4], c[2] / c[3], c[5], c[6], c[7]])
        self.big_n += 1

    def _load(self, day):
        """Seed the in-memory day from files a previous run already wrote (restart safety)."""
        try:
            mp = os.path.join(FLOW_DIR, "floww_m_%s_%s.parquet" % (self.sym, day))
            bp = os.path.join(FLOW_DIR, "floww_b_%s_%s.parquet" % (self.sym, day))
            pp = os.path.join(FLOW_DIR, "floww_p_%s_%s.parquet" % (self.sym, day))
            if os.path.exists(mp):
                df = pd.read_parquet(mp)
                self.m = {int(r.t): [float(r.bq), float(r.sq), float(r.bu), float(r.su), int(r.n)]
                          for r in df.itertuples(index=False)}
            if os.path.exists(bp):
                df = pd.read_parquet(bp)
                self.b = [[int(r.t), int(r.side), float(r.usd), float(r.q), int(r.n), float(r.vwap),
                           float(r.pmin), float(r.pmax), int(r.t1)] for r in df.itertuples(index=False)]
                self.big_n = len(self.b)
            if os.path.exists(pp):
                df = pd.read_parquet(pp)
                self.p = {(int(r.t5), float(r.px)): [float(r.bq), float(r.sq)] for r in df.itertuples(index=False)}
                self.pv_rows = len(self.p)
        except Exception as exc:                                  # noqa: BLE001
            log.warning("reload %s %s failed: %r", self.sym, day, exc)

    def roll(self, ms):
        d = day_of(ms)
        if self.day is None:
            self.day = d
            self.full_next = True
            self._load(d)                     # merge what a previous run recorded today
        elif d != self.day:
            self._close()
            snap = self.snapshot()            # the finished day is written off the loop (E10)
            if snap is not None:
                snap["final"] = True
                queue_pending(snap)
            self.m, self.b, self.p = {}, [], {}
            self.dirty = False
            self.big_n = self.pv_rows = 0
            self.day = d
            self.full_next = True
            self._load(d)

    def on_trade(self, d):
        ts = int(d.get("T") or 0)
        q = _f(d.get("v"))
        px = _f(d.get("p"))
        if ts <= 0 or q <= 0 or px <= 0:
            return
        self.roll(ts)
        side = 1 if (d.get("S") == "Buy") else -1
        usd = px * q
        m = ts // 60000 * 60000
        row = self.m.get(m)
        if row is None:
            row = self.m[m] = [0.0, 0.0, 0.0, 0.0, 0]
        if side > 0:
            row[0] += q
            row[2] += usd
        else:
            row[1] += q
            row[3] += usd
        row[4] += 1
        self.m_chg.add(m)
        c = self.cur
        if c is not None and c[1] == side and 0 <= ts - c[7] <= int(CLUSTER_GAP * 1000):
            c[2] += usd
            c[3] += q
            c[4] += 1
            if px < c[5]:
                c[5] = px
            if px > c[6]:
                c[6] = px
            c[7] = ts
        else:
            self._close()
            self.cur = [ts, side, usd, q, 1, px, px, ts]
        t5 = ts // 300000 * 300000 // 1000
        k = (t5, round(px, 10))
        pv = self.p.get(k)
        if pv is None:
            # E13: the cap refuses only NEW price rows; prices already in the table
            # keep accumulating (the old check skipped every trade above the cap)
            if self.pv_rows < PRICE_ROWS_MAX:
                pv = self.p[k] = [0.0, 0.0]
                self.pv_rows += 1
            else:
                self.pv_capped += 1
        if pv is not None:
            if side > 0:
                pv[0] += q
            else:
                pv[1] += q
            self.p_chg.add(k)
        self.trades += 1
        self.dirty = True

    # -- persistence ------------------------------------------------------
    def snapshot(self, full=None):
        """Rows changed since the previous snapshot (event-loop thread; None if no day yet).

        ``full`` (first snapshot of a day, after a reload, at shutdown, or when the
        writer lost its base) copies the whole day instead."""
        if self.day is None:
            return None
        if (self.sym, self.day) in _need_full:
            full = True
        if full is None:
            full = self.full_next
        if full:
            m_keys, p_keys, b_new = sorted(self.m), list(self.p), self.b
        else:
            m_keys, p_keys, b_new = sorted(self.m_chg), list(self.p_chg), self.b[self.b_sent:]
        snap = {"sym": self.sym, "day": self.day, "seq": _next_seq(), "full": bool(full), "final": False,
                "m": [(t,) + tuple(self.m[t]) for t in m_keys if t in self.m],
                "b": [list(x) for x in b_new],
                "p": [(k[0], k[1]) + tuple(self.p[k]) for k in p_keys if k in self.p],
                "tries": 0}
        self.m_chg = set()
        self.p_chg = set()
        self.b_sent = len(self.b)
        self.full_next = False
        return snap

    def take_snapshot(self, min_interval=None):
        """Snapshot for the periodic flush, or None when nothing changed / too soon."""
        if not self.dirty or self.day is None:
            return None
        now = time.time()
        if min_interval is not None and now - self._last_flush < min_interval:
            return None
        self._last_flush = now
        self.dirty = False
        return self.snapshot()

    def flush(self, min_interval=None):
        """Synchronous flush (shutdown / tests). A failed write leaves the symbol dirty."""
        snap = self.take_snapshot(min_interval)
        if snap is None:
            return 0
        if not write_snapshot(snap):
            if snap["day"] == self.day:
                self.dirty = True             # the mirror holds the rows; the next flush rewrites
            else:
                queue_pending({"sym": snap["sym"], "day": snap["day"], "rewrite": True, "final": True,
                               "seq": snap["seq"], "tries": 1})
            return 0
        return 1


# ------------------------------------------------------------------ liq rec
class LiqRec:
    """Append-only liquidation recorder in the layout g3_liq.load_events expects.

    Lines are buffered per UTC day and only dropped after they reached the disk
    (E11): a failed write keeps them for the next flush, and a buffered line of
    day D can never end up in the file of day D+1."""

    def __init__(self):
        self.fh = None
        self.day = None
        self.n = 0
        self.buf = {}            # day -> [json line]
        self.started = False
        self.fail = 0
        self.dropped = 0

    def start_log(self):
        if self.started:
            return
        os.makedirs(LIQ_DIR, exist_ok=True)
        self.started = True
        line = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " start pid %d\n" % os.getpid()
        try:
            with open(os.path.join(LIQ_DIR, "liq_rec.log"), "a", encoding="utf-8") as f:
                f.write(line)
        except OSError:
            pass

    def _open(self, day):
        """Make sure the day's file exists (g3_liq lists files by name)."""
        os.makedirs(LIQ_DIR, exist_ok=True)
        path = os.path.join(LIQ_DIR, "liq_%s.jsonl" % day)
        try:
            with open(path, "a", encoding="utf-8"):
                pass
        except OSError as exc:
            log.warning("liq file %s not writable: %r", path, exc)
        self.day = day

    def pending_lines(self):
        return sum(len(v) for v in self.buf.values())

    def on_liq(self, d):
        ts = int(d.get("T") or 0)
        sym = d.get("s") or ""
        v = _f(d.get("v"))
        p = _f(d.get("p"))
        if ts <= 0 or not sym or v <= 0 or p <= 0:
            return
        day = day_of(ts)
        if day != self.day:
            self.flush()
            self._open(day)
        # side is kept verbatim as Bybit sends it ("Buy" -> "B" = a LONG position
        # was liquidated, per the allLiquidation doc); see features.py E2
        self.buf.setdefault(day, []).append(json.dumps([ts, sym, "B" if d.get("S") == "Buy" else "S", v, p],
                                                       separators=(",", ":")))
        self.n += 1
        over = self.pending_lines() - LIQ_BUF_MAX
        if over > 0:                                   # disk refused writes for a long time
            oldest = min(self.buf)
            k = min(over, len(self.buf[oldest]))
            del self.buf[oldest][:k]
            self.dropped += k
            if not self.buf[oldest]:
                del self.buf[oldest]

    def flush(self):
        """Append buffered lines; returns True when nothing is left in memory."""
        for day in sorted(self.buf):
            lines = self.buf.get(day)
            if not lines:
                self.buf.pop(day, None)
                continue
            path = os.path.join(LIQ_DIR, "liq_%s.jsonl" % day)
            try:
                os.makedirs(LIQ_DIR, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                    f.flush()
                self.buf.pop(day, None)
            except OSError as exc:
                self.fail += 1
                if self.fail <= 3 or self.fail % 100 == 0:
                    log.warning("liq write %s failed (%d so far), %d lines kept: %r",
                                path, self.fail, self.pending_lines(), exc)
                return False
        return True


# ---------------------------------------------------------------- gap record
def record_gap(worker, t_from_ms, t_to_ms, reason, symbols=None):
    """Append one recorder outage to ``rec_gaps.jsonl`` (E10: gaps were invisible)."""
    global gaps_logged
    rec = {"worker": worker, "from_ms": int(t_from_ms), "to_ms": int(t_to_ms),
           "sec": round((t_to_ms - t_from_ms) / 1000.0, 1), "reason": str(reason)[:160]}
    if symbols is not None:
        rec["n_symbols"] = len(symbols)
    try:
        os.makedirs(os.path.dirname(GAPS_PATH), exist_ok=True)
        with open(GAPS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        gaps_logged += 1
    except OSError as exc:
        log.warning("gap record failed: %r", exc)
    log.warning("[%s] recording gap %.1fs (%s)", worker, rec["sec"], rec["reason"])
    return rec


# ---------------------------------------------------------------- ws workers
class WsWorker:
    """Persistent public WS connection; topics follow the universe with diffs."""

    def __init__(self, name, make_topics):
        self.name = name
        self.make_topics = make_topics
        self.subscribed = set()
        self.reconnects = 0
        self.last_data_ms = None      # last data message received
        self.down_since_ms = None     # set when a connection ends, cleared by the next subscribe
        self.down_reason = None
        self.gaps = 0

    async def _send(self, ws, op, topics):
        for i in range(0, len(topics), TOPIC_BATCH):
            await ws.send_str(json.dumps({"op": op, "args": topics[i:i + TOPIC_BATCH]}))
            await asyncio.sleep(SUB_GAP)
            if op == "subscribe":
                self.subscribed.update(topics[i:i + TOPIC_BATCH])
            else:
                self.subscribed.difference_update(topics[i:i + TOPIC_BATCH])

    async def _sync(self, ws, stop):
        while not stop.is_set():
            await asyncio.sleep(5)
            try:
                want = set(self.make_topics())
            except Exception:                                     # noqa: BLE001
                continue
            add = [t for t in want if t not in self.subscribed]
            rem = [t for t in self.subscribed if t not in want]
            try:
                if add:
                    await self._send(ws, "subscribe", add)
                if rem:
                    await self._send(ws, "unsubscribe", rem)
            except Exception:                                     # noqa: BLE001
                return

    def mark_down(self, reason, now_ms=None):
        """Connection ended: the outage starts at the drop, or at the last data if the
        stream went silent shortly before (heartbeat detection lag)."""
        if self.down_since_ms is not None:
            return
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        t = now_ms
        if self.last_data_ms is not None and 0 <= now_ms - self.last_data_ms <= 60_000:
            t = self.last_data_ms
        self.down_since_ms = t
        self.down_reason = reason

    def note_up(self, now_ms=None):
        """Subscribed again: close and record an open outage."""
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        if self.down_since_ms is not None:
            rec = record_gap(self.name, self.down_since_ms, now_ms, self.down_reason or "disconnect",
                             recorded_symbols())
            self.gaps += 1
            self.down_since_ms = None
            self.down_reason = None
            return rec
        return None

    def note_data(self, now_ms=None):
        self.last_data_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)

    def handle(self, msg):
        global errors, msg_count, trade_count, liq_count, last_msg
        if "op" in msg and msg.get("op") == "subscribe" and not msg.get("success", True):
            log.warning("[%s] subscribe rejected: %s", self.name, msg.get("ret_msg"))
            return
        topic = msg.get("topic") or ""
        data = msg.get("data")
        if not topic or data is None:
            return
        last_msg = time.time()
        self.note_data(int(last_msg * 1000))
        msg_count += 1
        kind, _, sym = topic.rpartition(".")
        agg = state.get(sym)
        try:
            if kind == "publicTrade":
                if agg is None:
                    return
                for d in data:
                    if retained and not accept_trade(sym, int(d.get("T") or 0)):
                        continue
                    agg.on_trade(d)
                trade_count += len(data)
            elif kind == "allLiquidation":
                for d in data:
                    liq.on_liq(d)
                liq_count += len(data)
        except Exception as exc:                                  # noqa: BLE001
            errors += 1
            if errors < 20:
                log.warning("[%s] handler error: %r", self.name, exc)

    async def run(self, stop):
        global errors
        backoff = 1.0
        while not stop.is_set():
            topics = self.make_topics()
            if not topics:
                await asyncio.sleep(2)
                continue
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.ws_connect(config.WS_PUBLIC, heartbeat=20,
                                               max_msg_size=16 * 1024 * 1024, autoping=True) as ws:
                        self.subscribed = set()
                        ws_status[self.name] = "connected"
                        await self._send(ws, "subscribe", topics)
                        ws_status[self.name] = "subscribed"
                        self.note_up()
                        sync = asyncio.create_task(self._sync(ws, stop))
                        try:
                            async for msg in ws:
                                if stop.is_set():
                                    break
                                if msg.type == aiohttp.WSMsgType.TEXT:
                                    try:
                                        self.handle(json.loads(msg.data))
                                    except Exception as exc:      # noqa: BLE001
                                        errors += 1
                                        log.warning("[%s] json error: %r", self.name, exc)
                                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                    break
                        finally:
                            sync.cancel()
                self.mark_down("closed")
            except asyncio.CancelledError:
                raise
            except Exception as exc:                              # noqa: BLE001
                ws_status[self.name] = "error: %s" % repr(exc)[:120]
                log.warning("[%s] connection failed: %r", self.name, exc)
                self.mark_down(repr(exc)[:120])
            finally:
                self.subscribed = set()
            self.reconnects += 1
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.7, 30.0)
        ws_status[self.name] = "stopped"


# -------------------------------------------------------------------- loops
def read_universe():
    try:
        with open(UNIVERSE_PATH, encoding="utf-8") as f:
            syms = [s for s in (json.load(f).get("symbols") or []) if s.endswith("USDT")]
    except Exception:                                             # noqa: BLE001
        syms = []
    return syms[:64]


def recorded_symbols(now_ms=None):
    """Universe plus the symbols that left it today (recorded until their day ends)."""
    today = day_of(int(time.time() * 1000) if now_ms is None else int(now_ms))
    return list(universe) + [s for s, d in retained.items() if s not in universe and d == today]


def accept_trade(sym, ts_ms):
    """False for a retained (left-universe) symbol's trade dated after its retained day.

    Review fix 1a: the symbol stays subscribed until the next sync; its first
    trades after UTC midnight would otherwise start a next-day file whose span
    ``exact_cover`` counts as exact although the recording stops right away."""
    d = retained.get(sym)
    if d is None or sym in universe:
        return True
    return day_of(ts_ms) <= d


def write_syms(path=None):
    """syms.txt = every symbol the recorder covers (g3lib_flow.want_symbol reads/extends it)."""
    path = path or SYMS_PATH
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("".join(s[:-4] + "\n" for s in recorded_symbols()))
        os.replace(tmp, path)
        return True
    except OSError as exc:
        log.warning("syms.txt write failed: %r", exc)
        return False


def _drop_symbol(s):
    agg = state.pop(s, None)
    if agg is not None:
        agg._close()
        snap = agg.snapshot()              # was dropped without a flush; final frees the mirror
        if snap is not None:
            snap["final"] = True
            queue_pending(snap)


def sync_universe(now_ms=None):
    """Follow universe.json (E3: this used to run only once, at start-up)."""
    global universe
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    today = day_of(now_ms)
    new = read_universe()
    changed = False
    # symbols that left on an earlier UTC day are finished now
    for s in [s for s, d in retained.items() if d != today and s not in new]:
        retained.pop(s, None)
        _drop_symbol(s)
        changed = True
    if not new:
        if changed:
            write_syms()
        return universe
    added = [s for s in new if s not in universe]
    removed = [s for s in universe if s not in new]
    for s in removed:
        retained.setdefault(s, today)
    for s in added:
        retained.pop(s, None)
        state.setdefault(s, SymbolAgg(s))
    universe = new
    if added or removed:
        changed = True
        log.info("universe %d symbols (+%d -%d, %d kept until day end)", len(universe), len(added),
                 len(removed), len(retained))
    if changed:
        write_syms()
    return universe


def flush_due(now, last_min):
    """Minute index to flush for, or None: right after each minute boundary (+lag)."""
    cur = int((now - MINUTE_FLUSH_LAG_S) // 60)
    return cur if cur != last_min else None


async def flush_parquet_once(now=None):
    """One off-loop flush round; returns (files ok, files failed)."""
    global flushed_through_ms, write_fail
    now = time.time() if now is None else now
    snap_ms = int(now * 1000)
    jobs = []
    while pending:                         # older (finished-day) states first
        jobs.append((None, pending.pop(0)))
    for agg in list(state.values()):
        s = agg.take_snapshot(min_interval=None)
        if s is not None:
            jobs.append((agg, s))
    if jobs:
        results = await asyncio.to_thread(write_many, [s for _, s in jobs])
    else:
        results = []
    bad = 0
    for (agg, s), ok in zip(jobs, results):
        if ok:
            continue
        bad += 1
        write_fail += 1
        if agg is not None and agg.day == s["day"] and state.get(agg.sym) is agg:
            agg.dirty = True                  # the mirror holds the rows; rewritten next round
        else:
            tries = s.get("tries", 0) + 1
            if tries >= PENDING_MAX_TRIES:
                log.warning("giving up on %s %s after %d failed writes", s["sym"], s["day"], tries)
                continue
            if (s["sym"], s["day"]) in _mirror:
                # the rows are folded into the mirror already: retry = rewrite from it,
                # so an older state can never be written over a newer one
                queue_pending({"sym": s["sym"], "day": s["day"], "rewrite": True, "seq": s.get("seq", 0),
                               "final": bool(s.get("final")), "tries": tries})
            else:
                queue_pending(dict(s, tries=tries))
    if not bad:
        # every trade received before the snapshot (minus the ws latency) is on disk
        flushed_through_ms = snap_ms - WS_LAG_MS
    return len(jobs) - bad, bad


async def flush_loop(stop):
    last_min = None
    while not stop.is_set():
        await asyncio.sleep(1)
        try:
            liq.flush()
        except Exception as exc:                                  # noqa: BLE001
            log.warning("liq flush failed: %r", exc)
        now = time.time()
        m = flush_due(now, last_min)
        if m is None:
            continue
        last_min = m
        try:
            ok, bad = await flush_parquet_once(now)
            if bad:
                log.warning("parquet flush: %d ok, %d failed (kept for retry)", ok, bad)
            elif ok:
                log.debug("flushed %d snapshots", ok)
            write_status()               # publish flow_flushed_through_ms right away
        except Exception as exc:                                  # noqa: BLE001
            log.warning("parquet flush round failed: %r", exc)


async def universe_loop(stop):
    while not stop.is_set():
        await asyncio.sleep(UNIVERSE_SEC)
        try:
            sync_universe()
        except Exception as exc:                                  # noqa: BLE001
            log.warning("universe sync failed: %r", exc)


async def prune_loop(stop):
    while not stop.is_set():
        await asyncio.sleep(PRUNE_SEC)
        try:
            await asyncio.to_thread(prune_old_days)
        except Exception as exc:                                  # noqa: BLE001
            log.warning("prune failed: %r", exc)


T_START = time.time()


def write_status():
    write_json_atomic(STATUS_PATH, {
        "ts": int(time.time() * 1000),
        "pid": os.getpid(),
        "uptime_sec": round(time.time() - T_START, 1),
        "universe": len(universe),
        "symbols": sorted(universe),
        "retained": sorted(retained),
        "ws": ws_status,
        "topics": {w.name: len(w.subscribed) for w in WORKERS},
        "reconnects": {w.name: w.reconnects for w in WORKERS},
        "gaps": {w.name: w.gaps for w in WORKERS},
        "down": {w.name: w.down_since_ms for w in WORKERS if w.down_since_ms is not None},
        "trades": trade_count,
        "liq_events": liq_count,
        "liq_total": liq.n if liq else 0,
        "liq_pending": liq.pending_lines() if liq else 0,
        "liq_write_fail": liq.fail if liq else 0,
        "liq_dropped": liq.dropped if liq else 0,
        "messages": msg_count,
        "last_msg_age_s": round(time.time() - last_msg, 1) if last_msg else None,
        "errors": errors,
        "flow_dir": FLOW_DIR,
        "liq_dir": LIQ_DIR,
        "pv_rows": sum(a.pv_rows for a in state.values()),
        "pv_capped": sum(a.pv_capped for a in state.values()),
        "big_orders": sum(a.big_n for a in state.values()),
        # E5: everything before this ms is in the floww_* parquet files
        "flow_flushed_through_ms": flushed_through_ms,
        "parquet_write_fail": write_fail,
        "parquet_write_sec": round(pq_seconds, 1),
        "pending_snapshots": len(pending),
    })


async def status_loop(stop):
    while not stop.is_set():
        await asyncio.sleep(10)
        try:
            write_status()
        except Exception:                                         # noqa: BLE001
            pass


WORKERS = []


def last_recorded_ms(now_ms=None, flow_dir=None, status_path=None):
    """Start of the newest minute in today's recorder files, else the last status ts.

    Used at start-up as the beginning of the restart outage (review fix 1b)."""
    import glob
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    d = flow_dir or FLOW_DIR
    newest = None
    for f in glob.glob(os.path.join(d, "floww_m_*_%s.parquet" % day_of(now_ms))):
        try:
            t = pd.read_parquet(f, columns=["t"])["t"]
            if len(t):
                v = int(t.max())
                newest = v if newest is None else max(newest, v)
        except Exception:                                         # noqa: BLE001
            continue
    if newest is None:
        try:
            with open(status_path or STATUS_PATH, encoding="utf-8") as fh:
                newest = int(json.load(fh).get("ts") or 0) or None
        except Exception:                                         # noqa: BLE001
            newest = None
    if newest is None or newest >= now_ms:
        return None
    return newest


def remove_orphan_tmp():
    """Temp files a hard kill left behind (unique names, so they are never overwritten)."""
    import glob
    n = 0
    for f in glob.glob(os.path.join(FLOW_DIR, "floww_*.parquet.*.tmp")):
        try:
            os.remove(f)
            n += 1
        except OSError:
            pass
    return n


def archive_has_day(sym, ymd, archive_dir=None):
    """True when flowbackfill cached the official archive for that symbol-day (fm/fb/fp files)."""
    d = archive_dir or ARCHIVE_DIR
    base = sym[:-4] if sym.endswith("USDT") and len(sym) > 4 else sym
    return all(os.path.isfile(os.path.join(d, "%s_%s_%s.parquet" % (k, base, ymd))) for k in ("fm", "fb", "fp"))


def prune_old_days(keep_days=PRUNE_KEEP_DAYS, hard_days=PRUNE_HARD_DAYS, now=None):
    """Drop recorder-day files that the official archive has already replaced.

    E18: a day is deleted after ``keep_days`` only if the archive has it; a day
    the archive never delivered is kept up to ``hard_days`` (it was deleted
    after 5 days while flowbackfill only looks 2-3 days back)."""
    import glob
    import re
    now = time.time() if now is None else now
    cutoff = now - keep_days * 86400
    hard = now - hard_days * 86400
    n = kept = 0
    for f in glob.glob(os.path.join(FLOW_DIR, "floww_*_*_*.parquet")):
        m = re.search(r"floww_[mbp]_(.+)_(\d{8})\.parquet$", os.path.basename(f))
        if not m:
            continue
        try:
            day = datetime.strptime(m.group(2), "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
        if day + 86400 >= cutoff:
            continue
        if day + 86400 >= hard and not archive_has_day(m.group(1), m.group(2)):
            kept += 1
            continue
        try:
            os.remove(f)
            n += 1
        except OSError:
            pass
    if n or kept:
        log.info("pruned %d recorder-day files older than %d days (%d kept: archive missing)", n, keep_days, kept)
    return n, kept


async def main():
    global liq
    os.makedirs(FLOW_DIR, exist_ok=True)
    os.makedirs(LIQ_DIR, exist_ok=True)
    remove_orphan_tmp()
    prune_old_days()
    liq = LiqRec()
    liq.start_log()
    liq._open(day_of(int(time.time() * 1000)))
    try:
        os.makedirs(os.path.dirname(GAPS_PATH), exist_ok=True)
        with open(GAPS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "start", "pid": os.getpid(), "t_ms": int(time.time() * 1000)}) + "\n")
    except OSError:
        pass
    restart_from = last_recorded_ms()
    stop = asyncio.Event()

    def _stop(*_a):
        log.info("shutdown signal")
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(sig, _stop)
        except NotImplementedError:
            signal.signal(sig, _stop)

    while not sync_universe():
        log.warning("universe.json missing; retrying")
        await asyncio.sleep(10)
    # the recorder covers every symbol of the universe that g3 asks about
    write_syms()

    tr = WsWorker("trade", lambda: ["publicTrade.%s" % s for s in recorded_symbols()])
    lq = WsWorker("liq", lambda: ["allLiquidation.%s" % s for s in recorded_symbols()])
    WORKERS.extend([tr, lq])
    if restart_from is not None:
        # review fix 1b: the time this process was not running is an outage too;
        # it is closed (and written to rec_gaps.jsonl) when each worker subscribes
        for w in (tr, lq):
            w.down_since_ms = restart_from
            w.down_reason = "restart"
    log.info("recording %d symbols: publicTrade + allLiquidation", len(universe))
    tasks = [
        asyncio.create_task(tr.run(stop)),
        asyncio.create_task(lq.run(stop)),
        asyncio.create_task(flush_loop(stop)),
        asyncio.create_task(status_loop(stop)),
        asyncio.create_task(universe_loop(stop)),
        asyncio.create_task(prune_loop(stop)),
    ]
    await stop.wait()
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    for agg in list(state.values()):
        try:
            agg.roll(int(time.time() * 1000))
            agg.dirty = True
            agg.full_next = True
            agg.flush()
        except Exception:                                         # noqa: BLE001
            pass
    for s in list(pending):
        try:
            if write_snapshot(s):
                pending.remove(s)
        except Exception:                                         # noqa: BLE001
            pass
    if pending:
        log.warning("%d day snapshots could not be written at shutdown", len(pending))
    liq.flush()
    log.info("recorder stopped")


def setup_logging():
    os.makedirs(config.LOGS, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    fh = logging.handlers.RotatingFileHandler(os.path.join(config.LOGS, "feedrec.log"),
                                              maxBytes=8 * 1024 * 1024, backupCount=3)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(sh)


if __name__ == "__main__":
    setup_logging()
    config.ensure_dirs()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
