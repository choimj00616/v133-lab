"""Bybit PUBLIC L2 order-book + trade recorder for the mid-horizon lane (paper only).

Subscribes (public linear websocket, no keys) to ``orderbook.50.<SYM>`` and
``publicTrade.<SYM>`` for the top-N USDT perpetuals by 24h turnover, rebuilds
each book from snapshot + delta, and every second samples per symbol:

  ts (ms UTC, whole second), ok (1 = book valid), bid, ask,
  bp0..bp9 / bq0..bq9 (bid price / size, best first), ap0..ap9 / aq0..aq9,
  and for trades received since the previous sample:
  buy_vol sell_vol buy_cnt sell_cnt            (taker side, base qty)
  buy_vol_touch sell_vol_touch buy_cnt_touch sell_cnt_touch
        buys at price >= previous sample's best ask / sells <= previous best bid
  buy_px_max sell_px_min last_px

Rows are buffered in numpy arrays and flushed at every hour change, every
``FLUSH_EVERY_S`` (default 300 s, mhconfig ``L2_FLUSH_SEC``) as a partial write
of the rows not yet on disk, and on SIGTERM / exit, to
<out>/YYYY-MM-DD/<SYM>_<HH>.parquet (UTC date/hour, zstd).  A flush into an
existing hour file (partial flush, or restart inside the same hour) merges and
de-duplicates by ts.  A hard kill loses at most ``FLUSH_EVERY_S`` of samples
(it was up to one hour, audit E12).

Data collection / modelling only: nothing here talks to an order endpoint and
nothing here may be used to score strategies (see mh.fillmodel usable flag).

  python -m mh.l2rec                       # production (data/l2, state/, logs/)
  python -m mh.l2rec --selftest            # offline book-reconstruction check
  python -m mh.l2rec --seconds 60 --out-dir /tmp/x   # short live smoke run
"""
import argparse
import asyncio
import datetime as dt
import glob
import json
import logging
import logging.handlers
import math
import os
import random
import signal
import sys
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import mhconfig as C  # noqa: E402

log = logging.getLogger("l2rec")

WS_URL = "wss://stream.bybit.com/v5/public/linear"
TICKERS_URL = C.REST + "/v5/market/tickers"
DEPTH = 50                 # subscribed depth
LEVELS = 10                # levels stored per side
TOP_N_DEFAULT = 20
TOP_N_MAX = 150            # hard upper bound for L2_TOP_N (memory: ~1.7 MB hour buffer per symbol)


def resolve_top_n(environ=None):
    """Number of recorded symbols: env ``L2_TOP_N`` (1..TOP_N_MAX), default 20 when unset/invalid."""
    v = (os.environ if environ is None else environ).get("L2_TOP_N", "")
    try:
        n = int(str(v).strip())
    except ValueError:
        return TOP_N_DEFAULT
    if n < 1:
        return TOP_N_DEFAULT
    return min(n, TOP_N_MAX)


TOP_N = resolve_top_n()
SYMS_PER_CONN = 5          # 5 symbols per websocket connection (20 symbols -> 4 connections, 150 -> 30)
ARGS_PER_SUB = 10
PING_S = 20
RECV_TIMEOUT_S = 30        # silence watchdog -> reconnect
STATUS_EVERY_S = 30
RESYNC_MIN_GAP_S = 2.0     # do not resubscribe the same book more often
RESYNC_TIMEOUT_S = 15.0    # no snapshot after a resync request -> reconnect
RSS_SOFT_MB = 1400         # early flush above this (hard limit 1.5 GB target)
FLUSH_EVERY_S = float(getattr(C, "L2_FLUSH_SEC", 300))   # partial flush cadence (E12)
FLUSH_MAX_TRIES = 5        # a rolled-over hour whose write failed is retried this often
DEFAULT_OUT = os.path.join(C.BASE, "data", "l2")
DEFAULT_STATUS = os.path.join(C.STATE_DIR, "l2rec_status.json")
DEFAULT_LOG = os.path.join(C.LOG_DIR, "l2rec.log")

BOOK_COLS = (["bid", "ask"] + [f"bp{i}" for i in range(LEVELS)] + [f"bq{i}" for i in range(LEVELS)]
             + [f"ap{i}" for i in range(LEVELS)] + [f"aq{i}" for i in range(LEVELS)])
TRADE_COLS = ["buy_vol", "sell_vol", "buy_cnt", "sell_cnt", "buy_vol_touch", "sell_vol_touch",
              "buy_cnt_touch", "sell_cnt_touch", "buy_px_max", "sell_px_min", "last_px"]
COLS = ["ts", "ok"] + BOOK_COLS + TRADE_COLS
NCOL = len(COLS)
CI = {c: i for i, c in enumerate(COLS)}
INT_COLS = {"ts": pa.int64(), "ok": pa.int8(), "buy_cnt": pa.int32(), "sell_cnt": pa.int32(),
            "buy_cnt_touch": pa.int32(), "sell_cnt_touch": pa.int32()}
NAN = float("nan")


# --------------------------------------------------------------------------------------------
# order book
# --------------------------------------------------------------------------------------------
class Book:
    """Local L2 book rebuilt from Bybit v5 snapshot/delta messages.

    apply() returns one of:
      'snapshot' - book replaced (initial, resend, or u == 1 service restart)
      'ok'       - delta applied
      'stale'    - delta with u <= current u, ignored
      'ignored'  - delta while waiting for a snapshot
      'gap'      - delta u != current u + 1  -> book invalid, caller must resync
      'crossed'  - book crossed after a delta -> book invalid, caller must resync
    """
    __slots__ = ("bids", "asks", "u", "seq", "ok", "n_snap", "n_delta")

    def __init__(self):
        self.bids = {}
        self.asks = {}
        self.u = -1
        self.seq = -1
        self.ok = False
        self.n_snap = 0
        self.n_delta = 0

    @staticmethod
    def _load(side, levels):
        for p, s in levels:
            sz = float(s)
            if sz > 0.0:
                side[float(p)] = sz

    @staticmethod
    def _upd(side, levels):
        for p, s in levels:
            sz = float(s)
            if sz == 0.0:
                side.pop(float(p), None)
            else:
                side[float(p)] = sz

    def invalidate(self):
        self.ok = False

    def apply(self, mtype, data):
        u = int(data.get("u", -1))
        seq = int(data.get("seq", -1))
        if mtype == "snapshot":
            self.bids = {}
            self.asks = {}
            self._load(self.bids, data.get("b", ()))
            self._load(self.asks, data.get("a", ()))
            self.u, self.seq, self.ok = u, seq, True
            self.n_snap += 1
            if self.bids and self.asks and max(self.bids) >= min(self.asks):
                self.ok = False
                return "crossed"
            return "snapshot"
        if not self.ok:
            return "ignored"
        if u <= self.u:
            return "stale"
        if u != self.u + 1:
            self.ok = False
            return "gap"
        self._upd(self.bids, data.get("b", ()))
        self._upd(self.asks, data.get("a", ()))
        self.u, self.seq = u, seq
        self.n_delta += 1
        b, a = data.get("b"), data.get("a")
        if (b or a) and self.bids and self.asks and max(self.bids) >= min(self.asks):
            self.ok = False
            return "crossed"
        return "ok"

    def top(self, n=LEVELS):
        """(bid_prices, bid_sizes, ask_prices, ask_sizes), best first; trims to DEPTH."""
        bk = sorted(self.bids, reverse=True)
        ak = sorted(self.asks)
        if len(bk) > DEPTH:
            for p in bk[DEPTH:]:
                del self.bids[p]
        if len(ak) > DEPTH:
            for p in ak[DEPTH:]:
                del self.asks[p]
        bk, ak = bk[:n], ak[:n]
        return bk, [self.bids[p] for p in bk], ak, [self.asks[p] for p in ak]


class TradeAcc:
    __slots__ = ("bv", "sv", "bc", "sc", "bvt", "svt", "bct", "sct", "bmax", "smin", "last",
                 "ref_bid", "ref_ask")

    def __init__(self):
        self.ref_bid = NAN
        self.ref_ask = NAN
        self.reset()

    def reset(self):
        self.bv = self.sv = self.bvt = self.svt = 0.0
        self.bc = self.sc = self.bct = self.sct = 0
        self.bmax = NAN
        self.smin = NAN
        self.last = NAN

    def add(self, side, p, v):
        self.last = p
        if side == "Buy":
            self.bv += v
            self.bc += 1
            if not (self.bmax >= p):        # NaN-safe max
                self.bmax = p
            if p >= self.ref_ask:           # False when ref is NaN
                self.bvt += v
                self.bct += 1
        else:
            self.sv += v
            self.sc += 1
            if not (self.smin <= p):
                self.smin = p
            if p <= self.ref_bid:
                self.svt += v
                self.sct += 1


class HourBuf:
    __slots__ = ("key", "arr", "n", "written", "fails")

    def __init__(self, key, cap=3700):
        self.key = key          # (YYYY-MM-DD, HH) UTC
        self.arr = np.full((cap, NCOL), np.nan)
        self.n = 0
        self.written = 0        # rows [0, written) are already in the hour file
        self.fails = 0

    def append(self, row):
        if self.n >= self.arr.shape[0]:
            self.arr = np.concatenate([self.arr, np.full((1000, NCOL), np.nan)])
        self.arr[self.n] = row
        self.n += 1

    def rows(self):
        return self.arr[: self.n]


# --------------------------------------------------------------------------------------------
# parquet writer
# --------------------------------------------------------------------------------------------
def to_table(arr):
    cols = []
    for i, c in enumerate(COLS):
        v = arr[:, i]
        t = INT_COLS.get(c)
        if t is not None:
            cols.append(pa.array(np.nan_to_num(v, nan=0).astype(t.to_pandas_dtype()), type=t))
        else:
            cols.append(pa.array(v, type=pa.float64()))
    return pa.table(cols, names=COLS)


def hour_path(out_dir, sym, key):
    return os.path.join(out_dir, key[0], f"{sym}_{key[1]}.parquet")


def write_hour(out_dir, sym, key, arr):
    """Write (or merge into) one hour file atomically. Returns (path, bytes_delta)."""
    path = hour_path(out_dir, sym, key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tab = to_table(arr)
    old = 0
    if os.path.exists(path):
        old = os.path.getsize(path)
        try:
            prev = pq.read_table(path)
            tab = pa.concat_tables([prev.select(COLS).cast(tab.schema), tab])
            idx = np.unique(tab.column("ts").to_numpy(), return_index=True)[1]
            tab = tab.take(pa.array(idx))   # unique() sorts by ts, first occurrence kept
        except Exception as e:  # corrupt partial file: keep it aside, write fresh
            log.warning("merge %s failed (%s); renaming old file", path, e)
            os.replace(path, path + f".bad{int(time.time())}")
            old = 0
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    os.close(fd)
    pq.write_table(tab, tmp, compression="zstd", compression_level=6)
    os.replace(tmp, path)
    return path, os.path.getsize(path) - old


def utc_key(ts_ms):
    d = dt.datetime.fromtimestamp(ts_ms / 1000.0, dt.UTC)
    return d.strftime("%Y-%m-%d"), d.strftime("%H")


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1.0


def top_symbols(n=TOP_N, timeout=15):
    r = requests.get(TICKERS_URL, params={"category": "linear"}, timeout=timeout,
                     headers={"User-Agent": "v133-evo-research/1.0"})
    j = r.json()
    if j.get("retCode") != 0:
        raise RuntimeError(f"tickers retCode {j.get('retCode')} {j.get('retMsg')}")
    rows = [t for t in j["result"]["list"] if t["symbol"].endswith("USDT") and "-" not in t["symbol"]]
    rows.sort(key=lambda t: float(t.get("turnover24h") or 0.0), reverse=True)
    return [t["symbol"] for t in rows[:n]]


# --------------------------------------------------------------------------------------------
# recorder
# --------------------------------------------------------------------------------------------
class Recorder:
    def __init__(self, out_dir, status_path, top_n=TOP_N, symbols=None):
        self.out_dir = out_dir
        self.status_path = status_path
        self.top_n = top_n
        self.fixed_symbols = symbols
        self.symbols = []
        self.books = {}
        self.acc = {}
        self.bufs = {}
        self.resync_req = {}         # sym -> time requested (pending snapshot)
        self.resync_last = {}
        self.resyncs = {}
        self.msgs = {}
        self.n_msgs = 0
        self.n_msgs_prev = 0
        self.t_status_prev = time.time()
        self.reconnects = 0
        self.conns = {}              # conn id -> ws
        self.sym_conn = {}           # sym -> conn id
        self.conn_tasks = []
        self.stop = asyncio.Event() if _has_loop() else None
        self.started = time.time()
        self.universe_ts = 0.0
        self.last_flush = None
        self.last_flush_files = 0
        self.flush_errors = 0
        self.samples = 0
        self.bytes_today = {}
        self.write_lock = None
        self.gap_events = 0
        self.crossed_events = 0
        self._pending = []

    # ---- universe ------------------------------------------------------------------------
    def set_symbols(self, syms):
        self.symbols = list(syms)
        for s in self.symbols:
            self.books.setdefault(s, Book())
            self.acc.setdefault(s, TradeAcc())
            self.resyncs.setdefault(s, 0)
            self.msgs.setdefault(s, 0)

    # ---- message handling (sync, testable offline) -----------------------------------------
    def handle(self, msg, now=None):
        """Process one decoded websocket message. Returns symbol needing resync or None."""
        topic = msg.get("topic")
        if topic is None:
            return None
        self.n_msgs += 1
        if topic.startswith("orderbook."):
            sym = topic.rsplit(".", 1)[1]
            bk = self.books.get(sym)
            if bk is None:
                return None
            self.msgs[sym] = self.msgs.get(sym, 0) + 1
            res = bk.apply(msg.get("type"), msg.get("data") or {})
            if res == "snapshot":
                self.resync_req.pop(sym, None)
                return None
            if res in ("gap", "crossed"):
                if res == "gap":
                    self.gap_events += 1
                else:
                    self.crossed_events += 1
                log.warning("%s book %s at u=%s -> resync", sym, res, (msg.get("data") or {}).get("u"))
                return sym
            return None
        if topic.startswith("publicTrade."):
            sym = topic.split(".", 1)[1]
            a = self.acc.get(sym)
            if a is None:
                return None
            self.msgs[sym] = self.msgs.get(sym, 0) + 1
            for t in msg.get("data") or ():
                try:
                    a.add(t["S"], float(t["p"]), float(t["v"]))
                except (KeyError, ValueError, TypeError):
                    continue
        return None

    def sample(self, ts_ms):
        """Append one row per symbol for sample time ts_ms; returns rows appended."""
        key = utc_key(ts_ms)
        n = 0
        for sym in self.symbols:
            bk, a = self.books[sym], self.acc[sym]
            row = np.full(NCOL, np.nan)
            row[0] = ts_ms
            ok = bk.ok and bk.bids and bk.asks
            if ok:
                bp, bq, ap, aq = bk.top(LEVELS)
                row[1] = 1
                row[2], row[3] = bp[0], ap[0]
                o = 4
                row[o:o + len(bp)] = bp
                row[o + LEVELS:o + LEVELS + len(bq)] = bq
                row[o + 2 * LEVELS:o + 2 * LEVELS + len(ap)] = ap
                row[o + 3 * LEVELS:o + 3 * LEVELS + len(aq)] = aq
            else:
                row[1] = 0
            t = CI["buy_vol"]
            row[t:t + 11] = (a.bv, a.sv, a.bc, a.sc, a.bvt, a.svt, a.bct, a.sct, a.bmax, a.smin, a.last)
            if ok:
                a.ref_bid, a.ref_ask = row[2], row[3]
            else:
                a.ref_bid = a.ref_ask = NAN
            a.reset()
            hb = self.bufs.get(sym)
            if hb is None or hb.key != key:
                if hb is not None and hb.n:
                    self._pending.append((sym, hb))
                hb = self.bufs[sym] = HourBuf(key)
            hb.append(row)
            n += 1
        self.samples += n
        return n

    def take_flush(self, everything=False, partial=False):
        """Collect buffers to write: completed hours (and all current ones if everything).

        ``partial``: also the current hours' rows that are not on disk yet; the
        buffers stay in place and keep filling (E12)."""
        jobs = list(self._pending or [])
        self._pending = []
        if everything:
            for sym, hb in list(self.bufs.items()):
                if hb.n > hb.written:
                    jobs.append((sym, hb))
            self.bufs = {}
        elif partial:
            for sym, hb in list(self.bufs.items()):
                if hb.n > hb.written:
                    jobs.append((sym, hb))
        return jobs

    def write_jobs(self, jobs, failed=None):
        """Write the unwritten rows of each job.

        ``failed``: list that receives the (sym, buffer) jobs to retry.  The async
        path passes its own list and re-queues them in the event-loop thread
        (review fix 8: the worker thread used to append to ``self._pending``,
        which the loop may rebind at the same time).  Without it (synchronous
        callers, already in the loop thread) they go to ``self._pending``."""
        files = 0
        retry = self._pending if failed is None else failed
        for sym, hb in jobs:
            start, end = hb.written, hb.n      # rows < n are complete (n is bumped after the fill)
            if end <= start:
                continue
            try:
                path, nb = write_hour(self.out_dir, sym, hb.key, hb.arr[start:end].copy())
                hb.written = max(hb.written, end)
                self.bytes_today[hb.key[0]] = self.bytes_today.get(hb.key[0], 0) + nb
                files += 1
            except Exception as e:
                self.flush_errors += 1
                hb.fails += 1
                log.exception("flush %s %s failed: %s", sym, hb.key, e)
                # a buffer that is no longer current would be lost: queue it again
                if self.bufs.get(sym) is not hb and hb.fails < FLUSH_MAX_TRIES:
                    retry.append((sym, hb))
        self.last_flush = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        self.last_flush_files = files
        if jobs:
            log.info("flushed %d files", files)
        return files

    def status(self):
        now = time.time()
        el = max(1e-6, now - self.t_status_prev)
        rate = (self.n_msgs - self.n_msgs_prev) / el
        self.n_msgs_prev, self.t_status_prev = self.n_msgs, now
        today = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
        return {
            "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "pid": os.getpid(),
            "uptime_s": round(now - self.started, 1),
            "out_dir": self.out_dir,
            "symbols": self.symbols,
            "universe_refreshed": (dt.datetime.fromtimestamp(self.universe_ts, dt.UTC).isoformat(timespec="seconds")
                                   if self.universe_ts else None),
            "connections": len(self.conns),
            "msgs_total": self.n_msgs,
            "msgs_per_s": round(rate, 1),
            "reconnects": self.reconnects,
            "resyncs_total": sum(self.resyncs.values()),
            "gap_events": self.gap_events,
            "crossed_events": self.crossed_events,
            "resyncs": {s: v for s, v in self.resyncs.items() if v},
            "book_ok": sum(1 for s in self.symbols if self.books[s].ok),
            "book_not_ok": [s for s in self.symbols if not self.books[s].ok],
            "samples_total": self.samples,
            "last_flush": self.last_flush,
            "last_flush_files": self.last_flush_files,
            "flush_errors": self.flush_errors,
            "flush_every_s": FLUSH_EVERY_S,
            "bytes_written_today": self.bytes_today.get(today, 0),
            "rss_mb": round(rss_mb(), 1),
            "paper_only": True,
            "note": "data collection only; not used for strategy scoring",
        }

    def write_status(self):
        st = self.status()
        os.makedirs(os.path.dirname(self.status_path), exist_ok=True)
        tmp = self.status_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f, indent=1)
        os.replace(tmp, self.status_path)
        return st

    # ---- async machinery -------------------------------------------------------------------
    async def refresh_universe(self, force=False):
        if self.fixed_symbols:
            if not self.symbols:
                self.set_symbols(self.fixed_symbols)
                self.universe_ts = time.time()
                return True
            return False
        for attempt in range(1000000):
            try:
                syms = await asyncio.to_thread(top_symbols, self.top_n)
                break
            except Exception as e:
                if self.symbols and not force:
                    log.warning("universe refresh failed (%s); keeping current list", e)
                    return False
                log.warning("universe fetch failed (%s); retry in 30 s", e)
                try:
                    await asyncio.wait_for(self.stop.wait(), 30)
                    return False
                except asyncio.TimeoutError:
                    continue
        self.universe_ts = time.time()
        changed = syms != self.symbols
        if changed:
            log.info("universe (%d): %s", len(syms), ",".join(syms))
            self.set_symbols(syms)
        return changed

    def start_conns(self):
        for t in self.conn_tasks:
            t.cancel()
        self.conn_tasks = []
        self.sym_conn = {}
        for k in range(0, len(self.symbols), SYMS_PER_CONN):
            grp = self.symbols[k:k + SYMS_PER_CONN]
            cid = k // SYMS_PER_CONN
            for s in grp:
                self.sym_conn[s] = cid
            self.conn_tasks.append(asyncio.create_task(self.conn_loop(cid, grp), name=f"conn{cid}"))

    async def _send(self, ws, op, args):
        for i in range(0, len(args), ARGS_PER_SUB):
            await ws.send(json.dumps({"op": op, "args": args[i:i + ARGS_PER_SUB]}))

    async def resync(self, sym):
        now = time.monotonic()
        if now - self.resync_last.get(sym, -1e9) < RESYNC_MIN_GAP_S:
            return
        self.resync_last[sym] = now
        self.resyncs[sym] = self.resyncs.get(sym, 0) + 1
        self.books[sym].invalidate()
        self.resync_req[sym] = now
        ws = self.conns.get(self.sym_conn.get(sym))
        if ws is None:
            return
        topic = f"orderbook.{DEPTH}.{sym}"
        try:
            await self._send(ws, "unsubscribe", [topic])
            await self._send(ws, "subscribe", [topic])
        except Exception as e:
            log.warning("resync send %s failed: %s", sym, e)

    async def conn_loop(self, cid, syms):
        import websockets
        backoff = 1.0
        args = [f"orderbook.{DEPTH}.{s}" for s in syms] + [f"publicTrade.{s}" for s in syms]
        while not self.stop.is_set():
            t_conn = time.monotonic()
            ping_task = None
            try:
                async with websockets.connect(WS_URL, ping_interval=None, close_timeout=5,
                                              max_size=2 ** 24, open_timeout=15) as ws:
                    for s in syms:
                        self.books[s].invalidate()
                        self.resync_req[s] = time.monotonic()
                    self.conns[cid] = ws
                    await self._send(ws, "subscribe", args)
                    log.info("conn%d connected (%s)", cid, ",".join(syms))
                    ping_task = asyncio.create_task(self._pinger(ws))
                    while not self.stop.is_set():
                        raw = await asyncio.wait_for(ws.recv(), RECV_TIMEOUT_S)
                        try:
                            msg = json.loads(raw)
                        except ValueError:
                            continue
                        if "topic" not in msg:
                            if msg.get("success") is False:
                                log.warning("conn%d control: %s", cid, msg)
                            continue
                        bad = self.handle(msg)
                        if bad is not None:
                            await self.resync(bad)
                        # pending resync that never produced a snapshot -> reconnect
                        now = time.monotonic()
                        for s in syms:
                            t = self.resync_req.get(s)
                            if t is not None and now - t > RESYNC_TIMEOUT_S:
                                raise RuntimeError(f"no snapshot for {s} after {RESYNC_TIMEOUT_S}s")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if self.stop.is_set():
                    break
                self.reconnects += 1
                if time.monotonic() - t_conn > 60:
                    backoff = 1.0
                d = min(60.0, backoff) * (0.7 + 0.6 * random.random())
                log.warning("conn%d dropped (%s: %s); reconnect in %.1fs", cid, type(e).__name__, e, d)
                backoff = min(60.0, backoff * 2)
                try:
                    await asyncio.wait_for(self.stop.wait(), d)
                except asyncio.TimeoutError:
                    pass
            finally:
                if ping_task:
                    ping_task.cancel()
                self.conns.pop(cid, None)
                for s in syms:
                    self.books[s].invalidate()

    async def _pinger(self, ws):
        while True:
            await asyncio.sleep(PING_S)
            await ws.send('{"op":"ping"}')

    async def flush_async(self, everything=False, partial=False):
        jobs = self.take_flush(everything, partial=partial)
        if not jobs:
            return 0
        failed = []
        async with self.write_lock:
            n = await asyncio.to_thread(self.write_jobs, jobs, failed)
        if failed:                         # back in the loop thread
            self._pending.extend(failed)
        return n

    async def sampler(self):
        nxt = math.floor(time.time()) + 1
        while not self.stop.is_set():
            d = nxt - time.time()
            if d > 0:
                try:
                    await asyncio.wait_for(self.stop.wait(), d)
                    break
                except asyncio.TimeoutError:
                    pass
            now = time.time()
            if now - nxt > 5:              # event loop stalled: skip missed seconds
                log.warning("sampler late by %.1fs", now - nxt)
                nxt = math.floor(now)
            self.sample(int(nxt * 1000))
            nxt += 1
            if self._pending:
                asyncio.create_task(self.flush_async())

    async def housekeeping(self):
        last_day = dt.datetime.now(dt.UTC).date()
        last_partial = time.time()
        while not self.stop.is_set():
            try:
                await asyncio.wait_for(self.stop.wait(), STATUS_EVERY_S)
                break
            except asyncio.TimeoutError:
                pass
            try:
                st = self.write_status()
                if st["rss_mb"] > RSS_SOFT_MB:
                    log.warning("rss %.0f MB > %d: early flush", st["rss_mb"], RSS_SOFT_MB)
                    await self.flush_async(everything=True)
                    last_partial = time.time()
                elif time.time() - last_partial >= FLUSH_EVERY_S:
                    last_partial = time.time()
                    await self.flush_async(partial=True)
                today = dt.datetime.now(dt.UTC).date()
                if today != last_day:
                    last_day = today
                    if await self.refresh_universe():
                        self.start_conns()
            except Exception as e:
                log.exception("housekeeping: %s", e)

    async def run(self, seconds=None):
        self.stop = asyncio.Event()
        self.write_lock = asyncio.Lock()
        self._pending = []
        today = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
        self.bytes_today[today] = sum(os.path.getsize(p) for p in
                                      glob.glob(os.path.join(self.out_dir, today, "*.parquet")))
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self.stop.set)
            except (NotImplementedError, RuntimeError):
                pass
        await self.refresh_universe(force=True)
        if self.stop.is_set():
            return
        self.start_conns()
        tasks = [asyncio.create_task(self.sampler()), asyncio.create_task(self.housekeeping())]
        if seconds:
            loop.call_later(seconds, self.stop.set)
        await self.stop.wait()
        log.info("stopping: final flush")
        for t in self.conn_tasks + tasks:
            t.cancel()
        await asyncio.gather(*self.conn_tasks, *tasks, return_exceptions=True)
        await self.flush_async(everything=True)
        self.write_status()
        log.info("stopped")


def _has_loop():
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


# --------------------------------------------------------------------------------------------
# offline self-test
# --------------------------------------------------------------------------------------------
def _snap(sym, u, bids, asks, seq=None):
    return {"topic": f"orderbook.{DEPTH}.{sym}", "type": "snapshot", "ts": 0,
            "data": {"s": sym, "b": [[str(p), str(q)] for p, q in bids],
                     "a": [[str(p), str(q)] for p, q in asks], "u": u, "seq": seq or u * 10}}


def _delta(sym, u, bids=(), asks=(), seq=None):
    return {"topic": f"orderbook.{DEPTH}.{sym}", "type": "delta", "ts": 0,
            "data": {"s": sym, "b": [[str(p), str(q)] for p, q in bids],
                     "a": [[str(p), str(q)] for p, q in asks], "u": u, "seq": seq or u * 10}}


def _trades(sym, rows):
    return {"topic": f"publicTrade.{sym}", "type": "snapshot", "ts": 0,
            "data": [{"T": 0, "s": sym, "S": s, "v": str(v), "p": str(p), "L": "ZeroPlusTick",
                      "i": "x", "BT": False} for s, p, v in rows]}


def selftest():
    fails = []

    def check(c, m):
        print(("PASS " if c else "FAIL ") + m)
        if not c:
            fails.append(m)

    S = "TESTUSDT"
    rec = Recorder(tempfile.mkdtemp(prefix="l2self_"), os.devnull, symbols=[S])
    rec.set_symbols([S])
    bk = rec.books[S]
    check(rec.handle(_snap(S, 100, [(100.0, 1), (99.9, 2), (99.8, 3)],
                           [(100.1, 1.5), (100.2, 2.5)])) is None and bk.ok, "snapshot loads book")
    check(max(bk.bids) == 100.0 and min(bk.asks) == 100.1, "best bid/ask after snapshot")
    rec.handle(_delta(S, 101, bids=[(100.0, 0), (99.95, 4)], asks=[(100.15, 1)]))
    check(100.0 not in bk.bids and bk.bids[99.95] == 4 and min(bk.asks) == 100.1, "delta delete + insert")
    rec.handle(_delta(S, 102, asks=[(100.1, 0.5)]))
    check(bk.asks[100.1] == 0.5, "delta size update")
    r = bk.apply("delta", {"u": 102, "b": [[99.0, 9]]})
    check(r == "stale" and 99.0 not in bk.bids, "duplicate u ignored")
    bad = rec.handle(_delta(S, 105, bids=[(99.7, 1)]))
    check(bad == S and not bk.ok and 99.7 not in bk.bids, "gap -> invalid + resync requested")
    check(bk.apply("delta", {"u": 106, "b": []}) == "ignored", "deltas ignored until snapshot")
    rec.handle(_snap(S, 1, [(101.0, 1)], [(101.1, 1)]))
    check(bk.ok and list(bk.bids) == [101.0] and bk.u == 1, "u=1 snapshot (service restart) overwrites")
    bad = rec.handle(_delta(S, 2, bids=[(101.2, 1)]))
    check(bad == S and not bk.ok, "crossed book -> resync")
    rec.handle(_snap(S, 10, [(100.0 - 0.1 * i, 1 + i) for i in range(60)],
                     [(100.1 + 0.1 * i, 2 + i) for i in range(60)]))
    rec.sample(1_700_000_000_000)
    rec.handle(_trades(S, [("Buy", 100.1, 2.0), ("Buy", 100.2, 1.0), ("Sell", 100.05, 3.0),
                           ("Sell", 100.0, 0.5), ("Sell", 99.9, 0.25)]))
    rec.sample(1_700_000_001_000)
    row = rec.bufs[S].rows()[-1]
    check(len(bk.bids) == DEPTH and len(bk.asks) == DEPTH, "book trimmed to depth 50")
    check(row[CI["ok"]] == 1 and abs(row[CI["bp9"]] - 99.1) < 1e-9 and row[CI["aq9"]] == 11, "top-10 levels")
    check(row[CI["buy_vol"]] == 3.0 and row[CI["buy_vol_touch"]] == 3.0 and row[CI["buy_cnt_touch"]] == 2,
          "buy volume at/through ask")
    check(row[CI["sell_vol"]] == 3.75 and row[CI["sell_vol_touch"]] == 0.75 and row[CI["sell_cnt"]] == 3,
          "sell volume at/through bid")
    check(row[CI["sell_px_min"]] == 99.9 and row[CI["buy_px_max"]] == 100.2, "trade extremes")
    jobs = rec.take_flush(everything=True)
    rec.write_jobs(jobs)
    path = hour_path(rec.out_dir, S, utc_key(1_700_000_000_000))
    t1 = pq.read_table(path)
    check(t1.num_rows == 2 and t1.column_names == COLS, "hour file written (2 rows, schema)")
    write_hour(rec.out_dir, S, utc_key(1_700_000_000_000), jobs[0][1].rows()[-1:])  # dup ts merge
    check(pq.read_table(path).num_rows == 2, "merge into existing hour file de-duplicates ts")
    import shutil
    shutil.rmtree(rec.out_dir, ignore_errors=True)
    print("selftest:", "OK" if not fails else f"{len(fails)} FAILED")
    return 0 if not fails else 1


def setup_logging(path, also_stderr=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hs = [logging.handlers.RotatingFileHandler(path, maxBytes=20 * 2 ** 20, backupCount=3)]
    if also_stderr:
        hs.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=hs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--seconds", type=float, default=None, help="stop after N seconds (smoke run)")
    ap.add_argument("--out-dir", default=None, help=f"parquet root (default {DEFAULT_OUT})")
    ap.add_argument("--status", default=None, help="status json path")
    ap.add_argument("--log", default=None, help="log file path")
    ap.add_argument("--top", type=int, default=TOP_N)
    ap.add_argument("--symbols", default=None, help="comma list overriding the top-N universe")
    a = ap.parse_args(argv)
    if a.selftest:
        logging.basicConfig(level=logging.ERROR)
        return selftest()
    out = a.out_dir or DEFAULT_OUT
    scratch = a.out_dir is not None
    status = a.status or (os.path.join(out, "l2rec_status.json") if scratch else DEFAULT_STATUS)
    logp = a.log or (os.path.join(out, "l2rec.log") if scratch else DEFAULT_LOG)
    setup_logging(logp, also_stderr=scratch or sys.stderr.isatty())
    syms = [s.strip().upper() for s in a.symbols.split(",")] if a.symbols else None
    rec = Recorder(out, status, top_n=max(1, min(a.top, TOP_N_MAX)), symbols=syms)
    log.info("l2rec start out=%s status=%s seconds=%s", out, status, a.seconds)
    asyncio.run(rec.run(seconds=a.seconds))
    return 0


if __name__ == "__main__":
    sys.exit(main())
