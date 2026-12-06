"""Layer 1 - 24/7 Bybit microstructure collector (public market data only).

Streams order books, tickers (price/funding/open interest), public trades and
liquidations for the top-50 liquid USDT perpetuals, builds a 2-second feature
row per symbol, publishes the live batch for the paper arena and writes daily
parquet chunks under /opt/v133_evo/data/ticks.

Subscription handling: topics are sharded over three connections (order book /
trades+tickers / liquidations) and kept in sync with the universe by
subscribe/unsubscribe diffs, so a 15-minute universe refresh never needs to tear
down a socket (no re-snapshot gap, no dropped ticks).
"""
import asyncio
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone

import aiohttp
import pyarrow as pa
import pyarrow.parquet as pq

import bybit
import config
import features
import ledger

log = logging.getLogger("collector")

STATUS_PATH = os.path.join(config.STATE, "collector_status.json")
LIVE_PATH = os.path.join(config.STATE, "live_snapshot.json")
UNIVERSE_PATH = os.path.join(config.STATE, "universe.json")
HELD_PATH = os.path.join(config.STATE, "arena_held_symbols.json")   # written by arena.py (D8)

state = {}          # symbol -> features.SymbolState
universe = []
buffers = []        # rows pending parquet flush
rows_total = 0
rows_today = 0
today = None
errors = 0
dropped = 0         # rows skipped because a symbol had no book yet
ws_status = {}
oi_cache = {}
TOPIC_BATCH = 10    # Bybit public subscribe request limit
SUB_GAP = 0.25      # seconds between subscribe requests
# Unsaved rows kept in memory when a parquet flush fails: ~50 symbols x 2 s is
# 25 rows/s, so 30 000 rows is ~20 min of ticks.  A feature row held as a dict
# is ~2-3 KB, so the cap bounds the buffer near 100 MB: enough to ride out a
# transient disk error, small enough that a permanent one cannot grow the
# collector without limit.
FLUSH_RETAIN_MAX = 30000
stale_skipped = 0   # rows withheld because the symbol's book was stale/invalid (B1)
RESYNC_MIN_GAP_S = 15.0
_resync_at = {}     # symbol -> time of the last resubscribe request


def _needs_resync(sym, now=None):
    """True when ``sym``'s book is invalid and no resubscribe went out recently."""
    st = state.get(sym)
    if st is None:
        return False
    now = time.time() if now is None else now
    # an invalid book, or a valid one that stopped updating (dead topic): both
    # get a fresh snapshot by resubscribing
    if not getattr(st, "resync_needed", False) and not (
            st.book_ready and not st.book_fresh(now * 1000.0)):
        return False
    if now - _resync_at.get(sym, 0.0) < RESYNC_MIN_GAP_S:
        return False
    _resync_at[sym] = now
    return True


# ---------------------------------------------------- held symbols (D8)
kept = []           # symbols outside the top-N still quoted because the arena holds them
kept_since = {}     # symbol -> time (s) it was first kept alive
_held_cache = {"mtime": None, "ts": 0, "symbols": frozenset()}


def read_held(now=None):
    """Symbols the arena holds (state/arena_held_symbols.json); empty when the file
    is missing, unreadable or older than HELD_SYMBOLS_FILE_MAX_AGE_SEC (arena down)."""
    now = time.time() if now is None else now
    try:
        mt = os.path.getmtime(HELD_PATH)
    except OSError:
        return frozenset()
    if mt != _held_cache["mtime"]:
        try:
            with open(HELD_PATH) as f:
                doc = json.load(f)
            _held_cache.update(mtime=mt, ts=float(doc.get("ts") or 0),
                               symbols=frozenset(str(x) for x in doc.get("symbols") or ()))
        except Exception:
            return frozenset()
    max_age = float(getattr(config, "HELD_SYMBOLS_FILE_MAX_AGE_SEC", 120.0))
    if now * 1000.0 - _held_cache["ts"] > max_age * 1000.0:
        return frozenset()
    return _held_cache["symbols"]


def refresh_kept(now=None):
    """Recompute the kept-alive symbols and prune the state of everything else.

    A held symbol that left the universe keeps its state, subscriptions and rows
    (flagged ``in_universe`` 0) so the arena closes it at live quotes.  Bounded:
    at most KEEP_HELD_MAX_SYMBOLS (longest-kept first) and KEEP_HELD_MAX_SEC each;
    beyond that the symbol is dropped and the arena's 180 s stale-close applies.
    """
    global kept
    now = time.time() if now is None else now
    uni = set(universe)
    held = read_held(now)
    cand = [s for s in held if s not in uni]
    max_sec = float(getattr(config, "KEEP_HELD_MAX_SEC", 13 * 3600.0))
    for s in list(kept_since):
        if s not in cand:
            kept_since.pop(s, None)
    out = []
    for s in cand:
        t0 = kept_since.setdefault(s, now)
        if now - t0 <= max_sec:
            out.append(s)
    out.sort(key=lambda s: (kept_since[s], s))
    out = out[:int(getattr(config, "KEEP_HELD_MAX_SYMBOLS", 20))]
    for s in out:
        state.setdefault(s, features.SymbolState(s))
    keep = uni | set(out)
    for s in list(state):
        if s not in keep:
            state.pop(s, None)
    if out != kept:
        log.info("held symbols outside the universe kept alive: %s", ",".join(out) or "-")
    kept = out
    return out


def live_symbols():
    """Universe plus the held symbols kept alive (D8): what is subscribed and quoted."""
    if not kept:
        return list(universe)
    uni = set(universe)
    return list(universe) + [s for s in kept if s not in uni]


def reset_books():
    """Order-book socket (re)connected: every local book waits for its new snapshot."""
    for st in state.values():
        st.reset_book()


def setup_logging():
    os.makedirs(config.LOGS, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    fh = logging.FileHandler(os.path.join(config.LOGS, "collector.log"))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(sh)


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"), default=float)
    os.replace(tmp, path)


# ------------------------------------------------------------------ ws worker

class WsWorker:
    """One persistent public WS connection with automatic resubscribe.

    ``make_topics()`` is re-read every few seconds; added topics are subscribed
    and removed topics unsubscribed on the live socket.
    """

    def __init__(self, name, make_topics, on_connect=None):
        self.name = name
        self.make_topics = make_topics      # () -> list[str]
        self.on_connect = on_connect        # () -> None, called on every (re)connect
        self.ws = None
        self.last_msg = 0
        self.reconnects = 0
        self.subscribed = set()
        self.req_seq = 0
        self.req_topics = {}                # req_id -> chunk (subscribe acks)
        self.rejected = {}                  # topic -> (rejections, time of last)
        self.resyncs = 0

    async def _send(self, ws, op, topics):
        for i in range(0, len(topics), TOPIC_BATCH):
            chunk = topics[i:i + TOPIC_BATCH]
            self.req_seq += 1
            req_id = "%s-%d" % (op[:3], self.req_seq)
            if op == "subscribe":
                self.req_topics[req_id] = list(chunk)
                if len(self.req_topics) > 500:          # acks that never came
                    for k in list(self.req_topics)[:250]:
                        self.req_topics.pop(k, None)
            # the set is updated BEFORE the send: the ack (handled by the receive
            # loop while this coroutine sleeps) must find the topics there, or a
            # rejection would be undone by a late update and never retried
            if op == "subscribe":
                self.subscribed.update(chunk)
            else:
                self.subscribed.difference_update(chunk)
            await ws.send_str(json.dumps({"op": op, "args": chunk, "req_id": req_id}))
            await asyncio.sleep(SUB_GAP)

    def _retry_ok(self, topic, now=None):
        """A rejected topic is retried with a growing pause (30 s x rejections, max 15 min)."""
        rej = self.rejected.get(topic)
        if rej is None:
            return True
        n, last = rej
        now = time.time() if now is None else now
        return (now - last) >= min(900.0, 30.0 * n)

    def _on_sub_ack(self, msg):
        """Subscribe ack: on rejection forget the chunk so the sync loop retries it (B16)."""
        topics = self.req_topics.pop(msg.get("req_id"), None)
        if msg.get("success", True):
            for t in topics or ():
                self.rejected.pop(t, None)
            return
        log.warning("[%s] subscribe rejected (%s): %s", self.name,
                    ",".join(topics or ["?"])[:200], msg.get("ret_msg"))
        now = time.time()
        for t in topics or ():
            self.subscribed.discard(t)
            n = self.rejected.get(t, (0, 0.0))[0]
            self.rejected[t] = (n + 1, now)

    async def resync_topics(self, ws, topics):
        """Unsubscribe + subscribe: Bybit answers with a fresh book snapshot (B2)."""
        topics = [t for t in topics if t in self.subscribed]
        if not topics:
            return
        await self._send(ws, "unsubscribe", topics)
        await self._send(ws, "subscribe", topics)
        self.resyncs += len(topics)
        log.warning("[%s] resubscribed %d book topic(s) after a gap/crossed book: %s",
                    self.name, len(topics), ",".join(topics)[:200])

    async def _sync_loop(self, ws, stop):
        """Keep the live subscription set equal to the current universe."""
        while not stop.is_set():
            await asyncio.sleep(5)
            try:
                want = set(self.make_topics())
            except Exception:
                continue
            add = [t for t in want if t not in self.subscribed and self._retry_ok(t)]
            rem = [t for t in self.subscribed if t not in want]
            try:
                # a topic Bybit rejected before is retried alone, so one bad topic
                # cannot get its whole batch of good ones rejected again
                again = [t for t in add if t in self.rejected]
                add = [t for t in add if t not in self.rejected]
                for t in again:
                    await self._send(ws, "subscribe", [t])
                if add:
                    await self._send(ws, "subscribe", add)
                    log.info("[%s] subscribed %d new topics", self.name, len(add))
                if rem:
                    await self._send(ws, "unsubscribe", rem)
                    log.info("[%s] unsubscribed %d stale topics", self.name, len(rem))
                if self.name == "orderbook":
                    bad = [t for t in self.subscribed
                           if _needs_resync(t.rpartition(".")[2])]
                    if bad:
                        await self.resync_topics(ws, bad)
            except Exception as exc:
                log.warning("[%s] topic sync failed: %r", self.name, exc)
                return

    async def run(self, stop: asyncio.Event):
        backoff = 1.0
        while not stop.is_set():
            topics = self.make_topics()
            if not topics:
                await asyncio.sleep(2)
                continue
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.ws_connect(config.WS_PUBLIC, heartbeat=20,
                                               max_msg_size=8 * 1024 * 1024,
                                               autoping=True) as ws:
                        self.ws = ws
                        self.subscribed = set()
                        if self.on_connect is not None:
                            # a new socket gets fresh snapshots: deltas must never be
                            # applied on top of the book of the dead connection
                            try:
                                self.on_connect()
                            except Exception as exc:
                                log.warning("[%s] on_connect failed: %r", self.name, exc)
                        ws_status[self.name] = "connected"
                        log.info("[%s] connected, %d topics", self.name, len(topics))
                        backoff = 1.0
                        await self._send(ws, "subscribe", topics)
                        ws_status[self.name] = "subscribed"
                        sync = asyncio.create_task(self._sync_loop(ws, stop))
                        try:
                            async for msg in ws:
                                if stop.is_set():
                                    break
                                if msg.type == aiohttp.WSMsgType.TEXT:
                                    self.last_msg = time.time()
                                    try:
                                        self.handle(json.loads(msg.data))
                                    except Exception as exc:
                                        global errors
                                        errors += 1
                                        log.warning("[%s] handler error: %r", self.name, exc)
                                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                    break
                        finally:
                            sync.cancel()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                ws_status[self.name] = "error: %s" % repr(exc)[:120]
                log.warning("[%s] connection failed: %r (retry in %.1fs)", self.name, exc, backoff)
            finally:
                self.ws = None
                self.subscribed = set()
            self.reconnects += 1
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.7, 30.0)
        ws_status[self.name] = "stopped"

    def handle(self, msg):
        if msg.get("op") == "subscribe":
            self._on_sub_ack(msg)
            return
        topic = msg.get("topic") or ""
        data = msg.get("data")
        if not topic or data is None:
            return
        kind, _, sym = topic.rpartition(".")
        if kind == "":
            return
        st = state.get(sym)
        if st is None:
            return
        if kind.startswith("orderbook"):
            res = st.on_orderbook(data[0] if isinstance(data, list) else data, msg.get("type"))
            if res in ("gap", "crossed", "empty"):
                log.warning("[%s] %s book %s (u=%s): row withheld until resync", self.name,
                            sym, res, (data[0] if isinstance(data, list) else data).get("u"))
        elif kind == "tickers":
            st.on_ticker(data)
        elif kind == "publicTrade":
            for d in data:
                st.on_trade(d)
        elif kind == "allLiquidation":
            for d in data:
                st.on_liquidation(d)


# ------------------------------------------------------------------- universe

def warmup_bars(hours=5.0):
    """Preload each symbol's 1 m bar server from the parquet history at start.

    The 15 m / 1 h / 4 h columns (mtf.py) need up to 4 h of completed bars, so a
    collector that starts cold would report a neutral 0.0 context for hours and
    every swing strategy would sit out.  Rebuilding the bars from what the
    collector already wrote is cheap (one duckdb scan) and keeps the swing pool
    trading across restarts; the 2 s rolling state (px, OI, flow) still warms up
    organically, it only needs seconds of ticks.
    """
    import glob
    try:
        import duckdb
    except ModuleNotFoundError:
        log.warning("warmup: duckdb missing, MTF context starts empty")
        return 0
    files = sorted(glob.glob(os.path.join(config.TICKS, "*", "*.parquet")))
    if not files:
        log.info("warmup: no parquet yet, MTF context starts empty")
        return 0
    cutoff = (time.time() - (hours + 0.25) * 3600) * 1000.0
    con = duckdb.connect()
    # delta_60s is what mtf.bars_from_rows uses as the bar's flow (the live bar
    # takes it from the last snapshot of its minute).  Leaving it out of this
    # SELECT left every warmed-up bar at flow 0, so flow_900s/flow_3600s were
    # biased toward 0 for up to 15 min / 60 min after each restart.
    # union_by_name + the COALESCE keep an older chunk that has no delta_60s
    # column from killing the whole warm-up.
    cols = ("symbol, ts, mid, buy_vol_60s, sell_vol_60s, "
            "COALESCE(delta_60s, (buy_vol_60s - sell_vol_60s) "
            "/ NULLIF(buy_vol_60s + sell_vol_60s, 0)) AS delta_60s")
    try:
        frames = con.execute(
            "SELECT " + cols + " FROM read_parquet(?, union_by_name=true) "
            "WHERE ts >= ? ORDER BY symbol, ts", [files, cutoff]).fetchall()
    except Exception as exc:
        log.warning("warmup: history unreadable (%r), MTF context starts empty", exc)
        con.close()
        return 0
    con.close()
    by_sym = {}
    for sym, ts, mid, b, s, d in frames:
        by_sym.setdefault(sym, []).append({"ts": ts, "mid": mid,
                                           "buy_vol_60s": b, "sell_vol_60s": s,
                                           "delta_60s": d})
    import mtf
    bars = 0
    now_min = int(time.time() * 1000 // mtf.BAR_MS)
    for sym, rows in by_sym.items():
        st = state.get(sym)
        if st is None:
            continue
        bb = mtf.bars_from_rows(rows)
        # bars_from_rows always returns the *open* minute as a trailing bar.  Live
        # code only appends a bar when the minute rolls, so keeping that partial
        # bar here would leave a second bar with the same label for this minute
        # (an off-by-one in every index lookback: ret_3600s/ret_14400s/atr_3600s
        # would silently point one minute too far back).
        while bb and bb[-1][0] >= now_min:
            bb.pop()
        if not bb:
            continue
        st.mb.clear()
        for item in bb[-st.mb.maxlen:]:
            st.mb.append(item)
        # the current minute is still open: start a fresh partial bar so the next
        # snapshot does not double count it
        st.cur_min = 0
        st.cur_hi = st.cur_lo = 0.0
        bars += len(st.mb)
    log.info("warmup: %d symbols / %d one-minute bars from the last %.1f h of ticks",
             len(by_sym), bars, hours)
    return bars


async def refresh_universe(session, force=False):
    global universe
    try:
        rows = await bybit.tickers(session)
        try:
            instr = await bybit.instruments(session)
        except Exception as exc:
            log.warning("instruments-info failed (%r); falling back to STOCK_LIKE list", exc)
            instr = None
        new = bybit.rank_universe(rows, instr, current=universe)
        min_n = int(getattr(config, "MIN_UNIVERSE_SYMBOLS", 1))
        if not new or (universe and len(new) < min_n):
            # an empty/truncated ticker answer must not wipe every symbol's state
            # (and flatten every open paper position 180 s later) - B13
            log.warning("universe refresh refused: %d symbols resolved (< %d), keeping %d",
                        len(new), min_n, len(universe))
            return rows
        if force or new != universe:
            added = [s for s in new if s not in universe]
            removed = [s for s in universe if s not in new]
            held = read_held()
            for s in removed:
                if s not in held:          # D8: a held symbol keeps its state
                    state.pop(s, None)
            for s in new:
                state.setdefault(s, features.SymbolState(s))
            universe = new
            write_json_atomic(UNIVERSE_PATH, {"ts": int(time.time() * 1000), "symbols": universe,
                                              "turnover_24h": {r["symbol"]: float(r.get("turnover24h") or 0)
                                                               for r in rows if r["symbol"] in universe}})
            log.info("universe (%d): %s", len(universe), ",".join(universe))
            if added:
                log.info("added: %s", ",".join(added))
            if removed:
                log.info("removed: %s", ",".join(removed))
            # live workers pick the change up by themselves (subscribe/unsubscribe diff)
        return rows
    except Exception as exc:
        log.warning("universe refresh failed: %r", exc)
        return []


async def oi_poller(session, stop):
    """Correct ticker-provided OI with REST open interest every 5 minutes."""
    while not stop.is_set():
        for sym in list(universe):
            try:
                oi = await bybit.open_interest(session, sym)
                if oi:
                    oi_cache[sym] = oi
                    st = state.get(sym)
                    if st is not None and st.oi <= 0:
                        st.oi = oi
            except Exception:
                pass
            await asyncio.sleep(0.15)
        await asyncio.sleep(300)


# ------------------------------------------------------------------- snapshot

def _row_day(r):
    """UTC day folder of a row, from the row's own ts (not the flush time)."""
    try:
        return datetime.fromtimestamp(float(r["ts"]) / 1000.0, timezone.utc).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def flush_buffer(force=False):
    """Write the buffered rows, one parquet file per UTC day the rows belong to.

    Rows taken just before midnight used to land in the next day's folder,
    because the folder came from the flush time (B16).
    """
    global buffers, rows_today
    if not buffers:
        return
    if not force and len(buffers) < max(200, len(universe) * 100):
        return
    rows = buffers
    buffers = []
    by_day = {}
    for r in rows:
        by_day.setdefault(_row_day(r), []).append(r)
    unsaved = []
    first_exc = None
    for day in sorted(by_day):
        part = by_day[day]
        d = os.path.join(config.TICKS, day)
        try:
            last_ts = max(float(r.get("ts") or 0.0) for r in part)
            stamp = datetime.fromtimestamp(last_ts / 1000.0, timezone.utc).strftime("%H%M%S")
        except Exception:
            stamp = datetime.now(timezone.utc).strftime("%H%M%S")
        fname = os.path.join(d, stamp + ".parquet")
        k = 1
        while os.path.exists(fname):          # never overwrite an earlier chunk
            fname = os.path.join(d, "%s_%d.parquet" % (stamp, k))
            k += 1
        tmp = fname + ".tmp"
        try:
            os.makedirs(d, exist_ok=True)
            tbl = pa.Table.from_pylist(part, schema=features.PARQUET_SCHEMA)
            # write beside the target and rename: a half-written file (ENOSPC) must
            # never be picked up by warmup's read_parquet glob
            pq.write_table(tbl, tmp, compression="zstd")
            os.replace(tmp, fname)
            log.info("flushed %d rows -> %s (%.1f KB)", len(part), fname,
                     os.path.getsize(fname) / 1024.0)
        except Exception as exc:
            log.error("parquet flush failed: %r", exc)
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass
            unsaved.extend(part)
            if first_exc is None:
                first_exc = exc
    if first_exc is not None:
        # Keep every unsaved row (not just the last one) so a transient disk /
        # permission error loses nothing; the cap only bounds memory when the
        # failure persists.
        kept = unsaved if len(unsaved) <= FLUSH_RETAIN_MAX else unsaved[-FLUSH_RETAIN_MAX:]
        if len(kept) < len(unsaved):
            log.error("flush retain cap %d: dropping the %d oldest unsaved rows",
                      FLUSH_RETAIN_MAX, len(unsaved) - len(kept))
        buffers = kept + buffers
        raise first_exc


def publish_live(rows):
    write_json_atomic(LIVE_PATH, {"ts": int(time.time() * 1000), "rows": rows})


def next_deadline(deadline, now, wave):
    """Fixed-rate schedule: the next snapshot time after ``deadline``.

    ``sleep(wave)`` after the work drifted the cadence to 2.05-2.1 s, so the
    sample-count windows (ret_60s = 30 samples) really spanned 62-65 s (B15).
    A loop that fell more than one period behind restarts from ``now`` instead
    of firing a burst of catch-up snapshots.
    """
    nxt = deadline + wave
    if nxt <= now - wave:
        nxt = now + wave
    return nxt


def snapshot_rows(now_ms):
    """Build one batch: only symbols whose book is valid AND fresh (B1/B2)."""
    global errors, dropped, stale_skipped
    rows = []
    btc = None
    uni = set(universe)
    for sym in live_symbols():
        st = state.get(sym)
        if st is None or not st.book_ready:
            dropped += 1
            continue
        if not st.book_fresh(now_ms):
            # the last book is not a current price: publishing it with a new ts
            # let TP/SL fire at a frozen price and kept the arena's 180 s stale
            # watch from ever firing
            stale_skipped += 1
            continue
        try:
            row = st.build_row(now_ms)
        except Exception as exc:
            errors += 1
            log.warning("build_row %s failed: %r", sym, exc)
            continue
        if row is None:
            continue
        # D8: 0 = quoted only because the arena still holds it (exits only)
        row["in_universe"] = 1 if sym in uni else 0
        if sym == "BTCUSDT":
            btc = row
        rows.append(row)
    if btc is not None:
        b30 = btc["ret_30s"]
        b60 = btc["ret_60s"]
        for r in rows:
            r["btc_ret_30s"] = b30
            r["btc_ret_60s"] = b60
            r["rel_ret_60s"] = r["ret_60s"] - b60
            if r["symbol"] == "BTCUSDT":
                r["rel_ret_60s"] = 0.0
    return rows


async def snapshot_loop(stop, wave):
    global rows_total, rows_today, today, errors, dropped
    last_flush = time.time()
    last_status = 0
    deadline = time.monotonic()
    while not stop.is_set():
        deadline = next_deadline(deadline, time.monotonic(), wave)
        await asyncio.sleep(max(0.0, deadline - time.monotonic()))
        now_ms = int(time.time() * 1000)
        try:
            refresh_kept()
        except Exception as exc:
            log.warning("held-symbol refresh failed: %r", exc)
        rows = snapshot_rows(now_ms)
        if not rows:
            continue
        d = datetime.fromtimestamp(now_ms / 1000, timezone.utc).strftime("%Y-%m-%d")
        if today != d:
            today = d
            rows_today = 0
        buffers.extend(rows)
        rows_total += len(rows)
        rows_today += len(rows)
        publish_live(rows)
        if time.time() - last_flush >= config.FLUSH_SEC:
            try:
                flush_buffer(force=True)
            except Exception as exc:
                log.warning("flush cycle failed; %d unsaved rows kept in memory (cap %d): %r",
                            len(buffers), FLUSH_RETAIN_MAX, exc)
            last_flush = time.time()
        if time.time() - last_status >= 10:
            last_status = time.time()
            try:
                write_json_atomic(STATUS_PATH, {
                    "ts": int(time.time() * 1000),
                    "pid": os.getpid(),
                    "universe": universe,
                    "n_symbols": len(universe),
                    "kept_held": list(kept),
                    "rows_today": rows_today,
                    "rows_total": rows_total,
                    "buffered": len(buffers),
                    "ws": ws_status,
                    "topics": {w.name: len(w.subscribed) for w in WORKERS},
                    "reconnects": {w.name: w.reconnects for w in WORKERS},
                    "errors": errors,
                    "dropped_no_book": dropped,
                    "stale_book_skipped": stale_skipped,
                    "book_gaps": sum(getattr(s, "book_gaps", 0) for s in state.values()),
                    "book_crossed": sum(getattr(s, "book_crossed", 0) for s in state.values()),
                    "book_resyncs": sum(getattr(w, "resyncs", 0) for w in WORKERS),
                    "rejected_topics": sum(len(getattr(w, "rejected", {})) for w in WORKERS),
                    "book_ready": sum(1 for s in universe if state.get(s) and state[s].book_ready),
                    "data_dir": config.TICKS,
                })
            except Exception:
                pass


WORKERS = []


async def main():
    setup_logging()
    config.ensure_dirs()
    ledger.init()
    log.info("collector starting (snapshot=%.1fs, max_symbols=%d)", config.SNAPSHOT_SEC, config.MAX_SYMBOLS)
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

    async with aiohttp.ClientSession() as session:
        rows = await refresh_universe(session, force=True)
        if not universe:
            log.error("no universe resolved; retrying in loop")
        while not universe:
            await asyncio.sleep(10)
            await refresh_universe(session, force=True)

        # 15 m / 1 h / 4 h context (mtf.py) from the collected history, so the
        # swing pool is not blind for the first hours after a collector restart.
        try:
            warmup_bars()
        except Exception as exc:
            log.warning("warmup failed: %r", exc)

        ob = WsWorker("orderbook", lambda: ["orderbook.50.%s" % s for s in live_symbols()],
                      on_connect=reset_books)
        tr = WsWorker("trade", lambda: ["publicTrade.%s" % s for s in live_symbols()] +
                                            ["tickers.%s" % s for s in live_symbols()])
        lq = WsWorker("liquidation", lambda: ["allLiquidation.%s" % s for s in live_symbols()])
        WORKERS.extend([ob, tr, lq])

        async def universe_loop():
            while not stop.is_set():
                await asyncio.sleep(config.UNIVERSE_REFRESH_SEC)
                await refresh_universe(session)

        tasks = [
            asyncio.create_task(ob.run(stop)),
            asyncio.create_task(tr.run(stop)),
            asyncio.create_task(lq.run(stop)),
            asyncio.create_task(universe_loop()),
            asyncio.create_task(oi_poller(session, stop)),
            asyncio.create_task(snapshot_loop(stop, config.SNAPSHOT_SEC)),
        ]
        await stop.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    try:
        flush_buffer(force=True)
    except Exception as exc:
        log.warning("final flush failed; %d unsaved rows lost: %r", len(buffers), exc)
    log.info("collector stopped")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
