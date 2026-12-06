"""Microstructure feature engineering for the 2-second snapshot collector.

Everything here is pure local computation on public market data: order book
imbalance, taker flow, open-interest change, funding, liquidation flow,
short-horizon returns / realised volatility and BTC lead-lag context.
"""
import math
import time as _time
from collections import deque

import pyarrow as pa

import config
import mtf

# Order-flow / book families added 2026-11-14 (신규 5대 축):
#   whale  -- single taker prints far above the symbol's usual print size
#   vpin   -- volume-bucket order-flow toxicity (buy/sell imbalance per bucket)
#   wall   -- largest 25-level book wall and depth surge vs its own baseline
#   atr    -- true range in bps on 1 m / 5 m bars (dynamic TP/SL for swing holds)
FLOW_FEATURES = [
    "whale_buy_60s", "whale_sell_60s", "whale_net_60s", "whale_cnt_60s", "whale_burst",
    "vpin_60s", "vpin_300s", "vpin_trend",
    "wall_bid_usd", "wall_ask_usd", "wall_imb", "wall_imb_d60", "depth_surge",
    "atr_60s", "atr_300s",
]

# Multi-timeframe context (mtf.py): 15 m / 1 h / 4 h trend, range and taker-flow
# imbalance derived from the 1-minute bar series.  They are row columns so a
# swing genome can read them exactly like ret_300s, and mtf.py gives the replay
# backtester the same numbers from the stored 2 s parquet rows.
MTF_FEATURES = list(mtf.MTF_COLUMNS)

# Snapshot-row schema version, written into every row as the integer column ``fv``.
#   (missing) / 1 : rows written before 2026-11-21.  ``on_liquidation`` read the
#                   Bybit ``allLiquidation`` side backwards, so liq_long_60s held
#                   the SHORT liquidations and liq_short_60s the LONG ones.
#   2             : side fixed (Bybit v5 doc: S == "Buy" -> a long position was
#                   liquidated), plus ``next_funding_ms`` and the USD size of the
#                   best bid / best ask level (``bid1_usd`` / ``ask1_usd``, D9 impact).
#   3             : + the ``*_v2`` book columns below (fv >= 2 still means the
#                   liquidation sides are corrected).
FEATURE_SCHEMA_VERSION = 3
# Ask-side book bug (found 2026-11-21, coordinator wave 3): ``_sums`` sorts BOTH
# sides by descending price, so on the ask side it reads the FARTHEST (highest)
# levels instead of the best ones.  The old columns keep exactly that definition
# (stored history and evolved genomes depend on it); correctly computed columns
# sit beside them under new names.  old name -> corrected name:
BOOK_V2_COLUMNS = {
    "imb_l1": "imb_l1_v2",
    "imb_l5": "imb_l5_v2",
    "imb_l25": "imb_l25_v2",
    "ask_depth_usd_25": "ask_depth_usd_25_v2",
    "depth_usd_25": "depth_usd_25_v2",
    "depth_surge": "depth_surge_v2",
}
# Output columns whose *sign* depends on the liquidation side.  There are none:
# both liquidation columns are non-negative USD sums, and the old bug swapped
# them rather than flipping a sign.  Multiplying them by -1 would turn USD sums
# negative, so the correction for old rows (fv missing or < 2) is the swap below.
LIQ_SIGNED_COLUMNS = ()
# Column pairs that must be SWAPPED on rows with fv missing or < 2.
LIQ_SWAPPED_PAIRS = (("liq_long_60s", "liq_short_60s"),)


def fix_legacy_liq(row):
    """Correct one old (fv < 2 or no fv) feature row in place; returns the row."""
    try:
        fv = int(row.get("fv") or 0)
    except (TypeError, ValueError):
        fv = 0
    if fv >= 2:
        return row
    for a, b in LIQ_SWAPPED_PAIRS:
        if a in row or b in row:
            row[a], row[b] = row.get(b, 0.0), row.get(a, 0.0)
    for c in LIQ_SIGNED_COLUMNS:
        if c in row and row[c] is not None:
            row[c] = -row[c]
    return row


FEATURE_COLUMNS = [
    "ts", "symbol", "mid", "last", "spread_bps", "bid1", "ask1",
    "imb_l1", "imb_l5", "imb_l25", "bid_depth_usd_25", "ask_depth_usd_25",
    "depth_usd_25",
    "ret_5s", "ret_15s", "ret_30s", "ret_60s", "ret_180s", "ret_300s",
    "vol_60s", "vol_300s", "vol_ratio", "range_60s_bps", "pos_range_60s",
    "buy_vol_60s", "sell_vol_60s", "delta_60s", "buy_ratio_60s", "trades_60s",
    "oi", "oi_d60", "oi_d300", "funding", "funding_bps",
    "liq_long_60s", "liq_short_60s",
    "btc_ret_30s", "btc_ret_60s", "rel_ret_60s",
    "hour", "dow", "regime",
] + FLOW_FEATURES + MTF_FEATURES + ["next_funding_ms", "bid1_usd", "ask1_usd"] + \
    list(BOOK_V2_COLUMNS.values()) + ["fv"]


# Stored per row but NOT a feature (so it is not in FEATURE_COLUMNS, and synthetic
# rows built from FEATURE_COLUMNS do not get a 0 here).  The collector sets it on
# every published row (D8):
#   in_universe = 1    the symbol was in the top-N universe at this snapshot
#                      (entries and exits allowed);
#   in_universe = 0    quoted only because the arena still held a position in it
#                      (exit-only: the arena opens nothing on such a row and a
#                      replay must not either);
#   in_universe = null rows written before the column existed (all in-universe).
STORED_EXTRA_COLUMNS = ("in_universe",)


def _col_type(c):
    if c == "regime":
        return pa.string()
    if c == "fv":
        return pa.int16()
    if c == "in_universe":
        return pa.int8()
    return pa.float64()


PARQUET_SCHEMA = pa.schema(
    [pa.field("symbol", pa.string())] +
    [pa.field(c, _col_type(c)) for c in FEATURE_COLUMNS if c != "symbol"] +
    [pa.field(c, _col_type(c)) for c in STORED_EXTRA_COLUMNS]
)


def column_type(name):
    """pyarrow type of a stored tick column (float64 for unknown names)."""
    try:
        return PARQUET_SCHEMA.field(name).type
    except KeyError:
        return pa.float64()


def null_column(name, n):
    """``n`` typed nulls for a stored column a parquet file lacks (loader helper):
    concatenating files of different vintages needs the same type per column."""
    return pa.nulls(int(n), type=column_type(name))


def _f(v, default=0.0):
    try:
        if v is None:
            return default
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return default
        return x
    except (TypeError, ValueError):
        return default


class SymbolState:
    """Rolling state for one symbol, fed by websocket callbacks."""

    SAMPLE_MS = int(config.SNAPSHOT_SEC * 1000)
    MAX_SAMPLES = 200          # 2s samples -> 400 s of price history
    ROLL_GAP_MS = max(10000, 5 * SAMPLE_MS)   # a pause this long restarts the 2 s windows

    def __init__(self, symbol):
        self.symbol = symbol
        self.bids = {}          # price(float) -> size(float)
        self.asks = {}
        self.book_ready = False
        self.book_updates = 0
        # book integrity (B1/B2): update id of the last applied message, wall
        # time (ms) of the last applied book message, and why/how often the book
        # had to be rebuilt.  ``resync_needed`` tells the collector to resubscribe.
        self.book_u = -1
        self.last_book_ms = 0
        self.resync_needed = False
        self.book_gaps = 0
        self.book_crossed = 0
        self.book_resets = 0
        self.last = 0.0
        self.mark = 0.0
        self.funding = 0.0
        self.next_funding_ms = 0.0   # ticker nextFundingTime (ms); 0 = not seen
        self.oi = 0.0
        self.bid1 = 0.0
        self.ask1 = 0.0
        self.px = deque(maxlen=self.MAX_SAMPLES)      # (ts_ms, mid)
        self.oi_hist = deque(maxlen=self.MAX_SAMPLES)  # (ts_ms, oi)
        self.trade_buckets = deque(maxlen=400)        # (sec, buy_vol, sell_vol, n, notional)
        self.cur_sec = 0
        self.cur_buy = 0.0
        self.cur_sell = 0.0
        self.cur_n = 0
        self.cur_notional = 0.0
        self.liqs = deque(maxlen=2000)                # (ts_ms, side(+1 long liq / -1 short liq), usd)
        self.last_trade_ts = 0
        self.msg_count = 0
        # --- whale / VPIN state (public taker prints only) ---
        self.whale_buckets = deque(maxlen=400)       # (sec, buy_usd, sell_usd, n)
        self.w_sec = 0
        self.w_buy = self.w_sell = 0.0
        self.w_n = 0
        self.vpin_buckets = deque(maxlen=80)         # [buy_usd, sell_usd] closed volume buckets
        self.vp_cur = [0.0, 0.0]
        self.vp_bucket_usd = float(getattr(config, "VPIN_BUCKET_MIN_USD", 20000.0))
        self.vpin_ready = 0
        # --- 1 m / 5 m bars for ATR and the 15 m / 1 h / 4 h context (mtf.py)
        self.mb = deque(maxlen=330)                  # [minute, high, low, close, buy_usd, sell_usd]
        self.cur_min = 0
        self.cur_hi = 0.0
        self.cur_lo = 0.0
        self.prev_delta = 0.0                        # previous snapshot delta_60s (bar flow)
        self.prev_mid = 0.0                          # previous snapshot price (bar close)
        # --- book wall / depth baseline ---
        self.depth_hist = deque(maxlen=220)          # (ts_ms, depth_usd_25, wall_imb)
        self.depth_hist_v2 = deque(maxlen=220)       # (ts_ms, depth_usd_25_v2) best levels

    # ---------------- order book ----------------

    def reset_book(self):
        """Forget the local book (reconnect / resubscribe): no row until a snapshot."""
        self.bids.clear()
        self.asks.clear()
        self.book_ready = False
        self.book_u = -1
        self.bid1 = self.ask1 = 0.0
        self.book_resets += 1

    def _invalidate(self, why):
        self.book_ready = False
        self.resync_needed = True
        if why == "gap":
            self.book_gaps += 1
        else:
            self.book_crossed += 1
        return why

    def on_orderbook(self, data, typ=None, now_ms=None):
        """Apply one Bybit v5 orderbook message -> status string.

        'snapshot' / 'ok' applied; 'stale' (u <= current) and 'ignored' (delta
        while no snapshot) dropped; 'gap' (u != current + 1), 'crossed' (best
        bid >= best ask) and 'empty' (a side has no level) invalidate the book
        and set ``resync_needed`` - the collector then resubscribes the topic
        and no row is published for the symbol until a fresh snapshot (B2).
        Messages without ``u`` (tests, old fixtures) skip the sequence check.
        """
        typ = typ or data.get("type")
        try:
            u = int(data.get("u", -1))
        except (TypeError, ValueError):
            u = -1
        if typ == "snapshot" or u == 1:      # u == 1: service restart -> full book
            self.bids.clear()
            self.asks.clear()
            for p, s in data.get("b", []):
                sz = _f(s)
                if sz > 0:
                    self.bids[_f(p)] = sz
            for p, s in data.get("a", []):
                sz = _f(s)
                if sz > 0:
                    self.asks[_f(p)] = sz
            self.book_u = u
            self.book_ready = True
            self.resync_needed = False
            status = "snapshot"
        else:
            if not self.book_ready:
                return "ignored"
            if u >= 0 and self.book_u >= 0:
                if u <= self.book_u:
                    return "stale"
                if u != self.book_u + 1:
                    return self._invalidate("gap")
            for p, s in data.get("b", []):
                px, sz = _f(p), _f(s)
                if sz <= 0:
                    self.bids.pop(px, None)
                else:
                    self.bids[px] = sz
            for p, s in data.get("a", []):
                px, sz = _f(p), _f(s)
                if sz <= 0:
                    self.asks.pop(px, None)
                else:
                    self.asks[px] = sz
            if u >= 0:
                self.book_u = u
            status = "ok"
        self.book_updates += 1
        self.msg_count += 1
        self._refresh_top()
        if not self.bids or not self.asks:
            self._invalidate("empty")
            return "empty"
        if self.bid1 >= self.ask1:
            self._invalidate("crossed")
            return "crossed"
        self.last_book_ms = int(now_ms) if now_ms is not None else int(_time.time() * 1000)
        return status

    def book_fresh(self, now_ms, max_age_ms=None):
        """True when the book is valid and was updated within ``BOOK_STALE_SEC`` (B1)."""
        if not self.book_ready or self.bid1 <= 0 or self.ask1 <= 0 or self.bid1 >= self.ask1:
            return False
        if max_age_ms is None:
            max_age_ms = float(getattr(config, "BOOK_STALE_SEC", 10.0)) * 1000.0
        return (now_ms - self.last_book_ms) <= max_age_ms

    def _refresh_top(self):
        # an emptied side must not keep its old best price (it was a phantom quote)
        self.bid1 = max(self.bids) if self.bids else 0.0
        self.ask1 = min(self.asks) if self.asks else 0.0

    # ---------------- tickers / trades / liquidations ----------------

    def on_ticker(self, d):
        self.last = _f(d.get("lastPrice"), self.last)
        self.mark = _f(d.get("markPrice"), self.mark)
        self.funding = _f(d.get("fundingRate"), self.funding)
        nft = _f(d.get("nextFundingTime"), 0.0)
        if nft > 0:
            self.next_funding_ms = nft
        oi = _f(d.get("openInterest"), 0.0)
        if oi > 0:
            self.oi = oi
        self.msg_count += 1

    def on_trade(self, d):
        px = _f(d.get("p"))
        sz = _f(d.get("v"))
        side = (d.get("S") or "").lower()      # Buy / Sell
        sec = int(d.get("T", 0)) // 1000
        if sec != self.cur_sec:
            self._roll_trade_bucket(sec)
        notional = px * sz
        if side == "buy":
            self.cur_buy += sz
        else:
            self.cur_sell += sz
        self.cur_n += 1
        self.cur_notional += notional
        self.last_trade_ts = int(d.get("T", 0))
        self.msg_count += 1
        self._on_flow(sec, side, notional)

    # ---------------- whale / VPIN ----------------

    WHALE_MIN_USD = float(getattr(config, "WHALE_MIN_USD", 50000.0))

    def _on_flow(self, sec, side, notional):
        """Whale prints (single fills >= WHALE_MIN_USD) and VPIN volume buckets."""
        if notional >= self.WHALE_MIN_USD:
            if sec != self.w_sec:
                if self.w_sec:
                    self.whale_buckets.append((self.w_sec, self.w_buy, self.w_sell, self.w_n))
                self.w_sec = sec
                self.w_buy = self.w_sell = 0.0
                self.w_n = 0
            if side == "buy":
                self.w_buy += notional
            else:
                self.w_sell += notional
            self.w_n += 1
        # VPIN: close a bucket once it holds `vp_bucket_usd` of notional
        self.vp_cur[0 if side == "buy" else 1] += notional
        if self.vp_cur[0] + self.vp_cur[1] >= self.vp_bucket_usd:
            self.vpin_buckets.append([self.vp_cur[0], self.vp_cur[1]])
            self.vp_cur = [0.0, 0.0]
            self.vpin_ready += 1
            # bucket size tracks ~5 s of turnover so VPIN stays comparable across symbols
            turn = 0.0
            for _s, _b, _a, _c, nt in list(self.trade_buckets)[-60:]:
                turn += nt
            if turn > 0:
                self.vp_bucket_usd = max(20_000.0, min(2_000_000.0, turn / 12.0))

    def _roll_trade_bucket(self, new_sec):
        if self.cur_sec:
            self.trade_buckets.append((self.cur_sec, self.cur_buy, self.cur_sell,
                                       self.cur_n, self.cur_notional))
        self.cur_sec = new_sec
        self.cur_buy = self.cur_sell = 0.0
        self.cur_n = 0
        self.cur_notional = 0.0

    def on_liquidation(self, d):
        # v5 allLiquidation: {"T": ms, "s": symbol, "S": "Buy"/"Sell", "v": size, "p": price}
        side = (d.get("S") or "").lower()
        usd = _f(d.get("p")) * _f(d.get("v"))
        # Bybit v5 allLiquidation: S == "Buy" means a LONG position was liquidated
        # (feedrec.py reads it the same way).  Before FEATURE_SCHEMA_VERSION 2 this
        # line had the sides reversed (E2): rows without fv>=2 carry swapped
        # liq_long_60s / liq_short_60s - see LIQ_SWAPPED_PAIRS / fix_legacy_liq().
        self.liqs.append((int(d.get("T", 0)), 1 if side == "buy" else -1, usd))

    # ---------------- snapshot ----------------

    @staticmethod
    def _sums_best(books, n, ask):
        """Size and USD of the BEST n levels: highest bids, LOWEST asks (v2 columns)."""
        items = sorted(books.items(), reverse=not ask)
        tot = 0.0
        usd = 0.0
        for px, sz in items[:n]:
            tot += sz
            usd += px * sz
        return tot, usd

    def _sums(self, books, n):
        # LEGACY definition, kept unchanged for the old columns: descending price on
        # both sides, i.e. the farthest asks.  Correct values: _sums_best / *_v2.
        items = sorted(books.items(), reverse=True)
        tot = 0.0
        usd = 0.0
        for px, sz in items[:n]:
            tot += sz
            usd += px * sz
        return tot, usd

    def _ret(self, n):
        if len(self.px) <= n:
            return 0.0
        p0 = self.px[-1 - n][1]
        p1 = self.px[-1][1]
        if p0 <= 0:
            return 0.0
        return (p1 / p0 - 1.0) * 1e4

    def _samples(self, n):
        return [t[1] for t in list(self.px)[-n:]] if self.px else []

    def _whale_window(self, now_ms, sec):
        """Whale (single-print) buy/sell USD and count inside the last `sec` seconds."""
        lo = now_ms - sec * 1000
        buy = sell = 0.0
        n = 0
        for s, b, a, c in self.whale_buckets:
            if s * 1000 >= lo:
                buy += b
                sell += a
                n += c
        if self.w_sec and self.w_sec * 1000 >= lo:
            buy += self.w_buy
            sell += self.w_sell
            n += self.w_n
        return buy, sell, n

    def _whale_baseline(self, now_ms, sec=60):
        """Mean whale count per `sec`-window over the previous 5 minutes."""
        hi = now_ms - sec * 1000
        lo = now_ms - 6 * sec * 1000
        n = 0
        for s, _b, _a, c in self.whale_buckets:
            ts = s * 1000
            if lo <= ts < hi:
                n += c
        return n / 5.0

    def _vpin(self, k):
        if not self.vpin_buckets or k <= 0:
            return 0.0
        rows = list(self.vpin_buckets)[-k:]
        tot = 0.0
        imb = 0.0
        for b, a in rows:
            s = b + a
            if s <= 0:
                continue
            tot += s
            imb += abs(b - a)
        return (imb / tot) if tot > 0 else 0.0

    def _atr_bps(self, n_bars=14, agg=1):
        """Wilder-ish ATR in bps from the last n 1 m bars (agg=5 -> 5 m bars)."""
        bars = list(self.mb)
        if agg > 1:
            rolled = []
            for i in range(0, len(bars) - agg + 1, agg):
                grp = bars[i:i + agg]
                rolled.append([grp[0][0], max(b[1] for b in grp), min(b[2] for b in grp), grp[-1][3]])
            bars = rolled
        if len(bars) < 3:
            return 0.0
        bars = bars[-(n_bars + 1):]
        trs = []
        for i in range(1, len(bars)):
            hi, lo, prev_c = bars[i][1], bars[i][2], bars[i - 1][3]
            if hi <= 0 or lo <= 0:
                continue
            tr = max(hi - lo, abs(hi - prev_c), abs(lo - prev_c))
            trs.append(tr)
        if not trs:
            return 0.0
        atr = sum(trs) / len(trs)
        close = bars[-1][3]
        return (atr / close * 1e4) if close > 0 else 0.0

    def _trade_window(self, now_ms, sec):
        lo = now_ms - sec * 1000
        buy = sell = 0.0
        n = 0
        for s, b, a, c, _notional in self.trade_buckets:
            if s * 1000 >= lo:
                buy += b
                sell += a
                n += c
        # include the in-progress second bucket
        if self.cur_sec * 1000 >= lo:
            buy += self.cur_buy
            sell += self.cur_sell
            n += self.cur_n
        return buy, sell, n

    def _liq_window(self, now_ms, sec):
        lo = now_ms - sec * 1000
        long_usd = short_usd = 0.0
        for ts, side, usd in self.liqs:
            if ts >= lo:
                if side > 0:
                    long_usd += usd
                else:
                    short_usd += usd
        return long_usd, short_usd

    def _oi_delta(self, now_ms, sec):
        if not self.oi_hist:
            return 0.0, 0.0
        lo = now_ms - sec * 1000
        ref = None
        for ts, oi in self.oi_hist:
            if ts <= lo:
                ref = oi
            else:
                break
        if ref is None:
            ref = self.oi_hist[0][1]
        if ref <= 0 or self.oi <= 0:
            return 0.0, 0.0
        return (self.oi / ref - 1.0) * 100.0, self.oi

    def build_row(self, now_ms):
        mid = 0.0
        if self.bid1 > 0 and self.ask1 > 0:
            mid = (self.bid1 + self.ask1) / 2.0
        elif self.last > 0:
            mid = self.last
        elif self.px:
            mid = self.px[-1][1]
        if mid <= 0:
            return None

        # The return/vol windows count samples, not seconds.  After a pause in
        # this symbol's rows (stale book skipped by the collector, resubscribe,
        # event-loop stall) the old samples would stretch "ret_60s" over the gap,
        # so the 2 s rolling state restarts instead (bars in ``mb`` are
        # minute-labelled and are kept).
        if self.px and (now_ms - self.px[-1][0]) > self.ROLL_GAP_MS:
            self.px.clear()
            self.oi_hist.clear()
            self.depth_hist.clear()
            self.depth_hist_v2.clear()

        if self.px and (now_ms - self.px[-1][0]) < self.SAMPLE_MS // 2:
            self.px[-1] = (now_ms, mid)
        else:
            self.px.append((now_ms, mid))
        self.oi_hist.append((now_ms, self.oi))

        b1, _ = self._sums(self.bids, 1)
        a1, _ = self._sums(self.asks, 1)
        b5, _ = self._sums(self.bids, 5)
        a5, _ = self._sums(self.asks, 5)
        a25v, a25usd = self._sums(self.asks, 25)
        b25v, b25usd = self._sums(self.bids, 25)
        # v2: best levels on the ask side (the bid side above is already the best)
        a1b, _ = self._sums_best(self.asks, 1, ask=True)
        a5b, _ = self._sums_best(self.asks, 5, ask=True)
        a25vb, a25usdb = self._sums_best(self.asks, 25, ask=True)

        def imb(bd, ad):
            tot = bd + ad
            return (bd - ad) / tot if tot > 0 else 0.0

        spread_bps = ((self.ask1 - self.bid1) / mid * 1e4) if (self.ask1 > 0 and self.bid1 > 0) else 0.0

        rets = {}
        for name, sec in (("ret_5s", 5), ("ret_15s", 15), ("ret_30s", 30),
                          ("ret_60s", 60), ("ret_180s", 180), ("ret_300s", 300)):
            n = max(1, int(round(sec / config.SNAPSHOT_SEC)))
            rets[name] = self._ret(n)

        smp = self._samples(31)
        if len(smp) > 3:
            r2 = [(smp[i] / smp[i - 1] - 1.0) for i in range(1, len(smp)) if smp[i - 1] > 0]
            mean = sum(r2) / len(r2)
            vol60 = math.sqrt(sum((x - mean) ** 2 for x in r2) / max(1, len(r2) - 1)) * 1e4
        else:
            vol60 = 0.0

        smp3 = self._samples(151)
        if len(smp3) > 10:
            r5 = [(smp3[i] / smp3[i - 1] - 1.0) for i in range(1, len(smp3)) if smp3[i - 1] > 0]
            mean = sum(r5) / len(r5)
            vol300 = math.sqrt(sum((x - mean) ** 2 for x in r5) / max(1, len(r5) - 1)) * 1e4
        else:
            vol300 = 0.0

        win = smp[-31:] if len(smp) >= 2 else [mid]
        hi, lo = max(win), min(win)
        range_bps = (hi - lo) / mid * 1e4 if mid > 0 else 0.0
        pos_range = ((mid - lo) / (hi - lo)) if hi > lo else 0.5

        buy, sell, n = self._trade_window(now_ms, 60)
        tot = buy + sell
        delta = (buy - sell) / tot if tot > 0 else 0.0

        # --- whale prints in the last 60 s vs the symbol's own baseline ---
        w_buy, w_sell, w_n = self._whale_window(now_ms, 60)
        w_tot = w_buy + w_sell
        w_net = ((w_buy - w_sell) / w_tot) if w_tot > 0 else 0.0
        base = self._whale_baseline(now_ms, 60)
        w_burst = (w_n / base) if base > 0 else (float(w_n) if w_n else 0.0)

        # --- VPIN (volume-bucket toxicity) ---
        v60 = self._vpin(12)
        v300 = self._vpin(60)

        # --- largest 25-level book wall + depth surge ---
        bid_items = sorted(self.bids.items(), reverse=True)[:25]
        ask_items = sorted(self.asks.items())[:25]
        wall_bid = max((px * sz for px, sz in bid_items), default=0.0)
        wall_ask = max((px * sz for px, sz in ask_items), default=0.0)
        wall_tot = wall_bid + wall_ask
        wall_imb = ((wall_bid - wall_ask) / wall_tot) if wall_tot > 0 else 0.0
        depth_now = b25usd + a25usd
        prev = [d for (t, d, _w) in self.depth_hist if now_ms - t >= 5000]
        depth_base = (sum(prev[-150:]) / len(prev[-150:])) if prev else 0.0
        depth_surge = (depth_now / depth_base) if depth_base > 0 else 1.0
        wall_prev = None
        for (t, _d, w) in self.depth_hist:
            if now_ms - t >= 60000:
                wall_prev = w
        wall_d60 = (wall_imb - wall_prev) if wall_prev is not None else 0.0
        self.depth_hist.append((now_ms, depth_now, wall_imb))
        depth_now_v2 = b25usd + a25usdb
        prev2 = [d for (t, d) in self.depth_hist_v2 if now_ms - t >= 5000]
        base2 = (sum(prev2[-150:]) / len(prev2[-150:])) if prev2 else 0.0
        depth_surge_v2 = (depth_now_v2 / base2) if base2 > 0 else 1.0
        self.depth_hist_v2.append((now_ms, depth_now_v2))

        # --- ATR on 1 m / 5 m bars, and the completed-bar series mtf.py reads ---
        minute = int(now_ms // 60000)
        if minute != self.cur_min:
            if self.cur_min and self.cur_hi > 0:
                # close = 이 분의 마지막 스냅샷 가격 (다음 분 첫 틱이 아니다).
                # 리플레이(mtf.bars_from_rows)와 정의를 맞추기 위해서다.
                close_px = self.prev_mid if self.prev_mid > 0 else mid
                # flow = 직전 스냅샷의 delta_60s (리플레이의 바 흐름과 같은 정의)
                self.mb.append([self.cur_min, self.cur_hi, self.cur_lo, close_px,
                                self.prev_delta, 1.0])
            self.cur_min = minute
            self.cur_hi = mid
            self.cur_lo = mid
        else:
            if mid > self.cur_hi:
                self.cur_hi = mid
            if mid < self.cur_lo or self.cur_lo <= 0:
                self.cur_lo = mid
        atr_1m = self._atr_bps(14, 1)
        atr_5m = self._atr_bps(14, 5)

        oi_d60, oi = self._oi_delta(now_ms, 60)
        oi_d300, _ = self._oi_delta(now_ms, 300)
        liq_long, liq_short = self._liq_window(now_ms, 60)

        vol_ratio = (vol60 / vol300) if vol300 > 0 else 1.0
        if vol300 > 0 and vol60 > 0:
            if vol_ratio > 1.8:
                regime = "hot"
            elif vol_ratio < 0.7:
                regime = "calm"
            else:
                regime = "normal"
        else:
            regime = "warmup"

        import datetime as _dt
        dt = _dt.datetime.fromtimestamp(now_ms / 1000, _dt.timezone.utc)

        row = {
            "ts": float(now_ms),
            "symbol": self.symbol,
            "mid": mid,
            "last": self.last or mid,
            "spread_bps": spread_bps,
            # no fabricated zero-spread book: a missing side stays 0 and the
            # arena skips the row (it never trades or exits on bid/ask <= 0)
            "bid1": self.bid1,
            "ask1": self.ask1,
            "imb_l1": imb(b1, a1),
            "imb_l5": imb(b5, a5),
            "imb_l25": imb(b25v, a25v),
            "bid_depth_usd_25": b25usd,
            "ask_depth_usd_25": a25usd,
            "depth_usd_25": b25usd + a25usd,
            "ret_5s": rets["ret_5s"], "ret_15s": rets["ret_15s"], "ret_30s": rets["ret_30s"],
            "ret_60s": rets["ret_60s"], "ret_180s": rets["ret_180s"], "ret_300s": rets["ret_300s"],
            "vol_60s": vol60, "vol_300s": vol300, "vol_ratio": vol_ratio,
            "range_60s_bps": range_bps, "pos_range_60s": pos_range,
            "buy_vol_60s": buy, "sell_vol_60s": sell, "delta_60s": delta,
            "buy_ratio_60s": (buy / tot) if tot > 0 else 0.5, "trades_60s": float(n),
            "oi": oi, "oi_d60": oi_d60, "oi_d300": oi_d300,
            "funding": self.funding, "funding_bps": self.funding * 1e4,
            "liq_long_60s": liq_long, "liq_short_60s": liq_short,
            "btc_ret_30s": 0.0, "btc_ret_60s": 0.0, "rel_ret_60s": 0.0,
            "hour": float(dt.hour), "dow": float(dt.weekday()),
            "regime": regime,
            "whale_buy_60s": w_buy, "whale_sell_60s": w_sell, "whale_net_60s": w_net,
            "whale_cnt_60s": float(w_n), "whale_burst": float(w_burst),
            "vpin_60s": round(v60, 4), "vpin_300s": round(v300, 4),
            "vpin_trend": round(v60 - v300, 4),
            "wall_bid_usd": wall_bid, "wall_ask_usd": wall_ask,
            "wall_imb": round(wall_imb, 4), "wall_imb_d60": round(wall_d60, 4),
            "depth_surge": round(depth_surge, 3),
            "atr_60s": round(atr_1m, 2), "atr_300s": round(atr_5m, 2),
            "next_funding_ms": float(self.next_funding_ms),
            # USD resting at the best bid / best ask (the arena's size impact, D9)
            "bid1_usd": (self.bid1 * self.bids.get(self.bid1, 0.0)) if self.bid1 > 0 else 0.0,
            "ask1_usd": (self.ask1 * self.asks.get(self.ask1, 0.0)) if self.ask1 > 0 else 0.0,
            # corrected book columns (BOOK_V2_COLUMNS): best levels on both sides
            "imb_l1_v2": imb(b1, a1b),
            "imb_l5_v2": imb(b5, a5b),
            "imb_l25_v2": imb(b25v, a25vb),
            "ask_depth_usd_25_v2": a25usdb,
            "depth_usd_25_v2": b25usd + a25usdb,
            "depth_surge_v2": round(depth_surge_v2, 3),
            "fv": FEATURE_SCHEMA_VERSION,
        }
        # 15 m / 1 h / 4 h context from the completed bars (mtf.py owns the maths,
        # the replay builds the same bars from parquet and gets identical values).
        row.update(mtf.mtf_from_bars(self.mb))
        self.prev_delta = delta
        self.prev_mid = mid
        return row
