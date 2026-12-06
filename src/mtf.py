"""Multi-timeframe (15 m / 1 h / 4 h) context features for swing strategies.

The arena, the replay backtester and the collector must all agree on what "the
1 h trend" is, otherwise a swing genome that looks good in replay is a different
strategy live.  So the definition lives here once:

    a 1-minute bar series is built from the 2 s snapshots,
    ``[minute, high, low, close, flow, weight]``,

and every derived column is a function of the *completed* bars only (a bar is
complete once its minute has passed, exactly like ``features.SymbolState.mb``):

    ret_900s / ret_3600s / ret_14400s   close-to-close change over 15 / 60 / 240 bars
    atr_3600s                            ATR in bps over the last 60 one-minute bars
    range_3600s_bps                      (highest high - lowest low) / close, 60 bars
    pos_range_3600s                      where close sits inside that 1 h range (0..1)
    pos_14400s                           same inside the 4 h range
    flow_900s / flow_3600s               mean taker-flow imbalance per 1 m bar over the
                                         last 15 / 60 bars (bar flow = delta_60s)

    atr_1h_bps (MTF_EXTRA_COLUMNS)       true hourly ATR in bps: mean true range of
                                         the last <= 4 non-overlapping 60-bar blocks
                                         ending at the last completed bar (block TR
                                         uses the close before the block)

Note on ``atr_3600s`` (C6, 2026-11-21): despite its name it is the mean *one-
minute* true range over the last 60 bars, roughly sqrt(60) ~ 8x smaller than an
hourly ATR.  It is kept unchanged because genomes were evolved on that scale;
``atr_1h_bps`` is the hourly ATR and is read only by genomes with ``atr_ver >= 2``.
It is an *extra* column (not in ``MTF_COLUMNS``) so the stored tick parquet
schema (``features.FEATURE_COLUMNS``) does not change; live rows get it from
``mtf_from_bars`` and the replay recomputes it from the bars in ``add_mtf``.

Two producers, one definition:

  * live   - ``features.SymbolState`` keeps its own bar deque and calls
             ``mtf_from_bars(state.mb)`` once per snapshot;
  * replay - ``add_mtf(rows)`` builds the same bars from the stored 2 s parquet
             rows and writes the same columns into each row dict.

``test_mtf_parity.py`` feeds one synthetic tick stream through both paths and
checks the columns agree, so a definition drift fails a test instead of quietly
changing what the pool is evolving toward.
"""
import math

MTF_COLUMNS = (
    "ret_900s", "ret_3600s", "ret_14400s",
    "atr_3600s", "range_3600s_bps", "pos_range_3600s", "pos_14400s",
    "flow_900s", "flow_3600s",
)

# extra columns written by both producers but not stored in the tick parquet
MTF_EXTRA_COLUMNS = ("atr_1h_bps",)
ALL_MTF_COLUMNS = MTF_COLUMNS + MTF_EXTRA_COLUMNS

BARS_15M = 15          # 15 minutes
BARS_1H = 60
BARS_4H = 240
ATR_BARS = 60          # ATR window, one-minute bars
ATR_1H_BLOCKS = 4      # hourly ATR: up to 4 one-hour blocks (needs 61..241 bars)
BAR_MS = 60_000


def _f(v, default=0.0):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if math.isnan(x) or math.isinf(x):
        return default
    return x


def empty_mtf():
    return {k: 0.0 for k in ALL_MTF_COLUMNS}


def _atr_1h_at(hi, lo, close, last):
    """Hourly ATR (bps) ending at bar index ``last`` from per-bar sequences.

    Block b covers bars [last-60b-59, last-60b]; it needs the bar before it for
    the previous close, so a block exists only when its start index is >= 1.
    Bars with a non-positive high/low are ignored inside a block (an all-invalid
    block is skipped).  0.0 when no block exists - a young series warms up with a
    neutral (non-tradable) ATR instead of an invented one.
    """
    if last < 0:
        return 0.0
    cur = close[last]
    if not (cur > 0):
        return 0.0
    trs = []
    for b in range(ATR_1H_BLOCKS):
        end = last - b * BARS_1H
        start = end - BARS_1H + 1
        if start < 1:
            break
        h = l = 0.0
        for i in range(start, end + 1):
            hi_i, lo_i = hi[i], lo[i]
            if hi_i <= 0 or lo_i <= 0:
                continue
            if h == 0.0 or hi_i > h:
                h = hi_i
            if l == 0.0 or lo_i < l:
                l = lo_i
        pc = close[start - 1]
        if h <= 0 or l <= 0 or pc <= 0:
            continue
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    if not trs:
        return 0.0
    return (sum(trs) / len(trs)) / cur * 1e4


def mtf_from_bars(bars):
    """MTF columns from a completed 1-minute bar sequence (oldest first).

    ``bars`` items are ``[minute, high, low, close, buy_usd, sell_usd]`` (a
    plain 4-item bar is read as zero flow).  A window longer than the available
    history uses what is there, and a return that needs more bars than exist is
    0.0 - the same rule the replay applies, so a young collector warms up with
    neutral context instead of inventing a trend.
    """
    out = empty_mtf()
    n = len(bars)
    if n < 1:
        return out
    last = bars[n - 1]
    close = _f(last[3])
    if close <= 0:
        return out

    def _close_at(back):
        if n - 1 - back < 0:
            return 0.0
        return _f(bars[n - 1 - back][3])

    c15 = _close_at(BARS_15M)
    c60 = _close_at(BARS_1H)
    c240 = _close_at(BARS_4H)
    if c15 > 0:
        out["ret_900s"] = (close / c15 - 1.0) * 1e4
    if c60 > 0:
        out["ret_3600s"] = (close / c60 - 1.0) * 1e4
    if c240 > 0:
        out["ret_14400s"] = (close / c240 - 1.0) * 1e4

    # --- ATR over the last ATR_BARS bars (needs the close before the window) ---
    start = max(0, n - 1 - ATR_BARS)
    if n - start >= 3:
        trs = []
        for i in range(start + 1, n):
            hi, lo = _f(bars[i][1]), _f(bars[i][2])
            pc = _f(bars[i - 1][3])
            if hi <= 0 or lo <= 0:
                continue
            trs.append(max(hi - lo, abs(hi - pc), abs(lo - pc)))
        if trs:
            out["atr_3600s"] = (sum(trs) / len(trs)) / close * 1e4

    # --- 1 h and 4 h ranges ---
    lo1, hi1 = _range(bars, max(0, n - BARS_1H), n)
    if hi1 > 0 and lo1 > 0:
        out["range_3600s_bps"] = (hi1 - lo1) / close * 1e4
        out["pos_range_3600s"] = (close - lo1) / (hi1 - lo1) if hi1 > lo1 else 0.5
    lo4, hi4 = _range(bars, max(0, n - BARS_4H), n)
    if hi4 > 0 and lo4 > 0:
        out["pos_14400s"] = (close - lo4) / (hi4 - lo4) if hi4 > lo4 else 0.5

    out["flow_900s"] = _flow(bars, max(0, n - BARS_15M), n)
    out["flow_3600s"] = _flow(bars, max(0, n - BARS_1H), n)
    out["atr_1h_bps"] = _atr_1h_at([_f(b[1]) for b in bars], [_f(b[2]) for b in bars],
                                   [_f(b[3]) for b in bars], n - 1)
    return out


def _range(bars, start, end):
    hi = lo = 0.0
    for i in range(start, end):
        b = bars[i]
        h, l = _f(b[1]), _f(b[2])
        if h <= 0 or l <= 0:
            continue
        if hi == 0.0 or h > hi:
            hi = h
        if lo == 0.0 or l < lo:
            lo = l
    return lo, hi


def _flow(bars, start, end):
    """Taker-flow imbalance over the bars [start, end): sum(flow*weight)/sum(weight).

    A bar's flow is the ``delta_60s`` of its last snapshot (the same rolling 60 s
    taker imbalance the feature row carries) and its weight is 1, so the window
    value is the mean per-minute imbalance - identical in live and replay, and it
    needs no notional column that the parquet history does not keep.
    """
    num = den = 0.0
    for i in range(start, end):
        b = bars[i]
        if len(b) < 5:
            continue
        w = _f(b[5], 1.0) if len(b) > 5 else 1.0
        num += _f(b[4]) * w
        den += w
    return num / den if den > 0 else 0.0


# ------------------------------------------------------------------- replay
def _row_price(r):
    """The snapshot mid the collector used for its bars.

    Live rows carry ``mid``; the replay rows come from parquet, which stores the
    book top (``bid1``/``ask1``) and not ``mid``, so the bar price is rebuilt with
    the same formula ``features.SymbolState.build_row`` uses: (bid1+ask1)/2, then
    last trade, then the previous sample.
    """
    mid = _f(r.get("mid"))
    if mid > 0:
        return mid
    b, a = _f(r.get("bid1")), _f(r.get("ask1"))
    if b > 0 and a > 0:
        return (b + a) / 2.0
    last = _f(r.get("last"))
    return last if last > 0 else 0.0


def bars_from_rows(rows):
    """1-minute bars from 2 s feature rows of ONE symbol (sorted by ts).

    The bar's flow is taken from the *last* snapshot inside its minute: that row
    carries the rolling 60 s taker imbalance of that minute's end, which is what
    the live collector stores when it closes the bar.
    """
    bars = []
    cur = None
    for r in rows:
        mid = _row_price(r)
        if mid <= 0:
            continue
        ts = _f(r.get("ts"))
        label = int(ts // BAR_MS)
        flow = _f(r.get("delta_60s"))      # (buy-sell)/(buy+sell) over the last 60 s
        if cur is None or label != cur[0]:
            if cur is not None:
                bars.append(cur)
            cur = [label, mid, mid, mid, flow, 1.0]
        else:
            if mid > cur[1]:
                cur[1] = mid
            if mid < cur[2]:
                cur[2] = mid
            cur[3] = mid
            cur[4] = flow
    if cur is not None:
        bars.append(cur)
    return bars


def add_mtf(rows, bars=None):
    """Write the MTF columns into every row of one symbol, in place.

    Vectorised: the bar series is turned into numpy arrays once, the rolling
    windows become prefix sums / running extremes, and each 2 s row picks the
    last *completed* bar (the one before its own minute) - the same bar the live
    collector would have had in hand at that moment.
    """
    import numpy as np

    if not rows:
        return rows
    if bars is None:
        bars = bars_from_rows(rows)
    if not bars:
        for r in rows:
            r.update(empty_mtf())
        return rows

    label = np.array([b[0] for b in bars], dtype=np.int64)
    hi = np.array([_f(b[1]) for b in bars], dtype=float)
    lo = np.array([_f(b[2]) for b in bars], dtype=float)
    close = np.array([_f(b[3]) for b in bars], dtype=float)
    flow = np.array([_f(b[4]) if len(b) > 4 else 0.0 for b in bars], dtype=float)
    weight = np.array([_f(b[5], 1.0) if len(b) > 5 else 1.0 for b in bars], dtype=float)
    nb = len(bars)

    # k[i] = index of the last bar completed before row i's own minute
    ts = np.array([_f(r.get("ts")) for r in rows], dtype=float)
    row_min = (ts // BAR_MS).astype(np.int64)
    k = np.searchsorted(label, row_min, side="left") - 1     # label < row_min

    def shift(arr, back):
        """arr[k - back] with 0 where there is no such bar."""
        idx = k - back
        ok = idx >= 0
        out = np.zeros(len(k), dtype=float)
        out[ok] = arr[idx[ok]]
        return out, ok

    def ret(back):
        ref, ok = shift(close, back)
        cur = np.where(k >= 0, close[np.clip(k, 0, nb - 1)], 0.0)
        out = np.zeros(len(k), dtype=float)
        good = ok & (ref > 0) & (cur > 0)
        out[good] = (cur[good] / ref[good] - 1.0) * 1e4
        return out

    r15, r60, r240 = ret(BARS_15M), ret(BARS_1H), ret(BARS_4H)

    # --- ATR: TR per bar, rolling mean over the last ATR_BARS TRs ---
    tr = np.zeros(nb, dtype=float)
    valid = np.zeros(nb, dtype=bool)
    for i in range(1, nb):
        if hi[i] <= 0 or lo[i] <= 0:
            continue
        tr[i] = max(hi[i] - lo[i], abs(hi[i] - close[i - 1]), abs(lo[i] - close[i - 1]))
        valid[i] = True
    csum = np.concatenate(([0.0], np.cumsum(np.where(valid, tr, 0.0))))
    cnt = np.concatenate(([0.0], np.cumsum(valid.astype(float))))
    kk = np.clip(k, 0, nb - 1)
    kp = np.clip(k + 1, 0, nb)                    # TRs counted are (max(0,k-60), k]
    stp = np.clip(np.maximum(0, kk - (ATR_BARS - 1)), 0, nb)
    sums = csum[kp] - csum[stp]
    cnts = cnt[kp] - cnt[stp]
    cur_close = np.where(k >= 0, close[kk], 0.0)
    have = (k >= 2) & (cnts >= 2) & (cur_close > 0)
    atr = np.zeros(len(k), dtype=float)
    atr[have] = (sums[have] / cnts[have]) / cur_close[have] * 1e4

    # --- rolling ranges over 1 h / 4 h ---
    def window_extreme(width):
        """(lowest low, highest high) over the last `width` bars ending at k."""
        out_max = np.zeros(len(k), dtype=float)
        out_min = np.zeros(len(k), dtype=float)
        # monotonic deque over the bar series, evaluated only at the needed k's
        need = np.unique(k[k >= 0])
        vmax, vmin = {}, {}
        dq_max, dq_min = [], []
        j = 0
        for kx in need:
            while j <= kx:
                while dq_max and hi[dq_max[-1]] <= hi[j]:
                    dq_max.pop()
                dq_max.append(j)
                while dq_min and lo[dq_min[-1]] >= lo[j]:
                    dq_min.pop()
                dq_min.append(j)
                j += 1
            while dq_max and dq_max[0] < kx - width + 1:
                dq_max.pop(0)
            while dq_min and dq_min[0] < kx - width + 1:
                dq_min.pop(0)
            vmax[kx] = hi[dq_max[0]] if dq_max else 0.0
            vmin[kx] = lo[dq_min[0]] if dq_min else 0.0
        ok = k >= 0
        for i in np.nonzero(ok)[0]:
            out_max[i] = vmax.get(int(k[i]), 0.0)
            out_min[i] = vmin.get(int(k[i]), 0.0)
        return out_min, out_max

    lo1, hi1 = window_extreme(BARS_1H)
    lo4, hi4 = window_extreme(BARS_4H)

    rng1 = np.where((hi1 > 0) & (lo1 > 0) & (cur_close > 0),
                    (hi1 - lo1) / np.where(cur_close > 0, cur_close, 1.0) * 1e4, 0.0)
    pos1 = np.where(hi1 > lo1, (cur_close - lo1) / np.where(hi1 > lo1, hi1 - lo1, 1.0), 0.5)
    pos4 = np.where(hi4 > lo4, (cur_close - lo4) / np.where(hi4 > lo4, hi4 - lo4, 1.0), 0.5)
    pos1 = np.where((k >= 0) & (hi1 > 0), pos1, 0.0)
    pos4 = np.where((k >= 0) & (hi4 > 0), pos4, 0.0)

    # --- flow imbalance over 15 m / 1 h ---
    sc = np.concatenate(([0.0], np.cumsum(flow * weight)))
    tc = np.concatenate(([0.0], np.cumsum(weight)))

    def flow(width):
        s0 = np.clip(k + 1 - width, 0, nb)
        s1 = np.clip(k + 1, 0, nb)
        num = sc[s1] - sc[s0]
        den = tc[s1] - tc[s0]
        out = np.zeros(len(k), dtype=float)
        good = (k >= 0) & (den > 0)
        out[good] = num[good] / den[good]
        return out

    f15, f60m = flow(BARS_15M), flow(BARS_1H)

    # --- true hourly ATR (C6): rolling 60-bar extremes at every bar, then the
    # mean TR of up to ATR_1H_BLOCKS blocks ending at k, k-60, k-120, ...
    big = np.inf
    hv = np.where(hi > 0, hi, -big)
    lv = np.where(lo > 0, lo, big)
    if nb >= BARS_1H:
        from numpy.lib.stride_tricks import sliding_window_view
        hmax = np.full(nb, -big)
        lmin = np.full(nb, big)
        hmax[BARS_1H - 1:] = sliding_window_view(hv, BARS_1H).max(axis=1)
        lmin[BARS_1H - 1:] = sliding_window_view(lv, BARS_1H).min(axis=1)
    else:
        hmax = np.full(nb, -big)
        lmin = np.full(nb, big)
    tr_sum = np.zeros(len(k), dtype=float)
    tr_cnt = np.zeros(len(k), dtype=float)
    for b in range(ATR_1H_BLOCKS):
        end = k - b * BARS_1H
        start = end - BARS_1H + 1
        okb = start >= 1
        e = np.clip(end, 0, nb - 1)
        s1 = np.clip(start - 1, 0, nb - 1)
        h = hmax[e]
        l = lmin[e]
        pc = close[s1]
        okb = okb & np.isfinite(h) & np.isfinite(l) & (h > 0) & (l > 0) & (pc > 0)
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        tr_sum += np.where(okb, tr, 0.0)
        tr_cnt += okb
    atr1h = np.zeros(len(k), dtype=float)
    good = (tr_cnt > 0) & (cur_close > 0)
    atr1h[good] = (tr_sum[good] / tr_cnt[good]) / cur_close[good] * 1e4

    cols = {
        "ret_900s": r15, "ret_3600s": r60, "ret_14400s": r240,
        "atr_3600s": atr, "range_3600s_bps": np.where(k >= 0, rng1, 0.0),
        "pos_range_3600s": pos1, "pos_14400s": pos4,
        "flow_900s": f15, "flow_3600s": f60m,
        "atr_1h_bps": atr1h,
    }
    for i, r in enumerate(rows):
        for c, arr in cols.items():
            v = float(arr[i])
            r[c] = 0.0 if (math.isnan(v) or math.isinf(v)) else v
    return rows
