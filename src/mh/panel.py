"""Point-in-time panel of Bybit USDT perpetuals on one time frame (paper research only).

Lanes: ``1d · 4h · 1h · 15m · 5m`` (``MH_TF``).  The 4 h lane is the frozen legacy lane and
must stay **bit identical** (``test_lanes.py::test_panel_4h_bitexact_against_cache``): its
window is full history, its columns are never compressed and every integer window is the
historical one.

Timing convention (no look-ahead):
  * bar t covers (end_t - bar, end_t];  features use data up to end_t only
  * a position decided at end_t is executed at the close of the bar ending
    ``end_t + EXEC_MS`` (1 h for every lane with bars >= 1 h, one bar for 5 m / 15 m grids)
    and held until the next execution price;  ``xret[t+1] = xpx[t+1]/xpx[t] - 1``
  * funding settled in (x_{t-1}, x_t] is charged to that position: ``fund[t+1]``
  * a symbol enters the universe only after MIN_LISTED_DAYS and by trailing
    LIQ_WINDOW_DAYS mean turnover rank (``liq_rank``, 0 = most liquid)

Storage is always full history (``data/hist/kline_5``, ``kline_15``, ``kline_60``); the
evaluation window (``MH_WINDOW_MONTHS_*``) only trims the grid, anchored to the first day of
a month so the returned row indices do not drift every time the cache is rebuilt.

Memory (design §8-1 + review C17): a lane whose grid x stored symbols would exceed
``CELL_BUDGET`` cells is built in two passes - turnover/close only to rank the cross-section
and pick columns (names inside the PIT universe for >= ``COL_RESIDENCY`` of the window), then
the full field set for the kept columns only.  That keeps the 5 m build near 3 GB instead of
~9 GB.

Survivorship (audit F3/E6, PANEL_VERSION 2): the symbol list is ``instruments.parquet``
(trading today) **plus** ``instruments_hist.parquet`` (every perp ``mh.histfetch`` has ever seen,
closed/delisted ones included, never dropped).  Delisted names are kept as long as their klines
are on disk.  A name whose real source bars stop before the panel end (``last_src_ms``) or whose
status history says it closed (``delisted``) is *gone*: ``mh.backtest`` books a terminal loss on
the weight held into that bar instead of a zero return.  What remains unverified offline: whether
Bybit's public kline endpoint still serves the history of a closed symbol.

PANEL_VERSION 2 (2026-11-21 audit F1-F12) changes, all outside the six legacy arrays
``close/xpx/xret/fund/turnover/rv`` (those stay bit identical per symbol name):
  * columns are sorted by symbol name (BTC first), never by today's 24 h turnover (F1)
  * ``liq_rank`` ties use ``method="min"`` (order independent);  on compressed lanes the rank is
    the pass-A rank over **all** stored symbols, never a re-rank among the kept columns (F2)
  * ``fund_sig``: funding settled in (bar_end_{t-1}, bar_end_t] - the signal-side funding (F4)
  * ``oi``: an OI record stamped ``ts`` is only used from ``ts + OI_TS_SHIFT_MS`` (F10, safe side)
  * ``spx``: Bybit USDT spot close at the execution time, when ``spot_60`` exists (F6)
  * ``universe()`` no longer requires the *next* execution price (F12)
  * ``last_src_ms`` / ``delisted`` / ``gone_ms`` per column (F3)

Spot hedgeability: ``has_spot[t, n]`` is True only when the perp has a Bybit USDT spot
pair that was listed at least ``SPOT_HEDGE_LAG_DAYS`` before bar t (point in time).
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import mhconfig as C  # noqa: E402

H_MS = 3_600_000
BAR_MS = C.BAR_MS
EXEC_MS = C.EXEC_MS
# source klines: every lane reads its own native interval, aggregates up only when the lane
# frame is coarser than the stored frame (4 h / 1 d are built from 1 h, never re-collected)
SRC_MS = H_MS if C.BAR_HOURS >= 1 else BAR_MS
SRC_DIR = "kline_60" if C.BAR_HOURS >= 1 else f"kline_{int(round(60 * C.BAR_HOURS))}"
G = max(1, int(round(BAR_MS / SRC_MS)))            # source bars per lane bar
EXEC_BARS = max(1, int(round(EXEC_MS / SRC_MS)))   # source bars between decision and execution
# PANEL_VERSION: bump whenever a fix changes panel contents.  Stored in the npz (``panel_version``);
# ``load`` refuses a cache written under another version so old caches / old results stay
# distinguishable (mh/evolve.py and paper.py record it via ``getattr(panel, "PANEL_VERSION", 1)``).
PANEL_VERSION = 4          # 3: D10 (no full-window column / min-bar selection, cs_mask)
#                            4: review fixes - trailing CS_MASK_DAYS mask on the build universe,
#                               PIT interior-gap delist rule, z floor = 8 float32 ulp (signals change)
# D10/M2: a name is in the cross-section at t when it was inside the universe in the trailing
# CS_MASK_DAYS (point in time; independent of where the panel starts once the panel has
# LIQ_WINDOW_DAYS + CS_MASK_DAYS of history).
CS_MASK_DAYS = float(getattr(C, "CS_MASK_DAYS", 30.0))
FIELDS = ("close", "high", "low", "turnover", "rv", "xpx", "xret", "fund", "fund_last",
          "oi", "prem", "fund_sig")
# spot leg of the carry book (F6): only lanes built from 1 h sources can carry
SPOT_FIELDS = ("spx",) if C.BAR_HOURS >= 1.0 else ()
SPOT_DIR = "spot_60"
# F10: Bybit's OI ``timestamp`` semantics (interval start or snapshot instant) are not verified.
# Safe version: a record is usable only one source hour after its stamp (at most 1 h stale).
OI_TS_SHIFT_MS = H_MS
# TERMS_V2 (2026-11-20 동결): V1 의 11 필드는 그대로 두고 보조 필드만 덧붙인다.  V1 패널은
# 비트동일성을 위해 아무 것도 더 만들지 않는다(4h 회귀 테스트가 그것을 검사한다).
AUX_FIELDS = C.AUX_FIELDS if C.TERMS_VERSION == "V2" and C.BAR_HOURS >= 1.0 else ()
FLOW_FIELDS = C.FLOW_FIELDS if C.TERMS_VERSION == "V2" and C.BAR_HOURS >= 1.0 else ()
EXTRA_FIELDS = tuple(AUX_FIELDS) + tuple(FLOW_FIELDS)
ALL_FIELDS = tuple(FIELDS) + tuple(SPOT_FIELDS) + EXTRA_FIELDS


class Panel:
    """Holds T x N float32 arrays; ``ts`` are bar END times (ms, UTC)."""

    def __init__(self, ts, symbols, arrays, liq_rank, age_bars, spot_first_ms=None,
                 last_src_ms=None, delisted=None, version=PANEL_VERSION, info=None, gone_ms=None):
        self.ts = ts
        self.symbols = list(symbols)
        self.a = arrays
        self.liq_rank = liq_rank
        self.age_bars = age_bars
        self.T, self.N = len(ts), len(symbols)
        self.btc = self.symbols.index("BTCUSDT") if "BTCUSDT" in self.symbols else 0
        if spot_first_ms is None:
            spot_first_ms = np.zeros(self.N, np.int64)
        self.spot_first_ms = np.asarray(spot_first_ms, np.int64).reshape(-1)
        if self.spot_first_ms.shape[0] != self.N:
            self.spot_first_ms = np.zeros(self.N, np.int64)
        if "has_spot" not in self.a:
            self.a["has_spot"] = self._spot_mask()
        # F3: per column, close time of the last REAL source bar (0 = unknown -> judged from
        # data) and the status-history flag "closed / delisted"
        self.last_src_ms = self._vec(last_src_ms, np.int64, 0)
        self.delisted = self._vec(delisted, bool, False)
        self.gone_ms = self._vec(gone_ms, np.int64, 0)       # status history: first seen closed/gone
        self.version = int(version)
        self.info = dict(info or {})
        self._cache = {}

    @property
    def cs_mask(self):
        """(T x N) bool, D10: names inside the PIT universe (``liq_rank < univ``) at some bar of
        the trailing ``CS_MASK_DAYS`` up to t.  Cross-sectional operators (``feats.cs_rank``/
        ``cs_z``) only see these names, so which never-in-universe columns a panel stores cannot
        change any result, and a name that becomes liquid later does not shape the
        cross-section before it does.

        * threshold (review M1): the SAME universe size the column rules used (``info["univ"]``,
          i.e. ``build(univ=...)``, default ``C.UNIVERSE_TOP``) on every lane;
        * trailing window (review M2): a fixed look-back, not "ever since the panel started", so
          two panels that start on different dates agree on every bar that has
          ``LIQ_WINDOW_DAYS + CS_MASK_DAYS`` of history in both (``cs_mask_warmup_days``)."""
        m = self.__dict__.get("_csm")
        if m is None or m.shape != (self.T, self.N):
            top = int(self.info.get("univ") or C.UNIVERSE_TOP)
            K = C.bars_days(CS_MASK_DAYS)
            if self.T:
                inu = (np.asarray(self.liq_rank) < top).astype(np.int32)
                cs = np.cumsum(inu, axis=0)
                prev = np.zeros_like(cs)
                if K < self.T:
                    prev[K:] = cs[:-K]
                m = (cs - prev) > 0
            else:
                m = np.zeros((0, self.N), bool)
            self.__dict__["_csm"] = m
        return m

    def _vec(self, v, dt, fill):
        if v is None:
            return np.full(self.N, fill, dt)
        v = np.asarray(v, dt).reshape(-1)
        return v if v.shape[0] == self.N else np.full(self.N, fill, dt)

    def _spot_mask(self):
        """(T x N) bool: the spot hedge leg existed ``SPOT_HEDGE_LAG_DAYS`` before the bar."""
        ms = self.spot_first_ms
        if not len(ms) or not np.any(ms > 0):
            return np.zeros((self.T, self.N), bool)
        lag = C.SPOT_HEDGE_LAG_DAYS * 86_400_000
        return (ms[None, :] > 0) & (np.asarray(self.ts)[:, None] >= ms[None, :] + lag)

    def __getattr__(self, k):
        a = self.__dict__.get("a")
        if a is not None and k in a:
            return a[k]
        raise AttributeError(k)

    def universe(self, n):
        """Point-in-time universe at each bar end.  Since PANEL_VERSION 2 (audit F12) it does
        not require ``xret[t]`` - that needs the execution price one hour *after* the decision,
        so names about to disappear were pre-excluded.  A name chosen at t whose execution
        price never comes is handled by the terminal-loss rule in ``mh.backtest``."""
        m = (self.liq_rank < n) & (self.age_bars >= C.MIN_LISTED_DAYS * C.BARS_PER_DAY)
        return m & np.isfinite(self.a["close"])

    def slice(self, t0, t1):
        """Rows [t0, t1) as a new Panel (feature cache not shared)."""
        arr = {k: v[t0:t1] for k, v in self.a.items()}
        q = Panel(self.ts[t0:t1], self.symbols, arr, self.liq_rank[t0:t1], self.age_bars[t0:t1],
                  spot_first_ms=self.spot_first_ms, last_src_ms=self.last_src_ms,
                  delisted=self.delisted, version=self.version, info=self.info,
                  gone_ms=self.gone_ms)
        q.__dict__["_csm"] = self.cs_mask[t0:t1]      # the slice keeps the history it came from
        return q

    def index_of(self, ts_ms):
        return int(np.searchsorted(self.ts, ts_ms, side="left"))


def _read(kind, sym, cols):
    p = os.path.join(C.HIST_DIR, kind, f"{sym}.parquet")
    if not os.path.exists(p):
        return None
    try:
        return pd.read_parquet(p, columns=cols)
    except Exception:  # noqa: BLE001
        return None


SPOT_META = os.path.join(C.HIST_DIR, "spot_meta.parquet")


def _read_spot_meta():
    """{perp: first weekly spot kline ms}.  Empty when the file is missing or unreadable:
    the carry lane then has no hedgeable name (fail closed, never fail open)."""
    try:
        df = pd.read_parquet(SPOT_META)
        return {str(s): int(v or 0) for s, v in zip(df.perp_symbol, df.spot_first_ms)
                if int(v or 0) > 0}
    except Exception:  # noqa: BLE001
        return {}


def _month_anchor(ms):
    """First day (UTC) of the month containing ``ms``: a stable window start.

    A rolling start (``now - N months``) moves every rebuild, which would renumber every row
    and make stored per-genome streams incomparable between cycles.
    """
    import datetime as _dt
    d = _dt.datetime.fromtimestamp(ms / 1000.0, tz=_dt.timezone.utc)
    return int(d.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)


def _symbol_turn(s, grid, bar_pos, ffill):
    """Pass A: bar turnover and a validity flag only (memory-light ranking input)."""
    k = _read(SRC_DIR, s, ["ts", "close", "turnover"])
    if k is None or not len(k):
        return None
    hc = (k.ts.values.astype(np.int64) + SRC_MS)
    ii = np.searchsorted(grid, hc)
    ok = (ii < len(grid)) & (grid[np.minimum(ii, len(grid) - 1)] == hc)
    if not ok.any():
        return None
    S = len(grid)
    close = np.full(S, np.nan, np.float64)
    turn = np.zeros(S)
    close[ii[ok]] = k.close.values[ok]
    turn[ii[ok]] = k.turnover.values[ok]
    cs = pd.Series(close).ffill(limit=ffill).values
    cum_t = np.concatenate([[0.0], np.cumsum(turn)])
    lo_i = np.maximum(bar_pos - G + 1, 0)
    t = (cum_t[bar_pos + 1] - cum_t[lo_i]).astype(np.float32)
    return t, np.isfinite(cs[bar_pos])


_AUX_WARNED = set()


def _aux_arrays(grid, bar_pos, cs, hh, ll, c4, turn_src, fdf):
    """TERMS_V2 kline_60 보조 5피처 — 1h 소스에서 4h/1h/1d 레인 바로 집계한다.

    clv           : 레인 바의 종가 위치값 (close-low)/(high-low)-0.5  (4h 바에서는 4h 미만 정보)
    ret_1h        : 레인 바 마지막 1h 봉의 로그수익률 (체결 타이밍의 마지막 1시간)
    turn_hhi      : 직전 24개 1h 회전율의 허핀달 지수 sum(t^2)/sum(t)^2 (집중도)
    prefund_drift : 직전 펀딩 정산 3회의 '정산 직전 1시간' 수익률 평균 (PIT)
    rsj           : 직전 168개 1h 수익률의 실현 왜도 (RV+ - RV-)/RV
    모든 값은 bar_end 까지의 정보만 쓴다.
    """
    S, T = len(grid), len(bar_pos)
    lr = np.diff(np.log(cs), prepend=np.nan)
    lr2 = np.nan_to_num(lr * lr)
    lr_pos2 = np.nan_to_num(np.where(lr > 0, lr * lr, 0.0))
    lr_neg2 = np.nan_to_num(np.where(lr < 0, lr * lr, 0.0))
    out = {}
    # --- clv: 레인 바 종가의 범위 내 위치
    with np.errstate(invalid="ignore", divide="ignore"):
        rng = hh - ll
        clv = np.where(rng > 0, (c4 - ll) / rng - 0.5, np.nan)
    out["clv"] = clv.astype(np.float32)
    # --- ret_1h: 레인 바의 마지막 1h 수익률 (bar_pos 는 1h 그리드 인덱스)
    out["ret_1h"] = lr[bar_pos].astype(np.float32)
    # --- turn_hhi: 직전 24개 1h 회전율 집중도
    def _win(a, d):
        a = np.asarray(a, np.float64)
        cum = np.concatenate([[0.0], np.cumsum(a)])
        lo_i = np.maximum(bar_pos - d + 1, 0)
        return cum[bar_pos + 1] - cum[lo_i]
    t1 = _win(turn_src, 24)
    t2 = _win(np.asarray(turn_src, np.float64) ** 2, 24)
    with np.errstate(invalid="ignore", divide="ignore"):
        hhi = np.where(t1 > 0, t2 / (t1 * t1), np.nan)
    out["turn_hhi"] = hhi.astype(np.float32)
    # --- rsj: 직전 168개 1h 수익률 실현 왜도
    rvp = _win(lr_pos2, 168)
    rvn = _win(lr_neg2, 168)
    with np.errstate(invalid="ignore", divide="ignore"):
        rsj = np.where(rvp + rvn > 0, (rvp - rvn) / (rvp + rvn), np.nan)
    out["rsj"] = rsj.astype(np.float32)
    # --- prefund_drift: 정산 직전 1시간 수익률의 최근 3회 평균
    pref = np.full(T, np.nan, np.float32)
    if fdf is not None and len(fdf):
        fts = np.sort(fdf.ts.values.astype(np.int64))
        j = np.searchsorted(grid, fts, side="left")          # 정산 시각에 끝나는 1h 봉 = 정산 직전 1시간
        m = j < S
        if m.any():
            jm = np.minimum(j[m], S - 1)
            v = lr[jm]                                        # 정산 직전 1h 수익률 (정산 순서)
            cv = np.concatenate([[0.0], np.cumsum(np.nan_to_num(v))])
            k = np.searchsorted(jm, bar_pos, side="right")    # bar_end 까지 이미 정산된 횟수
            a3 = np.maximum(k - 3, 0)
            n = k - a3
            vals = np.where(n > 0, (cv[k] - cv[a3]) / np.maximum(n, 1), np.nan)
            pref = vals.astype(np.float32)
    out["prefund_drift"] = pref
    return out


def _flow_arrays(s, grid, bar_pos, G):
    """TERMS_V2 공식 체결 아카이브 7피처를 1h 집계에서 레인 바로 올린다.

    저장 파일(data/hist/flow_60/<SYM>.parquet, mh/flowhist.py)은 1h 원자료다:
      ntr(체결 건수) · notional(명목) · net(매수-매도 명목) · bign/bignet(직전 30일 p99 초과 체결)
      · vpin(봉 안 5m 구간별 |매수-매도|/V 평균) · kyle(1일 5m 회귀 기울기, 그 날 마지막 봉에만)
    레인 바 값은 합(participation) 또는 마지막 값(kyle)이다.  데이터가 없는 바는 NaN 이며,
    이를 0 으로 채우지 않는다(신호가 없어진다).

    **공개 지연(PIT, 2026-11-17 실측)**: 원자료는 public.bybit.com 의 *일별* 파일이라 하루치가
    다음 날 01:09~01:10 UTC 에 올라온다(최악 25.4h). flowhist 타이머(11:25/19:25 KST =
    02:25/10:25 UTC)까지 감안하면 한 시간봉의 값은 **봉 종료 + 26h** 이후에야 알 수 있다.
    그래서 모든 flow 필드를 ``C.FLOW_LAG_BARS``(= ceil(26h / 봉 길이): 1h 26 · 4h 7 = 28h ·
    1d 2 = 48h) 만큼 뒤로 밀어서 붙인다.  밀기 전 값 기준의 정의(§TERMS_V2 사전등록)는 그대로다.
    """
    out = {k: np.full(len(bar_pos), np.nan, np.float32) for k in ("f_ntr", "f_notional", "f_net",
                                                                  "f_bign", "f_bignet", "f_vpin",
                                                                  "f_kyle")}
    pth = os.path.join(C.FLOW_DIR, f"{s}.parquet")
    if not os.path.exists(pth):
        return out
    try:
        f = pd.read_parquet(pth, columns=["ts", "ntr", "notional", "net", "bign", "bignet",
                                          "vpin", "kyle"])
    except Exception:  # noqa: BLE001
        return out
    if f is None or not len(f):
        return out
    S = len(grid)
    ts = f.ts.values.astype(np.int64)
    j = np.searchsorted(grid, ts)
    ok = j < S
    ok[ok] &= grid[np.minimum(j[ok], S - 1)] == ts[ok]
    if not ok.any():
        return out
    jj = j[ok]
    src = {}
    for name in ("ntr", "notional", "net", "bign", "bignet", "vpin"):
        v = np.zeros(S, np.float64)
        v[jj] = np.nan_to_num(f[name].values[ok].astype(np.float64))
        src[name] = v
    cov = np.zeros(S, np.float64)
    cov[jj] = 1.0
    ky = np.full(S, np.nan, np.float64)
    ky[jj] = f.kyle.values[ok].astype(np.float64)
    # kyle 은 1일 값: 그 날 마지막 봉에서 **다음 날 마지막 봉까지만** 유지한다(사전등록 §3).
    # 무제한 ffill 은 원자료가 끊긴 뒤에도 값을 남겨 "없는 정보"를 유지했다.
    ky = pd.Series(ky).ffill(limit=24).values

    # 공개 지연: 바 t 의 값은 '봉 종료 - FLOW_LAG_BARS 바' 까지 공개된 창이다.  창 길이 G 와
    # 값의 정의는 그대로이고 기준 시점만 과거로 옮긴다.  꼬리(최신 바)도 NaN 이 아니라
    # '공개된 가장 최근 창'을 들고 있다 — 백테스트와 전진 퍼이퍼가 같은 값을 본다.
    lag_src = int(getattr(C, "FLOW_LAG_BARS", 0) or 0) * G          # 소스(1h) 좌표
    bp = bar_pos - lag_src
    known = bp >= 0
    bpc = np.maximum(bp, 0)

    def win(a):
        cum = np.concatenate([[0.0], np.cumsum(a)])
        lo_i = np.maximum(bpc - G + 1, 0)
        return cum[bpc + 1] - cum[lo_i]

    n_cov = win(cov)
    have = known & (n_cov >= max(1.0, 0.5 * G))
    ntr = win(src["ntr"])
    notional = win(src["notional"])
    with np.errstate(invalid="ignore", divide="ignore"):
        out["f_ntr"] = np.where(have, ntr, np.nan).astype(np.float32)
        out["f_notional"] = np.where(have, notional, np.nan).astype(np.float32)
        out["f_net"] = np.where(have, win(src["net"]), np.nan).astype(np.float32)
        out["f_bign"] = np.where(have, win(src["bign"]), np.nan).astype(np.float32)
        out["f_bignet"] = np.where(have, win(src["bignet"]), np.nan).astype(np.float32)
        out["f_vpin"] = np.where(known & (n_cov > 0),
                                 win(src["vpin"]) / np.maximum(n_cov, 1), np.nan).astype(np.float32)
    out["f_kyle"] = np.where(known, ky[bpc], np.nan).astype(np.float32)
    return out


def _symbol_arrays(s, grid, bar_pos, ffill, full=True, min_src=0):
    """One symbol on the lane grid: the 11 float32 fields (``full``) or turnover/close only."""
    if full:
        k = _read(SRC_DIR, s, ["ts", "high", "low", "close", "turnover"])
    else:
        k = _read(SRC_DIR, s, ["ts", "close", "turnover"])
    if k is None or not len(k):
        return None
    hc = (k.ts.values.astype(np.int64) + SRC_MS)
    ii = np.searchsorted(grid, hc)
    ok = (ii < len(grid)) & (grid[np.minimum(ii, len(grid) - 1)] == hc)
    if not ok.any() or ok.sum() < min_src:
        return None
    S, T = len(grid), len(bar_pos)
    close = np.full(S, np.nan, np.float64)
    turn = np.zeros(S)
    close[ii[ok]] = k.close.values[ok]
    turn[ii[ok]] = k.turnover.values[ok]
    high = low = None
    if full:
        high = np.full(S, np.nan)
        low = np.full(S, np.nan)
        high[ii[ok]] = k.high.values[ok]
        low[ii[ok]] = k.low.values[ok]
    # forward-fill price gaps of <= 3 h inside a listed period
    cs = pd.Series(close).ffill(limit=ffill).values
    lr = np.diff(np.log(cs), prepend=np.nan)
    lr2 = np.nan_to_num(lr * lr)
    # aggregate the source grid into lane bars ending at bar_end
    cum_t = np.concatenate([[0.0], np.cumsum(turn)])
    cum_r = np.concatenate([[0.0], np.cumsum(lr2)])
    lo_i = np.maximum(bar_pos - G + 1, 0)
    turn4 = cum_t[bar_pos + 1] - cum_t[lo_i]
    rv4 = cum_r[bar_pos + 1] - cum_r[lo_i]
    if not full:
        return {"turnover": turn4.astype(np.float32), "close": cs[bar_pos].astype(np.float32)}
    if G > 1:
        hh = pd.Series(high).rolling(G, min_periods=1).max().values[bar_pos]
        ll = pd.Series(low).rolling(G, min_periods=1).min().values[bar_pos]
    else:
        hh, ll = high[bar_pos], low[bar_pos]
    c4 = cs[bar_pos]
    pos_x = bar_pos + EXEC_BARS
    xpx = cs[np.minimum(pos_x, S - 1)]
    xpx[pos_x >= S] = np.nan
    # 체결가의 원천 봉이 **실제로 있는가**(ffill 복제가 아닌가).  ``cs`` 는 3시간까지 ffill 하므로
    # ``xpx`` 가 유한하다는 것만으로는 체결가가 공개됐다고 볼 수 없다(2026-11-18 가짜 말단 봉).
    # 4h·1d 처럼 한 봉이 원천 여러 봉인 레인은 ffill 값이 직전 체결가와 달라 xret 이 0 이 되지
    # 않으므로, 수익률 휴리스틱 대신 이 마스크를 trim 판정에 쓴다. 저장 필드가 아니므로
    # (``build`` 가 따로 수집해 trim 에만 쓰고 버린다) npz 형식과 4h 비트동일성은 그대로다.
    # ``ok`` 는 **원천 행** 마스크이므로 격자 위치 마스크 ``have`` 로 바꿔 놓고 본다.
    have = np.zeros(S, bool)
    have[ii[ok]] = True
    xsrc = np.zeros(T, bool)
    in_grid = pos_x < S
    xsrc[in_grid] = have[pos_x[in_grid]]
    xret = np.full(T, np.nan)
    xret[1:] = xpx[1:] / xpx[:-1] - 1.0
    bar_end = grid[bar_pos]
    # funding: settlement in (x_{t-1}, x_t]  (P&L bucket of the position held over that span)
    fund = np.zeros(T)
    fund_sig = np.zeros(T)          # F4: settlement in (bar_end_{t-1}, bar_end_t] (known at bar end)
    fund_last = np.full(T, np.nan)
    f = _read("funding", s, ["ts", "rate"])
    if f is not None and len(f):
        fts = f.ts.values.astype(np.int64)
        fr = f.rate.values.astype(np.float64)
        xt = bar_end + EXEC_MS
        j = np.searchsorted(xt, fts, side="left")      # settlement s belongs to bar with x_{t-1} < s <= x_t
        m = (j > 0) & (j < T)
        np.add.at(fund, j[m], fr[m])
        js = np.searchsorted(bar_end, fts, side="left")   # bar_end_{t-1} < s <= bar_end_t
        ms = (js > 0) & (js < T)
        np.add.at(fund_sig, js[ms], fr[ms])
        # last settled rate known at bar end (information set)
        jj = np.searchsorted(fts, bar_end, side="right") - 1
        okj = jj >= 0
        fund_last[okj] = fr[jj[okj]]
    oi4 = np.full(T, np.nan)
    o = _read("oi_60", s, ["ts", "oi"])
    if o is not None and len(o):
        ots = o.ts.values.astype(np.int64) + OI_TS_SHIFT_MS     # F10 safe side (unverified)
        jj = np.searchsorted(ots, bar_end, side="right") - 1
        okj = (jj >= 0)
        oi4[okj] = o.oi.values[jj[okj]]
        stale = np.zeros(T, bool)
        stale[okj] = (bar_end[okj] - ots[jj[okj]]) > 6 * H_MS
        oi4[stale] = np.nan
    pr4 = np.full(T, np.nan)
    p = _read("premium_60", s, ["ts", "close"])
    if p is not None and len(p):
        pts = p.ts.values.astype(np.int64) + H_MS
        jj = np.searchsorted(pts, bar_end, side="right") - 1
        okj = jj >= 0
        pr4[okj] = p.close.values[jj[okj]]
        stale = np.zeros(T, bool)
        stale[okj] = (bar_end[okj] - pts[jj[okj]]) > 6 * H_MS
        pr4[stale] = np.nan
    valid = np.isfinite(c4)
    fund[~valid] = 0.0
    fund_sig[~valid] = 0.0
    out = {}
    for name, v in (("close", c4), ("high", hh), ("low", ll), ("turnover", turn4),
                    ("rv", rv4), ("xpx", xpx), ("xret", xret), ("fund", fund),
                    ("fund_last", fund_last), ("oi", oi4), ("prem", pr4), ("fund_sig", fund_sig)):
        vv = v.astype(np.float32)
        if name not in ("fund", "fund_sig"):
            vv[~valid & np.isfinite(vv)] = np.nan if name != "turnover" else 0.0
        out[name] = vv
    if SPOT_FIELDS:
        out["spx"] = _spot_exec(s, grid, bar_pos, ffill)
        out["spx"][~valid] = np.nan
    if EXTRA_FIELDS:
        # TERMS_V2 보조 필드: 같은 1h 소스에서 만들고, 상장 전 구간은 NaN 이다.
        try:
            aux = _aux_arrays(grid, bar_pos, cs, hh, ll, c4, turn, f)
        except Exception as e:  # noqa: BLE001 — 한 종목이 패널 전체를 죽이지는 않되, 조용히 넘기지 않는다
            if s not in _AUX_WARNED:
                _AUX_WARNED.add(s)
                print(f"panel[{C.LANE}] aux fields failed for {s}: {e}", flush=True)
            aux = {k2: np.full(T, np.nan, np.float32) for k2 in AUX_FIELDS}
        for name in AUX_FIELDS:
            vv = np.asarray(aux.get(name, np.full(T, np.nan, np.float32)), np.float32)
            vv[~valid] = np.nan
            out[name] = vv
        fl = _flow_arrays(s, grid, bar_pos, G) if FLOW_FIELDS else {}
        for name in FLOW_FIELDS:
            vv = np.asarray(fl.get(name, np.full(T, np.nan, np.float32)), np.float32)
            vv[~valid] = np.nan
            out[name] = vv
    # 비공개 진단 필드: 체결가 원천 봉 실재 마스크.  ``FIELDS``/npz 에는 절대 넣지 않고
    # ``build`` 가 trim 판정에만 쓰고 버린다.
    out["_xsrc"] = xsrc
    # F3: close time of the last real source bar of this symbol (ffill copies excluded)
    out["_last_src_ms"] = int(hc[ok].max())
    return out


def _spot_exec(perp, grid, bar_pos, ffill):
    """F6: Bybit USDT spot close at the execution time (bar_end + EXEC_MS), NaN when unknown.

    ``data/hist/spot_60/<PERP>.parquet`` (``mh.histfetch`` kind ``spot``) holds the 1 h spot
    klines of the mapped spot pair, stored under the perp's name.  Only returns are used, so
    the 1000x multiplier of the mapping does not matter.
    """
    T = len(bar_pos)
    out = np.full(T, np.nan, np.float32)
    k = _read(SPOT_DIR, perp, ["ts", "close"])
    if k is None or not len(k) or SRC_MS != H_MS:
        return out
    hc = k.ts.values.astype(np.int64) + H_MS
    ii = np.searchsorted(grid, hc)
    ok = (ii < len(grid)) & (grid[np.minimum(ii, len(grid) - 1)] == hc)
    if not ok.any():
        return out
    S = len(grid)
    close = np.full(S, np.nan, np.float64)
    close[ii[ok]] = k.close.values[ok]
    cs = pd.Series(close).ffill(limit=ffill).values
    pos_x = bar_pos + EXEC_BARS
    inside = pos_x < S
    out[inside] = cs[pos_x[inside]].astype(np.float32)
    return out


def real_rows(turnover, xret):
    """(T,) bool — 저장된 배열만으로 보는 실봉 근사 판정(1h·5m·15m 처럼 G=1 인 레인에서 정확).

    ① 원천 봉이 한 개도 없다 → 전 종목 ``turnover`` 가 0 이고 ``close`` 가 ffill 복제된다.
    ② 체결가(``xpx``)가 아직 없고 직전 체결가와 같다 → ``xret`` 이 전 종목 정확히 0
       (G=1 레인은 ffill 值이 곧 직전 체결가다.  G>1 은 ``_xsrc`` 마스크가 정확히 잡는다).

    ``panel.build`` 는 ffill 전 마스크(``_xsrc``)를 쓰고, 이 함수는 **저장된 배열만** 있는
    곳(``mh.paper`` 이중 가드, v3ind 신선도 진단)의 보조 판정으로 남긴다.
    """
    turn = np.asarray(turnover, np.float64)
    if turn.ndim != 2 or turn.shape[0] == 0:
        return np.zeros(0, bool)
    has_turn = np.nansum(np.abs(turn), axis=1) > 0
    xr = np.asarray(xret, np.float64)
    if xr.ndim != 2 or xr.shape[0] != turn.shape[0] or xr.shape[1] == 0:
        return has_turn
    moved = np.where(np.isfinite(xr), np.abs(xr), 0.0).max(axis=1) > 0
    return has_turn & moved


def real_lane_rows(turnover, xpx_finite, exec_src=None):
    """lane 바 하나가 **실제 원천 봉**으로 채워졌는가 → (T,) bool.

    ``panel.build`` 의 말단 trim 판정.  세 조건을 모두 본다.
      · ``xpx_finite``: 센티널(BTC) 체결가가 유한한가 — 종전 조건
      · ``turnover``  : 그 바 안에 원천 봉이 하나라도 있었는가
      · ``exec_src``  : 체결가가 ffill 복제가 아니라 실제 봉인가(``_symbol_arrays['_xsrc']``)
    """
    okx = np.asarray(xpx_finite, bool)
    T = len(okx)
    turn = np.asarray(turnover, np.float64)
    body = (np.nansum(np.abs(turn), axis=1) > 0) if (turn.ndim == 2 and turn.shape[0] == T) else np.ones(T, bool)
    src = np.ones(T, bool) if exec_src is None else np.asarray(exec_src, bool)
    if src.shape != (T,):
        src = np.ones(T, bool)
    return okx & body & src


def trim_last(arrays, exec_real, b):
    """꼬리에서 남길 행 수와 폴백 여부 → (last, fallback).

    실봉 판정을 통과한 행이 하나도 없으면(비유동 단일 종목 등) **종전 센티널**(BTC ``xpx``
    유한)로 폴백해 종전과 같은 절단을 유지한다 — 아무것도 자르지 않는 것이 더 나쁜 퇴행이다.
    """
    okx = np.isfinite(np.asarray(arrays["xpx"][:, b], np.float64))
    ok = real_lane_rows(arrays["turnover"], okx, exec_real)
    fallback = not bool(ok.any())
    if fallback:
        ok = okx
    last = int(np.nonzero(ok)[0][-1]) + 1 if ok.any() else len(okx)
    return last, fallback


INST_HIST = "instruments_hist.parquet"
_GONE_STATUSES = ("Closed", "Delivering", "Settling", "Gone")


def _instruments():
    """Crypto perps for the panel: today's list plus the never-dropped status history (E6/F3).

    -> (DataFrame symbol/launch_ms, {symbol: delisted flag}, {symbol: gone_ms}).
    ``instruments_hist.parquet`` is optional (older data dirs do not have it): the panel then
    simply has no delisted names.
    """
    inst = pd.read_parquet(os.path.join(C.HIST_DIR, "instruments.parquet"))
    if "status" not in inst.columns:
        inst = inst.assign(status="Trading")
    frames = [inst]
    hp = os.path.join(C.HIST_DIR, INST_HIST)
    if os.path.exists(hp):
        try:
            h = pd.read_parquet(hp)
            if "status" not in h.columns:
                h = h.assign(status="Trading")
            frames.append(h)
        except Exception as e:  # noqa: BLE001
            print(f"panel[{C.LANE}] {INST_HIST} unreadable ({e}): delisted names left out", flush=True)
    df = pd.concat(frames, ignore_index=True)
    if "symbol_type" in df.columns:
        df = df[df.symbol_type.fillna("").isin(C.CRYPTO_SYMBOL_TYPES)]
    live = set(inst.symbol)
    df = df.drop_duplicates("symbol", keep="first").reset_index(drop=True)   # today's row wins
    dl = {str(s): (str(s) not in live) or (str(st) in _GONE_STATUSES)
          for s, st in zip(df.symbol, df.status)}
    gm = {}
    if "gone_ms" in df.columns:
        gm = {str(s): int(v or 0) for s, v, d in zip(df.symbol, df.gone_ms.fillna(0), df.symbol)
              if dl.get(str(d))}
    return df, dl, gm


def _rank_min(liq):
    """Liquidity rank (0 = most liquid), ties share the lowest rank (order independent, F1)."""
    r = pd.DataFrame(-liq).rank(axis=1, method="min").values - 1
    return np.where(np.isfinite(r), r, 1e9)


def build(start_ms=None, end_ms=None, symbols=None, min_bars=180, verbose=False, univ=None):
    """Build the panel from data/hist parquet on this lane's grid.

    ``univ`` (default ``C.UNIVERSE_TOP``) drops columns that were never inside the lane's
    point-in-time universe, so a stored 500-symbol 5 m history does not become a 500-column
    panel.  ``None`` keeps every column (regression tests).
    """
    t0 = time.time()
    inst, delisted_map, gone_map = _instruments()
    spot_ms = _read_spot_meta()                 # point-in-time spot listing proxy
    launch = {str(s): int(v or 0) for s, v in zip(inst.symbol, inst.get("launch_ms", np.zeros(len(inst))))}
    known = set(inst.symbol)
    syms = list(inst.symbol) if symbols is None else [s for s in symbols if s in known]
    kdir = os.path.join(C.HIST_DIR, SRC_DIR)
    syms = [s for s in syms if os.path.exists(os.path.join(kdir, f"{s}.parquet"))]
    # F1: column order by NAME (BTC first as the anchor), never by today's 24 h turnover
    syms = sorted(set(syms))
    if "BTCUSDT" in syms:
        syms.remove("BTCUSDT")
        syms.insert(0, "BTCUSDT")
    now_ms = int(time.time() * 1000)
    if start_ms is None:
        start_ms = C.HIST_START_MS
        if C.WINDOW_MONTHS:
            start_ms = max(start_ms, _month_anchor(now_ms - int(C.WINDOW_MONTHS * 30.44 * 86_400_000)))
    start_ms = (start_ms // BAR_MS) * BAR_MS
    if end_ms is None:
        end_ms = (now_ms // SRC_MS) * SRC_MS   # close time of the last fully closed source bar
    grid = np.arange(start_ms + SRC_MS, end_ms + 1, SRC_MS, dtype=np.int64)   # source close times
    S = len(grid)
    # lane bar ends inside the grid, with the execution price already published
    bar_pos = np.arange(G - 1, S, G, dtype=np.int64)
    bar_pos = bar_pos[grid[bar_pos] <= end_ms - EXEC_MS]
    T = len(bar_pos)
    bar_end = grid[bar_pos]
    univ = C.UNIVERSE_TOP if univ is None else univ
    ffill = max(1, int(round(3 * H_MS / SRC_MS)))       # forward-fill gaps of <= 3 h of price
    # D10: a minimum bar count over the whole window is full-window information (a name delisted
    # early in the window has few bars and was silently dropped).  Any symbol with at least one
    # source bar enters the rank pool; ``min_bars`` is kept for API compatibility only.
    min_src = 1
    lw = C.bars_days(C.LIQ_WINDOW_DAYS)
    info = {"panel_version": PANEL_VERSION, "lane": C.LANE, "compressed": False,
            "univ": int(univ) if univ else int(C.UNIVERSE_TOP), "cs_mask_days": CS_MASK_DAYS}

    # ---- pass A: rank the cross-section on turnover only, then pick the columns --------
    compress = bool(univ) and C.CELL_BUDGET > 0 and T * len(syms) > C.CELL_BUDGET and C.LANE != "4h"
    keep_syms = syms
    thr = None
    rank_all = None              # F2: pass-A rank over ALL stored symbols, reused for kept columns
    cap = 0
    if compress:
        cols, valid_cols, kept = [], [], []
        for s in syms:
            r = _symbol_turn(s, grid, bar_pos, ffill)
            if r is None or r[0].size == 0:
                continue
            cols.append(r[0])
            valid_cols.append(r[1])
            kept.append(s)
        if cols:
            turn = np.stack(cols, axis=1)
            validA = np.stack(valid_cols, axis=1)
            liq = pd.DataFrame(turn.astype(np.float64)).rolling(
                lw, min_periods=max(2, lw // 3)).mean().to_numpy(copy=True)
            liq[~validA] = np.nan
            rankA = _rank_min(liq)
            inside = rankA < univ
            share = inside.mean(0)
            cap = max(30, int(C.CELL_BUDGET // max(1, T)))     # columns that fit the budget
            # D10 (2026-11-21): the ONLY column rule is "ever inside the PIT universe".  It is
            # information-free: a name that is never inside the universe can neither be held nor
            # enter a cross-sectional operator (``Panel.cs_mask``), so dropping it changes no
            # result.  The old full-window residency rungs (and MH_COL_RESIDENCY) chose columns
            # with data from after the bar they affect and are gone.  When even the ever-in set
            # does not fit the memory budget the lane fails closed instead of leaking.
            if C.COL_RESIDENCY > 0:
                print(f"panel[{C.LANE}] MH_COL_RESIDENCY={C.COL_RESIDENCY} ignored: full-window "
                      f"residency selection is look-ahead (D10)", flush=True)
            sel = share > 0
            if "BTCUSDT" in kept:
                sel[kept.index("BTCUSDT")] = True
            thr = 0.0
            if int(sel.sum()) > cap:
                raise RuntimeError(
                    f"panel[{C.LANE}] fail closed (D10): {int(sel.sum())} names were inside the PIT "
                    f"top-{univ} universe at some bar, but the cell budget fits only {cap} columns "
                    f"(T={T}, CELL_BUDGET={C.CELL_BUDGET}).  Dropping in-universe names would need "
                    f"future information.  Raise CELL_BUDGET to >= {int(sel.sum()) * T} or shorten "
                    f"the lane window.")
            keep_syms = [s for s, m in zip(kept, sel) if m]
            pos_of = {s: i for i, s in enumerate(kept)}
            rank_all = (rankA.astype(np.int32), pos_of)        # int32: half the memory
            del rankA
            info.update({"compressed": True, "residency": 0.0, "cap": int(cap),
                         "cols_all": len(kept), "cols_kept": int(sel.sum()),
                         "univ_deficit_max": 0, "univ_deficit_mean": 0.0})
            del turn, validA, liq, inside
        if verbose:
            print(f"panel[{C.LANE}] compress: {len(syms)} -> {len(keep_syms)} columns "
                  f"(residency >= {thr if thr is not None else 0:.2f}, cap {cap if compress else 0})",
                  flush=True)

    # ---- pass B: full field set for the kept columns -----------------------------------
    out = {k: [] for k in ALL_FIELDS}
    keep = []
    xsrc_cols = []
    last_src = []
    for s in keep_syms:
        a = _symbol_arrays(s, grid, bar_pos, ffill, full=True, min_src=min_src)
        if a is None:
            continue
        for k in ALL_FIELDS:
            out[k].append(a.get(k, np.full(T, np.nan, np.float32)))
        xsrc_cols.append(np.asarray(a.get("_xsrc", np.ones(T, bool)), bool))
        last_src.append(int(a.get("_last_src_ms", 0)))
        keep.append(s)
    if not keep:
        raise RuntimeError(f"panel[{C.LANE}] has no symbol with {min_bars} bars")
    arrays = {k: np.stack(v, axis=1) for k, v in out.items()}
    del out
    exec_real = np.stack(xsrc_cols, axis=1) if xsrc_cols else np.zeros((T, 0), bool)
    del xsrc_cols
    # listing age (bars since first valid close) and trailing-liquidity rank
    valid = np.isfinite(arrays["close"])
    if C.WINDOW_MONTHS:
        # a windowed panel cannot use "first valid close" as the listing date: every symbol
        # with older history would look newly listed on the first scored bar
        age = np.zeros((T, len(keep)), np.int32)
        for j, s in enumerate(keep):
            lm = launch.get(s, 0)
            if lm:
                age[:, j] = ((bar_end - lm) // BAR_MS).astype(np.int32)
            else:
                v = valid[:, j]
                first = int(np.argmax(v)) if v.any() else T
                age[:, j] = np.arange(T) - first
    else:
        first = np.where(valid.any(0), valid.argmax(0), T)
        age = (np.arange(T)[:, None] - first[None, :]).astype(np.int32)
        age[age < 0] = -1
    if rank_all is not None:
        # F2: the universe is ranked over every stored symbol (pass A), never re-ranked among
        # the survivors of the column selection
        rank32, pos_of = rank_all
        rank = np.ascontiguousarray(rank32[:, [pos_of[s] for s in keep]])
        del rank_all, rank32
    else:
        liq = pd.DataFrame(arrays["turnover"].astype(np.float64)).rolling(
            lw, min_periods=max(2, lw // 3)).mean().to_numpy(copy=True)
        liq[~valid] = np.nan
        rank = _rank_min(liq).astype(np.int32)
        del liq
    # drop trailing bars that carry no real source data, so an unfetched bar can never be
    # booked as a zero return.  The BTC ``xpx`` sentinel alone was not enough: the 3 h price
    # ffill makes a missing bar's xpx finite (2026-11-18 감시).
    b = keep.index("BTCUSDT") if "BTCUSDT" in keep else 0
    last, fb = trim_last(arrays, exec_real[:, b] if exec_real.shape[1] else None, b)
    del exec_real
    if fb:
        print(f"panel[{C.LANE}] 경고: 실봉 판정을 통과한 행이 없어 종전 센티널(xpx)로 폴백", flush=True)
    if last < T:
        arrays = {k: v[:last] for k, v in arrays.items()}
        print(f"panel[{C.LANE}] 말단 가짜 봉 {T - last}행 절단 · 마지막 실봉 "
              f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime(int(bar_end[last - 1]) / 1000))} UTC"
              f" (체결가 원천 봉/본체 봉 결측)", flush=True)
        bar_end, rank, age, T = bar_end[:last], rank[:last], age[:last], last
    last_src = np.asarray(last_src, np.int64)
    dl = np.array([bool(delisted_map.get(s, False)) for s in keep], bool)
    gms = np.array([int(gone_map.get(s, 0)) for s in keep], np.int64)
    # column subset: only names that were ever inside the lane's point-in-time universe
    if univ:
        col = (rank < univ).any(0)
        col[b] = True
        idx = np.nonzero(col)[0]
        if len(idx) and len(idx) < len(keep):
            keep = [keep[i] for i in idx]
            arrays = {k: np.ascontiguousarray(v[:, idx]) for k, v in arrays.items()}
            rank = np.ascontiguousarray(rank[:, idx])
            age = np.ascontiguousarray(age[:, idx])
            last_src, dl, gms = last_src[idx], dl[idx], gms[idx]
    info["delisted_cols"] = int(dl.sum())
    pnl = Panel(bar_end, keep, arrays, rank, age,
                spot_first_ms=np.array([spot_ms.get(s, 0) for s in keep], np.int64),
                last_src_ms=last_src, delisted=dl, version=PANEL_VERSION, info=info, gone_ms=gms)
    if verbose:
        u = pnl.has_spot[-1] if pnl.T else np.zeros(len(keep), bool)
        print(f"panel[{C.LANE}] T={pnl.T} N={len(keep)} built in {time.time() - t0:.1f}s "
              f"(spot hedgeable now: {int(np.sum(u))}, delisted cols: {int(dl.sum())})", flush=True)
    return pnl


def cs_mask_warmup_days():
    """History a panel needs before its cs_mask equals that of any longer panel (M2)."""
    return float(C.LIQ_WINDOW_DAYS) + CS_MASK_DAYS


def save(p, path=C.PANEL_CACHE):
    """Atomic write.  I13: the temp name is unique per writer (pid + random), so two jobs
    building the same lane can no longer interleave into one ``.tmp.npz``; the last
    ``os.replace`` wins with a complete file."""
    import json
    import uuid
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz"
    try:
        np.savez(tmp, ts=p.ts, symbols=np.array(p.symbols), liq_rank=p.liq_rank,
                 age_bars=p.age_bars, spot_first_ms=p.spot_first_ms,
                 last_src_ms=getattr(p, "last_src_ms", np.zeros(p.N, np.int64)),
                 delisted=getattr(p, "delisted", np.zeros(p.N, bool)),
                 gone_ms=getattr(p, "gone_ms", np.zeros(p.N, np.int64)),
                 panel_version=np.int64(getattr(p, "version", PANEL_VERSION)),
                 panel_info=np.array(json.dumps(getattr(p, "info", {}) or {})),
                 **{f"a_{k}": v for k, v in p.a.items()})
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def load(path=C.PANEL_CACHE, max_age_h=None, version=PANEL_VERSION):
    """Cached panel, or None when missing / too old / pre-spot / **another PANEL_VERSION**.

    ``version=None`` accepts any version (read-only diagnostics on an old cache)."""
    import json
    if not os.path.exists(path):
        return None
    if max_age_h is not None and (time.time() - os.path.getmtime(path)) > max_age_h * 3600:
        return None
    z = np.load(path, allow_pickle=False)
    if "a_has_spot" not in z.files:              # pre-spot cache: rebuild instead of "no spot"
        return None
    ver = int(z["panel_version"]) if "panel_version" in z.files else 1
    if version is not None and ver != int(version):
        return None
    arr = {k[2:]: z[k] for k in z.files if k.startswith("a_")}
    try:
        info = json.loads(str(z["panel_info"])) if "panel_info" in z.files else {}
    except Exception:  # noqa: BLE001
        info = {}
    return Panel(z["ts"], [str(s) for s in z["symbols"]], arr, z["liq_rank"], z["age_bars"],
                 spot_first_ms=z["spot_first_ms"],
                 last_src_ms=z["last_src_ms"] if "last_src_ms" in z.files else None,
                 delisted=z["delisted"] if "delisted" in z.files else None,
                 version=ver, info=info, gone_ms=z["gone_ms"] if "gone_ms" in z.files else None)


def _backfill_newer_than_cache():
    """True when a history backfill (or the spot metadata) **finished** after the cache was written.

    A backfill that is still running rewrites its status file every 50 jobs; treating that as
    "stale" would rebuild the panel (and reload its memory) in every slot for the whole run.
    """
    import json
    try:
        cache = os.path.getmtime(C.PANEL_CACHE)
        sts = [os.path.join(C.STATE_DIR, "histfetch_status.json"), SPOT_META]
        if C.BAR_HOURS < 1.0:      # 5 m / 15 m lanes only: they read kline_5 / kline_15.  The 1 h
            # lane reads kline_60, so a 5tf run (every 4 h since 2026-11-17) must NOT throw
            # away its 5.4 GB panel cache and rebuild it inside the next round-robin slot.
            sts.append(os.path.join(C.STATE_DIR, "histfetch_5tf_status.json"))
        for st in sts:
            if not os.path.exists(st) or os.path.getmtime(st) <= cache:
                continue
            if st.endswith(".json"):
                try:
                    with open(st) as f:
                        if json.load(f).get("state") == "running":
                            continue
                except Exception:  # noqa: BLE001
                    pass
            return True
        return False
    except OSError:
        return False


def _window_anchor_ok(p):
    """A windowed panel must start on its month anchor, else rebuild (stable row indices)."""
    if not C.WINDOW_MONTHS or not len(p.ts):
        return True
    start = int(np.min(p.ts)) - BAR_MS
    return abs(start - _month_anchor(start)) < BAR_MS


def get(max_age_h=6, verbose=False):
    p = None if _backfill_newer_than_cache() else load(max_age_h=max_age_h)
    if p is not None and not _window_anchor_ok(p):
        p = None
    if p is None:
        p = build(verbose=verbose)
        save(p)
    return p


if __name__ == "__main__":
    p = build(verbose=True)
    save(p)
    u = p.universe(C.UNIVERSE_TOP).sum(1)
    i = min(200, p.T - 1)
    print("universe size first/median/last:", u[i], int(np.median(u)), u[-1])
    hs = p.has_spot.sum(1)
    print("spot-hedgeable names first/median/last:", hs[i], int(np.median(hs)), hs[-1])
