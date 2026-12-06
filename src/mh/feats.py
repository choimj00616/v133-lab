"""Terminals (base features) and operators for the GP alpha language.

Every terminal / operator maps T x N float32 -> T x N float32 using only rows <= t
(no look-ahead).  NaN means "unknown"; cross-sectional ops ignore NaN.
"""
import numpy as np
import pandas as pd

from mh import mhconfig as C

# Windows are declared in HOURS and converted to bars on this lane's grid, so a terminal
# means the same economic horizon on every lane (``ret_180`` = 30 days whether the bar is
# 4 h or 5 m).  On the 4 h lane the conversion reproduces the historical integers exactly:
# (12, 24, 72, 168, 336, 720) h -> (3, 6, 18, 42, 84, 180) bars.
_H_WINDOWS = (12, 24, 72, 168, 336, 720)          # 12h, 1d, 3d, 7d, 14d, 30d
WINDOWS = tuple(C.bars(h) for h in _H_WINDOWS)
EPS = 1e-12


# ------------------------------------------------------------------ helpers
def _df(x):
    return pd.DataFrame(x, copy=False)


def _f32(x):
    a = np.asarray(x, dtype=np.float32)
    if not a.flags.writeable:          # pandas 3 copy-on-write returns read-only views
        a = a.copy()
    return a


def _wsum(a, d):
    """Trailing sum over the last d rows (fewer at the start), float64."""
    cs = np.cumsum(a, axis=0, dtype=np.float64)
    out = cs.copy()
    out[d:] -= cs[:-d]
    return out


def _prep(x):
    m = np.isfinite(x)
    return m, np.where(m, x, 0.0)


def roll_mean(x, d, minp=None):
    minp = max(2, d // 2) if minp is None else minp
    m, xz = _prep(x)
    n = _wsum(m, d)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = _wsum(xz, d) / n
    out[n < minp] = np.nan
    return _f32(out)


def roll_sum(x, d):
    m, xz = _prep(x)
    n = _wsum(m, d)
    out = _wsum(xz, d)
    out[n < max(2, d // 2)] = np.nan
    return _f32(out)


def roll_std(x, d):
    m, xz = _prep(x)
    with np.errstate(invalid="ignore"):
        c = np.nanmean(np.where(m, x, np.nan), axis=0, keepdims=True)
    c = np.nan_to_num(c)
    xc = np.where(m, x - c, 0.0).astype(np.float64)
    n = _wsum(m, d)
    s1 = _wsum(xc, d)
    s2 = _wsum(xc * xc, d)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1)
    out = np.sqrt(np.maximum(var, 0))
    out[n < max(3, d // 2)] = np.nan
    return _f32(out)


def _roll_ext(x, d, fn, fill):
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    m = np.isfinite(x)
    xf = np.where(m, x, fill).astype(np.float32)
    f = maximum_filter1d if fn == "max" else minimum_filter1d
    # trailing window [t-d+1, t]
    out = f(xf, size=d, axis=0, mode="nearest", origin=d - 1 - d // 2)
    n = _wsum(m, d)
    out = out.astype(np.float32)
    out[n < max(2, d // 2)] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


def roll_max(x, d):
    return _roll_ext(x, d, "max", -np.inf)


def roll_min(x, d):
    return _roll_ext(x, d, "min", np.inf)


def shift(x, d):
    out = np.full_like(x, np.nan)
    if d < len(x):
        out[d:] = x[:-d]
    return out


def ewm(x, d):
    return _f32(_df(x).ewm(span=d, min_periods=max(2, d // 2)).mean().values)


# D10 (2026-11-21): cross-sectional operators only see names that have been inside the lane's
# PIT universe at some bar <= t (``Panel.cs_mask``).  Otherwise the set of columns a panel
# stores - names that become liquid LATER, or never - would shape the cross-section (ranks,
# z-scores) of everybody else before those names are known.  The mask is set for the duration
# of a terminal / expression evaluation by ``cs_scope(p)``; arrays of another shape (e.g. the
# rebalance-row subset in ``backtest.target_weights``, already universe-masked) pass through.
_CS = {"mask": None, "all": True}


class cs_scope:
    def __init__(self, p):
        m = getattr(p, "cs_mask", None) if p is not None else None
        self.m = None if m is None else np.asarray(m, bool)

    def __enter__(self):
        self.prev = (_CS["mask"], _CS["all"])
        _CS["mask"], _CS["all"] = self.m, (True if self.m is None else bool(self.m.all()))
        return self

    def __exit__(self, *a):
        _CS["mask"], _CS["all"] = self.prev


def _cs_masked(x):
    m = _CS["mask"]
    if m is None or _CS["all"] or getattr(x, "shape", None) != m.shape:
        return x
    return np.where(m, x, np.nan)


def cs_rank(x):
    """Cross-sectional percentile rank centred to [-0.5, 0.5]; NaN stays NaN.

    Ties get the **average** rank of their group (audit F1, 2026-11-21).  The old stable
    argsort broke ties by column position, and the columns were ordered by *today's* 24 h
    turnover, so a tie-heavy signal (funding at the base rate) leaked "big names today" into
    the book.  Average ranks make the output independent of column order.
    """
    x = _cs_masked(np.asarray(x))
    m = np.isfinite(x)
    if x.ndim != 2 or x.shape[1] == 0:
        return np.full(x.shape, np.nan, np.float32)
    xf = np.where(m, x, np.inf)
    o = np.argsort(xf, axis=1, kind="stable")
    sv = np.take_along_axis(xf, o, axis=1)
    T, N = x.shape
    pos = np.broadcast_to(np.arange(1, N + 1, dtype=np.float64), (T, N))
    start = np.ones((T, N), bool)
    start[:, 1:] = sv[:, 1:] != sv[:, :-1]
    end = np.ones((T, N), bool)
    end[:, :-1] = start[:, 1:]
    first = np.maximum.accumulate(np.where(start, pos, 0.0), axis=1)
    last = np.minimum.accumulate(np.where(end, pos, np.inf)[:, ::-1], axis=1)[:, ::-1]
    avg = (0.5 * (first + last)).astype(np.float32)
    r = np.empty((T, N), np.float32)
    np.put_along_axis(r, o, avg, axis=1)
    n = m.sum(1, keepdims=True).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = r / n - 0.5
    out[~m] = np.nan
    return out


# relative dispersion floor (audit F11, tightened after review): the panel stores float32, so a
# std below ~8 float32 ulp of the typical magnitude cannot be told apart from rounding noise,
# and dividing by it produced arbitrary +-5 ranks.  Only such rows / windows are "no
# dispersion" = 0; any dispersion above 8 ulp (e.g. 1e-5 relative on a 1e-4 funding rate) is
# kept as real.  The floor only guards a division by ~0.
Z_REL_FLOOR = 8.0 * float(np.finfo(np.float32).eps)          # ~9.5e-7


def cs_z(x):
    x64 = np.asarray(_cs_masked(np.asarray(x)), np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nanmean(x64, axis=1, keepdims=True)
        s = np.nanstd(x64, axis=1, keepdims=True)
        scale = np.nanmean(np.abs(x64), axis=1, keepdims=True)
        flat = ~(s > Z_REL_FLOOR * np.nan_to_num(scale))
        z = (x64 - m) / np.where(flat, 1.0, s)          # no additive EPS: it biased small real s
    z = np.where(flat & np.isfinite(x64), 0.0, z)
    return _f32(np.clip(z, -5, 5))


def ts_zscore(x, d):
    """Trailing z-score with a relative std floor (F11); a flat window gives 0, not noise."""
    mu = roll_mean(x, d)
    sd = roll_std(x, d)
    lvl = roll_mean(np.abs(x), d)
    with np.errstate(invalid="ignore", divide="ignore"):
        flat = ~(sd > Z_REL_FLOOR * np.nan_to_num(lvl))
        z = (np.asarray(x, np.float64) - mu) / np.where(flat, 1.0, sd)
    z = np.where(flat & np.isfinite(z), 0.0, z)
    return _f32(z)


def logret(close, d):
    with np.errstate(invalid="ignore", divide="ignore"):
        return _f32(np.log(close / shift(close, d)))


# ------------------------------------------------------------------ terminals
def _btc_col(p, x):
    return x[:, p.btc:p.btc + 1]


def _beta(p, d=None):
    d = C.bars(720) if d is None else d                # 30 days
    key = ("beta", d)
    if key in p._cache:
        return p._cache[key]
    r = logret(p.close, 1)
    b = _btc_col(p, r)
    mb = roll_mean(np.repeat(b, 1, 1), d)
    mr = roll_mean(r, d)
    cov = roll_mean(r * b, d) - mr * mb
    var = roll_mean(b * b, d) - mb * mb
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = _f32(np.clip(cov / (var + EPS), -3, 5))
    p._cache[key] = beta
    return beta


def _har(p):
    """HAR-RV style log-vol forecast (fixed Corsi-type weights) per symbol."""
    key = ("har",)
    if key in p._cache:
        return p._cache[key]
    rv = np.maximum(p.rv.astype(np.float32), 1e-10)
    d1 = roll_mean(rv, C.bars(24))
    w1 = roll_mean(rv, C.bars(168))
    m1 = roll_mean(rv, C.bars(720))
    f = 0.45 * d1 + 0.30 * w1 + 0.25 * m1
    out = _f32(0.5 * np.log(f * C.BARS_PER_DAY + 1e-12))       # log daily vol forecast
    p._cache[key] = out
    return out


def fund_signal(p):
    """Funding that had **settled at or before bar end** (audit F4) - the signal-side view.

    ``p.fund`` is the P&L bucket: settlements in (x_{t-1}, x_t] with x_t = bar_end + EXEC_MS,
    so on the 1 h lane row t already holds the 08:00 settlement at the 07:00 decision (and on
    4 h the hourly-funding names leak the same way).  Panels built since PANEL_VERSION 2 carry
    ``fund_sig`` = settlements in (bar_end_{t-1}, bar_end_t].  A hand-built panel without it
    falls back to ``fund`` shifted one row, which only uses settlements <= x_{t-1} <= bar_end_t
    (EXEC_MS <= BAR_MS on every lane): later, never earlier.
    """
    v = p.a.get("fund_sig")
    if v is not None:
        return v
    key = ("fund_sig_fallback",)
    if key not in p._cache:
        p._cache[key] = shift(np.asarray(p.fund, np.float32), 1)
    return p._cache[key]


def _aux(p, name):
    """TERMS_V2 보조 필드 — 없는 패널(V1)에서는 전부 NaN (신호 없음, 예외 없음)."""
    v = p.a.get(name)
    if v is None:
        return np.full((p.T, p.N), np.nan, np.float32)
    return v


def _flow_ratio(p, num, den="f_notional"):
    a, b = _aux(p, num), _aux(p, den)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _f32(a / np.where(np.abs(b) > 0, b, np.nan))


def _log_flow(p, name):
    a = _aux(p, name)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _f32(np.where(a > 0, np.log(a), np.nan))


def _avg_size(p):
    """log(명목/체결 수) - 직전 30일 평균 (같은 레인 바 단위)."""
    n, v = _aux(p, "f_ntr"), _aux(p, "f_notional")
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(n > 0, v / np.where(n > 0, n, np.nan), np.nan)
        ls = np.where(a > 0, np.log(a), np.nan)
    return _f32(ls - roll_mean(ls, C.bars(720)))


def _absorb(p):
    """1일 순흐름 **비율**(순매수/총명목) 순위 - 1일 수익률 순위.  원 명목 순위는 대형주 순서가 된다.

    흐름 쪽은 공개 지연(`C.FLOW_LAG_BARS`)만큼 과거 창을 쓰므로, 수익률도 **같은 시점**으로 민다.
    그러지 않으면 [E−52h,E−28h] 의 흐름을 [E−24h,E] 의 수익률과 비교하게 되어 정의가 깨진다
    (가격 과거값을 쓰는 것은 누출이 아니다 — 둘 다 E 시점에 알 수 있는 값이다).
    """
    n = roll_sum(_aux(p, "f_net"), C.bars(24))
    v = roll_sum(_aux(p, "f_notional"), C.bars(24))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = n / np.where(v > 0, v, np.nan)
    ret = logret(p.close, C.bars(24))
    lag = int(getattr(C, "FLOW_LAG_BARS", 0) or 0)
    if lag:
        ret = shift(ret, lag)
    return _f32(cs_rank(r) - cs_rank(ret))


def _v2_terminals():
    """TERMS_V2 (2026-11-20 동결): kline_60 보조 5 + 공식 체결 아카이브 7 = 12 터미널.

    V1 대비 같은 예산으로 비교한다.  정의·코드 해시는 사전 등록된 그대로이며, 여기서 바꾸면
    동결이 꺠진다(사전 등록 파일의 sha256 재확인 필요).
    """
    d1d = C.bars(24)
    d30 = C.bars(720)
    out = []
    # --- kline_60 보조 5 -----------------------------------------------------------------
    out.append(("clv", lambda p: _aux(p, "clv"), ("free", "trend")))
    out.append(("ret_1h_resid", lambda p: _f32(_aux(p, "ret_1h") - _beta(p) * _btc_col(p, _aux(p, "ret_1h"))),
                ("free", "trend")))
    out.append(("turn_hhi", lambda p: _aux(p, "turn_hhi"), ("free", "flow")))
    out.append(("prefund_drift", lambda p: _aux(p, "prefund_drift"), ("free", "carry", "flow")))
    out.append(("rsj", lambda p: _aux(p, "rsj"), ("free", "trend")))
    # --- 공식 체결 아카이브 7 -------------------------------------------------------------
    out.append(("tflow_imb", lambda p: _flow_ratio(p, "f_net"), ("free", "flow")))
    out.append(("big_imb", lambda p: _flow_ratio(p, "f_bignet"), ("free", "flow")))
    out.append(("ntr_shock", lambda p: _f32(_log_flow(p, "f_ntr") - roll_mean(_log_flow(p, "f_ntr"), d30)),
                ("free", "flow")))
    out.append(("avg_size", _avg_size, ("free", "flow")))
    out.append(("vpin_5m", lambda p: _aux(p, "f_vpin"), ("free", "flow")))
    out.append(("kyle_1d", lambda p: _aux(p, "f_kyle"), ("free", "flow")))
    out.append(("absorb_1d", _absorb, ("free", "flow")))
    return out


def _mk_terminals():
    T = {}

    def reg(name, fn, island=("free",)):
        T[name] = (fn, island)

    for k in (1, 3, 6, 18, 42, 84, 180):        # 4h, 12h, 1d, 3d, 7d, 14d, 30d
        kk = C.bars(k * 4)
        reg(f"ret_{k}", lambda p, k=kk: logret(p.close, k), ("free", "trend"))
        reg(f"resid_{k}", lambda p, k=kk: _f32(logret(p.close, k) - _beta(p) * _btc_col(p, logret(p.close, k))),
            ("free", "trend"))
    for k in (6, 42, 180):                      # 1d, 7d, 30d
        kk = C.bars(k * 4)
        reg(f"vol_{k}", lambda p, k=kk: _f32(np.sqrt(roll_sum(p.rv, k))), ("free", "trend", "flow"))
        reg(f"range_{k}", lambda p, k=kk: roll_mean(np.log(p.high / p.low), k), ("free", "trend"))
    reg("har", _har, ("free", "trend", "flow"))
    reg("vol_ratio", lambda p: _f32(_har(p) - 0.5 * np.log(roll_mean(np.maximum(p.rv, 1e-10), C.bars(720))
                                                        * C.BARS_PER_DAY)),
        ("free", "trend", "flow"))
    reg("beta", lambda p: _beta(p), ("free", "trend"))
    reg("maxret_42", lambda p: roll_max(logret(p.close, 1), C.bars(168)), ("free", "trend"))
    reg("minret_42", lambda p: roll_min(logret(p.close, 1), C.bars(168)), ("free", "trend"))
    reg("fund_last", lambda p: p.fund_last, ("free", "carry"))
    for k in (3, 18, 42, 180):
        kk = C.bars(k * 4)
        reg(f"fund_{k}", lambda p, k=kk: roll_mean(fund_signal(p), k), ("free", "carry"))
    reg("fund_chg", lambda p: _f32(roll_mean(fund_signal(p), C.bars(72)) - roll_mean(fund_signal(p), C.bars(720))),
        ("free", "carry"))
    reg("prem", lambda p: p.prem, ("free", "carry"))
    for k in (6, 42):
        kk = C.bars(k * 4)
        reg(f"prem_{k}", lambda p, k=kk: roll_mean(p.prem, k), ("free", "carry"))
    for k in (1, 6, 42):
        kk = C.bars(k * 4)
        reg(f"oi_chg_{k}", lambda p, k=kk: logret(p.oi, k), ("free", "carry", "flow"))
    reg("oi_turn", lambda p: _f32(np.log((p.oi * p.close + 1) / (roll_mean(p.turnover, C.bars(168)) + 1))),
        ("free", "carry", "flow"))
    for k in (1, 6, 18):
        kk = C.bars(k * 4)
        reg(f"turn_shock_{k}", lambda p, k=kk: _f32(np.log((roll_mean(p.turnover, k) if k > 1 else p.turnover) + 1)
                                                     - np.log(roll_mean(p.turnover, C.bars(720)) + 1)),
            ("free", "flow"))
    reg("size", lambda p: _f32(np.log(roll_mean(p.turnover, C.bars(720)) + 1)), ("free", "flow", "trend"))
    reg("amihud", lambda p: _f32(np.log(roll_mean(np.abs(logret(p.close, 1)) / (p.turnover + 1), C.bars(168))
                                        + 1e-14)),
        ("free", "flow"))
    reg("delev_6", lambda p: _f32(-np.minimum(logret(p.oi, C.bars(24)), 0) * np.sign(logret(p.close, C.bars(24)))),
        ("free", "flow", "carry"))
    reg("delev_1", lambda p: _f32(-np.minimum(logret(p.oi, C.bars(4)), 0) * np.sign(logret(p.close, C.bars(4)))),
        ("free", "flow", "carry"))
    reg("skew_42", lambda p: _f32(_df(logret(p.close, 1)).rolling(C.bars(168), min_periods=max(5, C.bars(84)))
                                   .skew().values),
        ("free", "trend"))
    reg("updown_42", lambda p: roll_mean(np.sign(logret(p.close, 1)), C.bars(168)), ("free", "trend"))
    if C.TERMS_VERSION == "V2":
        for name, fn, isl in _v2_terminals():
            reg(name, fn, isl)
    return T


TERMINALS = _mk_terminals()


def terminal(p, name):
    key = ("T", name)
    v = p._cache.get(key)
    if v is None:
        with cs_scope(p):
            v = TERMINALS[name][0](p)
        v = _f32(v)
        v[~np.isfinite(v)] = np.nan
        p._cache[key] = v
    return v


def island_terminals(island):
    return [n for n, (_, isl) in TERMINALS.items() if island == "free" or island in isl]


# ------------------------------------------------------------------ operators
def _safe_div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return _f32(a / np.where(np.abs(b) < 1e-9, np.nan, b))


UNARY = {
    "neg": lambda x: -x,
    "abs": np.abs,
    "sign": np.sign,
    "ssqrt": lambda x: _f32(np.sign(x) * np.sqrt(np.abs(x))),
    "rank": cs_rank,
    "z": cs_z,
}
TSOPS = {
    "ts_mean": roll_mean,
    "ts_std": roll_std,
    "ts_delta": lambda x, d: _f32(x - shift(x, d)),
    "ts_max": roll_max,
    "ts_min": roll_min,
    "ts_ewm": ewm,
    "ts_zs": ts_zscore,
}
BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": _safe_div,
    "max": np.fmax,
    "min": np.fmin,
    "gate": lambda a, b: _f32(np.where(b > 0, a, 0.0)),
}
# "lin": [ "lin", w, a, b ] -> w*z(a) + (1-w)*z(b)
