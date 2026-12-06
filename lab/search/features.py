"""Primitive features for the track-B grammar (version ``F1``). Every feature is causal: row ``t`` uses panel rows
``<= t`` and hedge rows ``<= t`` only (shift-tested in ``lab/tests/test_search.py``).

Conventions are those of ``lab.signals`` (whose private helpers are imported, never modified): "over ``L``" means
rows ``t-L+1 .. t`` (``lag`` shifts the window back), at most ``floor(0.05 L)`` invalid rows, NaN otherwise.
Features are *raw values*; direction (long high or long low) is chosen by the grammar's sign, so every feature
appears with both signs.

``FEATURES`` is an ordered tuple of ``(name, function)``; the order and the source of this module enter the
grammar hash (``grammar.grammar_hash``), so changing a feature creates a new grammar version.
"""
from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from lab.signals import _cumret, _enough, _mean, _rolling_sum, _shift, _std, _window

FEATURE_VERSION = "F1"


@dataclass(frozen=True)
class Ctx:
    """Column subset of a panel (T, U) plus the hedge return (T,)."""
    ret: np.ndarray
    close: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    volume: np.ndarray
    mcap: np.ndarray
    hedge: np.ndarray


def ctx_from_panel(panel, cols: np.ndarray, hedge: np.ndarray) -> Ctx:
    c = np.asarray(cols)
    return Ctx(ret=panel.ret[:, c], close=panel.close[:, c], open=panel.open[:, c], high=panel.high[:, c],
               low=panel.low[:, c], volume=panel.volume[:, c], mcap=panel.mcap[:, c],
               hedge=np.asarray(hedge, dtype=float))


# ---------------------------------------------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------------------------------------------

def _valid_ret(ctx: Ctx) -> np.ndarray:
    return np.isfinite(ctx.ret) & (ctx.ret > -1.0)


def _logp(ctx: Ctx) -> np.ndarray:
    """Running log total-return index (invalid rows = 0 return). Row t uses rows <= t."""
    v = _valid_ret(ctx)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.cumsum(np.log1p(np.where(v, ctx.ret, 0.0)), axis=0)


def _roll(a: np.ndarray, L: int, how: str) -> np.ndarray:
    """Causal rolling max/min/mean over rows t-L+1..t of a finite-or-NaN array (min_periods=1)."""
    r = pd.DataFrame(a).rolling(L, min_periods=1)
    return getattr(r, how)().to_numpy()


def _ols(ctx: Ctx, L: int) -> dict[str, np.ndarray]:
    """Rolling OLS of ret on hedge over rows t-L+1..t: beta, alpha (per day), rho, resid std; NaN rule."""
    y = ctx.ret
    x = ctx.hedge
    v = np.isfinite(y) & np.isfinite(x)[:, None]
    x0 = np.where(v, x[:, None], 0.0)
    y0 = np.where(v, y, 0.0)
    n = _rolling_sum(v.astype(float), L)
    sx, sy = _rolling_sum(x0, L), _rolling_sum(y0, L)
    sxx, sxy, syy = _rolling_sum(x0 * x0, L), _rolling_sum(x0 * y0, L), _rolling_sum(y0 * y0, L)
    with np.errstate(invalid="ignore", divide="ignore"):
        vx = sxx / n - (sx / n) ** 2
        vy = syy / n - (sy / n) ** 2
        cxy = sxy / n - sx * sy / (n * n)
        b = cxy / vx
        a = sy / n - b * sx / n
        rho = cxy / np.sqrt(vx * vy)
        rv = np.maximum(vy - b * cxy, 0.0) * n / (n - 2.0)
        ok = _enough(n, L) & (n >= 5) & (vx > 0) & (vy > 0)
    nan = np.nan
    return {"beta": np.where(ok, b, nan), "alpha": np.where(ok, a, nan), "rho": np.where(ok, rho, nan),
            "ivol": np.where(ok, np.sqrt(rv), nan)}


def _dv(ctx: Ctx) -> np.ndarray:
    with np.errstate(invalid="ignore", over="ignore"):
        return ctx.close * ctx.volume


# ---------------------------------------------------------------------------------------------------------------
# feature constructors (each returns a function Ctx -> (T, U))
# ---------------------------------------------------------------------------------------------------------------

def f_mom(L: int, lag: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        return _cumret(ctx.ret, L, lag)
    return f


def f_vol(L: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        return _std(ctx.ret, L, 0)
    return f


def f_vol_ratio(Ls: int, Ll: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        a, b = _std(ctx.ret, Ls, 0), _std(ctx.ret, Ll, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > 0, a / b, np.nan)
    return f


def f_ols(L: int, key: str) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        return _ols(ctx, L)[key]
    return f


def f_ext(L: int, how: str) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        v = np.isfinite(ctx.ret)
        m = _roll(np.where(v, ctx.ret, np.nan), L, how)
        c = _rolling_sum(v.astype(float), L)
        return np.where(_enough(c, L), m, np.nan)
    return f


def f_skew(L: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        x = ctx.ret
        v = np.isfinite(x)
        x0 = np.where(v, x, 0.0)
        s1, c = _window(x0, v, L)
        s2, _ = _window(x0 * x0, v, L)
        s3, _ = _window(x0 ** 3, v, L)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = s1 / c
            m2 = s2 / c - mu * mu
            m3 = s3 / c - 3.0 * mu * s2 / c + 2.0 * mu ** 3
            g = m3 / np.power(np.maximum(m2, 0.0), 1.5)
        return np.where(_enough(c, L) & (c >= 3) & (m2 > 0), g, np.nan)
    return f


def f_dist_ext(L: int, how: str) -> Callable[[Ctx], np.ndarray]:
    """log(P[t]) - max/min log P over rows t-L..t (total-return index)."""
    def f(ctx: Ctx) -> np.ndarray:
        lp = _logp(ctx)
        m = pd.DataFrame(lp).rolling(L + 1, min_periods=L + 1)
        m = (m.max() if how == "max" else m.min()).to_numpy()
        c = _rolling_sum(_valid_ret(ctx).astype(float), L)
        return np.where(_enough(c, L) & np.isfinite(m), lp - m, np.nan)
    return f


def f_ma_gap(L: int) -> Callable[[Ctx], np.ndarray]:
    """log(P[t]) - mean(log P over rows t-L+1..t)."""
    def f(ctx: Ctx) -> np.ndarray:
        lp = _logp(ctx)
        m = pd.DataFrame(lp).rolling(L, min_periods=L).mean().to_numpy()
        c = _rolling_sum(_valid_ret(ctx).astype(float), L)
        return np.where(_enough(c, L) & np.isfinite(m), lp - m, np.nan)
    return f


def _intraday(ctx: Ctx) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.isfinite(ctx.close) & np.isfinite(ctx.open) & (ctx.close > 0) & (ctx.open > 0)
        x = np.where(v, np.log(np.where(v, ctx.close / np.where(v, ctx.open, 1.0), 1.0)), 0.0)
    return x, v


def f_intraday(L: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        x, v = _intraday(ctx)
        s, c = _window(x, v, L)
        return np.where(_enough(c, L), s, np.nan)
    return f


def f_overnight(L: int) -> Callable[[Ctx], np.ndarray]:
    """sum over L of log(1+ret) - log(close/open): close(t-1) -> open(t) incl. splits/dividends."""
    def f(ctx: Ctx) -> np.ndarray:
        x, v = _intraday(ctx)
        vr = _valid_ret(ctx) & v
        with np.errstate(invalid="ignore", divide="ignore"):
            on = np.where(vr, np.log1p(np.where(vr, ctx.ret, 0.0)) - x, 0.0)
        s, c = _window(on, vr, L)
        return np.where(_enough(c, L), s, np.nan)
    return f


def f_range(L: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.isfinite(ctx.high) & np.isfinite(ctx.low) & (ctx.low > 0) & (ctx.high >= ctx.low)
            x = np.where(v, np.log(np.where(v, ctx.high / np.where(v, ctx.low, 1.0), 1.0)), 0.0)
        return _mean(x, v, L, 0)
    return f


def f_clv(L: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        h, lo, c = ctx.high, ctx.low, ctx.close
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & (h > lo)
            x = np.where(v, (2 * c - h - lo) / np.where(v, h - lo, 1.0), 0.0)
        return _mean(x, v, L, 0)
    return f


def f_up_days(L: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        v = np.isfinite(ctx.ret)
        return _mean((np.where(v, ctx.ret, 0.0) > 0).astype(float), v, L, 0)
    return f


def f_amihud(L: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        dv = _dv(ctx)
        with np.errstate(invalid="ignore", divide="ignore"):
            term = np.abs(ctx.ret) / dv
            v = np.isfinite(ctx.ret) & np.isfinite(dv) & (dv > 0) & np.isfinite(term)
        return _mean(np.where(v, term, 0.0), v, L, 0)
    return f


def f_turnover(L: int) -> Callable[[Ctx], np.ndarray]:
    """mean of close*volume / (mcap*(1+ret)) (split-neutral daily turnover, see signals H15)."""
    def f(ctx: Ctx) -> np.ndarray:
        dv = _dv(ctx)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            den = ctx.mcap * (1.0 + ctx.ret)
            term = dv / den
            v = np.isfinite(term) & np.isfinite(den) & (den > 0)
        return _mean(np.where(v, term, 0.0), v, L, 0)
    return f


def f_dv_ratio(Ls: int, Ll: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        dv = _dv(ctx)
        v = np.isfinite(dv)
        a, b = _mean(np.where(v, dv, 0.0), v, Ls, 0), _mean(np.where(v, dv, 0.0), v, Ll, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > 0, a / b, np.nan)
    return f


def f_log_dv(L: int) -> Callable[[Ctx], np.ndarray]:
    def f(ctx: Ctx) -> np.ndarray:
        dv = _dv(ctx)
        v = np.isfinite(dv)
        m = _mean(np.where(v, dv, 0.0), v, L, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(m > 0, np.log(np.where(m > 0, m, 1.0)), np.nan)
    return f


def f_size(ctx: Ctx) -> np.ndarray:
    m = ctx.mcap
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(m) & (m > 0), np.log(np.where(m > 0, m, 1.0)), np.nan)


def f_issuance(L: int) -> Callable[[Ctx], np.ndarray]:
    """log mcap[t] - log mcap[t-L] - (log P[t-1] - log P[t-1-L]): share growth net of the total return
    (mcap[t] uses data <= t-1). Approximately log share-count change minus the dividend yield."""
    def f(ctx: Ctx) -> np.ndarray:
        lm = f_size(ctx)
        lp = _logp(ctx)
        d_lm = lm - _shift(lm, L)
        d_lp = _shift(lp - _shift(lp, L), 1)
        c = _shift(_rolling_sum(_valid_ret(ctx).astype(float), L), 1)
        return np.where(_enough(c, L) & np.isfinite(d_lm) & np.isfinite(d_lp), d_lm - d_lp, np.nan)
    return f


FEATURES: tuple[tuple[str, Callable[[Ctx], np.ndarray]], ...] = (
    *[(f"mom_{L}_{g}", f_mom(L, g)) for L, g in ((5, 0), (10, 0), (21, 0), (63, 0), (126, 0), (252, 0),
                                                 (42, 21), (105, 21), (231, 21), (126, 126), (21, 21))],
    *[(f"vol_{L}", f_vol(L)) for L in (21, 63, 126, 252)],
    ("vol_ratio_21_252", f_vol_ratio(21, 252)),
    *[(f"beta_{L}", f_ols(L, "beta")) for L in (63, 126, 252)],
    *[(f"alpha_{L}", f_ols(L, "alpha")) for L in (63, 126, 252)],
    *[(f"ivol_{L}", f_ols(L, "ivol")) for L in (21, 63, 252)],
    *[(f"rho_{L}", f_ols(L, "rho")) for L in (63, 252)],
    *[(f"max_{L}", f_ext(L, "max")) for L in (5, 21, 63)],
    *[(f"min_{L}", f_ext(L, "min")) for L in (5, 21, 63)],
    *[(f"skew_{L}", f_skew(L)) for L in (63, 252)],
    *[(f"dhigh_{L}", f_dist_ext(L, "max")) for L in (21, 63, 126, 252)],
    *[(f"dlow_{L}", f_dist_ext(L, "min")) for L in (21, 63, 126, 252)],
    *[(f"magap_{L}", f_ma_gap(L)) for L in (10, 50, 200)],
    *[(f"intra_{L}", f_intraday(L)) for L in (5, 21, 63)],
    *[(f"overn_{L}", f_overnight(L)) for L in (5, 21, 63)],
    *[(f"range_{L}", f_range(L)) for L in (5, 21, 63)],
    *[(f"clv_{L}", f_clv(L)) for L in (5, 21)],
    *[(f"updays_{L}", f_up_days(L)) for L in (21, 63, 252)],
    *[(f"amihud_{L}", f_amihud(L)) for L in (21, 252)],
    *[(f"turn_{L}", f_turnover(L)) for L in (21, 252)],
    *[(f"dvratio_{a}_{b}", f_dv_ratio(a, b)) for a, b in ((5, 63), (21, 252), (63, 252))],
    ("logdv_63", f_log_dv(63)),
    ("size", f_size),
    *[(f"iss_{L}", f_issuance(L)) for L in (63, 252)],
)
FEATURE_NAMES: tuple[str, ...] = tuple(n for n, _ in FEATURES)


def compute_all(ctx: Ctx, names: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """``{name: (T, U) float}``; non-finite -> NaN."""
    want = set(FEATURE_NAMES if names is None else names)
    out = {}
    for n, fn in FEATURES:
        if n in want:
            a = np.asarray(fn(ctx), dtype=float)
            out[n] = np.where(np.isfinite(a), a, np.nan)
    return out


def module_source() -> str:
    return inspect.getsource(sys.modules[__name__])
