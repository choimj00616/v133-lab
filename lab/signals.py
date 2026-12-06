"""Fixed hypothesis-signal library H01..H20 (``lab/HYPOTHESES_US_V0.md``; SPEC sections 0.1 and 5).

Every ``SignalSpec.fn(panel, mkt_ret)`` returns the *raw definition value* (T, N) float, NaN where undefined;
``compute`` applies the sign (higher = long). Row ``t`` of the output uses panel rows ``<= t`` and ``mkt_ret`` rows
``<= t`` only; ``panel.dates`` is used only by H19 and only at row ``t`` itself. Each spec function's docstring states
the earliest and latest row it touches relative to ``t``.

Row arithmetic (one convention for every window)
------------------------------------------------
"``r`` over ``t-a .. t-b``" means the returns earned from the close of row ``t-a`` to the close of row ``t-b``,
i.e. ``ret`` rows ``t-a+1 .. t-b`` (``L = a-b`` rows). Example: H01 ``t-252 .. t-21`` = rows ``t-251 .. t-21``
(231 rows); H07 ``t-5 .. t`` = rows ``t-4 .. t`` (5 rows); "over ``t-252 .. t``" = rows ``t-251 .. t`` (252 rows).
Per-day quantities that are not returns (dollar volume, turnover, ``abs(r)/dvol``) use the same rows, so every
"252-day" window is rows ``t-251 .. t`` and every "21-day" window is rows ``t-20 .. t``. H04's price-index levels at
rows ``t-252 .. t`` span exactly the returns ``t-251 .. t``.

Missing data (NaN rule)
-----------------------
* The window must lie inside the panel (its first row ``>= 0``); otherwise NaN ("insufficient history").
* A window of ``L`` rows may have at most ``floor(0.05 * L)`` invalid rows (231 -> 11, 252 -> 12, 126 -> 6,
  105 -> 5, 21 -> 1, 5 -> 0); otherwise NaN. Rows before a name's first bar count as invalid like any other.
* A row is *invalid* for a term when any input of that term is non-finite (or out of domain: ``ret <= -1`` for a
  log return, dollar volume ``<= 0`` as a divisor). Invalid rows are treated as a 0 return when compounding and are
  excluded from means, standard deviations, maxima, skewness and regressions. For the regression family a row is
  valid only if both ``ret`` and ``mkt_ret`` are finite, so ``mkt_ret`` NaN rows (before the hedge existed) count as
  missing and make the dependent signals NaN there.
* ``compute`` maps every non-finite output (``+-inf``) to NaN.

Implementation notes (causality of the arithmetic itself)
---------------------------------------------------------
Window sums use ``_rolling_sum``: blocks of ``L`` rows anchored at row 0, in-block prefix sums plus the suffix sum of
the previous (complete) block. The value at row ``t`` reads only rows ``t-L+1 .. t``; an extreme or non-finite
value affects only windows containing it (a global cumsum would poison every later row), and the result is
bitwise identical when rows ``> t`` change or are cut off. Heavy signals are computed in column chunks
(``COL_CHUNK``). There is no caching keyed on the panel, no ``np.roll``, no full-sample statistic and no backfill.
"""
from __future__ import annotations

import hashlib
import inspect
import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from lab.panel import Panel

MISSING_FRAC = 0.05
COL_CHUNK = 256
REG_WINDOW = 252                      # rolling OLS window (rows t-251 .. t)
SPLIT_LOG_THRESHOLD = 0.04            # H18: |log| jump treated as split-like (see _h18)
SPLIT_MATCH_TOL = 0.03                # H18: max |log(share jump / price-gap factor)| for an exact split match
SEASON_YEARS = 5                      # H19
SEASON_OFFSET_DAYS = 15               # H19: target month = month of dates[t] + 15 calendar days (middle of a 21-row hold)

REBALANCE = {"slow": 21, "fast": 5}


@dataclass(frozen=True)
class SignalSpec:
    """One frozen hypothesis. ``fn(panel, mkt_ret)`` -> raw definition value (T, N), NaN where undefined."""

    id: str
    name: str
    sign: int
    speed: str
    fn: Callable[[Panel, np.ndarray], np.ndarray]

    def __post_init__(self) -> None:
        if self.sign not in (1, -1):
            raise ValueError(f"{self.id}: sign must be +1 or -1")
        if self.speed not in REBALANCE:
            raise ValueError(f"{self.id}: speed must be one of {sorted(REBALANCE)}")


# ----------------------------------------------------------------------------------------------------------------
# window primitives (pure, causal)
# ----------------------------------------------------------------------------------------------------------------

def _max_missing(L: int) -> int:
    """Invalid rows allowed in an ``L``-row window: ``floor(0.05 * L)``."""
    return int(np.floor(MISSING_FRAC * L + 1e-9))


def _rolling_sum(a: np.ndarray, L: int) -> np.ndarray:
    """Sum over rows ``t-L+1 .. t`` for each ``t >= L-1`` (NaN for ``t < L-1``). ``a`` (T, M) should be finite.

    Block decomposition anchored at row 0: with blocks ``[kL, (k+1)L)``, the window ending at ``t`` is the in-block
    prefix ``t - t%L .. t`` plus (when ``t%L != L-1``) the suffix ``t-L+1 .. end of the previous block``. Both pieces
    read only rows inside the window.
    """
    T = a.shape[0]
    if a.ndim == 2 and a.shape[1] > COL_CHUNK:
        out = np.empty(a.shape)
        for j0 in range(0, a.shape[1], COL_CHUNK):
            out[:, j0:j0 + COL_CHUNK] = _rolling_sum(a[:, j0:j0 + COL_CHUNK], L)
        return out
    out = np.full(a.shape, np.nan)
    if T < L:
        return out
    nb = -(-T // L)
    pad = np.zeros((nb * L,) + a.shape[1:])
    pad[:T] = a
    blk = pad.reshape((nb, L) + a.shape[1:])
    pre = np.cumsum(blk, axis=1).reshape(pad.shape)[:T]                    # row kL .. t within each block
    suf = np.cumsum(blk[:, ::-1], axis=1)[:, ::-1].reshape(pad.shape)[:T]  # row s .. end of s's block
    t = np.arange(L - 1, T)
    out[t] = pre[t]
    part = (t % L) != (L - 1)
    tp = t[part]
    out[tp] += suf[tp - L + 1]
    return out


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """Row ``t`` of the result is row ``t-k`` of ``a`` (``k >= 0``; first ``k`` rows NaN). Never wraps."""
    if k < 0:
        raise ValueError("negative shift would read the future")
    if k == 0:
        return a
    out = np.full(a.shape, np.nan)
    out[k:] = a[:-k]
    return out


def _window(term: np.ndarray, valid: np.ndarray, L: int, lag: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``(sum of valid terms, number of valid rows)`` over rows ``t-lag-L+1 .. t-lag``; NaN where the window starts
    before row 0. Invalid rows contribute 0."""
    t0 = np.where(valid, term, 0.0)
    s = _shift(_rolling_sum(t0, L), lag)
    c = _shift(_rolling_sum(valid.astype(float), L), lag)
    return s, c


def _enough(count: np.ndarray, L: int) -> np.ndarray:
    """True where a window of ``L`` rows has at most ``floor(0.05 L)`` invalid rows (NaN count -> False)."""
    with np.errstate(invalid="ignore"):
        return count >= (L - _max_missing(L))


def _chunked(N: int, T: int, func: Callable[[slice], np.ndarray]) -> np.ndarray:
    """Evaluate ``func(column slice) -> (T, k)`` over column chunks and stitch."""
    out = np.empty((T, N))
    for j0 in range(0, N, COL_CHUNK):
        sl = slice(j0, min(N, j0 + COL_CHUNK))
        out[:, sl] = func(sl)
    return out


def _cumret(ret: np.ndarray, L: int, lag: int) -> np.ndarray:
    """Compounded return ``prod(1 + r) - 1`` over rows ``t-lag-L+1 .. t-lag``; invalid rows (non-finite or
    ``<= -1``) are 0 returns; NaN unless at most ``floor(0.05 L)`` are invalid."""
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.isfinite(ret) & (ret > -1.0)
        lt = np.log1p(np.where(v, ret, 0.0))
    s, c = _window(lt, v, L, lag)
    with np.errstate(invalid="ignore", over="ignore"):
        return np.where(_enough(c, L), np.expm1(s), np.nan)


def _std(x: np.ndarray, L: int, lag: int = 0) -> np.ndarray:
    """Sample std (ddof=1) of the valid (finite) ``x`` over rows ``t-lag-L+1 .. t-lag``; NaN rule as above."""
    v = np.isfinite(x)
    s1, c = _window(x, v, L, lag)
    s2, _ = _window(np.where(v, x, 0.0) ** 2, v, L, lag)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / c) / (c - 1.0)
        sd = np.sqrt(np.maximum(var, 0.0))
    return np.where(_enough(c, L) & (c >= 2), sd, np.nan)


def _mean(term: np.ndarray, valid: np.ndarray, L: int, lag: int = 0) -> np.ndarray:
    """Mean of valid terms over rows ``t-lag-L+1 .. t-lag``; NaN rule as above."""
    s, c = _window(term, valid, L, lag)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(_enough(c, L) & (c >= 1), s / c, np.nan)


def _ffill(a: np.ndarray) -> np.ndarray:
    """Forward fill along rows (causal: row ``t`` takes the last finite value at a row ``<= t``)."""
    T = a.shape[0]
    idx = np.where(np.isfinite(a), np.arange(T)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(a, idx, axis=0)


def _dollar_volume(panel: Panel) -> np.ndarray:
    """As-traded dollar volume ``close * volume`` (row-local)."""
    with np.errstate(invalid="ignore", over="ignore"):
        return panel.close * panel.volume


# ----------------------------------------------------------------------------------------------------------------
# rolling OLS of ret on mkt_ret (regression family)
# ----------------------------------------------------------------------------------------------------------------

def _pair_sums(y: np.ndarray, x: np.ndarray, L: int, lag: int) -> dict[str, np.ndarray]:
    """Pair-masked sums over rows ``t-lag-L+1 .. t-lag``: n, Sx, Sy, Sxx, Sxy, Syy (valid = both finite)."""
    v = np.isfinite(y) & np.isfinite(x)[:, None]
    x0 = np.where(v, x[:, None], 0.0)
    y0 = np.where(v, y, 0.0)
    out = {"n": _shift(_rolling_sum(v.astype(float), L), lag)}
    for k, term in (("Sx", x0), ("Sy", y0), ("Sxx", x0 * x0), ("Sxy", x0 * y0), ("Syy", y0 * y0)):
        out[k] = _shift(_rolling_sum(term, L), lag)
    return out


def _ols_coefs(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rolling OLS ``y = a + b x`` with intercept; coefficients at row ``t`` from rows ``t-251 .. t``.

    Returns ``(a, b, ok)``; ``ok`` = at most 12 invalid rows, >= 3 valid rows, positive x variance."""
    W = REG_WINDOW
    s = _pair_sums(y, x, W, 0)
    n = s["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        den = n * s["Sxx"] - s["Sx"] ** 2
        b = (n * s["Sxy"] - s["Sx"] * s["Sy"]) / den
        a = (s["Sy"] - b * s["Sx"]) / n
        ok = _enough(n, W) & (n >= 3) & (den > 1e-12 * n * s["Sxx"]) & (s["Sxx"] > 0)
    return a, b, ok


def _resid_window(y: np.ndarray, x: np.ndarray, L: int, lag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                            np.ndarray]:
    """Residuals ``e_s = y_s - a_t - b_t x_s`` (coefficients of row ``t``) over rows ``s = t-lag-L+1 .. t-lag``.

    Returns ``(sum e, sum e^2, n valid, ok)`` with ``ok`` = regression ok and the sub-window NaN rule met."""
    a, b, ok_reg = _ols_coefs(y, x)
    s = _pair_sums(y, x, L, lag)
    n = s["n"]
    with np.errstate(invalid="ignore", over="ignore"):
        se = s["Sy"] - a * n - b * s["Sx"]
        see = (s["Syy"] - 2 * a * s["Sy"] - 2 * b * s["Sxy"] + a * a * n + 2 * a * b * s["Sx"]
               + b * b * s["Sxx"])
    return se, see, n, ok_reg & _enough(n, L)


def _resid_std(se: np.ndarray, see: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Sample std (ddof=1) of residuals from their sum and sum of squares."""
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (see - se * se / n) / (n - 1.0)
        return np.where(n >= 2, np.sqrt(np.maximum(var, 0.0)), np.nan)


# ----------------------------------------------------------------------------------------------------------------
# the 20 definitions (one named function each; the fingerprint hashes their source and this module's)
# ----------------------------------------------------------------------------------------------------------------

def _h01_mom_12_1(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H01: compounded ``ret`` over rows ``t-251 .. t-21`` (close of ``t-252`` -> close of ``t-21``; 231 rows,
    <= 11 missing). Touches ``ret`` rows ``t-251 .. t-21``."""
    return _cumret(panel.ret, 231, 21)


def _h02_mom_6_1(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H02: compounded ``ret`` over rows ``t-125 .. t-21`` (close ``t-126`` -> close ``t-21``; 105 rows, <= 5
    missing). Touches ``ret`` rows ``t-125 .. t-21``."""
    return _cumret(panel.ret, 105, 21)


def _h03_mom_12_7(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H03: compounded ``ret`` over rows ``t-251 .. t-126`` (close ``t-252`` -> close ``t-126``; 126 rows, <= 6
    missing). Touches ``ret`` rows ``t-251 .. t-126``."""
    return _cumret(panel.ret, 126, 126)


def _h04_high_52w(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H04: ``P[t] / max(P[t-252 .. t])`` with ``P`` the total-return index ``prod(1 + ret)`` (invalid ``ret`` -> 0
    return), computed in logs as ``exp(LP[t] - max LP[t-252..t])``. The ratio depends on ``ret`` rows
    ``t-251 .. t`` only (<= 12 missing); ``LP`` is a running sum from row 0, so earlier rows enter only through
    floating-point rounding, never rows ``> t``. Touches ``ret`` rows ``0 .. t`` (mathematically ``t-251 .. t``)."""
    ret = panel.ret
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.isfinite(ret) & (ret > -1.0)
        lp = np.cumsum(np.log1p(np.where(v, ret, 0.0)), axis=0)
    mx = pd.DataFrame(lp).rolling(253, min_periods=253).max().to_numpy()   # levels rows t-252 .. t
    c = _rolling_sum(v.astype(float), 252)                                  # ret rows t-251 .. t
    with np.errstate(invalid="ignore", over="ignore"):
        return np.where(_enough(c, 252) & np.isfinite(mx), np.exp(lp - mx), np.nan)


def _h05_resid_mom_12_1(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H05: ``sum(e) / std(e)`` (ddof=1) over residual rows ``s = t-251 .. t-21`` (231 rows, <= 11 missing), with
    ``e_s = ret_s - a_t - b_t mkt_s`` and ``(a_t, b_t)`` the OLS of ``ret`` on ``mkt_ret`` over rows ``t-251 .. t``
    (<= 12 missing). Touches ``ret``/``mkt_ret`` rows ``t-251 .. t``."""
    x = np.asarray(mkt_ret, dtype=float)

    def f(sl: slice) -> np.ndarray:
        se, see, n, ok = _resid_window(panel.ret[:, sl], x, 231, 21)
        sd = _resid_std(se, see, n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(ok & (sd > 0), se / sd, np.nan)
    return _chunked(panel.N, panel.T, f)


def _h06_mom_12_1_voladj(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H06: H01 / std(``ret`` rows ``t-251 .. t``, ddof=1, <= 12 missing). Touches ``ret`` rows ``t-251 .. t``."""
    m = _cumret(panel.ret, 231, 21)
    sd = _std(panel.ret, 252, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, m / sd, np.nan)


def _h07_rev_5(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H07: compounded ``ret`` over rows ``t-4 .. t`` (close ``t-5`` -> close ``t``; 5 rows, 0 missing).
    Touches ``ret`` rows ``t-4 .. t``."""
    return _cumret(panel.ret, 5, 0)


def _h08_rev_21(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H08: compounded ``ret`` over rows ``t-20 .. t`` (close ``t-21`` -> close ``t``; 21 rows, <= 1 missing).
    Touches ``ret`` rows ``t-20 .. t``."""
    return _cumret(panel.ret, 21, 0)


def _h09_resid_rev_21(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H09: ``sum(e)`` over residual rows ``s = t-20 .. t`` (21 rows, <= 1 missing), coefficients of row ``t``
    (OLS over rows ``t-251 .. t``). Touches ``ret``/``mkt_ret`` rows ``t-251 .. t``."""
    x = np.asarray(mkt_ret, dtype=float)

    def f(sl: slice) -> np.ndarray:
        se, _, _, ok = _resid_window(panel.ret[:, sl], x, 21, 0)
        return np.where(ok, se, np.nan)
    return _chunked(panel.N, panel.T, f)


def _h10_low_vol_252(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H10: std (ddof=1) of ``ret`` rows ``t-251 .. t`` (<= 12 missing; equals ``np.nanstd(..., ddof=1)``).
    Touches ``ret`` rows ``t-251 .. t``."""
    return _std(panel.ret, 252, 0)


def _h11_low_ivol_21(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H11: std (ddof=1) of residuals over rows ``s = t-20 .. t`` (<= 1 missing), coefficients of row ``t``.
    Touches ``ret``/``mkt_ret`` rows ``t-251 .. t``."""
    x = np.asarray(mkt_ret, dtype=float)

    def f(sl: slice) -> np.ndarray:
        se, see, n, ok = _resid_window(panel.ret[:, sl], x, 21, 0)
        return np.where(ok, _resid_std(se, see, n), np.nan)
    return _chunked(panel.N, panel.T, f)


def _h12_low_beta_252(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H12: OLS slope of ``ret`` on ``mkt_ret`` (with intercept) over rows ``t-251 .. t`` (<= 12 missing pairs).
    Touches ``ret``/``mkt_ret`` rows ``t-251 .. t``."""
    x = np.asarray(mkt_ret, dtype=float)

    def f(sl: slice) -> np.ndarray:
        _, b, ok = _ols_coefs(panel.ret[:, sl], x)
        return np.where(ok, b, np.nan)
    return _chunked(panel.N, panel.T, f)


def _h13_low_max_21(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H13: max of valid ``ret`` over rows ``t-20 .. t`` (<= 1 missing). Touches ``ret`` rows ``t-20 .. t``."""
    v = np.isfinite(panel.ret)
    mx = pd.DataFrame(np.where(v, panel.ret, np.nan)).rolling(21, min_periods=1).max().to_numpy()
    c = _rolling_sum(v.astype(float), 21)
    return np.where(_enough(c, 21), mx, np.nan)


def _h14_illiq_amihud_252(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H14: mean of ``abs(ret[s]) / (close[s] * volume[s])`` over rows ``s = t-251 .. t``; a row is valid when
    ``ret`` is finite and the as-traded dollar volume is finite and ``> 0`` (<= 12 invalid). Units: return per
    dollar traded. Touches ``ret``/``close``/``volume`` rows ``t-251 .. t``."""
    dv = _dollar_volume(panel)
    with np.errstate(invalid="ignore", divide="ignore"):
        term = np.abs(panel.ret) / dv
        v = np.isfinite(panel.ret) & np.isfinite(dv) & (dv > 0) & np.isfinite(term)
    return _mean(term, v, 252, 0)


def _h15_low_turnover_252(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H15: mean over rows ``s = t-251 .. t`` of the daily turnover
    ``tau[s] = close[s] * volume[s] / (mcap[s] * (1 + ret[s]))`` (<= 12 invalid rows).

    Why this equals ``volume / shares`` and is split-neutral: ``mcap[s] = close[s-1] * sh(s-1)`` (shares known by
    ``s-1``, on the share basis of day ``s-1``) and ``1 + ret[s] = (close[s] * S + D) / close[s-1]`` (``S`` = split
    ratio, ``D`` = dividend on ex-date ``s``), so the denominator is ``close[s] * (S * sh(s-1)) * (1 + D/(S
    close[s]))``. ``S * sh(s-1)`` is the share count on day ``s``'s basis -- the same basis as the as-traded
    ``volume[s]`` -- so a 4-for-1 split (volume x4, close /4, ``S = 4``) leaves ``tau`` unchanged. The only
    distortion is the factor ``1 / (1 + dividend yield)`` on ex-dividend rows (~0.5% on ~4 rows a year).
    Causality: every input is from row ``s <= t`` (``mcap[s]`` itself uses data ``<= s-1``); ``mcap[s+1]``, which
    would carry day ``s``'s basis directly, is deliberately not used because at ``s = t`` it is row ``t+1``.
    Shares are company-level for multi-class sids (importer), so a class's turnover is understated.
    Touches ``close``/``volume``/``mcap``/``ret`` rows ``t-251 .. t``."""
    dv = _dollar_volume(panel)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        den = panel.mcap * (1.0 + panel.ret)
        term = dv / den
        v = np.isfinite(term) & np.isfinite(den) & (den > 0) & np.isfinite(dv)
    return _mean(term, v, 252, 0)


def _h16_vol_shock_21(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H16: mean dollar volume over rows ``t-20 .. t`` / mean dollar volume over rows ``t-251 .. t`` (as-traded
    ``close * volume``; a row is valid when finite, zero volume counts as 0; <= 1 and <= 12 invalid rows).
    Touches ``close``/``volume`` rows ``t-251 .. t``."""
    dv = _dollar_volume(panel)
    v = np.isfinite(dv)
    num = _mean(dv, v, 21, 0)
    den = _mean(dv, v, 252, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _h17_small_size(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H17: ``log(mcap[t])`` (point-in-time: ``mcap[t]`` is built from data ``<= t-1``); NaN if not finite/positive.
    Touches ``mcap`` row ``t`` only (i.e. close and shares of day ``t-1``)."""
    m = panel.mcap
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(m) & (m > 0), np.log(np.where(m > 0, m, 1.0)), np.nan)


def _h18_net_issuance_252(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H18: split-adjusted ``log(shares known at t) - log(shares known at t-252)``.

    ``sp[q] = mcap[q] / close[q-1]`` is the share count known by day ``q-1``, on day ``q-1``'s split basis.
    ``spf`` = ``sp`` forward-filled (causal). Per row ``q`` the basis step ``g[q] = spf[q] / spf[q-1]`` mixes real
    share changes with split adjustments of the bar of row ``q-1``. The split part is identified from the
    price-gap factor of that bar, ``f = (1 + ret[q-1]) * close_ffill[q-2] / close[q-1]`` (= ``S + D/close``):

    * ``|log f| <= 0.04`` or ``|log g| <= 0.04``: no split (``S_est = 1``) -- ordinary days, dividends (``g = 1``)
      and real issuance (``f ~ 1``) all land here;
    * both ``> 0.04`` and ``|log g - log f| <= 0.03``: a split, ``S_est = g`` (exact cancellation, also when a
      dividend falls on the split day);
    * both ``> 0.04`` but mismatched (a split on the same row as a new share observation): ``S_est = f``.

    ``H18[t] = sum_{q = t-251 .. t} (log g[q] - log S_est[q])``, which telescopes to ``log sp[t] - log sp[t-252] -
    sum log S_est``. A pure split gives 0 (up to the rounding of ``mcap/close``), a real 10% share increase
    ``log 1.1``, cash dividends with constant shares 0. Requires finite ``sp[t]`` and ``sp[t-252]`` (bars on rows
    ``t-1`` and ``t-253`` and known shares) and <= 12 invalid ``ret`` rows among ``t-252 .. t-1``.
    Limitation: a split whose share jump is not visible in ``mcap`` (missing split event) is missed in both ``f``
    and ``g`` consistently; a split coinciding with a new filing is attributed via the price gap ``f``.
    Touches ``mcap`` rows ``t-252 .. t``, ``close`` rows ``t-253 .. t-1`` (forward fill may reach earlier only
    inside the window's no-bar rows), ``ret`` rows ``t-252 .. t-1``."""
    T, N = panel.T, panel.N
    close, ret, mcap = panel.close, panel.ret, panel.mcap
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        sp = np.full((T, N), np.nan)
        if T > 1:
            sp[1:] = mcap[1:] / close[:-1]
        sp = np.where(np.isfinite(sp) & (sp > 0), sp, np.nan)
        lspf = np.log(_ffill(sp))
        cff = _ffill(np.where(np.isfinite(close) & (close > 0), close, np.nan))
        # price-gap factor of the bar of row p (needs close_ffill[p-1]); stored at q = p + 1
        logf_p = np.zeros((T, N))
        if T > 1:
            fp = (1.0 + ret[1:]) * cff[:-1] / close[1:]
            logf_p[1:] = np.where(np.isfinite(fp) & (fp > 0), np.log(np.where(fp > 0, fp, 1.0)), 0.0)
        logf = np.zeros((T, N))
        logg = np.full((T, N), np.nan)
        if T > 1:
            logf[1:] = logf_p[:-1]
            logg[1:] = lspf[1:] - lspf[:-1]
        big = (np.abs(logf) > SPLIT_LOG_THRESHOLD) & (np.abs(logg) > SPLIT_LOG_THRESHOLD)
        match = np.abs(logg - logf) <= SPLIT_MATCH_TOL
        logS = np.where(big, np.where(match, logg, logf), 0.0)
        d = logg - logS
        dv = np.isfinite(d)
    s, c = _window(d, dv, 252, 0)                                   # q = t-251 .. t
    rv = np.zeros((T, N), dtype=bool)
    if T > 1:
        rv[1:] = np.isfinite(ret[:-1])                              # ret row q-1 = t-252 .. t-1
    _, rc = _window(np.zeros((T, N)), rv, 252, 0)
    ends = np.isfinite(sp) & np.isfinite(_shift(sp, 252))
    return np.where(ends & (c >= 252) & _enough(rc, 252), s, np.nan)


def _h19_seasonal_same_month(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H19: mean simple return of calendar month ``M`` in each of the 5 previous years.

    ``M`` = the calendar month of ``dates[t] + SEASON_OFFSET_DAYS (15) calendar days`` — roughly the middle of the
    21-row holding period that follows a decision at ``t`` (a pure function of ``dates[t]``; ``dates[t+1]`` is never
    read), ``Y0`` its year. The months used are ``(Y0-k, M)``, ``k = 1..5``; each ends at least 10 months before
    ``dates[t]``, so it is complete before ``t``. Month return = ``prod(1 + ret) - 1`` over the panel rows dated in
    that month (the first row's ``ret`` is the return from the previous month's last close); a month counts only if
    the panel has a row before it (its start is covered) and at most ``floor(0.05 * rows)`` of its rows have an
    invalid ``ret`` (treated as 0). All 5 months are required. Touches ``ret`` rows dated in months
    ``Y0-5/M .. Y0-1/M`` (earliest ~ t-1281, latest ~ t-230 on a 252-day year) and ``dates[0 .. t]``."""
    dates = panel.dates
    T, N = panel.T, panel.N
    out = np.full((T, N), np.nan)
    if T == 0:
        return out
    mid = dates.astype("datetime64[M]").astype(np.int64)            # month id of each row (non-decreasing)
    starts = np.flatnonzero(np.r_[True, mid[1:] != mid[:-1]])
    ends = np.r_[starts[1:], T]
    ret = panel.ret
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.isfinite(ret) & (ret > -1.0)
        lt = np.log1p(np.where(v, ret, 0.0))
    mvals = np.full((starts.size, N), np.nan)
    for k, (s0, e0) in enumerate(zip(starts, ends)):
        if s0 == 0:
            continue                                                 # month start not covered by the panel
        L = int(e0 - s0)
        cnt = v[s0:e0].sum(axis=0)
        with np.errstate(over="ignore"):
            r = np.expm1(lt[s0:e0].sum(axis=0))
        mvals[k] = np.where(cnt >= L - _max_missing(L), r, np.nan)
    month_ids = mid[starts]
    target = (dates + np.timedelta64(SEASON_OFFSET_DAYS, "D")).astype("datetime64[M]").astype(np.int64)   # f(dates[t]) only
    for tm in np.unique(target):
        rows = np.flatnonzero(target == tm)
        want = tm - 12 * np.arange(1, SEASON_YEARS + 1)
        pos = np.searchsorted(month_ids, want)
        okp = (pos < month_ids.size) & (month_ids[np.minimum(pos, month_ids.size - 1)] == want)
        if not okp.all():
            continue
        vals = mvals[pos]                                             # (5, N)
        val = np.where(np.isfinite(vals).all(axis=0), vals.mean(axis=0), np.nan)
        out[rows] = val
    return out


def _h20_skew_low_252(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """H20: sample skewness of valid ``ret`` over rows ``t-251 .. t`` (<= 12 missing), bias-uncorrected
    ``g1 = m3 / m2**1.5`` with ``m_k = mean((r - mean r)**k)`` (population moments, ddof=0), from power sums.
    Touches ``ret`` rows ``t-251 .. t``."""
    x = panel.ret
    v = np.isfinite(x)
    x0 = np.where(v, x, 0.0)
    L = 252
    s1, c = _window(x0, v, L)
    s2, _ = _window(x0 * x0, v, L)
    s3, _ = _window(x0 * x0 * x0, v, L)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = s1 / c
        m2 = s2 / c - mu * mu
        m3 = s3 / c - 3.0 * mu * s2 / c + 2.0 * mu ** 3
        g1 = m3 / np.power(np.maximum(m2, 0.0), 1.5)
    return np.where(_enough(c, L) & (c >= 3) & (m2 > 0), g1, np.nan)


# ----------------------------------------------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------------------------------------------

REGISTRY: dict[str, SignalSpec] = {s.id: s for s in (
    SignalSpec("H01", "mom_12_1", +1, "slow", _h01_mom_12_1),
    SignalSpec("H02", "mom_6_1", +1, "slow", _h02_mom_6_1),
    SignalSpec("H03", "mom_12_7", +1, "slow", _h03_mom_12_7),
    SignalSpec("H04", "high_52w", +1, "slow", _h04_high_52w),
    SignalSpec("H05", "resid_mom_12_1", +1, "slow", _h05_resid_mom_12_1),
    SignalSpec("H06", "mom_12_1_voladj", +1, "slow", _h06_mom_12_1_voladj),
    SignalSpec("H07", "rev_5", -1, "fast", _h07_rev_5),
    SignalSpec("H08", "rev_21", -1, "fast", _h08_rev_21),
    SignalSpec("H09", "resid_rev_21", -1, "fast", _h09_resid_rev_21),
    SignalSpec("H10", "low_vol_252", -1, "slow", _h10_low_vol_252),
    SignalSpec("H11", "low_ivol_21", -1, "fast", _h11_low_ivol_21),
    SignalSpec("H12", "low_beta_252", -1, "slow", _h12_low_beta_252),
    SignalSpec("H13", "low_max_21", -1, "fast", _h13_low_max_21),
    SignalSpec("H14", "illiq_amihud_252", +1, "slow", _h14_illiq_amihud_252),
    SignalSpec("H15", "low_turnover_252", -1, "slow", _h15_low_turnover_252),
    SignalSpec("H16", "vol_shock_21", +1, "fast", _h16_vol_shock_21),
    SignalSpec("H17", "small_size", -1, "slow", _h17_small_size),
    SignalSpec("H18", "net_issuance_252", -1, "slow", _h18_net_issuance_252),
    SignalSpec("H19", "seasonal_same_month", +1, "slow", _h19_seasonal_same_month),
    SignalSpec("H20", "skew_low_252", -1, "slow", _h20_skew_low_252),
)}


def compute(panel: Panel, spec_id: str, mkt_ret: np.ndarray, registry: dict[str, SignalSpec] | None = None
            ) -> np.ndarray:
    """Signal ``spec.sign * spec.fn(panel, mkt_ret)``, (T, N) float, higher = long; NaN where undefined (every
    non-finite value is mapped to NaN). ``mkt_ret`` is (T,) aligned to ``panel.dates`` (``panel.ret`` convention).
    ``registry`` defaults to ``REGISTRY`` (an argument only so tests can use a copy)."""
    reg = REGISTRY if registry is None else registry
    if spec_id not in reg:
        raise KeyError(f"unknown signal {spec_id!r}")
    spec = reg[spec_id]
    x = np.asarray(mkt_ret, dtype=float)
    if x.shape != (panel.T,):
        raise ValueError(f"mkt_ret must have shape ({panel.T},), got {x.shape}")
    raw = np.asarray(spec.fn(panel, x), dtype=float)
    if raw.shape != (panel.T, panel.N):
        raise ValueError(f"{spec_id}: fn returned shape {raw.shape}, expected {(panel.T, panel.N)}")
    out = spec.sign * raw
    out[~np.isfinite(out)] = np.nan
    return out


def _module_source() -> str:
    return inspect.getsource(sys.modules[__name__])


def registry_fingerprint(registry: dict[str, SignalSpec] | None = None) -> str:
    """sha256 over, for every spec in order, ``(id, name, sign, speed, source text of fn)``, followed by the source
    text of this whole module (so a change to a shared helper or constant -- which a thin spec function's own
    source would not show -- also changes the fingerprint; any edit of ``signals.py``, comments included, does)."""
    reg = REGISTRY if registry is None else registry
    h = hashlib.sha256()
    for sid, spec in reg.items():
        try:
            src = inspect.getsource(spec.fn)
        except (OSError, TypeError) as exc:
            raise ValueError(f"{sid}: cannot read the source of fn ({exc}); use a named def") from exc
        for part in (sid, spec.id, spec.name, str(spec.sign), spec.speed, src):
            b = part.encode("utf-8")
            h.update(len(b).to_bytes(8, "big"))
            h.update(b)
    b = _module_source().encode("utf-8")
    h.update(len(b).to_bytes(8, "big"))
    h.update(b)
    return h.hexdigest()
