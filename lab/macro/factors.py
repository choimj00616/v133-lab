"""Pre-registered factor building blocks of the rebuilt lab (docs/REBUILD_PLAN_20261205.md).

Every function returns a (T, N) array whose row t uses rows <= t of its inputs only (tested by perturbing later
rows). ``ret`` is the daily return of a long position (NaN = no bar). Decision weights are raw (unit) sleeves:
cross-sectional sleeves hold +1/k in each long and -1/k in each short; time-series sleeves hold sign / n_active.
"""
from __future__ import annotations

import warnings

import numpy as np


def cum_return(ret: np.ndarray, window: int, skip: int = 0, min_obs: int | None = None) -> np.ndarray:
    """Sum of log(1 + ret) over rows ``t-skip-window+1 .. t-skip``; NaN unless >= min_obs finite rows
    (default: 80% of the window)."""
    ret = np.asarray(ret, dtype=float)
    T, N = ret.shape
    need = int(np.ceil(0.8 * window)) if min_obs is None else int(min_obs)
    lg = np.where(np.isfinite(ret), np.log1p(np.maximum(ret, -0.999999)), 0.0)
    ok = np.isfinite(ret).astype(float)
    cs = np.vstack([np.zeros((1, N)), np.cumsum(lg, axis=0)])
    cn = np.vstack([np.zeros((1, N)), np.cumsum(ok, axis=0)])
    out = np.full((T, N), np.nan)
    for t in range(T):
        hi = t - skip + 1
        lo = hi - window
        if lo < 0 or hi <= 0:
            continue
        n = cn[hi] - cn[lo]
        out[t] = np.where(n >= need, cs[hi] - cs[lo], np.nan)
    return out


def rolling_moment(ret: np.ndarray, window: int, kind: str, min_obs: int | None = None) -> np.ndarray:
    """Trailing ``'vol'`` (std) or ``'skew'`` of daily returns over rows ``t-window+1 .. t``."""
    ret = np.asarray(ret, dtype=float)
    T, N = ret.shape
    need = int(np.ceil(0.8 * window)) if min_obs is None else int(min_obs)
    out = np.full((T, N), np.nan)
    for t in range(window - 1, T):
        a = ret[t - window + 1: t + 1]
        n = np.isfinite(a).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(a, axis=0)
            sd = np.nanstd(a, axis=0, ddof=1)
            if kind == "vol":
                v = sd
            elif kind == "skew":
                v = np.nanmean((a - mu) ** 3, axis=0) / np.where(sd > 0, sd, np.nan) ** 3
            else:
                raise ValueError(kind)
        out[t] = np.where(n >= need, v, np.nan)
    return out


def xs_sleeve(score: np.ndarray, eligible: np.ndarray, k: int | None = None, frac: float | None = None) -> np.ndarray:
    """Long the ``k`` highest scores (+1/k each), short the ``k`` lowest (-1/k each) among eligible assets with a
    finite score. ``frac``: k = floor(frac * n) per row instead. Rows with fewer than 2k names: all zero.
    Ties are broken by column index (stable)."""
    score = np.asarray(score, dtype=float)
    T, N = score.shape
    out = np.zeros((T, N))
    for t in range(T):
        idx = np.flatnonzero(np.isfinite(score[t]) & eligible[t])
        kk = k if k is not None else int(np.floor(frac * idx.size))
        if kk < 1 or idx.size < 2 * kk:
            continue
        order = idx[np.argsort(score[t, idx], kind="stable")]
        out[t, order[-kk:]] = 1.0 / kk
        out[t, order[:kk]] = -1.0 / kk
    return out


def ts_sleeve(score: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """sign(score) / n_active per row (assets with a finite, non-zero score among eligible)."""
    score = np.asarray(score, dtype=float)
    s = np.where(np.isfinite(score) & eligible, np.sign(score), 0.0)
    n = np.abs(s).sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.where(n > 0, n, 1.0), 0.0)


def eligible_from(ret: np.ndarray, min_history: int) -> np.ndarray:
    """(T, N) bool: the asset has a bar on row t and at least ``min_history`` bars on rows <= t."""
    f = np.isfinite(np.asarray(ret, dtype=float))
    return f & (np.cumsum(f, axis=0) >= min_history)
