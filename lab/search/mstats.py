"""Vectorised statistics and the multiple-testing correction for track B.

Correction (pre-declared in ``SEARCH_B.md``): a studentised max-t stationary bootstrap (White's reality check /
Romano-Wolf first step). One fixed resampling matrix ``W`` (``BOOT_N`` stationary-bootstrap resamples of the
evaluation days, mean block ``BOOT_BLOCK``, seed ``BOOT_SEED``) is applied to *every* candidate ever evaluated on the
same market and window, so the per-resample maxima of different batches and runs combine by ``max``. For resample
``b`` and candidate ``c``: ``t*_bc = (mean_b(x_c) - mean(x_c)) / se_c`` with ``se_c`` the Newey-West standard error
of the full-sample mean. The family-wise 5% critical value is the 95% quantile over ``b`` of ``max_c t*_bc``; it
accounts for the correlation between candidates (Bonferroni over K would not).
"""
from __future__ import annotations

import numpy as np

NW_LAGS = 5
BOOT_N = 1000
BOOT_BLOCK = 21
BOOT_SEED = 20261128
PERIODS = 252


def stationary_counts(T: int, n: int = BOOT_N, block: int = BOOT_BLOCK, seed: int = BOOT_SEED) -> np.ndarray:
    """(n, T) float32: how often each day appears in each stationary-bootstrap resample of length T."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, T), dtype=np.float32)
    p = 1.0 / block
    for b in range(n):
        jump = rng.random(T) < p
        jump[0] = True
        starts = rng.integers(0, T, size=T)
        idx = np.empty(T, dtype=np.int64)
        cur = 0
        for i in range(T):
            cur = starts[i] if jump[i] else (cur + 1) % T
            idx[i] = cur
        out[b] = np.bincount(idx, minlength=T)
    return out


def nw_se(x: np.ndarray, lags: int = NW_LAGS) -> np.ndarray:
    """Newey-West standard error of the mean per row of ``x`` (C, T) (same estimator as ``lab.stats.t_stat``)."""
    n = x.shape[1]
    xc = x - x.mean(axis=1, keepdims=True)
    lrv = (xc * xc).sum(axis=1) / (n - 1)
    for k in range(1, min(lags, n - 1) + 1):
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * (xc[:, k:] * xc[:, :-k]).sum(axis=1) / (n - 1)
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.where(lrv > 0, lrv, np.nan) / n)


def sharpe(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, x.mean(axis=1) / sd * np.sqrt(PERIODS), np.nan)


def year_starts(dates: np.ndarray) -> np.ndarray:
    y = np.asarray(dates).astype("datetime64[Y]")
    return np.flatnonzero(np.r_[True, y[1:] != y[:-1]])


def positive_year_share(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        lg = np.log1p(np.maximum(x, -0.999999))
    per = np.add.reduceat(lg, starts, axis=1)
    return (per > 0).mean(axis=1)


def summarize(net: np.ndarray, net2: np.ndarray, turnover: np.ndarray, starts: np.ndarray) -> dict[str, np.ndarray]:
    se = nw_se(net)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = net.mean(axis=1) / se
    return {"t": t, "se": se, "sr": sharpe(net), "sr_x2": sharpe(net2), "pos_years": positive_year_share(net, starts),
            "ann_ret": net.mean(axis=1) * PERIODS, "turnover": turnover.mean(axis=1)}


def boot_max(net: np.ndarray, se: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(BOOT_N,) max over candidates of the centred, studentised bootstrap t (candidates with NaN se skipped)."""
    ok = np.isfinite(se) & (se > 0)
    if not ok.any():
        return np.full(W.shape[0], -np.inf)
    x = net[ok]
    T = x.shape[1]
    mb = (W.astype(np.float64) @ x.T) / T                       # (n, C)
    ts = (mb - x.mean(axis=1)[None, :]) / se[ok][None, :]
    return ts.max(axis=1)


def critical_value(maxes: np.ndarray, alpha: float = 0.05) -> float:
    """Family-wise critical t from the per-resample maxima (``max`` already taken over every candidate)."""
    return float(np.quantile(maxes, 1.0 - alpha))
