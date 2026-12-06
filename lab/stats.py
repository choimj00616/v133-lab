"""Performance statistics and multiple-testing thresholds (SPEC section 5). numpy/pandas/stdlib only.

Conventions: ``r`` is a 1-D array of *daily* returns (fractions). Non-finite entries are dropped before every
statistic (they mean "no observation"). Annualisation uses ``PERIODS_PER_YEAR = 252``.
"""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable

import numpy as np
import pandas as pd

PERIODS_PER_YEAR: int = 252
EULER_GAMMA: float = 0.5772156649015329
_N = NormalDist()


def _clean(r) -> np.ndarray:
    x = np.asarray(r, dtype=float).ravel()
    return x[np.isfinite(x)]


def sharpe_ann(r, periods: int = PERIODS_PER_YEAR) -> float:
    """Annualised Sharpe ratio ``mean / std(ddof=1) * sqrt(periods)`` (no risk-free rate). NaN if < 2 obs or
    zero variance."""
    x = _clean(r)
    if x.size < 2:
        return float("nan")
    sd = float(x.std(ddof=1))
    if sd == 0.0:
        return float("nan")
    return float(x.mean()) / sd * math.sqrt(periods)


def newey_west_var(x: np.ndarray, lags: int) -> float:
    """Newey-West (Bartlett kernel) long-run variance of ``x``.

    ``LRV = g0 + 2 * sum_{k=1..L} (1 - k/(L+1)) g_k`` with ``g_k = sum_t (x_t - m)(x_{t-k} - m) / (n - 1)``.
    The ``1/(n-1)`` normalisation makes lag 0 equal the ordinary sample variance (ddof=1).
    """
    n = x.size
    xc = x - x.mean()
    lrv = float(xc @ xc) / (n - 1)
    for k in range(1, min(lags, n - 1) + 1):
        g = float(xc[k:] @ xc[:-k]) / (n - 1)
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * g
    return lrv


def t_stat(r, nw_lags: int = 5) -> float:
    """t-statistic of the mean, ``mean / sqrt(LRV / n)`` with the Newey-West LRV (``nw_lags=0`` -> the classic
    ``mean / (s / sqrt(n))``). NaN if < 2 obs or LRV <= 0."""
    if nw_lags < 0:
        raise ValueError("nw_lags must be >= 0")
    x = _clean(r)
    if x.size < 2:
        return float("nan")
    lrv = newey_west_var(x, int(nw_lags))
    if not lrv > 0:
        return float("nan")
    return float(x.mean()) / math.sqrt(lrv / x.size)


def block_bootstrap_ci(r, block: int = 21, n: int = 2000, seed: int = 0, alpha: float = 0.05,
                       stat: Callable[[np.ndarray], float] = sharpe_ann) -> tuple[float, float]:
    """Moving-block bootstrap percentile CI ``(lo, hi)`` at level ``1 - alpha`` of ``stat`` (default annualised
    Sharpe).

    Each resample concatenates blocks of ``block`` consecutive observations with uniformly random starts in
    ``[0, len - block]`` and truncates to the original length. Deterministic given ``seed``
    (``numpy.random.default_rng``). Resamples whose statistic is NaN are dropped.
    """
    x = _clean(r)
    m = x.size
    if m < 2:
        return float("nan"), float("nan")
    block = int(max(1, min(block, m)))
    rng = np.random.default_rng(seed)
    nb = -(-m // block)
    starts = rng.integers(0, m - block + 1, size=(n, nb))
    offs = np.arange(block)
    vals = np.array([stat(x[(s[:, None] + offs[None, :]).ravel()[:m]]) for s in starts], dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def expected_max_sr(n_trials: int, var_sr_trials: float) -> float:
    """Expected maximum Sharpe of ``n_trials`` unskilled trials (Bailey & Lopez de Prado 2014)::

        SR0 = sqrt(V) * ((1 - g) * Z^-1(1 - 1/N) + g * Z^-1(1 - 1/(N e)))

    ``g`` = Euler-Mascheroni constant, ``Z^-1`` the standard normal quantile, ``V = var_sr_trials``. ``N = 1``
    gives 0 (no selection).
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if var_sr_trials < 0:
        raise ValueError("var_sr_trials must be >= 0")
    if n_trials == 1:
        return 0.0
    nt = float(n_trials)
    z = (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / nt) + EULER_GAMMA * _N.inv_cdf(1 - 1 / (nt * math.e))
    return math.sqrt(var_sr_trials) * z


def deflated_sharpe(sr: float, n_obs: int, n_trials: int, skew: float, kurt: float, var_sr_trials: float
                    ) -> float:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014): probability that the true Sharpe exceeds the
    expected maximum of ``n_trials`` unskilled trials::

        DSR = Phi( (SR - SR0) * sqrt(T - 1) / sqrt(1 - skew * SR + (kurt - 1) / 4 * SR^2) )

    with ``SR0 = expected_max_sr(n_trials, var_sr_trials)``.

    Units: ``sr`` and ``var_sr_trials`` are **per-period** (e.g. daily, not annualised) Sharpe ratio and the
    variance of the per-period Sharpe ratios across trials; ``n_obs = T`` the number of return observations;
    ``skew`` the sample skewness; ``kurt`` the **non-excess** kurtosis (3 for a normal distribution).
    """
    if n_obs < 2:
        raise ValueError("n_obs must be >= 2")
    sr0 = expected_max_sr(int(n_trials), float(var_sr_trials))
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if not den > 0:
        raise ValueError(f"non-positive variance term in DSR denominator ({den})")
    return _N.cdf((sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(den))


def bonferroni_t(alpha: float, n_tests: int) -> float:
    """One-sided Bonferroni threshold on a (normal) t-statistic: ``Z^-1(1 - alpha / n_tests)``."""
    if not (0 < alpha < 1) or n_tests < 1:
        raise ValueError("need 0 < alpha < 1 and n_tests >= 1")
    return _N.inv_cdf(1 - alpha / n_tests)


def yearly_table(dates, r) -> pd.DataFrame:
    """Per calendar year: ``n_days, ann_ret (mean*252), ann_vol (std*sqrt 252), sharpe, cum_ret (compounded),
    max_dd (of the compounded curve within the year, <= 0)``. Rows with non-finite ``r`` are dropped."""
    d = pd.to_datetime(np.asarray(dates))
    x = np.asarray(r, dtype=float)
    if d.size != x.size:
        raise ValueError("dates and r must have the same length")
    df = pd.DataFrame({"year": d.year, "r": x})
    df = df[np.isfinite(df["r"])]
    rows = []
    for y, g in df.groupby("year", sort=True):
        v = g["r"].to_numpy()
        curve = np.cumprod(1 + v)
        peak = np.maximum.accumulate(np.concatenate(([1.0], curve)))[1:]
        rows.append({"year": int(y), "n_days": int(v.size), "ann_ret": float(v.mean() * PERIODS_PER_YEAR),
                     "ann_vol": float(v.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR)) if v.size > 1 else float("nan"),
                     "sharpe": sharpe_ann(v), "cum_ret": float(curve[-1] - 1),
                     "max_dd": float(np.min(curve / peak - 1))})
    return pd.DataFrame(rows, columns=["year", "n_days", "ann_ret", "ann_vol", "sharpe", "cum_ret",
                                       "max_dd"]).set_index("year")
