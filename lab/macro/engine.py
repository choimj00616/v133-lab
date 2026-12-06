"""Daily multi-asset backtest engine of the rebuilt lab (FX / commodities / crypto-1d; docs/REBUILD_PLAN_20261205.md).

Inputs are plain arrays on one calendar:

* ``ret`` (T, N): the day's return of a 1-unit long position in asset ``i`` (excess of financing: FX = spot change
  + interest differential; commodity instrument total return; crypto perp price return - funding paid by a long).
  NaN = no bar that day (the position earns 0 and cannot be traded).
* ``target`` (T, N): target weights (fractions of NAV, signed) **decided with data up to and including row t**;
  rows that are not decision rows are ignored. NaN target = 0.

Timing (as ``lab.backtest``): a decision at the close of row ``t`` (``t % rebalance == phase``) is executed at the
close of row ``t + lag`` (default 1) and earns from row ``t + lag + 1`` on. Between executions weights drift with
returns. An asset without a bar on the execution row keeps its drifted weight (it cannot be traded).

Cost: ``turnover_i * cost_bps_i * cost_mult / 1e4`` charged on the execution row, where ``turnover_i`` is the
absolute change of weight. Returns are simple daily returns of NAV; a NAV <= 0 raises ``ArithmeticError``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Result:
    net: np.ndarray        # (T,) daily net return of NAV (gross - cost)
    gross: np.ndarray      # (T,)
    cost: np.ndarray       # (T,)
    turnover: np.ndarray   # (T,) sum of |weight change| on execution rows
    weights: np.ndarray    # (T, N) weights held at the END of row t (after any execution at t)


def backtest(ret: np.ndarray, target: np.ndarray, *, rebalance: int, cost_bps: np.ndarray | float,
             lag: int = 1, phase: int = 0, cost_mult: float = 1.0) -> Result:
    ret = np.asarray(ret, dtype=float)
    target = np.asarray(target, dtype=float)
    T, N = ret.shape
    if target.shape != (T, N):
        raise ValueError("target must have the shape of ret")
    if rebalance < 1 or lag < 1 or not 0 <= phase < rebalance:
        raise ValueError("rebalance >= 1, lag >= 1, 0 <= phase < rebalance")
    bps = np.broadcast_to(np.asarray(cost_bps, dtype=float), (N,)) * float(cost_mult) / 1e4
    w = np.zeros(N)
    net = np.zeros(T)
    gross = np.zeros(T)
    cost = np.zeros(T)
    turn = np.zeros(T)
    held = np.zeros((T, N))
    pending: dict[int, np.ndarray] = {}
    for t in range(T):
        r = ret[t]
        has = np.isfinite(r)
        g = float(np.dot(w[has], r[has]))
        if 1.0 + g <= 0:
            raise ArithmeticError(f"portfolio wiped out at row {t}")
        w = np.where(has, w * (1.0 + np.where(has, r, 0.0)), w) / (1.0 + g)       # drift
        c = 0.0
        if t in pending:
            tgt = pending.pop(t)
            new = np.where(has, tgt, w)                                           # untradable: keep drifted weight
            d = np.abs(new - w)
            turn[t] = float(d.sum())
            c = float(np.dot(d, bps))
            w = new
        gross[t], cost[t] = g, c
        net[t] = (1.0 + g) * (1.0 - c) - 1.0
        held[t] = w
        if t % rebalance == phase and t + lag < T:
            pending[t + lag] = np.where(np.isfinite(target[t]), target[t], 0.0)
    return Result(net=net, gross=gross, cost=cost, turnover=turn, weights=held)


def hold_returns(ret: np.ndarray, target: np.ndarray, *, rebalance: int, lag: int = 1, phase: int = 0) -> np.ndarray:
    """Cost-free daily return of holding the (un-drifted) decision weights: row u earns ``sum_i w_i * ret[u, i]``
    with ``w`` = the target of the latest decision row ``t`` with ``t + lag < u``. Used only to size sleeves
    (a causal volatility estimate); never reported as performance."""
    ret = np.asarray(ret, dtype=float)
    T, N = ret.shape
    out = np.zeros(T)
    w = np.zeros(N)
    for u in range(T):
        t = u - lag - 1
        if t >= 0 and t % rebalance == phase:
            w = np.where(np.isfinite(target[t]), target[t], 0.0)
        r = ret[u]
        out[u] = float(np.nansum(w * np.where(np.isfinite(r), r, 0.0)))
    return out


def rolling_vol(x: np.ndarray, window: int, min_obs: int) -> np.ndarray:
    """Annualisation-free trailing std of ``x`` over rows ``t-window+1 .. t`` (NaN until ``min_obs`` rows)."""
    x = np.asarray(x, dtype=float)
    out = np.full(x.size, np.nan)
    for t in range(x.size):
        a = x[max(0, t - window + 1): t + 1]
        if a.size >= min_obs:
            out[t] = float(np.std(a, ddof=1))
    return out


def combine_sleeves(ret: np.ndarray, sleeves: list[np.ndarray], *, rebalance: int, lag: int = 1, phase: int = 0,
                    vol_window: int = 126, min_obs: int = 63, target_daily_vol: float = 0.10 / np.sqrt(252),
                    max_scale: float = 5.0, max_gross: float = 6.0) -> np.ndarray:
    """Equal-risk combination: each sleeve's decision weights are multiplied by ``target_daily_vol / vol_t`` where
    ``vol_t`` is the trailing std (rows <= t) of the sleeve's own cost-free hold returns, capped at ``max_scale``;
    the combined target is the mean over sleeves that have a scale; gross exposure is capped at ``max_gross``.
    Everything at row t uses returns of rows <= t only."""
    T, N = ret.shape
    acc = np.zeros((T, N))
    cnt = np.zeros(T)
    for raw in sleeves:
        hr = hold_returns(ret, raw, rebalance=rebalance, lag=lag, phase=phase)
        vol = rolling_vol(hr, vol_window, min_obs)
        with np.errstate(invalid="ignore", divide="ignore"):
            sc = np.where((vol > 0) & np.isfinite(vol), np.minimum(target_daily_vol / vol, max_scale), np.nan)
        ok = np.isfinite(sc)
        acc[ok] += np.where(np.isfinite(raw[ok]), raw[ok], 0.0) * sc[ok, None]
        cnt += ok
    out = np.full((T, N), np.nan)
    m = cnt > 0
    out[m] = acc[m] / cnt[m, None]
    gross = np.abs(out).sum(axis=1)
    over = m & (gross > max_gross)
    out[over] *= (max_gross / gross[over])[:, None]
    return out
