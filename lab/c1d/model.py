"""Crypto-1d strategy procedure (lab/CRYPTO1D.md): universe -> ingredients -> ranks -> pooled ridge -> long/short.

``params`` (a plain dict; the spec file fixes it): ``universe_n``, ``min_history``, ``ingredients`` (names),
``lam``, ``horizon``, ``frac``, ``rebalance``, ``lag``, ``cost_bps``, ``target_annual_vol``, ``max_gross``.
Decision at the close of UTC day t, execution at the close of day t+1 (``lab.macro.engine``); returns are the perp
long holder's return including funding; cost = turnover x ``cost_bps`` (>= the 6.5 bps floor of the crypto lab).
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from lab import stats
from lab.c1d import data as D
from lab.c1d import features as FE
from lab.macro import engine as E
from lab.macro import factors as F
from lab.macro import learn as LN

MIN_COST_BPS = 6.5


def members(panel, params: dict) -> np.ndarray:
    """(T, N) bool: in the point-in-time top-``universe_n`` by 30-day quote volume, a bar today, enough history."""
    from lab import universe_crypto
    uni = np.asarray(universe_crypto.build_universe(panel, n=int(params["universe_n"]), lookback_days=30,
                                                    min_listing_age_days=30, min_history_days=20), dtype=bool)
    return uni & F.eligible_from(np.asarray(panel.ret, dtype=float), int(params["min_history"]))


def design(panel, params: dict, root=None) -> tuple[np.ndarray, np.ndarray, dict]:
    arr = D.arrays(panel, root)
    mem = members(panel, params)
    feats = FE.compute(arr)
    return LN.rank_features(feats, list(params["ingredients"]), mem), mem, arr


def trailing_beta_vol(arr: dict) -> tuple[np.ndarray, np.ndarray]:
    """(beta to BTC over 60 days, daily volatility over 30 days), rows <= t."""
    from lab.macro import features2 as G
    ret = arr["ret"]
    j = int(arr.get("btc_col", -1))
    x = ret[:, j] if j >= 0 else np.full(ret.shape[0], np.nan)
    return G.roll_beta(ret, x, 60)[0], F.rolling_moment(ret, 30, "vol")


def target(arr: dict, mem: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Training target per decision row t (known at row t + lag + horizon): the cross-sectional rank of
    ``raw``: the forward log return; ``resid``: forward log return minus beta_t x BTC's forward log return (beta
    known at t); ``volscaled``: forward log return / (vol_t x sqrt(horizon))."""
    kind = params.get("target", "raw")
    lag, h = int(params["lag"]), int(params["horizon"])
    if kind == "raw":
        return LN.forward_target(arr["ret"], mem, lag, h)
    ret = arr["ret"]
    T, N = ret.shape
    lg = np.where(np.isfinite(ret), np.log1p(np.maximum(ret, -0.999999)), np.nan)
    fwd = np.full((T, N), np.nan)
    for t in range(T):
        a, b = t + lag + 1, t + lag + h
        if b >= T:
            break
        w = lg[a:b + 1]
        fwd[t] = np.where(np.isfinite(w).sum(axis=0) >= int(np.ceil(0.8 * h)), np.nansum(w, axis=0), np.nan)
    beta, vol = trailing_beta_vol(arr)
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "resid":
            j = int(arr["btc_col"])
            fwd = fwd - beta * fwd[:, j][:, None]
        elif kind == "volscaled":
            fwd = fwd / (vol * math.sqrt(h))
        else:
            raise ValueError(kind)
    ok = mem & np.isfinite(fwd)
    y = LN.rank_rows(fwd, ok)
    y[~ok] = np.nan
    return y, np.minimum(np.arange(T) + lag + h, T)


def sleeve(sc: np.ndarray, mem: np.ndarray, arr: dict, params: dict) -> np.ndarray:
    """Unit long/short book from the score. ``weighting`` 'equal': +-1/k per name; 'inv_vol': weights proportional
    to 1 / vol_30 inside each leg (each leg sums to 1). ``beta_hedge``: a BTC position that offsets the book's net
    beta to BTC (betas known at t; names without a beta count as beta 1)."""
    raw = F.xs_sleeve(sc, mem, frac=float(params["frac"]))
    if params.get("weighting", "equal") == "equal" and not params.get("beta_hedge", False):
        return raw
    beta, vol = trailing_beta_vol(arr)
    out = raw.copy()
    if params.get("weighting", "equal") == "inv_vol":
        with np.errstate(invalid="ignore", divide="ignore"):
            iv = np.where((vol > 0) & np.isfinite(vol), 1.0 / vol, np.nan)
        for sgn in (1.0, -1.0):
            leg = (raw * sgn) > 0
            w = np.where(leg, iv, 0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(np.where(leg, iv, np.nan), axis=1, keepdims=True)
            w = np.where(leg & ~np.isfinite(w), med, w)                 # no vol yet: the leg's median weight
            tot = np.nansum(w, axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                out = np.where(leg, sgn * w / np.where(tot > 0, tot, 1.0), out)
    if params.get("beta_hedge", False):
        j = int(arr["btc_col"])
        b = np.where(np.isfinite(beta), beta, 1.0)
        net = np.nansum(out * b, axis=1)
        out[:, j] = out[:, j] - net
    return out


def fit(arr: dict, X: np.ndarray, mem: np.ndarray, params: dict, cut_row: int, first_row: int = 0) -> np.ndarray:
    y, known = target(arr, mem, params)
    T = X.shape[0]
    rows = LN.train_rows(T, known, np.arange(T) >= first_row, cut_row)
    return LN.fit(X, y, rows, float(params["lam"]))


def run(arr: dict, X: np.ndarray, mem: np.ndarray, params: dict, beta: np.ndarray, phase: int = 0,
        cost_mult: float = 1.0) -> E.Result:
    if float(params["cost_bps"]) < MIN_COST_BPS:
        raise ValueError(f"cost_bps below the {MIN_COST_BPS} bps floor")
    sc = LN.score(X, np.asarray(beta, dtype=float), mem)
    raw = sleeve(sc, mem, arr, params)
    rb, lag = int(params["rebalance"]), int(params["lag"])
    tgt = E.combine_sleeves(arr["ret"], [raw], rebalance=rb, lag=lag, phase=phase, vol_window=90, min_obs=45,
                            target_daily_vol=float(params["target_annual_vol"]) / math.sqrt(365),
                            max_scale=5.0, max_gross=float(params["max_gross"]))
    return E.backtest(arr["ret"], tgt, rebalance=rb, cost_bps=float(params["cost_bps"]), lag=lag, phase=phase,
                      cost_mult=cost_mult)


def stat(net: np.ndarray, net2: np.ndarray | None = None) -> dict:
    net = np.asarray(net, dtype=float)
    sd = float(np.std(net, ddof=1)) if net.size > 1 else float("nan")
    eq = np.cumprod(1 + net)
    out = {"n_days": int(net.size), "t": float(stats.t_stat(net, nw_lags=5)) if net.size > 10 else float("nan"),
           "sharpe": float(np.mean(net) / sd * math.sqrt(365)) if sd and sd > 0 else float("nan"),
           "ann_ret": float(np.mean(net) * 365), "ann_vol": sd * math.sqrt(365),
           "max_drawdown": float(np.min(eq / np.maximum.accumulate(eq) - 1)) if net.size else float("nan")}
    if net2 is not None:
        s2 = float(np.std(net2, ddof=1))
        out["sharpe_x2"] = float(np.mean(net2) / s2 * math.sqrt(365)) if s2 > 0 else float("nan")
    return out
