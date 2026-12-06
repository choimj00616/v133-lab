"""Crypto-1d ingredient library (lab/CRYPTO1D.md). Every ingredient is (T, N); row t uses rows <= t only (tested).

Inputs: ``lab.c1d.data.arrays``. Windows are in days. Ingredients whose input is missing are NaN (neutral after
cross-sectional ranking).
"""
from __future__ import annotations

import warnings

import numpy as np

from lab.macro import factors as F
from lab.macro import features2 as G


def compute(a: dict) -> dict[str, np.ndarray]:
    ret = a["ret"]
    T, N = ret.shape
    close, high, low, turn, fund = a["close"], a["high"], a["low"], a["turnover"], a["funding"]
    oi, prem = a["oi"], a["prem"]
    out: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # --- returns
        out["mom_1"] = np.where(np.isfinite(ret), np.log1p(np.maximum(ret, -0.999999)), np.nan)
        for L in (3, 7, 14, 30, 60, 90):
            out[f"mom_{L}"] = F.cum_return(ret, L)
        out["mom_30_7"] = F.cum_return(ret, 23, skip=7)
        out["mom_90_30"] = F.cum_return(ret, 60, skip=30)
        vol = {L: F.rolling_moment(ret, L, "vol") for L in (7, 30, 90)}
        for L, v in vol.items():
            out[f"vol_{L}"] = v
        out["volratio_7_90"] = vol[7] / vol[90]
        out["skew_30"] = F.rolling_moment(ret, 30, "skew")
        out["skew_90"] = F.rolling_moment(ret, 90, "skew")
        out["max_30"] = _roll_ext(ret, 30, "max")
        out["min_30"] = _roll_ext(ret, 30, "min")
        out["dist_high_90"] = G._dist_ext(ret, 90, "high")
        out["dist_low_90"] = G._dist_ext(ret, 90, "low")
        rng = np.where((close > 0) & np.isfinite(high) & np.isfinite(low), (high - low) / close, np.nan)
        out["range_7"] = G.roll_mean(rng, 7)
        out["range_30"] = G.roll_mean(rng, 30)
        clv = np.where(high > low, (2 * close - high - low) / (high - low), np.nan)
        out["clv_7"] = G.roll_mean(clv, 7)
        # --- relation to BTC
        j = int(a.get("btc_col", -1))
        x = ret[:, j] if j >= 0 else np.full(T, np.nan)
        beta, res = G.roll_beta(ret, x, 60)
        out["beta_btc_60"], out["ivol_60"] = beta, res
        out["corr_btc_60"] = beta * F.rolling_moment(np.broadcast_to(x[:, None], (T, 1)).copy(), 60, "vol") / vol_n(ret, 60)
        # --- liquidity
        lt = np.log(np.where(turn > 0, turn, np.nan))
        out["logturn_30"] = G.roll_mean(lt, 30)
        out["turn_chg_7_30"] = G.roll_mean(lt, 7) - G.roll_mean(lt, 30)
        out["turn_chg_30_90"] = G.roll_mean(lt, 30) - G.roll_mean(lt, 90)
        out["amihud_30"] = np.log(G.roll_mean(np.where(turn > 0, np.abs(ret) / turn, np.nan), 30))
        out["age"] = np.log1p(a["age_days"])
        # --- funding (positive = longs pay)
        out["fund_1"] = fund
        out["fund_7"] = G.roll_mean(fund, 7)
        out["fund_30"] = G.roll_mean(fund, 30)
        out["fund_chg_7_30"] = out["fund_7"] - out["fund_30"]
        out["fund_vol_30"] = F.rolling_moment(fund, 30, "vol")
        # --- open interest / premium
        oi_usd = np.where((oi > 0) & (close > 0), oi * close, np.nan)
        lo = np.log(oi_usd)
        for L in (1, 7, 30):
            out[f"oi_chg_{L}"] = G._chg(lo, L)
        out["oi_px_div_7"] = G._chg(np.log(np.where(oi > 0, oi, np.nan)), 7) - G._chg(np.log(np.where(close > 0, close, np.nan)), 7)
        out["oi_to_turn_7"] = lo - G.roll_mean(lt, 7)
        out["prem_1"] = prem
        out["prem_7"] = G.roll_mean(prem, 7)
        out["prem_30"] = G.roll_mean(prem, 30)
        sd = F.rolling_moment(prem, 30, "vol")
        out["prem_z_30"] = np.where(sd > 0, (prem - out["prem_30"]) / sd, np.nan)
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}


def vol_n(ret: np.ndarray, L: int) -> np.ndarray:
    return F.rolling_moment(ret, L, "vol")


def _roll_ext(x: np.ndarray, w: int, kind: str) -> np.ndarray:
    T = x.shape[0]
    out = np.full(x.shape, np.nan)
    for t in range(w - 1, T):
        a = x[t - w + 1: t + 1]
        n = np.isfinite(a).sum(axis=0)
        v = np.nanmax(a, axis=0) if kind == "max" else np.nanmin(a, axis=0)
        out[t] = np.where(n >= int(np.ceil(0.8 * w)), v, np.nan)
    return out


NAMES: tuple[str, ...] = (
    "mom_1", "mom_3", "mom_7", "mom_14", "mom_30", "mom_60", "mom_90", "mom_30_7", "mom_90_30",
    "vol_7", "vol_30", "vol_90", "volratio_7_90", "skew_30", "skew_90", "max_30", "min_30",
    "dist_high_90", "dist_low_90", "range_7", "range_30", "clv_7",
    "beta_btc_60", "ivol_60", "corr_btc_60",
    "logturn_30", "turn_chg_7_30", "turn_chg_30_90", "amihud_30", "age",
    "fund_1", "fund_7", "fund_30", "fund_chg_7_30", "fund_vol_30",
    "oi_chg_1", "oi_chg_7", "oi_chg_30", "oi_px_div_7", "oi_to_turn_7", "prem_1", "prem_7", "prem_30", "prem_z_30")
GROUPS: dict[str, tuple[str, ...]] = {
    "price": NAMES[:22], "btc": NAMES[22:25], "liquidity": NAMES[25:30], "funding": NAMES[30:35],
    "oi_premium": NAMES[35:]}
