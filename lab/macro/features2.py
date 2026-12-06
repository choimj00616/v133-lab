"""Ingredient library of the many-ingredient FX learner (lab/MACRO.md section 6). Every ingredient is a (T, N) array
whose row t uses rows <= t of the panel only (tested by perturbing later rows).

Panel inputs: ``ret`` (T, N) daily long-currency excess return; ``aux`` with (T, N) arrays ``carry`` (policy-rate
differential to USD, % p.a.), ``equity`` (local equity index level), ``cpi_yoy`` (% yoy, already lagged for
publication), ``yield10`` (% p.a., lagged), ``reer`` (real effective exchange rate index, lagged) and (T,) arrays
``g_<name>`` for global series: levels ``g_vix``, ``g_us10y``, ``g_us3m``, ``g_us_cpi_yoy``, ``g_us_yield10`` and
price levels ``g_spx``, ``g_gold``, ``g_oil``, ``g_copper``, ``g_us_equity``.
A missing input makes its ingredients all-NaN (neutral after ranking); the spec lists the ingredient names.
"""
from __future__ import annotations

import warnings

import numpy as np

from lab.macro import factors as F


def _roll_sum(x: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing sum and count of finite values over rows t-w+1 .. t (rows < w-1: partial windows)."""
    x = np.asarray(x, dtype=float)
    f = np.isfinite(x)
    cs = np.cumsum(np.where(f, x, 0.0), axis=0)
    cn = np.cumsum(f.astype(float), axis=0)
    s, n = cs.copy(), cn.copy()
    s[w:] = cs[w:] - cs[:-w]
    n[w:] = cn[w:] - cn[:-w]
    return s, n


def roll_mean(x: np.ndarray, w: int, min_frac: float = 0.8) -> np.ndarray:
    s, n = _roll_sum(x, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= np.ceil(min_frac * w), s / np.where(n > 0, n, 1.0), np.nan)


def roll_beta(y: np.ndarray, x: np.ndarray, w: int, min_frac: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Trailing OLS beta of each column of ``y`` (T, N) on ``x`` (T,) and the residual std, pairwise-complete."""
    y = np.asarray(y, dtype=float)
    X = np.broadcast_to(np.asarray(x, dtype=float)[:, None], y.shape)
    ok = np.isfinite(y) & np.isfinite(X)
    yy, xx = np.where(ok, y, np.nan), np.where(ok, X, np.nan)
    sx, n = _roll_sum(xx, w)
    sy, _ = _roll_sum(yy, w)
    sxx, _ = _roll_sum(xx * xx, w)
    sxy, _ = _roll_sum(xx * yy, w)
    syy, _ = _roll_sum(yy * yy, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        nn = np.where(n > 0, n, np.nan)
        vx = sxx / nn - (sx / nn) ** 2
        cxy = sxy / nn - (sx / nn) * (sy / nn)
        vy = syy / nn - (sy / nn) ** 2
        beta = np.where(vx > 1e-18, cxy / vx, np.nan)
        res = np.sqrt(np.maximum(vy - beta * cxy, 0.0))
    good = n >= np.ceil(min_frac * w)
    return np.where(good, beta, np.nan), np.where(good, res, np.nan)


def _chg(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(np.shape(x), np.nan)
    out[k:] = np.asarray(x, dtype=float)[k:] - np.asarray(x, dtype=float)[:-k]
    return out


def _logret(level: np.ndarray, k: int = 1) -> np.ndarray:
    lv = np.asarray(level, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lg = np.log(np.where(lv > 0, lv, np.nan))
    return _chg(lg, k)


def _dist_ext(ret: np.ndarray, w: int, kind: str) -> np.ndarray:
    """log(index / trailing max) (kind 'high', <= 0) or log(index / trailing min) ('low', >= 0) of the
    total-return index built from ``ret`` (missing bars carry the index)."""
    lg = np.cumsum(np.where(np.isfinite(ret), np.log1p(np.maximum(ret, -0.999999)), 0.0), axis=0)
    T = lg.shape[0]
    out = np.full(lg.shape, np.nan)
    for t in range(w - 1, T):
        a = lg[t - w + 1: t + 1]
        out[t] = lg[t] - (a.max(axis=0) if kind == "high" else a.min(axis=0))
    return np.where(np.isfinite(ret), out, np.nan)


def compute(ret: np.ndarray, aux: dict) -> dict[str, np.ndarray]:
    ret = np.asarray(ret, dtype=float)
    T, N = ret.shape
    nan2 = np.full((T, N), np.nan)
    A = lambda k: np.asarray(aux[k], dtype=float) if k in aux else nan2
    G = lambda k: np.asarray(aux[k], dtype=float) if k in aux else np.full(T, np.nan)
    out: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # --- price / return ingredients
        for L in (5, 21, 63, 126, 252):
            out[f"mom_{L}"] = F.cum_return(ret, L)
        out["mom_252_21"] = F.cum_return(ret, 231, skip=21)
        vol = {L: F.rolling_moment(ret, L, "vol") for L in (21, 63, 252)}
        for L, v in vol.items():
            out[f"vol_{L}"] = v
        out["volratio_21_252"] = vol[21] / vol[252]
        out["skew_126"] = F.rolling_moment(ret, 126, "skew")
        out["dist_high_252"] = _dist_ext(ret, 252, "high")
        out["dist_low_252"] = _dist_ext(ret, 252, "low")
        basket = np.nanmean(ret, axis=1)                       # equal-weight dollar factor (all assets with a bar)
        b, res = roll_beta(ret, basket, 126)
        out["beta_dollar_126"], out["ivol_126"] = b, res
        # --- carry ingredients
        c = A("carry")
        out["carry"] = c
        out["carry_chg_63"] = _chg(c, 63)
        out["carry_chg_252"] = _chg(c, 252)
        out["carry_to_vol"] = c / (vol[63] * np.sqrt(252) * 100.0)
        # --- macro ingredients (relative to the US)
        eq = A("equity")
        us_eq = G("g_us_equity")
        for L in (21, 63, 252):
            out[f"eq_rel_{L}"] = _logret(eq, L) - _logret(us_eq, L)[:, None]
        infl = A("cpi_yoy") - G("g_us_cpi_yoy")[:, None]
        out["infl_diff"] = infl
        out["infl_diff_chg_252"] = _chg(infl, 252)
        out["real_rate_diff"] = c - infl
        y10 = A("yield10") - G("g_us_yield10")[:, None]
        out["yield10_diff"] = y10
        out["yield10_diff_chg_63"] = _chg(y10, 63)
        out["slope_diff"] = y10 - c
        reer = A("reer")
        lr = np.log(np.where(reer > 0, reer, np.nan))
        out["reer_dev_378"] = lr - roll_mean(lr, 378)          # value: level against its 18-month mean
        out["reer_chg_252"] = _chg(lr, 252)
        # --- sensitivities to global series
        for name, series, is_level in (("vix", G("g_vix"), True), ("us10y", G("g_us10y"), True),
                                       ("spx", G("g_spx"), False), ("gold", G("g_gold"), False),
                                       ("oil", G("g_oil"), False), ("copper", G("g_copper"), False)):
            x = _chg(series, 1) if is_level else _logret(series, 1)
            out[f"beta_{name}_126"] = roll_beta(ret, x, 126)[0]
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}


NAMES: tuple[str, ...] = (
    "mom_5", "mom_21", "mom_63", "mom_126", "mom_252", "mom_252_21", "vol_21", "vol_63", "vol_252",
    "volratio_21_252", "skew_126", "dist_high_252", "dist_low_252", "beta_dollar_126", "ivol_126",
    "carry", "carry_chg_63", "carry_chg_252", "carry_to_vol",
    "eq_rel_21", "eq_rel_63", "eq_rel_252", "infl_diff", "infl_diff_chg_252", "real_rate_diff",
    "yield10_diff", "yield10_diff_chg_63", "slope_diff", "reer_dev_378", "reer_chg_252",
    "beta_vix_126", "beta_us10y_126", "beta_spx_126", "beta_gold_126", "beta_oil_126", "beta_copper_126")
