"""Crypto features for track B (version ``F3``) on a 4h ``CryptoPanel`` cut at the crypto selection end.

Windows are in 4h rows: 6 = 1 day, 18 = 3 days, 42 = 1 week, 126 = 3 weeks, 180 = 30 days, 540 = 90 days.
Price/volatility/regression/extreme/range features reuse the causal ``F1`` constructors (``lab.search.features``)
with ``ret`` = the perp long holder's total return (price + funding) and the hedge = the BTC perp. Market cap does
not exist: size/turnover/issuance features are not defined; liquidity uses quote volume (``turnover``).
Funding features use the per-row booked funding rate (positive = longs pay). Row ``t`` uses rows ``<= t``.
"""
from __future__ import annotations

import inspect
import sys
from typing import Callable

import numpy as np

from lab.search import features as F
from lab.signals import _mean

FEATURE_VERSION = "F3"
D, D3, W1, W3, M1, M3 = 6, 18, 42, 126, 180, 540


def ctx_from_panel(panel, cols: np.ndarray, hedge: np.ndarray) -> F.Ctx:
    c = np.asarray(cols)
    # dollar volume for the F1 liquidity constructors = quote volume (close * volume is base * price)
    vol = np.where(np.isfinite(panel.close[:, c]) & (panel.close[:, c] > 0),
                   panel.turnover[:, c] / np.where(panel.close[:, c] > 0, panel.close[:, c], 1.0), np.nan)
    return F.Ctx(ret=panel.ret[:, c], close=panel.close[:, c], open=panel.open[:, c], high=panel.high[:, c],
                 low=panel.low[:, c], volume=vol, mcap=np.full((panel.T, c.size), np.nan),
                 hedge=np.asarray(hedge, dtype=float))


def f_fund_mean(L: int) -> Callable:
    def f(panel, cols):
        x = panel.funding[:, cols]
        v = np.isfinite(x)
        return _mean(np.where(v, x, 0.0), v, L, 0)
    return f


def f_fund_change(Ls: int, Ll: int) -> Callable:
    def f(panel, cols):
        a, b = f_fund_mean(Ls)(panel, cols), f_fund_mean(Ll)(panel, cols)
        return a - b
    return f


def f_age(panel, cols):
    """log(1 + rows since the sid's first usable bar in this panel) (causal running count)."""
    has = np.isfinite(panel.close[:, cols])
    seen = np.maximum.accumulate(has, axis=0)
    first = np.argmax(has, axis=0)
    rows = np.arange(panel.T)[:, None] - first[None, :]
    return np.where(seen, np.log1p(np.maximum(rows, 0)), np.nan)


PRICE: tuple[tuple[str, Callable[[F.Ctx], np.ndarray]], ...] = (
    *[(f"c_mom_{L}_{g}", F.f_mom(L, g)) for L, g in ((1, 0), (D, 0), (D3, 0), (W1, 0), (W3, 0), (M1, 0), (M3, 0),
                                                     (M1, W1), (M3, M1))],
    *[(f"c_vol_{L}", F.f_vol(L)) for L in (W1, M1, M3)],
    ("c_vol_ratio", F.f_vol_ratio(W1, M3)),
    *[(f"c_beta_{L}", F.f_ols(L, "beta")) for L in (M1, M3)],
    *[(f"c_alpha_{L}", F.f_ols(L, "alpha")) for L in (M1, M3)],
    *[(f"c_ivol_{L}", F.f_ols(L, "ivol")) for L in (W1, M1)],
    ("c_rho_180", F.f_ols(M1, "rho")),
    *[(f"c_max_{L}", F.f_ext(L, "max")) for L in (D, W1, M1)],
    *[(f"c_min_{L}", F.f_ext(L, "min")) for L in (D, W1, M1)],
    *[(f"c_skew_{L}", F.f_skew(L)) for L in (M1, M3)],
    *[(f"c_dhigh_{L}", F.f_dist_ext(L, "max")) for L in (W1, M1, M3)],
    *[(f"c_dlow_{L}", F.f_dist_ext(L, "min")) for L in (W1, M1, M3)],
    *[(f"c_magap_{L}", F.f_ma_gap(L)) for L in (D3, W3, M3)],
    *[(f"c_range_{L}", F.f_range(L)) for L in (D, W1, M1)],
    *[(f"c_clv_{L}", F.f_clv(L)) for L in (D, W1)],
    *[(f"c_updays_{L}", F.f_up_days(L)) for L in (W1, M1)],
    *[(f"c_amihud_{L}", F.f_amihud(L)) for L in (W1, M1)],
    *[(f"c_dvratio_{a}_{b}", F.f_dv_ratio(a, b)) for a, b in ((D, M1), (W1, M3), (M1, M3))],
    ("c_logqv_180", F.f_log_dv(M1)),
)
EXTRA: tuple[tuple[str, Callable], ...] = (
    *[(f"c_fund_{L}", f_fund_mean(L)) for L in (D, W1, M1, M3)],
    ("c_fund_chg_w_m3", f_fund_change(W1, M3)),
    ("c_age", f_age),
)
FEATURE_NAMES: tuple[str, ...] = tuple(n for n, _ in PRICE) + tuple(n for n, _ in EXTRA)


def compute_all(panel, cols: np.ndarray, hedge: np.ndarray) -> dict[str, np.ndarray]:
    ctx = ctx_from_panel(panel, cols, hedge)
    out = {}
    for n, fn in PRICE:
        a = np.asarray(fn(ctx), dtype=float)
        out[n] = np.where(np.isfinite(a), a, np.nan)
    for n, fn in EXTRA:
        with np.errstate(invalid="ignore", divide="ignore"):
            a = np.asarray(fn(panel, np.asarray(cols)), dtype=float)
        out[n] = np.where(np.isfinite(a), a, np.nan)
    return out


def module_source() -> str:
    return inspect.getsource(sys.modules[__name__])
