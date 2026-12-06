"""Fundamental features for track B (version ``F2``), built from the point-in-time arrays of ``lab.search.fund``
stored in the selection file. Row ``t`` uses filings with ``asof <= dates[t-1]`` and ``mcap[t]`` (data ``<= t-1``).

Financial firms (current SIC 6000-6999, static -- not point-in-time) are NaN in every F2 feature (V1-draft rule).
A ratio is NaN when its denominator is not finite and positive. Raw values; the grammar picks the sign.

Suffixes: ``a0`` latest fiscal year, ``a1`` the year before, ``q`` latest quarterly balance (see ``fund.py``).
"""
from __future__ import annotations

import inspect
import sys
from typing import Callable

import numpy as np

FEATURE_VERSION = "F2"


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.where(np.isfinite(b) & (b > 0), a / np.where(b > 0, b, 1.0), np.nan)


def _defs() -> dict[str, Callable[[Callable[[str], np.ndarray], np.ndarray], np.ndarray]]:
    """name -> f(get, M) where get('book_equity__a0') returns a (T, U) array and M is the market cap."""
    d: dict[str, Callable] = {}

    def ev(g, M):
        return M + np.nan_to_num(g("debt__q"), nan=0.0) - np.nan_to_num(g("cash__q"), nan=0.0)

    def gp(g, s):
        return g(f"gross_profit__{s}")

    # value (scaled by market cap / enterprise value)
    d["bm"] = lambda g, M: _div(g("book_equity__a0"), M)
    d["bm_q"] = lambda g, M: _div(g("book_equity__q"), M)
    d["ep"] = lambda g, M: _div(g("net_income__a0"), M)
    d["cfp"] = lambda g, M: _div(g("operating_cash_flow__a0"), M)
    d["sp"] = lambda g, M: _div(g("revenue__a0"), M)
    d["gp_m"] = lambda g, M: _div(gp(g, "a0"), M)
    d["oi_m"] = lambda g, M: _div(g("operating_income__a0"), M)
    d["fcf_m"] = lambda g, M: _div(g("operating_cash_flow__a0") - g("capex__a0"), M)
    d["ebit_ev"] = lambda g, M: _div(g("operating_income__a0"), ev(g, M))
    d["sales_ev"] = lambda g, M: _div(g("revenue__a0"), ev(g, M))
    d["cash_m"] = lambda g, M: _div(g("cash__q"), M)
    d["debt_m"] = lambda g, M: _div(g("debt__q"), M)
    # quality / profitability
    d["gp_a"] = lambda g, M: _div(gp(g, "a0"), g("total_assets__a0"))
    d["roa"] = lambda g, M: _div(g("net_income__a0"), g("total_assets__a0"))
    d["roe"] = lambda g, M: _div(g("net_income__a0"), g("book_equity__a1"))
    d["opm"] = lambda g, M: _div(g("operating_income__a0"), g("revenue__a0"))
    d["gpm"] = lambda g, M: _div(gp(g, "a0"), g("revenue__a0"))
    d["cfo_a"] = lambda g, M: _div(g("operating_cash_flow__a0"), g("total_assets__a0"))
    d["accr"] = lambda g, M: _div(g("net_income__a0") - g("operating_cash_flow__a0"),
                                  0.5 * (g("total_assets__a0") + g("total_assets__a1")))
    d["capex_a"] = lambda g, M: _div(g("capex__a0"), g("total_assets__a0"))
    d["da_a"] = lambda g, M: _div(g("depreciation_amortization__a0"), g("total_assets__a0"))
    d["sga_rev"] = lambda g, M: _div(g("sga_expense__a0"), g("revenue__a0"))
    d["intcov"] = lambda g, M: _div(g("operating_income__a0"), g("interest_expense__a0"))
    d["cur_ratio"] = lambda g, M: _div(g("current_assets__q"), g("current_liabilities__q"))
    d["lev"] = lambda g, M: _div(g("total_liabilities__q"), g("total_assets__q"))
    d["cash_a"] = lambda g, M: _div(g("cash__q"), g("total_assets__q"))
    d["noa"] = lambda g, M: _div(g("book_equity__a0") + g("debt__a0") - g("cash__a0"), g("total_assets__a1"))
    # growth / change
    d["ag"] = lambda g, M: _div(g("total_assets__a0"), g("total_assets__a1")) - 1.0
    d["rg"] = lambda g, M: _div(g("revenue__a0"), g("revenue__a1")) - 1.0
    d["eg"] = lambda g, M: _div(g("net_income__a0") - g("net_income__a1"), g("total_assets__a1"))
    d["cfg"] = lambda g, M: _div(g("operating_cash_flow__a0") - g("operating_cash_flow__a1"), g("total_assets__a1"))
    d["gpg"] = lambda g, M: _div(gp(g, "a0"), gp(g, "a1")) - 1.0
    d["dgpm"] = lambda g, M: _div(gp(g, "a0"), g("revenue__a0")) - _div(gp(g, "a1"), g("revenue__a1"))
    d["droa"] = lambda g, M: (_div(g("net_income__a0"), g("total_assets__a0"))
                              - _div(g("net_income__a1"), g("total_assets__a1")))
    d["eqg"] = lambda g, M: _div(g("book_equity__a0"), g("book_equity__a1")) - 1.0
    d["capexg"] = lambda g, M: _div(g("capex__a0"), g("capex__a1")) - 1.0
    d["dlev"] = lambda g, M: (_div(g("total_liabilities__a0"), g("total_assets__a0"))
                              - _div(g("total_liabilities__a1"), g("total_assets__a1")))
    return d


DEFS = _defs()
FEATURE_NAMES: tuple[str, ...] = tuple(DEFS)


def compute_all(fund: dict[str, np.ndarray], fund_cols: np.ndarray, financial: np.ndarray, mcap: np.ndarray,
                cols: np.ndarray) -> dict[str, np.ndarray]:
    """{name: (T, U) float} on panel columns ``cols`` (each must be in ``fund_cols``); ``mcap`` (T, N)."""
    pos = {int(c): j for j, c in enumerate(fund_cols)}
    try:
        idx = np.array([pos[int(c)] for c in cols])
    except KeyError as exc:
        raise ValueError(f"column {exc} has no fundamental arrays") from None
    cache: dict[str, np.ndarray] = {}

    def get(k: str) -> np.ndarray:
        if k not in cache:
            cache[k] = fund[k][:, idx].astype(float)
        return cache[k]

    M = mcap[:, cols]
    fin = np.asarray(financial)[cols]
    out = {}
    for n, fn in DEFS.items():
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            a = np.asarray(fn(get, M), dtype=float)
        a = np.where(np.isfinite(a), a, np.nan)
        a[:, fin] = np.nan
        out[n] = a
    return out


def module_source() -> str:
    return inspect.getsource(sys.modules[__name__])
