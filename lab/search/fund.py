"""Point-in-time fundamental arrays for track B (used by ``lab.search.prepare``; rules follow the V1 draft).

For trading row ``t`` only filings with ``asof <= dates[t-1]`` are used (EDGAR acceptance can be after the close).
USD values only. Per (sid, concept):

* ``<c>__a0``: value of the latest fiscal year (``fiscal_period == 'FY'``) known at the cutoff, i.e. the FY with the
  greatest ``period_end`` among filings so far; for a ``period_end`` the latest filing wins (amendments,
  restatements filed later replace earlier values from their ``asof`` on).
* ``<c>__a1``: the prior fiscal year: the known FY value whose ``period_end`` is 365 +- 35 days before ``a0``'s
  (closest), same cutoff.
* ``<c>__q`` (instant concepts only): latest balance of any fiscal period (Q1/Q2/Q3/FY) known at the cutoff.
* Staleness: ``a0``/``a1`` are NaN when ``dates[t] - period_end(a0) > 457`` days (15 months), ``q`` when
  ``> 200`` days. Never filled from older years.

Derived concepts, computed inside each filing (same ``accn`` and period key), so they are as point-in-time as their
parts: ``debt`` = ``debt_total`` if reported, else (``debt_long_term_total`` or the sum of the reported long-term
noncurrent/current parts) + (sum of the reported ``short_term_borrowings``/``debt_current``); missing when no part
is reported. ``gross_profit`` falls back to ``revenue - cost_of_revenue`` when both are in the filing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INSTANT = ("total_assets", "total_liabilities", "book_equity", "cash", "current_assets", "current_liabilities",
           "debt")
FLOW = ("revenue", "cost_of_revenue", "gross_profit", "operating_income", "net_income", "operating_cash_flow",
        "capex", "depreciation_amortization", "sga_expense", "interest_expense")
STALE_ANNUAL_DAYS = 457
STALE_Q_DAYS = 200
PRIOR_DAYS, PRIOR_TOL = 365, 35
_DEBT_PARTS = ("debt_total", "debt_long_term_total", "debt_long_term_noncurrent", "debt_long_term_current",
               "short_term_borrowings", "debt_current")


def array_keys() -> list[str]:
    keys = []
    for c in INSTANT + FLOW:
        keys += [f"{c}__a0", f"{c}__a1"]
    keys += [f"{c}__q" for c in INSTANT]
    return keys


def _derive(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-filing ``debt`` and fallback ``gross_profit`` rows."""
    key = ["asof", "accn", "period_end", "fiscal_period"]
    out = [df]
    parts = df[df["concept"].isin(_DEBT_PARTS)]
    if not parts.empty:
        w = parts.pivot_table(index=key, columns="concept", values="value", aggfunc="last")
        g = lambda c: w[c] if c in w else pd.Series(np.nan, index=w.index)
        lt_parts = pd.concat([g("debt_long_term_noncurrent"), g("debt_long_term_current")], axis=1)
        lt = g("debt_long_term_total").fillna(lt_parts.sum(axis=1, min_count=1))
        st = pd.concat([g("short_term_borrowings"), g("debt_current")], axis=1).sum(axis=1, min_count=1)
        debt = g("debt_total").fillna(pd.concat([lt, st], axis=1).sum(axis=1, min_count=1)).dropna()
        out.append(debt.rename("value").reset_index().assign(concept="debt"))
    fl = df[df["concept"].isin(("revenue", "cost_of_revenue", "gross_profit"))]
    if not fl.empty:
        w = fl.pivot_table(index=key, columns="concept", values="value", aggfunc="last")
        if "revenue" in w and "cost_of_revenue" in w:
            gp = w["gross_profit"] if "gross_profit" in w else pd.Series(np.nan, index=w.index)
            fb = (w["revenue"] - w["cost_of_revenue"])[gp.isna()].dropna()
            out.append(fb.rename("value").reset_index().assign(concept="gross_profit"))
    return pd.concat(out, ignore_index=True)


def _states_annual(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(asof, period_end of a0, a0, a1) after each asof day, from FY rows sorted by (asof, accn)."""
    known: dict[np.datetime64, float] = {}
    A, P, V0, V1 = [], [], [], []
    for asof, grp in rows.groupby("asof", sort=True):
        for pe, v in zip(grp["period_end"].to_numpy(), grp["value"].to_numpy()):
            known[pe] = float(v)
        latest = max(known)
        prev = [pe for pe in known
                if abs(int((latest - pe) / np.timedelta64(1, "D")) - PRIOR_DAYS) <= PRIOR_TOL]
        v1 = np.nan
        if prev:
            best = min(prev, key=lambda pe: abs(int((latest - pe) / np.timedelta64(1, "D")) - PRIOR_DAYS))
            v1 = known[best]
        A.append(asof); P.append(latest); V0.append(known[latest]); V1.append(v1)
    return (np.array(A, dtype="datetime64[D]"), np.array(P, dtype="datetime64[D]"), np.array(V0), np.array(V1))


def _states_latest(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    known: dict[np.datetime64, float] = {}
    A, P, V = [], [], []
    for asof, grp in rows.groupby("asof", sort=True):
        for pe, v in zip(grp["period_end"].to_numpy(), grp["value"].to_numpy()):
            known[pe] = float(v)
        latest = max(known)
        A.append(asof); P.append(latest); V.append(known[latest])
    return np.array(A, dtype="datetime64[D]"), np.array(P, dtype="datetime64[D]"), np.array(V)


def _to_rows(dates: np.ndarray, rows: np.ndarray, asof: np.ndarray, pe: np.ndarray, vals: list[np.ndarray],
             stale_days: int) -> list[np.ndarray]:
    """Values at panel rows ``rows`` using states with ``asof <= dates[row-1]``."""
    out = [np.full(rows.size, np.nan) for _ in vals]
    ok_r = rows >= 1
    cut = np.where(ok_r, dates[np.maximum(rows - 1, 0)], np.datetime64("NaT", "D"))
    idx = np.searchsorted(asof, cut, side="right") - 1
    good = ok_r & (idx >= 0)
    if not good.any():
        return out
    ii = idx[good]
    age = (dates[rows[good]] - pe[ii]).astype("timedelta64[D]").astype(np.int64)
    fresh = age <= stale_days
    for o, v in zip(out, vals):
        tmp = np.full(ii.size, np.nan)
        tmp[fresh] = v[ii[fresh]]
        o[good] = tmp
    return out


def sid_arrays(df: pd.DataFrame, dates: np.ndarray, rows: np.ndarray) -> dict[str, np.ndarray]:
    """{array key: (len(rows),) float} for one sid's store fundamentals frame."""
    res = {k: np.full(rows.size, np.nan) for k in array_keys()}
    if df.empty:
        return res
    d = df[(df["unit"] == "USD") & np.isfinite(df["value"].astype(float))].copy()
    if d.empty:
        return res
    for c in ("asof", "period_end"):
        d[c] = pd.to_datetime(d[c]).to_numpy().astype("datetime64[D]")
    d = d[["asof", "accn", "period_end", "fiscal_period", "concept", "value"]]
    d = _derive(d).sort_values(["asof", "accn"], kind="stable")
    for c in INSTANT + FLOW:
        sub = d[d["concept"] == c]
        fy = sub[sub["fiscal_period"] == "FY"]
        if not fy.empty:
            a, p, v0, v1 = _states_annual(fy)
            res[f"{c}__a0"], res[f"{c}__a1"] = _to_rows(dates, rows, a, p, [v0, v1], STALE_ANNUAL_DAYS)
        if c in INSTANT:
            inst = sub[sub["fiscal_period"].isin(("Q1", "Q2", "Q3", "FY"))]
            if not inst.empty:
                a, p, v = _states_latest(inst)
                res[f"{c}__q"], = _to_rows(dates, rows, a, p, [v], STALE_Q_DAYS)
    return res
