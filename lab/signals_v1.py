"""Fixed hypothesis-signal library V1-01..V1-12 (``lab/HYPOTHESES_US_V1.md``): accounting signals, point in time.

Every ``SignalSpec.fn(panel, mkt_ret)`` returns the raw definition value (T, N), NaN where undefined; ``compute``
applies the sign. Row ``t`` uses filings with ``asof <= dates[t-1]`` (EDGAR acceptance can be after the close),
``panel.mcap[t]`` (data ``<= t-1``) and, for V1-12 signal (8), V0's ``signals._h18_net_issuance_252`` (rows ``<= t``).

Point-in-time accounting (HYPOTHESES_US_V1.md "Point-in-time accounting rules"):
* USD values of the store's ``fundamentals`` (``lab.collectors.fundamentals`` concept map). For each
  ``(concept, period_end)`` the latest filing with ``asof <= cutoff`` wins (amendments and later comparatives replace
  earlier values from their own ``asof`` on, never before).
* ``Y0`` = the latest fiscal year (``fiscal_period == 'FY'``) known at the cutoff (greatest ``period_end``); its
  balance sheet = the FY instant values at that ``period_end``. ``Y_{-k}`` = the FY whose ``period_end`` is
  365 +- 35 days before ``Y_{-(k-1)}``'s (closest; consecutive chain). Missing -> the name is excluded.
* Staleness: NaN when ``dates[t] - period_end(Y0) > 457`` days (15 months).
* ``gross_profit`` = reported, else ``revenue - cost_of_revenue`` in the same filing. ``total_debt``: see
  ``_derive`` (no double counting of current debt; 0 for a filing with total assets and no debt tag).
  ``equity`` = ``book_equity``. Fiscal years from annual reports (10-K) only.
* A ratio is NaN when its divisor is not > 0 (equity, total assets, revenue, mean capex intensity).
* Financial firms (current SIC 6000-6999, static, ``store.read_sic``) and sids without a SIC row are NaN in every
  signal.
"""
from __future__ import annotations

import hashlib
import inspect
import logging
import sys

import numpy as np
import pandas as pd

from lab.panel import Panel
from lab.signals import REBALANCE, SignalSpec, _h18_net_issuance_252

log = logging.getLogger(__name__)

STALE_DAYS = 457
PRIOR_DAYS, PRIOR_TOL = 365, 35
N_PRIOR = 3                                      # Y0 .. Y_{-3} (V1-08 needs four annual values)
ISS_TOL = 1e-9                                   # V1-12 (8): H18 <= 1e-9 counts as "no net issuance" (rounding)
CONCEPTS = ("book_equity", "total_assets", "cash", "debt", "revenue", "cost_of_revenue", "gross_profit",
            "operating_income", "net_income", "operating_cash_flow", "capex")
_DEBT_PARTS = ("debt_total", "debt_long_term_total", "debt_long_term_noncurrent", "debt_long_term_current",
               "short_term_borrowings", "debt_current")

_CACHE: dict = {}


# ------------------------------------------------------------------------------------------------ PIT tables
def _derive(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-filing ``debt`` and fallback ``gross_profit`` rows (same filing = same asof, accn, period).

    ``debt`` (one filing, one period): (a) ``debt_total`` if reported; else (b) long-term noncurrent part (or
    ``debt_long_term_total - debt_long_term_current`` when both exist) + current debt, where current debt is
    ``debt_current`` if reported (it already contains short-term borrowings and current maturities), else the sum of
    the reported ``short_term_borrowings`` and ``debt_long_term_current``; else (c) ``debt_long_term_total`` (it
    already contains current maturities) + ``short_term_borrowings`` if reported; else (d) current debt as in (b);
    else (e) **0** when the same filing reports ``total_assets`` for that period and no debt tag at all (debt-free
    firms); otherwise missing."""
    key = ["asof", "accn", "period_end", "fiscal_period"]
    out = [df]
    w = df[df["concept"].isin(_DEBT_PARTS + ("total_assets",))].pivot_table(
        index=key, columns="concept", values="value", aggfunc="last")
    if not w.empty:
        g = lambda c: w[c] if c in w else pd.Series(np.nan, index=w.index)
        tot, ltt, ltn, ltc = g("debt_total"), g("debt_long_term_total"), g("debt_long_term_noncurrent"), g("debt_long_term_current")
        stb, cur = g("short_term_borrowings"), g("debt_current")
        cur_any = cur.fillna(pd.concat([stb, ltc], axis=1).sum(axis=1, min_count=1))
        ltn_any = ltn.fillna(ltt - ltc)
        b = ltn_any + cur_any.fillna(0.0)
        c = ltt + stb.fillna(0.0)
        debt = tot.fillna(b.where(ltn_any.notna())).fillna(c).fillna(cur_any)
        no_tag = w[[x for x in _DEBT_PARTS if x in w]].isna().all(axis=1) if any(x in w for x in _DEBT_PARTS) \
            else pd.Series(True, index=w.index)
        debt = debt.where(debt.notna() | ~(no_tag & g("total_assets").notna()), 0.0).dropna()
        out.append(debt.rename("value").reset_index().assign(concept="debt"))
    fl = df[df["concept"].isin(("revenue", "cost_of_revenue", "gross_profit"))]
    if not fl.empty:
        w = fl.pivot_table(index=key, columns="concept", values="value", aggfunc="last")
        if "revenue" in w and "cost_of_revenue" in w:
            gp = w["gross_profit"] if "gross_profit" in w else pd.Series(np.nan, index=w.index)
            fb = (w["revenue"] - w["cost_of_revenue"])[gp.isna()].dropna()
            out.append(fb.rename("value").reset_index().assign(concept="gross_profit"))
    return pd.concat(out, ignore_index=True)


def _chain(known: dict, latest) -> list:
    """period_end of Y0, Y-1, .. Y-N_PRIOR (None when the chain breaks)."""
    out = [latest]
    cur = latest
    for _ in range(N_PRIOR):
        if cur is None:
            out.append(None)
            continue
        cands = [pe for pe in known
                 if abs(int((cur - pe) / np.timedelta64(1, "D")) - PRIOR_DAYS) <= PRIOR_TOL]
        cur = min(cands, key=lambda pe: abs(int((cur - pe) / np.timedelta64(1, "D")) - PRIOR_DAYS)) if cands else None
        out.append(cur)
    return out


ANNUAL_FORMS = ("10-K", "10-K/A", "10-KT", "10-KT/A")


def sid_table(df: pd.DataFrame, dates: np.ndarray) -> dict[str, np.ndarray]:
    """{``<concept>__y<k>``: (T,) float} for k = 0..N_PRIOR on the panel rows (cutoff ``dates[t-1]``).
    Fiscal-year values come from annual reports only (``form`` in ``ANNUAL_FORMS``): a 10-Q repeating the prior
    year-end balance sheet as a comparative does not define a fiscal year."""
    T = dates.size
    res = {f"{c}__y{k}": np.full(T, np.nan) for c in CONCEPTS for k in range(N_PRIOR + 1)}
    if df.empty:
        return res
    d = df[(df["unit"] == "USD") & np.isfinite(df["value"].astype(float)) & df["form"].isin(ANNUAL_FORMS)].copy()
    if d.empty:
        return res
    for c in ("asof", "period_end"):
        d[c] = pd.to_datetime(d[c]).to_numpy().astype("datetime64[D]")
    d = _derive(d[["asof", "accn", "period_end", "fiscal_period", "concept", "value"]])
    d = d[(d["fiscal_period"] == "FY") & d["concept"].isin(CONCEPTS)].sort_values(["asof", "accn"], kind="stable")
    if d.empty:
        return res
    # states after each filing day: Y0 is the latest FY period_end over all concepts known so far
    known: dict[str, dict] = {c: {} for c in CONCEPTS}
    all_pe: dict = {}
    asofs, rows = [], []
    for asof, grp in d.groupby("asof", sort=True):
        for c, pe, v in zip(grp["concept"].to_numpy(), grp["period_end"].to_numpy(), grp["value"].to_numpy()):
            known[c][pe] = float(v)
            all_pe[pe] = True
        latest = max(all_pe)
        chain = _chain(all_pe, latest)
        rows.append({f"{c}__y{k}": (known[c].get(pe, np.nan) if pe is not None else np.nan)
                     for c in CONCEPTS for k, pe in enumerate(chain)} | {"_pe0": latest})
        asofs.append(asof)
    asofs = np.array(asofs, dtype="datetime64[D]")
    cut = np.full(T, np.datetime64("NaT", "D"))
    cut[1:] = dates[:-1]
    idx = np.searchsorted(asofs, cut, side="right") - 1
    ok = (np.arange(T) >= 1) & (idx >= 0)
    pe0 = np.array([r["_pe0"] for r in rows], dtype="datetime64[D]")
    age = np.full(T, 10 ** 6)
    age[ok] = (dates[ok] - pe0[idx[ok]]).astype("timedelta64[D]").astype(np.int64)
    fresh = ok & (age <= STALE_DAYS)
    for k in res:
        vals = np.array([r[k] for r in rows])
        res[k][fresh] = vals[idx[fresh]]
    return res


def tables(panel: Panel) -> dict[str, np.ndarray]:
    """{key: (T, N)} for the panel (cached per panel identity); financials / no-SIC sids are NaN."""
    ck = (panel.snapshot_id, str(panel.dates[0]), str(panel.dates[-1]), panel.T, tuple(panel.sids))
    if _CACHE.get("key") == ck:
        return _CACHE["tables"]
    from lab import store
    T, N = panel.T, panel.N
    keys = [f"{c}__y{k}" for c in CONCEPTS for k in range(N_PRIOR + 1)]
    out = {k: np.full((T, N), np.nan) for k in keys}
    sic = store.read_sic()
    sic_map = dict(zip(sic["sid"], sic["sic"].astype(str)))
    n_fin = n_nosic = 0
    bad = np.zeros(N, dtype=bool)
    for j, s in enumerate(panel.sids):
        code = sic_map.get(s)
        if code is None or not code.strip():
            n_nosic += 1
            bad[j] = True
            continue
        if len(code) == 4 and code.startswith("6"):
            n_fin += 1
            bad[j] = True
            continue
        f = store.read_fundamentals(s)
        if not f.empty:                                    # never read filings after the panel's last date
            f = f[pd.to_datetime(f["asof"]).to_numpy().astype("datetime64[D]") <= panel.dates[-1]]
        tab = sid_table(f, panel.dates)
        for k in keys:
            out[k][:, j] = tab[k]
    log.info("signals_v1: fundamentals for %d sids (%d financial and %d without SIC excluded)", N, n_fin, n_nosic)
    _CACHE.update({"key": ck, "tables": out, "bad": bad, "n_financial": n_fin, "n_no_sic": n_nosic})
    return out


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.where(np.isfinite(b) & (b > 0), a / np.where(b > 0, b, 1.0), np.nan)


def _g(panel: Panel, c: str, k: int = 0) -> np.ndarray:
    return tables(panel)[f"{c}__y{k}"]


def _gp(panel: Panel, k: int = 0) -> np.ndarray:
    return _g(panel, "gross_profit", k)


def _fin_mask(panel: Panel, x: np.ndarray) -> np.ndarray:
    """NaN for sids excluded by ``tables`` (financial / no SIC); needed for the market-cap based ratios."""
    tables(panel)
    x = np.array(x, dtype=float)
    x[:, _CACHE["bad"]] = np.nan
    return x


# ------------------------------------------------------------------------------------------------ definitions
def _v101_book_to_market(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-01: equity(Y0) / M[t]."""
    return _fin_mask(panel, _div(_g(panel, "book_equity"), panel.mcap))


def _v102_earnings_yield(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-02: net_income(Y0) / M[t] (negative earnings kept)."""
    return _fin_mask(panel, _div(_g(panel, "net_income"), panel.mcap))


def _v103_cashflow_yield(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-03: operating_cash_flow(Y0) / M[t]."""
    return _fin_mask(panel, _div(_g(panel, "operating_cash_flow"), panel.mcap))


def _v104_gross_profitability(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-04: gross_profit(Y0) / total_assets(Y0)."""
    return _fin_mask(panel, _div(_gp(panel), _g(panel, "total_assets")))


def _v105_operating_profitability(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-05: operating_income(Y0) / equity(Y0)."""
    return _fin_mask(panel, _div(_g(panel, "operating_income"), _g(panel, "book_equity")))


def _v106_roe(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-06: net_income(Y0) / equity(Y-1)."""
    return _fin_mask(panel, _div(_g(panel, "net_income"), _g(panel, "book_equity", 1)))


def _v107_asset_growth(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-07: total_assets(Y0) / total_assets(Y-1) - 1 (sign -)."""
    return _fin_mask(panel, _div(_g(panel, "total_assets"), _g(panel, "total_assets", 1)) - 1.0)


def _v108_abnormal_capex(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-08: CE(Y0) / mean(CE(Y-1), CE(Y-2), CE(Y-3)) - 1, CE = capex / revenue (four consecutive years, positive
    mean) (sign -)."""
    ce = [_div(_g(panel, "capex", k), _g(panel, "revenue", k)) for k in range(4)]
    m = (ce[1] + ce[2] + ce[3]) / 3.0
    return _fin_mask(panel, _div(ce[0], m) - 1.0)


def _v109_accruals_cf(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-09: (net_income(Y0) - operating_cash_flow(Y0)) / mean(TA(Y0), TA(Y-1)) (sign -)."""
    ta = 0.5 * (_g(panel, "total_assets") + _g(panel, "total_assets", 1))
    return _fin_mask(panel, _div(_g(panel, "net_income") - _g(panel, "operating_cash_flow"), ta))


def _v110_noa(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-10: (equity(Y0) + total_debt(Y0) - cash(Y0)) / TA(Y-1) (sign -)."""
    num = _g(panel, "book_equity") + _g(panel, "debt") - _g(panel, "cash")
    return _fin_mask(panel, _div(num, _g(panel, "total_assets", 1)))


def _v111_market_leverage(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-11: total_debt(Y0) / M[t]."""
    return _fin_mask(panel, _div(_g(panel, "debt"), panel.mcap))


def _v112_piotroski_f8(panel: Panel, mkt_ret: np.ndarray) -> np.ndarray:
    """V1-12: sum of 8 binary signals (NaN if any input is missing):
    (1) ROA > 0, (2) CFO > 0, (3) ROA > ROA(-1), (4) CFO > ROA, (5) debt/TA < debt(-1)/TA(-1),
    (6) GP/revenue > GP(-1)/revenue(-1), (7) revenue/TA(-1) > revenue(-1)/TA(-2), (8) H18 net issuance <= 0;
    ROA = NI / TA(-1), CFO = OCF / TA(-1), ROA(-1) = NI(-1) / TA(-2)."""
    ta0, ta1, ta2 = (_g(panel, "total_assets", k) for k in range(3))
    roa = _div(_g(panel, "net_income"), ta1)
    roa1 = _div(_g(panel, "net_income", 1), ta2)
    cfo = _div(_g(panel, "operating_cash_flow"), ta1)
    lev0 = _div(_g(panel, "debt"), ta0)
    lev1 = _div(_g(panel, "debt", 1), ta1)
    gm0 = _div(_gp(panel), _g(panel, "revenue"))
    gm1 = _div(_gp(panel, 1), _g(panel, "revenue", 1))
    at0 = _div(_g(panel, "revenue"), ta1)
    at1 = _div(_g(panel, "revenue", 1), ta2)
    iss = _h18_net_issuance_252(panel, mkt_ret)
    with np.errstate(invalid="ignore"):
        parts = [roa > 0, cfo > 0, roa > roa1, cfo > roa, lev0 < lev1, gm0 > gm1, at0 > at1, iss <= ISS_TOL]
    inputs = [roa, roa1, cfo, lev0, lev1, gm0, gm1, at0, at1, iss]
    ok = np.logical_and.reduce([np.isfinite(x) for x in inputs])
    score = np.sum([p.astype(float) for p in parts], axis=0)
    return _fin_mask(panel, np.where(ok, score, np.nan))


REGISTRY: dict[str, SignalSpec] = {s.id: s for s in (
    SignalSpec("V1-01", "book_to_market", +1, "slow", _v101_book_to_market),
    SignalSpec("V1-02", "earnings_yield", +1, "slow", _v102_earnings_yield),
    SignalSpec("V1-03", "cashflow_yield", +1, "slow", _v103_cashflow_yield),
    SignalSpec("V1-04", "gross_profitability", +1, "slow", _v104_gross_profitability),
    SignalSpec("V1-05", "operating_profitability", +1, "slow", _v105_operating_profitability),
    SignalSpec("V1-06", "roe", +1, "slow", _v106_roe),
    SignalSpec("V1-07", "low_asset_growth", -1, "slow", _v107_asset_growth),
    SignalSpec("V1-08", "low_abnormal_capex", -1, "slow", _v108_abnormal_capex),
    SignalSpec("V1-09", "low_accruals_cf", -1, "slow", _v109_accruals_cf),
    SignalSpec("V1-10", "low_noa", -1, "slow", _v110_noa),
    SignalSpec("V1-11", "high_leverage", +1, "slow", _v111_market_leverage),
    SignalSpec("V1-12", "piotroski_f8", +1, "slow", _v112_piotroski_f8),
)}


def compute(panel: Panel, spec_id: str, mkt_ret: np.ndarray, registry: dict[str, SignalSpec] | None = None
            ) -> np.ndarray:
    """``spec.sign * spec.fn(panel, mkt_ret)``, (T, N) float, higher = long; every non-finite value -> NaN."""
    reg = REGISTRY if registry is None else registry
    if spec_id not in reg:
        raise KeyError(f"unknown signal {spec_id!r}")
    spec = reg[spec_id]
    x = np.asarray(mkt_ret, dtype=float)
    if x.shape != (panel.T,):
        raise ValueError(f"mkt_ret must have shape ({panel.T},), got {x.shape}")
    raw = np.asarray(spec.fn(panel, x), dtype=float)
    if raw.shape != (panel.T, panel.N):
        raise ValueError(f"{spec_id}: fn returned shape {raw.shape}, expected {(panel.T, panel.N)}")
    out = spec.sign * raw
    out[~np.isfinite(out)] = np.nan
    return out


def registry_fingerprint(registry: dict[str, SignalSpec] | None = None) -> str:
    """sha256 over (id, name, sign, speed, fn source) of every spec + this module's source + the V0 helper used."""
    reg = REGISTRY if registry is None else registry
    h = hashlib.sha256()
    for sid, spec in reg.items():
        for part in (sid, spec.id, spec.name, str(spec.sign), spec.speed, inspect.getsource(spec.fn)):
            b = part.encode("utf-8")
            h.update(len(b).to_bytes(8, "big"))
            h.update(b)
    for src in (inspect.getsource(sys.modules[__name__]), inspect.getsource(_h18_net_issuance_252)):
        b = src.encode("utf-8")
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


assert set(s.speed for s in REGISTRY.values()) <= set(REBALANCE)
