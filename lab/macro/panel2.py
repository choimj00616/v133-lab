"""FX panel for the many-ingredient learner (lab/MACRO.md section 6): G10 + emerging currencies with macro inputs.

Returns and ``carry`` are built exactly as in ``lab.macro.panel.fx_arrays`` (BIS reference rates and policy rates;
EUR uses the Bundesbank rate before 1999). ``aux`` adds the raw inputs of ``lab.macro.features2``, each aligned to
the panel rows **as of the day it was publicly known** (so the ledger's slice of the panel bounds them too):

* daily series (equity indices, global series): the last value on or before the row's date (carried at most
  ``DAILY_FFILL`` calendar days);
* monthly series: a value of reference month ``m`` becomes available ``lag`` days after the end of ``m``
  (CPI 75 days, 10-year yield 30, real effective exchange rate 60, OECD share-price index 30). Australia's and New
  Zealand's CPI are quarterly figures repeated monthly: they become available 60 days after the quarter's end.

Sources are latest-vintage files, not point-in-time vintages (revisions are small for these series; documented).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lab.macro import panel as P

G10 = P.FX_G10
EM = ("KRW", "MXN", "ZAR", "BRL", "TRY", "PLN", "HUF", "CZK", "INR", "ILS", "CLP", "COP", "THB", "IDR", "PHP")
ASSETS = G10 + EM
EQUITY_MONTHLY = ("PLN", "HUF", "CZK", "CLP", "COP")       # no daily local index on Yahoo: OECD monthly share prices
QUARTERLY_CPI = ("AUD", "NZD")
GLOBAL_FILES = {"g_vix": "VIX", "g_us10y": "TNX", "g_us3m": "IRX", "g_spx": "GSPC", "g_gold": "GC_F",
                "g_oil": "CL_F", "g_copper": "HG_F"}
LAG_DAYS = {"cpi": 75, "cpi_quarterly": 60, "yield10": 30, "reer": 60, "share": 30}
DAILY_FFILL = 10


def _daily(path: Path, col: str = "close") -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    d = pd.read_parquet(path)
    s = pd.Series(d[col].to_numpy(dtype=float), index=pd.DatetimeIndex(d["date"]).normalize())
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[np.isfinite(s)]


def _monthly(path: Path, col: str = "value") -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    d = pd.read_parquet(path)
    s = pd.Series(d[col].to_numpy(dtype=float), index=pd.DatetimeIndex(d["period"]).normalize())
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[np.isfinite(s)]


def available_monthly(s: pd.Series, lag_days: int, quarterly: bool = False) -> pd.Series:
    """Re-index a reference-month series by the day it becomes known: end of the month (or of its quarter) +
    ``lag_days``."""
    if s.empty:
        return s
    end = (s.index + pd.offsets.QuarterEnd(0)) if quarterly else (s.index + pd.offsets.MonthEnd(0))
    out = pd.Series(s.to_numpy(), index=end + pd.Timedelta(days=lag_days))
    return out[~out.index.duplicated(keep="last")].sort_index()


def asof(s: pd.Series, dates: pd.DatetimeIndex, max_age_days: int | None) -> np.ndarray:
    """Last value known on or before each date (NaN before the first; NaN if older than ``max_age_days``)."""
    if s.empty:
        return np.full(len(dates), np.nan)
    pos = np.searchsorted(s.index.values, dates.values, side="right") - 1
    out = np.where(pos >= 0, s.to_numpy()[np.maximum(pos, 0)], np.nan)
    if max_age_days is not None:
        age = (dates.values - s.index.values[np.maximum(pos, 0)]).astype("timedelta64[D]").astype(float)
        out = np.where((pos >= 0) & (age <= max_age_days), out, np.nan)
    return out


def yoy(index_level: pd.Series) -> pd.Series:
    """Percent change against the value 12 months earlier (by calendar month, not by row)."""
    if index_level.empty:
        return index_level
    prev = index_level.reindex(index_level.index - pd.DateOffset(years=1))
    v = (index_level.to_numpy() / prev.to_numpy() - 1.0) * 100.0
    out = pd.Series(v, index=index_level.index)
    return out[np.isfinite(out)]


def build_fx2(assets: tuple[str, ...] = ASSETS, start: str = "1995-01-02", min_quotes: int = 5,
              raw: Path | None = None) -> P.MacroPanel:
    root = raw or P.RAW
    fx, ex = root / "fx", root / "fx_extra"
    spot = {a: P._series(fx / "spot_bis" / f"{a}.parquet", "ccy_per_usd") for a in assets}
    rate = {a: P._series(fx / "policy_rate" / f"{a}.parquet", "rate") for a in assets}
    if "EUR" in assets:
        leg = P._series(fx / "policy_rate" / "EUR_legacy_DE.parquet", "rate")
        rate["EUR"] = pd.concat([leg[leg.index < rate["EUR"].index[0]], rate["EUR"]])
    usd = P._series(fx / "policy_rate" / "USD.parquet", "rate")
    dates, ret, carry = P.fx_arrays(spot, rate, usd, assets, start, min_quotes)
    idx = pd.DatetimeIndex(dates)
    T, N = ret.shape

    def cols(fn) -> np.ndarray:
        return np.column_stack([fn(a) for a in assets])

    def equity(a: str) -> np.ndarray:
        if a in EQUITY_MONTHLY:
            return asof(available_monthly(_monthly(ex / "share_price_oecd" / f"{a}.parquet"), LAG_DAYS["share"]),
                        idx, 100)
        return asof(_daily(ex / "equity" / f"{a}.parquet"), idx, DAILY_FFILL)

    def cpi(a: str) -> pd.Series:
        q = a in QUARTERLY_CPI
        return available_monthly(yoy(_monthly(ex / "cpi" / f"{a}.parquet")),
                                 LAG_DAYS["cpi_quarterly"] if q else LAG_DAYS["cpi"], quarterly=q)

    aux = {"carry": carry, "equity": cols(equity),
           "cpi_yoy": cols(lambda a: asof(cpi(a), idx, 200)),
           "yield10": cols(lambda a: asof(available_monthly(_monthly(ex / "yield10" / f"{a}.parquet"),
                                                            LAG_DAYS["yield10"]), idx, 100)),
           "reer": cols(lambda a: asof(available_monthly(_monthly(ex / "reer" / f"{a}.parquet", "reer"),
                                                         LAG_DAYS["reer"]), idx, 130))}
    for k, f in GLOBAL_FILES.items():
        aux[k] = asof(_daily(ex / "global" / f"{f}.parquet"), idx, DAILY_FFILL)
    aux["g_us_equity"] = aux["g_spx"].copy()
    aux["g_us_cpi_yoy"] = asof(cpi("USD"), idx, 200)
    aux["g_us_yield10"] = asof(available_monthly(_monthly(ex / "yield10" / "USD.parquet"), LAG_DAYS["yield10"]),
                               idx, 100)
    snap = hashlib.sha256(json.dumps({"fx": json.loads((fx / "MANIFEST.json").read_text())["files"],
                                      "fx_extra": json.loads((ex / "MANIFEST.json").read_text())["files"]},
                                     sort_keys=True).encode()).hexdigest()
    return P.MacroPanel(market="fx", dates=dates, assets=tuple(assets), ret=ret, aux=aux, snapshot_id=snap,
                        meta={"source": "BIS spot/policy rates + fx_extra (Yahoo, BIS, OECD)", "start": start,
                              "lag_days": LAG_DAYS})
