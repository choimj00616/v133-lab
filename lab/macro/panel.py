"""Panels of the rebuilt lab: one calendar, daily long-position returns, signal inputs (docs/REBUILD_PLAN_20261205.md).

``MacroPanel`` is what the ledger slices (``slice_panel``; ``eval_start``/``eval_end`` are set by the ledger).

FX (``build_fx``): raw files of ``lab.macro.collect_fx`` (BIS reference rates ``ccy_per_usd`` and BIS central-bank
policy rates, percent per annum).

* Calendar: the days on which at least ``min_quotes`` of the universe have a BIS quote (weekdays), from ``start``.
* ``ret[t, i]`` = return in USD of holding currency ``i`` against USD from the previous calendar row to row ``t``:
  ``S[t-1] / S[t] - 1`` (``S`` = units of currency per USD, so a falling ``S`` is a gain) plus the interest
  differential accrued over the calendar days in between, ``(r_i - r_usd)[t-1] / 100 * days / 360``, with ``r`` the
  policy rates known on row ``t-1`` (forward-filled over missing days: a central bank that publishes no rate keeps
  its last one). NaN when either quote is missing.
* ``aux['carry'][t, i]`` = ``(r_i - r_usd)[t]`` in percent per annum (the carry signal input, known on row t).

The policy rate is a proxy of the deposit/forward-implied rate (documented approximation; the cost model is set
with that in mind). Nothing here looks at performance.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW = Path("/opt/v133_lab/lab_data_macro/raw")
FX_G10 = ("EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK")


@dataclass(frozen=True)
class MacroPanel:
    market: str
    dates: np.ndarray                      # (T,) datetime64[D], strictly ascending
    assets: tuple[str, ...]
    ret: np.ndarray                        # (T, N) daily return of a long position (NaN = no bar)
    aux: dict = field(default_factory=dict)        # name -> (T, N) signal inputs known on row t
    snapshot_id: str = ""
    meta: dict = field(default_factory=dict)
    eval_start: np.datetime64 | None = None
    eval_end: np.datetime64 | None = None

    @property
    def T(self) -> int:
        return int(self.dates.size)

    @property
    def N(self) -> int:
        return len(self.assets)


def slice_panel(panel: MacroPanel, start: Any = None, end: Any = None) -> MacroPanel:
    """Rows with ``start <= date <= end`` (the ledger's slicer). Values are copied, not recomputed."""
    m = np.ones(panel.T, dtype=bool)
    if start is not None:
        m &= panel.dates >= np.datetime64(start, "D")
    if end is not None:
        m &= panel.dates <= np.datetime64(end, "D")
    if not m.any():
        raise ValueError(f"slice [{start}, {end}] selects no rows")
    return dataclasses.replace(panel, dates=panel.dates[m].copy(), ret=panel.ret[m].copy(),
                               aux={k: v[m].copy() for k, v in panel.aux.items()}, meta=dict(panel.meta))


def _series(path: Path, col: str) -> pd.Series:
    d = pd.read_parquet(path)
    s = pd.Series(d[col].to_numpy(dtype=float), index=pd.DatetimeIndex(d["date"]).normalize())
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[np.isfinite(s)]


def fx_arrays(spot: dict[str, pd.Series], rate: dict[str, pd.Series], usd_rate: pd.Series, assets: tuple[str, ...],
              start: str, min_quotes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dates, ret, carry) from per-currency spot and rate series (pure; tested on synthetic series)."""
    S = pd.DataFrame({a: spot[a] for a in assets})
    S = S[S.index >= pd.Timestamp(start)]
    S = S[S.notna().sum(axis=1) >= min_quotes]
    idx = S.index
    all_days = pd.date_range(min(idx[0], *(r.index[0] for r in rate.values()), usd_rate.index[0]), idx[-1], freq="D")
    R = pd.DataFrame({a: rate[a].reindex(all_days).ffill() for a in assets}).reindex(idx)
    U = usd_rate.reindex(all_days).ffill().reindex(idx)
    carry = R.sub(U, axis=0)
    days = np.r_[np.nan, np.diff(idx.values).astype("timedelta64[D]").astype(float)]
    s = S.to_numpy(dtype=float)
    ret = np.full(s.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret[1:] = s[:-1] / s[1:] - 1.0
    acc = carry.to_numpy(dtype=float)[:-1] / 100.0 * days[1:, None] / 360.0
    ret[1:] = ret[1:] + np.where(np.isfinite(acc), acc, np.nan)
    return idx.values.astype("datetime64[D]"), ret, carry.to_numpy(dtype=float)


def raw_snapshot(folder: Path) -> str:
    man = json.loads((folder / "MANIFEST.json").read_text())
    files = man["files"]
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def build_fx(assets: tuple[str, ...] = FX_G10, start: str = "1999-01-04", min_quotes: int = 5,
             raw: Path | None = None) -> MacroPanel:
    folder = (raw or RAW) / "fx"
    spot = {a: _series(folder / "spot_bis" / f"{a}.parquet", "ccy_per_usd") for a in assets}
    rate = {a: _series(folder / "policy_rate" / f"{a}.parquet", "rate") for a in assets}
    usd = _series(folder / "policy_rate" / "USD.parquet", "rate")
    dates, ret, carry = fx_arrays(spot, rate, usd, assets, start, min_quotes)
    return MacroPanel(market="fx", dates=dates, assets=tuple(assets), ret=ret, aux={"carry": carry},
                      snapshot_id=raw_snapshot(folder),
                      meta={"source": "BIS WS_XRU reference rates + WS_CBPOL policy rates", "start": start,
                            "min_quotes": min_quotes, "day_count": 360})
