"""Crypto-1d inputs (lab/CRYPTO1D.md): arrays of a daily ``CryptoPanel`` plus open interest / premium from the
extension store, on the panel's rows. Row t = UTC day t (bar open 00:00, known at 24:00).

Extension files (``oi_4h`` / ``prem_4h``: ``ts`` = 4h bucket open, value known at the bucket close): the value of
day t is the **last bucket of that UTC day** (bucket open <= 20:00, so known by 24:00). No bucket after the last
panel day is read, so a panel cut by the ledger bounds these inputs too. A symbol without a file gets NaN.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DAY_MS = 86_400_000


def ext_dir() -> Path:
    return Path(os.environ.get("LAB_CRYPTO_EXT_DIR", "/opt/v133_lab/lab_data_crypto_ext"))


def day_index(panel) -> np.ndarray:
    return np.asarray(panel.dates).astype("datetime64[ms]").astype(np.int64) // DAY_MS


def daily_ext(panel, kind: str, col: str, root: Path | None = None) -> np.ndarray:
    """(T, N) last value of each UTC day from ``<root>/<kind>/<SYMBOL>.parquet`` (NaN where missing)."""
    root = root or ext_dir()
    days = day_index(panel)
    last_ms = (int(days[-1]) + 1) * DAY_MS - 1
    out = np.full((panel.T, panel.N), np.nan)
    for j, sid in enumerate(panel.sids):
        p = root / kind / f"{str(sid).split(':')[-1]}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["ts", col])
        d = d[(d.ts <= last_ms) & np.isfinite(d[col])]
        if d.empty:
            continue
        d = d.sort_values("ts")
        dd = (d.ts.to_numpy() // DAY_MS)
        keep = np.r_[dd[1:] != dd[:-1], True]                      # last bucket of each day
        dd, v = dd[keep], d[col].to_numpy(dtype=float)[keep]
        pos = np.searchsorted(days, dd)
        ok = (pos < days.size) & (days[np.minimum(pos, days.size - 1)] == dd)
        out[pos[ok], j] = v[ok]
    return out


def arrays(panel, root: Path | None = None) -> dict[str, np.ndarray]:
    """Inputs of ``lab.c1d.features.compute`` from a daily CryptoPanel (all (T, N) unless noted)."""
    H = np.timedelta64(24, "h")
    ft = np.asarray(panel.first_ts).astype("datetime64[h]")
    d = np.asarray(panel.dates).astype("datetime64[h]")
    age = (d[:, None] - ft[None, :]) / H
    with np.errstate(invalid="ignore"):
        age = np.where(np.isfinite(age) & (age >= 0), age, np.nan)
    btc = [i for i, s in enumerate(panel.sids) if str(s).endswith(":BTCUSDT")]
    return {"ret": np.asarray(panel.ret, dtype=float), "close": np.asarray(panel.close, dtype=float),
            "high": np.asarray(panel.high, dtype=float), "low": np.asarray(panel.low, dtype=float),
            "turnover": np.asarray(panel.turnover, dtype=float), "funding": np.asarray(panel.funding, dtype=float),
            "age_days": age, "oi": daily_ext(panel, "oi_4h", "oi", root),
            "prem": daily_ext(panel, "prem_4h", "prem", root), "btc_col": int(btc[0]) if btc else -1}
