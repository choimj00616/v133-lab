"""Crypto extension features ``F3E`` (open interest, premium index) for the G3E search (``SEARCH_B.md`` section 12).

Data: the extension store of ``lab.collectors.import_crypto_ext`` (``oi_4h``, ``prem_4h``; ``ts`` = 4h bar open,
values known at that bar's close). They are aligned to the panel rows by bar open time; **no row after the panel's
last bar is read** (rows with ``ts > panel.dates[-1]`` are dropped before alignment), so a panel cut by the ledger
(selection end, or a released validation/forward slice) bounds what these features can see. A symbol without an
extension file gets NaN (not a member of that feature's ranking). Row ``t`` uses rows ``<= t`` only.

Windows in 4h rows (as F3): 6 = 1 day, 42 = 1 week, 180 = 30 days.
"""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lab.signals import _ffill, _mean

FEATURE_VERSION = "F3E"
D, W1, M1 = 6, 42, 180
MAX_STALE_ROWS = 6            # an OI / premium value older than 6 rows (1 day) is treated as missing


def ext_dir() -> Path:
    return Path(os.environ.get("LAB_CRYPTO_EXT_DIR", "/opt/v133_lab/lab_data_crypto_ext"))


def _rows_ms(panel) -> np.ndarray:
    return np.asarray(panel.dates).astype("datetime64[ms]").astype(np.int64)


def load_ext(panel, cols: np.ndarray, kind: str, col: str, root: Path | None = None) -> np.ndarray:
    """(T, U) values of ``kind/col`` on the panel rows; NaN where missing. Never reads past the panel end."""
    root = root or ext_dir()
    ms = _rows_ms(panel)
    last = ms[-1]
    out = np.full((panel.T, len(cols)), np.nan)
    for j, c in enumerate(np.asarray(cols)):
        sym = str(panel.sids[c]).split(":")[-1]
        p = root / kind / f"{sym}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["ts", col])
        d = d[d.ts <= last]
        if d.empty:
            continue
        idx = np.searchsorted(ms, d.ts.to_numpy())
        ok = (idx < ms.size) & (ms[np.minimum(idx, ms.size - 1)] == d.ts.to_numpy())
        out[idx[ok], j] = d[col].to_numpy(dtype=float)[ok]
    return out


def _ffill_limited(a: np.ndarray, limit: int) -> np.ndarray:
    T = a.shape[0]
    f = np.isfinite(a)
    last = np.where(f, np.arange(T)[:, None], -10 ** 9)
    np.maximum.accumulate(last, axis=0, out=last)
    filled = _ffill(a)
    age = np.arange(T)[:, None] - last
    return np.where(age <= limit, filled, np.nan)


def _log_change(x: np.ndarray, k: int) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        prev = np.full_like(x, np.nan)
        prev[k:] = x[:-k]
        r = np.log(x / prev)
    return np.where(np.isfinite(r), r, np.nan)


def _roll_std(x: np.ndarray, L: int) -> np.ndarray:
    v = np.isfinite(x)
    m = _mean(np.where(v, x, 0.0), v, L, 0)
    m2 = _mean(np.where(v, x * x, 0.0), v, L, 0)
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.maximum(m2 - m * m, 0.0))


def compute_all(panel, cols: np.ndarray, root: Path | None = None) -> dict[str, np.ndarray]:
    cols = np.asarray(cols)
    oi = _ffill_limited(load_ext(panel, cols, "oi_4h", "oi", root), MAX_STALE_ROWS)
    prem = _ffill_limited(load_ext(panel, cols, "prem_4h", "prem", root), MAX_STALE_ROWS)
    close = panel.close[:, cols]
    qv = panel.turnover[:, cols]
    with np.errstate(invalid="ignore", divide="ignore"):
        oi_usd = np.where(oi > 0, oi * close, np.nan)
        qv_m = _mean(np.where(np.isfinite(qv), qv, 0.0), np.isfinite(qv), W1, 0)
        oi_qv = np.log(oi_usd / qv_m)
    pv = np.isfinite(prem)
    p6 = _mean(np.where(pv, prem, 0.0), pv, D, 0)
    p42 = _mean(np.where(pv, prem, 0.0), pv, W1, 0)
    p180 = _mean(np.where(pv, prem, 0.0), pv, M1, 0)
    sd180 = _roll_std(prem, M1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pz = np.where(sd180 > 0, (p6 - p180) / sd180, np.nan)
    px42 = _log_change(np.where(close > 0, close, np.nan), W1)
    out = {
        "e_oi_chg_6": _log_change(oi_usd, D),
        "e_oi_chg_42": _log_change(oi_usd, W1),
        "e_oi_chg_180": _log_change(oi_usd, M1),
        "e_oi_px_div_42": _log_change(oi, W1) - px42,
        "e_oi_qv_42": oi_qv,
        "e_prem_6": p6,
        "e_prem_42": p42,
        "e_prem_180": p180,
        "e_prem_z_180": pz,
        "e_prem_chg_42": p6 - p42,
    }
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}


FEATURE_NAMES = ("e_oi_chg_6", "e_oi_chg_42", "e_oi_chg_180", "e_oi_px_div_42", "e_oi_qv_42", "e_prem_6",
                 "e_prem_42", "e_prem_180", "e_prem_z_180", "e_prem_chg_42")


def module_source() -> str:
    return inspect.getsource(sys.modules[__name__])
