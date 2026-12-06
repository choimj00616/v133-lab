"""Chart data for the dashboard: closed candles from the Bybit collector's raw 1h files, and the coin list.

Raw: ``/opt/v133_lab/lab_data_crypto_fwd/raw/kline_60/<SYMBOL>.parquet`` (``ts`` = 1h bar open, epoch ms UTC; only
complete bars are written by ``lab.collectors.bybit_forward``). 4h and 1D bars are grouped from 1h bars on the UTC
grid (4h buckets start at 00/04/08/12/16/20 UTC, the research store's grid); a bucket is shown once it has closed.
Read-only; results cached by file mtime.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/opt/v133_lab/lab_data_crypto_fwd/raw")
HOUR = 3_600_000
TF_MS = {"60": HOUR, "240": 4 * HOUR, "D": 24 * HOUR}
BASE_RE = re.compile(r"^[A-Z0-9]{1,20}$")
_cache: dict = {}
_lock = threading.Lock()


def _hourly(sym: str) -> np.ndarray | None:
    p = RAW / "kline_60" / f"{sym}.parquet"
    try:
        m = p.stat().st_mtime
    except OSError:
        return None
    k = ("h", sym)
    with _lock:
        hit = _cache.get(k)
        if hit and hit[0] == m:
            return hit[1]
    df = pd.read_parquet(p, columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
    a = df.to_numpy(dtype=float)
    with _lock:
        _cache[k] = (m, a)
    return a


def candles(base: str, tf: str, n: int = 1500, until: int | None = None) -> dict:
    if not BASE_RE.match(base) or tf not in TF_MS:
        raise ValueError("bad base or tf")
    h = _hourly(base + "USDT")
    if h is None or not len(h):
        return {"base": base, "tf": tf, "candles": [], "no_more": True, "next_close_ms": None}
    step = TF_MS[tf]
    if tf == "60":
        bars = h
    else:
        k = ("a", base, tf)
        m = (RAW / "kline_60" / f"{base}USDT.parquet").stat().st_mtime
        with _lock:
            hit = _cache.get(k)
        if hit and hit[0] == m:
            bars = hit[1]
        else:
            g = (h[:, 0] // step).astype(np.int64)
            last_end = h[-1, 0] + HOUR
            out = []
            starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
            ends = np.r_[starts[1:], len(g)]
            for s, e in zip(starts, ends):
                t0 = g[s] * step
                if t0 + step > last_end:              # still forming
                    continue
                blk = h[s:e]
                out.append([t0, blk[0, 1], blk[:, 2].max(), blk[:, 3].min(), blk[-1, 4], blk[:, 5].sum(), blk[:, 6].sum()])
            bars = np.array(out, dtype=float) if out else np.zeros((0, 7))
            with _lock:
                _cache[k] = (m, bars)
    if until is not None:
        bars = bars[bars[:, 0] <= until]
    n = max(1, min(int(n), 5000))
    sel = bars[-n:]
    last = h[-1, 0] + HOUR
    nxt = (int(bars[-1, 0]) + 2 * step) if len(bars) else None
    return {"base": base, "tf": tf, "candles": [[int(r[0]), *[float(x) for x in r[1:]]] for r in sel],
            "no_more": len(bars) <= n, "next_close_ms": nxt, "last_hour_close_ms": int(last)}


def coins() -> dict:
    """Crypto perps of the collector registry with last price, 24h change/turnover and 30-day turnover."""
    from lab.labcfg import CRYPTO_SYMBOL_TYPES
    reg = pd.read_parquet(RAW / "instruments.parquet")
    reg = reg[reg.symbol_type.fillna("").isin(CRYPTO_SYMBOL_TYPES)]
    rows = []
    for _, r in reg.iterrows():
        h = _hourly(r.symbol)
        if h is None or len(h) < 2:
            continue
        last = h[-1]
        prev = h[-25] if len(h) >= 25 else h[0]
        rows.append({"base": r.symbol[:-4] if r.symbol.endswith("USDT") else r.symbol, "symbol": r.symbol,
                     "last": float(last[4]), "chg24h": float(last[4] / prev[4] - 1) if prev[4] else None,
                     "turnover24h": float(h[-24:, 6].sum()), "turnover30d": float(h[-720:, 6].sum()),
                     "listed_ms": int(r.launch_ms), "delisted_seen": bool(r.delisted_seen),
                     "last_bar_ms": int(last[0])})
    rows.sort(key=lambda x: -x["turnover30d"])
    for i, x in enumerate(rows, 1):
        x["rank30d"] = i
    return {"updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "coins": rows}
