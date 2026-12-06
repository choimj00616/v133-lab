"""On-disk parquet store for the crypto lane (perpetual futures, intraday bars).

Root: ``labcfg.crypto_data_dir()`` (env ``LAB_CRYPTO_DATA_DIR``, default ``<repo>/lab_data_crypto``), deliberately
separate from the US store so that US snapshot ids do not change when crypto files are added.

Layout::

    crypto_identity.parquet
    bars_1h/<file>.parquet   bars_4h/<file>.parquet   bars_1d/<file>.parquet
    funding/<file>.parquet
    MANIFEST.json

``<file>`` is the percent-encoded sid (``store.sid_to_filename``). Sids are ``CRYPTO:<EXCHANGE>:<SYMBOL>``, e.g.
``CRYPTO:BYBIT:BTCUSDT`` (upper-case letters, digits; ``make_sid``/``parse_sid``).

Time conventions
----------------
* Every timestamp is UTC, stored as ``timestamp[ms, tz=UTC]`` and read back as ``datetime64[ns, UTC]``. Writers accept
  tz-aware datetimes only (a tz-naive time is ambiguous and refused); raw epoch-ms integers go through ``ms_to_utc``,
  which checks the unit (seconds or microseconds by mistake give 1970 / year-50000 dates and are refused).
* Bar ``ts`` is the bar **open** time (exchange kline convention). A bar of length ``H`` hours covers
  ``[ts, ts + H)``; its data is known only at ``ts + H`` (its close). ``ts`` must be aligned to the interval
  measured from the epoch: 4h bars open at 00/04/08/12/16/20 UTC, daily bars at 00:00 UTC.
* Funding ``ts`` is the settlement time. ``rate`` is the fraction paid per settlement (not annualised):
  **positive rate = longs pay shorts**, negative = shorts pay longs.

Bars schema: ``ts, open, high, low, close, volume (base units), turnover (quote units, USDT), n_sub (number of
hourly sub-bars present), complete (bool), source``. Native hourly bars have ``n_sub = 1``. A resampled bar is
``complete`` iff all ``H`` hourly bars of its bucket are present (``resample_hourly``); incomplete bars are stored,
flagged, and excluded by the panel by default.

Guarantees (as in ``lab.store``): writers validate the exact column set, dtypes, sort order, duplicates and the
content rules and raise ``StoreError`` without writing anything on failure; writes are atomic; readers raise on a
missing or malformed file (``read_funding`` included: a perp without funding history cannot be priced honestly).
"""
from __future__ import annotations

import json
import logging
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lab import labcfg
from lab.store import (StoreError, _atomic_write_table, _read_table, _sha256_file, filename_to_sid,
                       sid_to_filename, snapshot_id_from_hashes)

log = logging.getLogger(__name__)

MANIFEST_NAME = "MANIFEST.json"
MANIFEST_VERSION = 1
IDENTITY_NAME = "crypto_identity.parquet"
MS_PER_HOUR = 3_600_000
#: Plausible epoch-ms range for raw inputs: 2001-09-09 .. 2096-10-02.
MS_MIN, MS_MAX = 1.0e12, 4.0e12
_SID_RE = re.compile(r"^CRYPTO:([A-Z0-9]+):([A-Z0-9]+)$")


def _interval_hours(interval: str) -> int:
    try:
        return int(labcfg.CRYPTO_INTERVAL_HOURS[interval])
    except KeyError:
        raise StoreError(f"interval must be one of {sorted(labcfg.CRYPTO_INTERVAL_HOURS)}, got {interval!r}") from None


def bar_kind(interval: str) -> str:
    """Directory name of the bars of ``interval`` (``'4h'`` -> ``'bars_4h'``)."""
    _interval_hours(interval)
    return f"bars_{interval}"


SID_KINDS: tuple[str, ...] = tuple(f"bars_{k}" for k in labcfg.CRYPTO_INTERVAL_HOURS) + ("funding",)


# --------------------------------------------------------------------------------------------------------
# sids and paths
# --------------------------------------------------------------------------------------------------------
def make_sid(exchange: str, symbol: str) -> str:
    """``make_sid('bybit', 'BTCUSDT') -> 'CRYPTO:BYBIT:BTCUSDT'`` (validated)."""
    sid = f"CRYPTO:{str(exchange).upper()}:{str(symbol).upper()}"
    parse_sid(sid)
    return sid


def parse_sid(sid: Any) -> tuple[str, str]:
    """Return ``(exchange, symbol)`` of a crypto sid; raises ``StoreError`` for anything else."""
    m = _SID_RE.match(sid) if isinstance(sid, str) else None
    if not m:
        raise StoreError(f"invalid crypto sid {sid!r}: expected 'CRYPTO:<EXCHANGE>:<SYMBOL>' (A-Z, 0-9)")
    return m.group(1), m.group(2)


def root() -> Path:
    """Crypto store root (``labcfg.crypto_data_dir()``)."""
    return labcfg.crypto_data_dir()


def identity_path() -> Path:
    return root() / IDENTITY_NAME


def bars_path(sid: str, interval: str) -> Path:
    parse_sid(sid)
    return root() / bar_kind(interval) / f"{sid_to_filename(sid)}.parquet"


def funding_path(sid: str) -> Path:
    parse_sid(sid)
    return root() / "funding" / f"{sid_to_filename(sid)}.parquet"


def manifest_path() -> Path:
    return root() / MANIFEST_NAME


# --------------------------------------------------------------------------------------------------------
# schema / coercion
# --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Col:
    """``kind`` in ``str|float|int|bool|ts``; ``nullable`` only for ``ts``."""

    name: str
    kind: str
    nullable: bool = False


IDENTITY_SPEC: tuple[Col, ...] = (
    Col("sid", "str"), Col("exchange", "str"), Col("symbol", "str"), Col("symbol_type", "str"),
    Col("launch_ts", "ts", True), Col("delisted", "bool"), Col("delist_ts", "ts", True), Col("source", "str"),
)
BARS_SPEC: tuple[Col, ...] = (
    Col("ts", "ts"), Col("open", "float"), Col("high", "float"), Col("low", "float"), Col("close", "float"),
    Col("volume", "float"), Col("turnover", "float"), Col("n_sub", "int"), Col("complete", "bool"),
    Col("source", "str"),
)
FUNDING_SPEC: tuple[Col, ...] = (Col("ts", "ts"), Col("rate", "float"), Col("source", "str"))

IDENTITY_COLUMNS = tuple(c.name for c in IDENTITY_SPEC)
BARS_COLUMNS = tuple(c.name for c in BARS_SPEC)
FUNDING_COLUMNS = tuple(c.name for c in FUNDING_SPEC)

_ARROW = {"str": pa.string(), "float": pa.float64(), "int": pa.int64(), "bool": pa.bool_(),
          "ts": pa.timestamp("ms", tz="UTC")}


def _schema(spec: tuple[Col, ...]) -> pa.Schema:
    return pa.schema([pa.field(c.name, _ARROW[c.kind], nullable=(c.nullable or c.kind == "float")) for c in spec])


def ms_to_utc(ms: Any) -> pd.Series:
    """Epoch milliseconds (int) -> ``datetime64[ns, UTC]`` Series; refuses values outside ``[MS_MIN, MS_MAX]``."""
    a = pd.Series(ms)
    if not pd.api.types.is_integer_dtype(a):
        raise StoreError(f"epoch-ms timestamps must be integers, got {a.dtype}")
    if len(a) and (a.min() < MS_MIN or a.max() > MS_MAX):
        raise StoreError(f"epoch-ms out of range [{MS_MIN:.0e}, {MS_MAX:.0e}] (seconds or microseconds by mistake?): "
                         f"min={a.min()} max={a.max()}")
    return pd.to_datetime(a.astype("int64"), unit="ms", utc=True).reset_index(drop=True)


def _coerce_col(s: pd.Series, col: Col, where: str) -> pd.Series:
    n = len(s)
    if col.kind == "str":
        vals = s.tolist()
        if any(not isinstance(v, str) for v in vals):
            raise StoreError(f"{where}: all values must be str (no nulls)")
        return pd.Series(vals, dtype=object)
    if col.kind == "bool":
        if n == 0:
            return pd.Series([], dtype=bool)
        if not pd.api.types.is_bool_dtype(s) or s.isna().any():
            raise StoreError(f"{where}: must be bool without nulls, got {s.dtype}")
        return s.astype(bool)
    if col.kind == "int":
        if n == 0:
            return pd.Series([], dtype="int64")
        if not pd.api.types.is_integer_dtype(s) or pd.api.types.is_bool_dtype(s):
            raise StoreError(f"{where}: must be an integer dtype, got {s.dtype}")
        return s.astype("int64")
    if col.kind == "float":
        if n == 0:
            return pd.Series([], dtype="float64")
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            raise StoreError(f"{where}: must be numeric, got {s.dtype}")
        return s.astype("float64")
    if col.kind == "ts":
        if n == 0:
            return pd.Series([], dtype="datetime64[ns, UTC]")
        if s.isna().all() and col.nullable:
            return pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]")
        if not isinstance(s.dtype, pd.DatetimeTZDtype):
            raise StoreError(f"{where}: must be tz-aware datetimes (UTC); got {s.dtype}. Convert epoch ms with "
                             "ms_to_utc; tz-naive times are refused as ambiguous")
        ts = s.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
        if ts.isna().any() and not col.nullable:
            raise StoreError(f"{where}: null timestamps are not allowed")
        nn = ts.dropna()
        if (nn != nn.dt.floor("ms")).any():
            raise StoreError(f"{where}: sub-millisecond timestamps are not supported")
        return ts.reset_index(drop=True)
    raise AssertionError(col.kind)


def _coerce(df: Any, spec: tuple[Col, ...], what: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise StoreError(f"{what}: expected a pandas DataFrame, got {type(df).__name__}")
    names = [c.name for c in spec]
    if df.columns.duplicated().any():
        raise StoreError(f"{what}: duplicate column names")
    missing = [n for n in names if n not in df.columns]
    extra = [str(c) for c in df.columns if c not in names]
    if missing or extra:
        raise StoreError(f"{what}: columns must be exactly {names}; missing={missing} unexpected={extra}")
    return pd.DataFrame({c.name: _coerce_col(df[c.name].reset_index(drop=True), c, f"{what}.{c.name}")
                         for c in spec}, columns=names)


def _to_table(frame: pd.DataFrame, spec: tuple[Col, ...]) -> pa.Table:
    arrays = []
    for c in spec:
        s = frame[c.name]
        if c.kind == "str":
            arrays.append(pa.array(s.tolist(), type=pa.string()))
        elif c.kind == "ts":
            arrays.append(pa.array(s, type=_ARROW["ts"], from_pandas=True))
        elif c.kind == "bool":
            arrays.append(pa.array(s.to_numpy(dtype=bool), type=pa.bool_()))
        elif c.kind == "int":
            arrays.append(pa.array(s.to_numpy(dtype="int64"), type=pa.int64()))
        else:
            arrays.append(pa.array(s.to_numpy(dtype="float64"), type=pa.float64(), from_pandas=True))
    return pa.Table.from_arrays(arrays, schema=_schema(spec))


def _from_table(table: pa.Table, spec: tuple[Col, ...], what: str) -> pd.DataFrame:
    expected = [(c.name, _ARROW[c.kind]) for c in spec]
    actual = [(f.name, f.type) for f in table.schema]
    if actual != expected:
        raise StoreError(f"{what}: unexpected schema {actual}, expected {expected}")
    out = {}
    for c in spec:
        col = table[c.name]
        if c.kind == "str":
            out[c.name] = pd.Series(col.to_pylist(), dtype=object)
        elif c.kind == "ts":
            out[c.name] = col.to_pandas().astype("datetime64[ns, UTC]").reset_index(drop=True)
        elif c.kind == "bool":
            out[c.name] = col.to_pandas().astype(bool).reset_index(drop=True)
        elif c.kind == "int":
            out[c.name] = col.to_pandas().astype("int64").reset_index(drop=True)
        else:
            out[c.name] = col.to_pandas().astype("float64").reset_index(drop=True)
    return pd.DataFrame(out, columns=[c.name for c in spec])


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise StoreError(msg)


def _ex(mask: np.ndarray, frame: pd.DataFrame, col: str = "ts", k: int = 5) -> str:
    return ", ".join(str(v) for v in frame.loc[mask, col].head(k).tolist())


def _ts_ms(s: pd.Series) -> np.ndarray:
    """Epoch ms (int64) of a tz-aware UTC datetime Series."""
    if not isinstance(s.dtype, pd.DatetimeTZDtype):
        raise StoreError(f"ts must be tz-aware UTC datetimes, got {s.dtype}")
    return (s.dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64") // 1_000_000).to_numpy()


def _check_ts_sorted_unique(frame: pd.DataFrame, what: str) -> np.ndarray:
    ms = _ts_ms(frame["ts"])
    if ms.size > 1:
        _require(bool(np.all(ms[1:] > ms[:-1])), f"{what}: ts must be strictly ascending (sorted, no duplicates)")
    return ms


# --------------------------------------------------------------------------------------------------------
# validators
# --------------------------------------------------------------------------------------------------------
def _validate_identity(df: pd.DataFrame) -> pd.DataFrame:
    what = "crypto_identity"
    _require(len(df) > 0, f"{what}: empty frame (no silent empties)")
    for sid, ex, sym in zip(df["sid"], df["exchange"], df["symbol"]):
        e, s = parse_sid(sid)
        _require(e == ex and s == sym, f"{what}: sid {sid!r} does not match exchange={ex!r} symbol={sym!r}")
    dup = df["sid"].duplicated(keep=False).to_numpy()
    _require(not dup.any(), f"{what}: sid must be unique, duplicates e.g. {_ex(dup, df, 'sid')}")
    bad = (~df["delisted"] & df["delist_ts"].notna()).to_numpy()
    _require(not bad.any(), f"{what}: delist_ts set on a sid that is not delisted: {_ex(bad, df, 'sid')}")
    return df.sort_values("sid", kind="stable").reset_index(drop=True)


def _validate_bars(df: pd.DataFrame, sid: str, interval: str) -> None:
    what = f"{bar_kind(interval)}[{sid}]"
    H = _interval_hours(interval)
    _require(len(df) > 0, f"{what}: empty frame (no silent empties)")
    ms = _check_ts_sorted_unique(df, what)
    bad = ms % (H * MS_PER_HOUR) != 0
    _require(not bad.any(), f"{what}: ts must be bar open times aligned to {interval} from the epoch (UTC); "
                            f"bad: {_ex(bad, df)}")
    px = df[["open", "high", "low", "close"]].to_numpy()
    bad = ~(np.isfinite(px) & (px > 0)).all(axis=1)
    _require(not bad.any(), f"{what}: prices must be finite and > 0; bad: {_ex(bad, df)}")
    o, h, l, c = px.T
    bad = ~((l <= np.minimum(o, c)) & (np.maximum(o, c) <= h))
    _require(not bad.any(), f"{what}: need low <= min(open, close) and max(open, close) <= high; bad: {_ex(bad, df)}")
    for col in ("volume", "turnover"):
        v = df[col].to_numpy()
        bad = ~(np.isfinite(v) & (v >= 0))
        _require(not bad.any(), f"{what}: {col} must be finite and >= 0; bad: {_ex(bad, df)}")
    n = df["n_sub"].to_numpy()
    bad = (n < 1) | (n > H)
    _require(not bad.any(), f"{what}: n_sub must be in 1..{H}; bad: {_ex(bad, df)}")
    bad = df["complete"].to_numpy() != (n == H)
    _require(not bad.any(), f"{what}: complete must equal (n_sub == {H}); bad: {_ex(bad, df)}")


def _validate_funding(df: pd.DataFrame, sid: str) -> None:
    what = f"funding[{sid}]"
    _require(len(df) > 0, f"{what}: empty frame (no silent empties)")
    _check_ts_sorted_unique(df, what)
    r = df["rate"].to_numpy()
    bad = ~np.isfinite(r)
    _require(not bad.any(), f"{what}: rate must be finite; bad: {_ex(bad, df)}")
    bad = np.abs(r) > labcfg.CRYPTO_FUNDING_ABS_MAX
    _require(not bad.any(), f"{what}: |rate| > {labcfg.CRYPTO_FUNDING_ABS_MAX} per settlement (unit error?); "
                            f"bad: {_ex(bad, df)}")


# --------------------------------------------------------------------------------------------------------
# public writers / readers
# --------------------------------------------------------------------------------------------------------
def write_identity(df: pd.DataFrame) -> Path:
    """Validate and atomically write ``crypto_identity.parquet`` (sorted by sid on disk)."""
    frame = _validate_identity(_coerce(df, IDENTITY_SPEC, "crypto_identity"))
    return _atomic_write_table(_to_table(frame, IDENTITY_SPEC), identity_path())


def read_identity() -> pd.DataFrame:
    """Read ``crypto_identity.parquet`` (raises ``StoreError`` if absent)."""
    return _from_table(_read_table(identity_path(), "crypto_identity"), IDENTITY_SPEC, "crypto_identity")


def validate_bars(sid: str, interval: str, df: pd.DataFrame) -> None:
    """Run every ``write_bars`` check without writing (dry runs). Raises ``StoreError``."""
    _validate_bars(_coerce(df, BARS_SPEC, f"{bar_kind(interval)}[{sid}]"), sid, interval)


def validate_funding(sid: str, df: pd.DataFrame) -> None:
    """Run every ``write_funding`` check without writing (dry runs). Raises ``StoreError``."""
    parse_sid(sid)
    _validate_funding(_coerce(df, FUNDING_SPEC, f"funding[{sid}]"), sid)


def write_bars(sid: str, interval: str, df: pd.DataFrame) -> Path:
    """Validate and atomically write the bars of ``sid`` at ``interval`` (see module docstring for the rules)."""
    path = bars_path(sid, interval)
    frame = _coerce(df, BARS_SPEC, f"{bar_kind(interval)}[{sid}]")
    _validate_bars(frame, sid, interval)
    return _atomic_write_table(_to_table(frame, BARS_SPEC), path)


def read_bars(sid: str, interval: str) -> pd.DataFrame:
    """Read the bars of ``sid`` at ``interval`` (raises ``StoreError`` if absent)."""
    what = f"{bar_kind(interval)}[{sid}]"
    return _from_table(_read_table(bars_path(sid, interval), what), BARS_SPEC, what)


def write_funding(sid: str, df: pd.DataFrame) -> Path:
    """Validate and atomically write the funding settlements of ``sid`` (positive rate = longs pay)."""
    path = funding_path(sid)
    frame = _coerce(df, FUNDING_SPEC, f"funding[{sid}]")
    _validate_funding(frame, sid)
    return _atomic_write_table(_to_table(frame, FUNDING_SPEC), path)


def read_funding(sid: str) -> pd.DataFrame:
    """Read the funding settlements of ``sid`` (raises ``StoreError`` if absent: no silent zero funding)."""
    return _from_table(_read_table(funding_path(sid), f"funding[{sid}]"), FUNDING_SPEC, f"funding[{sid}]")


def list_sids(kind: str = "bars_4h") -> list[str]:
    """Sorted sids that have a file of ``kind`` (``bars_1h|bars_4h|bars_1d|funding``); missing dir -> ``StoreError``."""
    if kind not in SID_KINDS:
        raise StoreError(f"kind must be one of {SID_KINDS}, got {kind!r}")
    d = root() / kind
    if not d.is_dir():
        raise StoreError(f"{kind} directory not found: {d}")
    return sorted(filename_to_sid(p.stem) for p in d.glob("*.parquet"))


# --------------------------------------------------------------------------------------------------------
# raw hourly input and resampling
# --------------------------------------------------------------------------------------------------------
def hourly_from_raw(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    """Raw exchange 1h klines (``ts`` epoch ms bar open, ``open, high, low, close, volume, turnover``) -> a frame in
    the bars schema with ``n_sub = 1, complete = True``. No row is dropped here (``clean_hourly`` does that)."""
    need = ["ts", "open", "high", "low", "close", "volume", "turnover"]
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise StoreError(f"raw hourly bars missing columns {missing}")
    if len(raw) == 0:
        raise StoreError("raw hourly bars: empty frame")
    out = pd.DataFrame({"ts": ms_to_utc(raw["ts"].to_numpy())})
    for c in need[1:]:
        out[c] = pd.to_numeric(raw[c], errors="raise").astype("float64").to_numpy()
    out["n_sub"] = np.ones(len(out), dtype=np.int64)
    out["complete"] = np.ones(len(out), dtype=bool)
    out["source"] = source
    return out


def clean_hourly(h1: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop hourly rows that break a bar rule (non-positive/NaN price, OHLC inconsistency, negative volume) and
    duplicated ``ts`` (all copies). Returns ``(clean frame sorted by ts, counts)``. A dropped hour makes its 4h/1d
    bucket incomplete; the counts must be reported by the caller (never dropped silently)."""
    df = h1.sort_values("ts", kind="stable").reset_index(drop=True)
    px = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        ok_px = (np.isfinite(px) & (px > 0)).all(axis=1)
        o, h, l, c = px.T
        ok_ohlc = (l <= np.minimum(o, c)) & (np.maximum(o, c) <= h)
        vol = df[["volume", "turnover"]].to_numpy(dtype=float)
        ok_vol = (np.isfinite(vol) & (vol >= 0)).all(axis=1)
    dup = df["ts"].duplicated(keep=False).to_numpy()
    keep = ok_px & ok_ohlc & ok_vol & ~dup
    counts = {"n_in": int(len(df)), "n_bad_price": int((~ok_px).sum()),
              "n_bad_ohlc": int((ok_px & ~ok_ohlc).sum()), "n_bad_volume": int((~ok_vol).sum()),
              "n_duplicate_ts": int(dup.sum()), "n_dropped": int((~keep).sum())}
    if counts["n_dropped"]:
        log.warning("clean_hourly: dropped %d of %d rows (%s)", counts["n_dropped"], counts["n_in"], counts)
    return df.loc[keep].reset_index(drop=True), counts


def resample_hourly(h1: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Aggregate hourly bars (bars schema, ``n_sub == 1``) into ``interval`` bars aligned from the epoch (UTC).

    Bucket of an hourly bar opening at ``ts``: ``floor(ts / H) * H`` (H = 4h -> 00/04/08/... UTC, 24h -> 00:00 UTC).
    Per bucket: ``open`` = open of the earliest present hour, ``close`` = close of the latest present hour,
    ``high``/``low`` = max/min, ``volume``/``turnover`` = sums, ``n_sub`` = number of present hours,
    ``complete = (n_sub == H)``. Only buckets with at least one hour appear. Incomplete buckets (a missing hour, a
    listing in the middle of a bucket, a trailing bucket that is still forming) are flagged, never dropped and never
    filled. Input must be hour-aligned, strictly ascending; anything else raises ``StoreError``.
    """
    H = _interval_hours(interval)
    need = list(BARS_COLUMNS)
    if [c for c in need if c not in h1.columns]:
        raise StoreError(f"resample_hourly: input needs columns {need}")
    if len(h1) == 0:
        raise StoreError("resample_hourly: empty input")
    ms = _ts_ms(h1["ts"])
    if not np.all(ms % MS_PER_HOUR == 0):
        raise StoreError("resample_hourly: hourly ts must be aligned to whole hours")
    if ms.size > 1 and not np.all(ms[1:] > ms[:-1]):
        raise StoreError("resample_hourly: hourly ts must be strictly ascending")
    if (h1["n_sub"].to_numpy() != 1).any():
        raise StoreError("resample_hourly: input must be native hourly bars (n_sub == 1)")
    if H == 1:
        return h1[need].reset_index(drop=True).copy()
    step = H * MS_PER_HOUR
    bucket = (ms // step) * step
    starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    ends = np.r_[starts[1:], ms.size] - 1
    o = h1["open"].to_numpy(dtype=float)
    hi = h1["high"].to_numpy(dtype=float)
    lo = h1["low"].to_numpy(dtype=float)
    c = h1["close"].to_numpy(dtype=float)
    out = pd.DataFrame({
        "ts": pd.to_datetime(bucket[starts], unit="ms", utc=True),
        "open": o[starts], "high": np.maximum.reduceat(hi, starts), "low": np.minimum.reduceat(lo, starts),
        "close": c[ends],
        "volume": np.add.reduceat(h1["volume"].to_numpy(dtype=float), starts),
        "turnover": np.add.reduceat(h1["turnover"].to_numpy(dtype=float), starts),
        "n_sub": (ends - starts + 1).astype(np.int64),
    })
    out["complete"] = out["n_sub"].to_numpy() == H
    src = h1["source"].astype(str).to_numpy()
    out["source"] = [f"{s}|resampled_1h" for s in src[starts]]
    return out[need]


def funding_from_raw(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    """Raw funding (``ts`` epoch ms settlement time, ``rate`` fraction per settlement) -> funding schema frame."""
    for c in ("ts", "rate"):
        if c not in raw.columns:
            raise StoreError(f"raw funding missing column {c!r}")
    if len(raw) == 0:
        raise StoreError("raw funding: empty frame")
    return pd.DataFrame({"ts": ms_to_utc(raw["ts"].to_numpy()),
                         "rate": pd.to_numeric(raw["rate"], errors="raise").astype("float64").to_numpy(),
                         "source": source})


# --------------------------------------------------------------------------------------------------------
# manifest / snapshot id (same hashing as lab.store, over the crypto root only)
# --------------------------------------------------------------------------------------------------------
def _scan_files() -> dict[str, Path]:
    r = root()
    if not r.is_dir():
        return {}
    return {p.relative_to(r).as_posix(): p for p in sorted(r.rglob("*.parquet")) if p.is_file()}


def write_manifest() -> str:
    """Hash every parquet file under the crypto root, write ``MANIFEST.json`` atomically, return the ``snapshot_id``."""
    files = _scan_files()
    if not files:
        raise StoreError(f"no parquet files under {root()}: refusing to write an empty manifest")
    entries = {}
    for rel, p in files.items():
        entries[rel] = {"sha256": _sha256_file(p), "size": p.stat().st_size,
                        "rows": pq.ParquetFile(p).metadata.num_rows}
    snap = snapshot_id_from_hashes({k: v["sha256"] for k, v in entries.items()})
    doc = {"version": MANIFEST_VERSION, "snapshot_id": snap, "data_grade": labcfg.read_crypto_data_grade(),
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": entries}
    path = manifest_path()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    log.info("crypto manifest written: %d files, snapshot_id=%s", len(entries), snap)
    return snap


def read_manifest() -> dict:
    """Read the crypto ``MANIFEST.json`` (raises ``StoreError`` if absent or malformed)."""
    path = manifest_path()
    if not path.is_file():
        raise StoreError(f"crypto manifest not found: {path} (run write_manifest())")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreError(f"cannot read crypto manifest {path}: {exc}") from exc
    if not isinstance(doc, dict) or "snapshot_id" not in doc or not isinstance(doc.get("files"), dict):
        raise StoreError(f"malformed crypto manifest {path}")
    return doc


def verify_manifest() -> list[str]:
    """Relative paths changed, added or removed since ``write_manifest()`` (empty list = unchanged)."""
    rec = {rel: e["sha256"] for rel, e in read_manifest()["files"].items()}
    files = _scan_files()
    changed = {rel for rel, p in files.items() if rel in rec and _sha256_file(p) != rec[rel]}
    return sorted(changed | (set(files) - set(rec)) | (set(rec) - set(files)))
