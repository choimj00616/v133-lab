"""On-disk parquet store for the lab (SPEC section 2).

Layout under ``labcfg.data_dir()``::

    identity.parquet   tickers.parquet
    bars/<file>.parquet   events/<file>.parquet   shares/<file>.parquet   fundamentals/<file>.parquet
    sic.parquet (static, current SIC code per sid; NOT point-in-time)
    MANIFEST.json

``<file>`` is the security id percent-encoded (``urllib.parse.quote(sid, safe='')``) so that ids such as
``US:0000320193:COM`` are legal file names on Windows. ``list_sids`` decodes them again.

Date and time conventions
-------------------------
* On disk every date column is pyarrow ``date32`` (no time part): ``date``, ``asof``, ``period_end``,
  ``first_date``, ``last_date``, ``delist_date``, ``from_date``, ``to_date``.
* Readers return pandas frames in which these columns have dtype ``datetime64[ns]``, normalized (time 00:00,
  tz-naive); missing values are ``NaT``. Writers accept ``datetime64`` (tz-naive, midnight only),
  ``datetime.date`` objects or ISO strings and reject anything with a time-of-day part.
* ``fetched_at`` is stored as ``timestamp[us, tz=UTC]`` and read back as ``datetime64[ns, UTC]``
  (tz-naive input is interpreted as UTC).
* Prices are as-traded, unadjusted, in the listing currency per share; volume is shares per day.
  Bar dates are exchange trading dates; the data of day ``t`` is only known after the close of ``t``.

Guarantees
----------
* Writers validate schema (exact column set), dtypes, sort order, duplicates and the OHLCV rules; a failure
  raises ``StoreError`` and writes nothing. Writes are atomic (temp file in the target directory, fsync,
  ``os.replace``): a crash or a failing write leaves the previous file intact.
* Readers raise ``StoreError`` for a missing/corrupt file, except ``read_events``/``read_shares``/``read_fundamentals`` which return
  an empty frame with the right columns when the file is absent (a security may have no events/shares).
  Readers check the schema but not the content rules, so ``lab.qa`` can inspect files that bypassed the writer.
* ``identity`` and ``tickers`` are written in canonical order (sorted by key) so the file bytes do not depend
  on input order; ``bars``/``events``/``shares`` must already be sorted by the writer's caller.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lab import labcfg

log = logging.getLogger(__name__)

MANIFEST_NAME = "MANIFEST.json"
MANIFEST_VERSION = 1
DELIST_REASONS: tuple[str, ...] = ("acquired", "bankrupt", "other", "unknown", "")
EVENT_KINDS: tuple[str, ...] = ("split", "dividend")
SID_KINDS: tuple[str, ...] = ("bars", "events", "shares", "fundamentals")

#: Canonical fundamentals concepts (``fundamentals.concept``). The us-gaap tag mapping that produces them lives in
#: ``lab.collectors.fundamentals.CONCEPT_MAP``. All are monetary amounts in ``unit`` (an ISO currency code, as
#: reported -- no FX conversion). Instant concepts have ``period_start = NaT``; flow concepts carry the start.
FUND_INSTANT_CONCEPTS: tuple[str, ...] = (
    "total_assets", "total_liabilities", "liabilities_and_equity", "book_equity", "cash",
    "current_assets", "current_liabilities", "debt_total", "debt_long_term_total", "debt_long_term_noncurrent",
    "debt_long_term_current", "debt_current", "short_term_borrowings",
)
FUND_FLOW_CONCEPTS: tuple[str, ...] = (
    "revenue", "cost_of_revenue", "gross_profit", "operating_income", "net_income", "operating_cash_flow",
    "capex", "depreciation_amortization", "sga_expense", "interest_expense",
)
FUND_CONCEPTS: tuple[str, ...] = FUND_INSTANT_CONCEPTS + FUND_FLOW_CONCEPTS
#: ``fiscal_period`` vocabulary. Instants: Q1/Q2/Q3 (fiscal quarter-end balance) and FY (fiscal year-end balance).
#: Flows: Q1..Q4 (3-month quarter), 6M / 9M (fiscal year-to-date ending at Q2 / Q3), FY (12-month fiscal year).
FUND_PERIODS_INSTANT: tuple[str, ...] = ("Q1", "Q2", "Q3", "FY")
FUND_PERIODS_FLOW: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4", "6M", "9M", "FY")
#: Sort order (and uniqueness key) of a fundamentals file.
FUND_KEY: tuple[str, ...] = ("asof", "concept", "period_end", "fiscal_period", "unit", "accn")


class StoreError(Exception):
    """Missing or invalid store data. The store never returns a silent empty result."""


# --------------------------------------------------------------------------------------------------------
# schema description
# --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Col:
    """One column: ``kind`` in ``str|date|bool|float|ts``; ``nullable`` allows nulls (dates only)."""

    name: str
    kind: str
    nullable: bool = False


IDENTITY_SPEC: tuple[Col, ...] = (
    Col("sid", "str"), Col("name", "str"), Col("first_date", "date"), Col("last_date", "date"),
    Col("delisted", "bool"), Col("delist_date", "date", True), Col("delist_reason", "str"), Col("source", "str"),
)
TICKERS_SPEC: tuple[Col, ...] = (
    Col("sid", "str"), Col("ticker", "str"), Col("exchange", "str"), Col("from_date", "date"),
    Col("to_date", "date", True),
)
BARS_SPEC: tuple[Col, ...] = (
    Col("date", "date"), Col("open", "float"), Col("high", "float"), Col("low", "float"), Col("close", "float"),
    Col("volume", "float"), Col("source", "str"), Col("fetched_at", "ts"),
)
EVENTS_SPEC: tuple[Col, ...] = (Col("date", "date"), Col("kind", "str"), Col("value", "float"))
SHARES_SPEC: tuple[Col, ...] = (
    Col("asof", "date"), Col("period_end", "date"), Col("shares", "float"), Col("source", "str"),
)

IDENTITY_COLUMNS = tuple(c.name for c in IDENTITY_SPEC)
TICKERS_COLUMNS = tuple(c.name for c in TICKERS_SPEC)
BARS_COLUMNS = tuple(c.name for c in BARS_SPEC)
EVENTS_COLUMNS = tuple(c.name for c in EVENTS_SPEC)
FUND_SPEC: tuple[Col, ...] = (
    Col("asof", "date"), Col("period_start", "date", True), Col("period_end", "date"), Col("fiscal_period", "str"),
    Col("concept", "str"), Col("value", "float"), Col("unit", "str"), Col("form", "str"), Col("accn", "str"),
    Col("source", "str"),
)
SIC_SPEC: tuple[Col, ...] = (
    Col("sid", "str"), Col("cik", "str"), Col("sic", "str"), Col("sic_description", "str"), Col("source", "str"),
    Col("fetched_at", "ts"),
)

SHARES_COLUMNS = tuple(c.name for c in SHARES_SPEC)
FUND_COLUMNS = tuple(c.name for c in FUND_SPEC)
SIC_COLUMNS = tuple(c.name for c in SIC_SPEC)

_ARROW_TYPE = {
    "str": pa.string(), "date": pa.date32(), "bool": pa.bool_(), "float": pa.float64(),
    "ts": pa.timestamp("us", tz="UTC"),
}


def _schema(spec: tuple[Col, ...]) -> pa.Schema:
    return pa.schema([pa.field(c.name, _ARROW_TYPE[c.kind], nullable=(c.nullable or c.kind == "float"))
                      for c in spec])


# --------------------------------------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------------------------------------
def sid_to_filename(sid: str) -> str:
    """Return the file stem used for ``sid`` (percent-encoded, Windows-safe)."""
    return quote(sid, safe="")


def filename_to_sid(stem: str) -> str:
    """Inverse of ``sid_to_filename``."""
    return unquote(stem)


def identity_path() -> Path:
    """Path of ``identity.parquet`` under the current data dir."""
    return labcfg.data_dir() / "identity.parquet"


def tickers_path() -> Path:
    """Path of ``tickers.parquet`` under the current data dir."""
    return labcfg.data_dir() / "tickers.parquet"


def bars_path(sid: str) -> Path:
    """Path of ``bars/<sid>.parquet``."""
    return labcfg.data_dir() / "bars" / f"{sid_to_filename(_check_sid(sid))}.parquet"


def events_path(sid: str) -> Path:
    """Path of ``events/<sid>.parquet``."""
    return labcfg.data_dir() / "events" / f"{sid_to_filename(_check_sid(sid))}.parquet"


def shares_path(sid: str) -> Path:
    """Path of ``shares/<sid>.parquet``."""
    return labcfg.data_dir() / "shares" / f"{sid_to_filename(_check_sid(sid))}.parquet"


def fundamentals_path(sid: str) -> Path:
    """Path of ``fundamentals/<sid>.parquet``."""
    return labcfg.data_dir() / "fundamentals" / f"{sid_to_filename(_check_sid(sid))}.parquet"


def sic_path() -> Path:
    """Path of ``sic.parquet`` under the current data dir."""
    return labcfg.data_dir() / "sic.parquet"


def manifest_path() -> Path:
    """Path of ``MANIFEST.json``."""
    return labcfg.data_dir() / MANIFEST_NAME


def _check_sid(sid: Any) -> str:
    if not isinstance(sid, str) or not sid.strip() or sid != sid.strip():
        raise StoreError(f"invalid sid {sid!r}: must be a non-empty string without surrounding whitespace")
    return sid


# --------------------------------------------------------------------------------------------------------
# coercion: DataFrame <-> typed frame <-> arrow table
# --------------------------------------------------------------------------------------------------------
def _coerce_col(s: pd.Series, col: Col, what: str) -> pd.Series:
    where = f"{what}.{col.name}"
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
            raise StoreError(f"{where}: must be bool dtype without nulls, got {s.dtype}")
        return s.astype(bool)
    if col.kind == "float":
        if n == 0:
            return pd.Series([], dtype="float64")
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            raise StoreError(f"{where}: must be numeric, got {s.dtype}")
        return s.astype("float64")
    if col.kind == "date":
        if n == 0:
            return pd.Series([], dtype="datetime64[ns]")
        if pd.api.types.is_datetime64_any_dtype(s):
            ts = s
        elif s.dtype == object or pd.api.types.is_string_dtype(s):
            try:
                ts = pd.to_datetime(s, errors="raise")
            except (ValueError, TypeError) as exc:
                raise StoreError(f"{where}: cannot parse as dates ({exc})") from exc
        else:
            raise StoreError(f"{where}: must be date-like, got {s.dtype}")
        if getattr(ts.dt, "tz", None) is not None:
            raise StoreError(f"{where}: timezone-aware timestamps are not accepted (use exchange dates)")
        try:
            ts = ts.astype("datetime64[ns]")
        except (OverflowError, pd.errors.OutOfBoundsDatetime) as exc:
            raise StoreError(f"{where}: date out of range") from exc
        if ts.isna().any() and not col.nullable:
            raise StoreError(f"{where}: null dates are not allowed")
        nn = ts.dropna()
        if (nn != nn.dt.normalize()).any():
            raise StoreError(f"{where}: values must be pure dates (no time-of-day part)")
        return ts
    if col.kind == "ts":
        if n == 0:
            return pd.Series([], dtype="datetime64[ns, UTC]")
        if not (pd.api.types.is_datetime64_any_dtype(s) or s.dtype == object or pd.api.types.is_string_dtype(s)):
            raise StoreError(f"{where}: must be timestamp-like, got {s.dtype}")
        try:
            ts = pd.to_datetime(s, utc=True, errors="raise")
        except (ValueError, TypeError) as exc:
            raise StoreError(f"{where}: cannot parse as timestamps ({exc})") from exc
        if ts.isna().any():
            raise StoreError(f"{where}: null timestamps are not allowed")
        return ts.dt.floor("us").astype("datetime64[ns, UTC]")
    raise AssertionError(col.kind)


def _coerce(df: Any, spec: tuple[Col, ...], what: str) -> pd.DataFrame:
    """Type-coerce ``df`` to ``spec`` (exact column set, dtypes, nullability); no business rules."""
    if not isinstance(df, pd.DataFrame):
        raise StoreError(f"{what}: expected a pandas DataFrame, got {type(df).__name__}")
    names = [c.name for c in spec]
    if df.columns.duplicated().any():
        raise StoreError(f"{what}: duplicate column names")
    missing = [n for n in names if n not in df.columns]
    extra = [str(c) for c in df.columns if c not in names]
    if missing or extra:
        raise StoreError(f"{what}: columns must be exactly {names}; missing={missing} unexpected={extra}")
    out = {c.name: _coerce_col(df[c.name].reset_index(drop=True), c, what) for c in spec}
    return pd.DataFrame(out, columns=names)


def _to_table(frame: pd.DataFrame, spec: tuple[Col, ...]) -> pa.Table:
    arrays = []
    for c in spec:
        s = frame[c.name]
        if c.kind == "str":
            arrays.append(pa.array(s.tolist(), type=pa.string()))
        elif c.kind == "date":
            arrays.append(pa.array(s.values.astype("datetime64[D]"), type=pa.date32(), from_pandas=True))
        elif c.kind == "bool":
            arrays.append(pa.array(s.to_numpy(dtype=bool), type=pa.bool_()))
        elif c.kind == "float":
            arrays.append(pa.array(s.to_numpy(dtype="float64"), type=pa.float64(), from_pandas=True))
        else:
            arrays.append(pa.array(s, type=_ARROW_TYPE["ts"], from_pandas=True))
    return pa.Table.from_arrays(arrays, schema=_schema(spec))


def _empty_frame(spec: tuple[Col, ...]) -> pd.DataFrame:
    return _coerce(pd.DataFrame({c.name: [] for c in spec}), spec, "empty")


def _from_table(table: pa.Table, spec: tuple[Col, ...], what: str) -> pd.DataFrame:
    expected = [(c.name, _ARROW_TYPE[c.kind]) for c in spec]
    actual = [(f.name, f.type) for f in table.schema]
    if actual != expected:
        raise StoreError(f"{what}: unexpected schema {actual}, expected {expected}")
    out: dict[str, pd.Series] = {}
    for c in spec:
        col = table[c.name]
        if c.kind == "str":
            out[c.name] = pd.Series(col.to_pylist(), dtype=object)
        elif c.kind == "date":
            out[c.name] = col.to_pandas(date_as_object=False).astype("datetime64[ns]").reset_index(drop=True)
        elif c.kind == "bool":
            out[c.name] = col.to_pandas().astype(bool).reset_index(drop=True)
        elif c.kind == "float":
            out[c.name] = col.to_pandas().astype("float64").reset_index(drop=True)
        else:
            out[c.name] = col.to_pandas().astype("datetime64[ns, UTC]").reset_index(drop=True)
    return pd.DataFrame(out, columns=[c.name for c in spec])


# --------------------------------------------------------------------------------------------------------
# file I/O
# --------------------------------------------------------------------------------------------------------
def _atomic_write_table(table: pa.Table, path: Path) -> Path:
    """Write ``table`` to ``path`` atomically (temp file + fsync + ``os.replace``). Removes the temp on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        pq.write_table(table, tmp, compression="zstd")
        with open(tmp, "rb+") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        raise StoreError(f"cannot write {path}: {exc}") from exc
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def _read_table(path: Path, what: str) -> pa.Table:
    if not path.is_file():
        raise StoreError(f"{what}: file not found: {path}")
    try:
        return pq.ParquetFile(path).read()
    except (OSError, pa.ArrowException) as exc:
        raise StoreError(f"{what}: cannot read {path}: {exc}") from exc


def _examples(mask: np.ndarray, frame: pd.DataFrame, col: str, k: int = 5) -> str:
    vals = frame.loc[mask, col].head(k).tolist()
    return ", ".join(str(v)[:10] if isinstance(v, pd.Timestamp) else str(v) for v in vals)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise StoreError(msg)


def _check_sorted_unique(frame: pd.DataFrame, keys: list[str], what: str) -> None:
    dup = frame.duplicated(subset=keys, keep=False).to_numpy()
    _require(not dup.any(), f"{what}: duplicate {keys} rows, e.g. {_examples(dup, frame, keys[0])}")
    if len(frame) > 1:
        ordered = frame.sort_values(keys, kind="stable").index.equals(frame.index)
        _require(ordered, f"{what}: rows must be sorted ascending by {keys}")


# --------------------------------------------------------------------------------------------------------
# validators (business rules)
# --------------------------------------------------------------------------------------------------------
def _validate_identity(df: pd.DataFrame) -> pd.DataFrame:
    what = "identity"
    for sid in df["sid"]:
        _check_sid(sid)
    dup = df["sid"].duplicated(keep=False).to_numpy()
    _require(not dup.any(), f"{what}: sid must be unique, duplicates e.g. {_examples(dup, df, 'sid')}")
    bad = ~df["delist_reason"].isin(DELIST_REASONS).to_numpy()
    _require(not bad.any(), f"{what}: delist_reason must be in {DELIST_REASONS}, got {_examples(bad, df, 'delist_reason')}")
    bad = (df["last_date"] < df["first_date"]).to_numpy()
    _require(not bad.any(), f"{what}: last_date < first_date for {_examples(bad, df, 'sid')}")
    return df.sort_values("sid", kind="stable").reset_index(drop=True)


def _validate_tickers(df: pd.DataFrame) -> pd.DataFrame:
    what = "tickers"
    for sid in df["sid"]:
        _check_sid(sid)
    bad = (df["ticker"].str.strip() == "").to_numpy()
    _require(not bad.any(), f"{what}: empty ticker for {_examples(bad, df, 'sid')}")
    bad = (df["to_date"].notna() & (df["to_date"] < df["from_date"])).to_numpy()
    _require(not bad.any(), f"{what}: to_date < from_date for {_examples(bad, df, 'sid')}")
    dup = df.duplicated(subset=["sid", "ticker", "from_date"], keep=False).to_numpy()
    _require(not dup.any(), f"{what}: duplicate (sid, ticker, from_date) rows, e.g. {_examples(dup, df, 'sid')}")
    return df.sort_values(["sid", "from_date", "ticker"], kind="stable").reset_index(drop=True)


def _validate_bars(df: pd.DataFrame, sid: str) -> None:
    what = f"bars[{sid}]"
    _require(len(df) > 0, f"{what}: empty frame (no silent empties)")
    _check_sorted_unique(df, ["date"], what)
    px = df[["open", "high", "low", "close"]].to_numpy()
    bad = ~(np.isfinite(px) & (px > 0)).all(axis=1)
    _require(not bad.any(), f"{what}: prices must be finite and > 0; bad dates {_examples(bad, df, 'date')}")
    o, h, l, c = px[:, 0], px[:, 1], px[:, 2], px[:, 3]
    bad = ~((l <= np.minimum(o, c)) & (np.maximum(o, c) <= h))
    _require(not bad.any(),
             f"{what}: need low <= min(open, close) and max(open, close) <= high; bad dates {_examples(bad, df, 'date')}")
    v = df["volume"].to_numpy()
    bad = ~(np.isfinite(v) & (v >= 0))
    _require(not bad.any(), f"{what}: volume must be finite and >= 0; bad dates {_examples(bad, df, 'date')}")


def _validate_events(df: pd.DataFrame, sid: str) -> None:
    what = f"events[{sid}]"
    bad = ~df["kind"].isin(EVENT_KINDS).to_numpy()
    _require(not bad.any(), f"{what}: kind must be in {EVENT_KINDS}, got {_examples(bad, df, 'kind')}")
    val = df["value"].to_numpy()
    bad = ~(np.isfinite(val) & (val > 0))
    _require(not bad.any(), f"{what}: value must be finite and > 0 (split ratio / cash per share); "
                            f"bad rows {_examples(bad, df, 'date')}")
    _check_sorted_unique(df, ["date", "kind"], what)


def _validate_shares(df: pd.DataFrame, sid: str) -> None:
    what = f"shares[{sid}]"
    val = df["shares"].to_numpy()
    bad = ~(np.isfinite(val) & (val > 0))
    _require(not bad.any(), f"{what}: shares must be finite and > 0; bad asof {_examples(bad, df, 'asof')}")
    _check_sorted_unique(df, ["asof", "period_end"], what)


def _validate_fundamentals(df: pd.DataFrame, sid: str) -> None:
    what = f"fundamentals[{sid}]"
    bad = ~df["concept"].isin(FUND_CONCEPTS).to_numpy()
    _require(not bad.any(), f"{what}: concept must be one of FUND_CONCEPTS, got {_examples(bad, df, 'concept')}")
    bad = ~np.isfinite(df["value"].to_numpy())
    _require(not bad.any(), f"{what}: value must be finite (may be negative); bad asof {_examples(bad, df, 'asof')}")
    instant = df["concept"].isin(FUND_INSTANT_CONCEPTS).to_numpy()
    has_start = df["period_start"].notna().to_numpy()
    bad = instant & has_start
    _require(not bad.any(), f"{what}: instant concepts need period_start = null; {_examples(bad, df, 'concept')}")
    bad = ~instant & ~has_start
    _require(not bad.any(), f"{what}: flow concepts need a period_start; {_examples(bad, df, 'concept')}")
    fp = df["fiscal_period"]
    bad = ((instant & ~fp.isin(FUND_PERIODS_INSTANT).to_numpy())
           | (~instant & ~fp.isin(FUND_PERIODS_FLOW).to_numpy()))
    _require(not bad.any(), f"{what}: fiscal_period not allowed for the concept kind: "
                            f"{_examples(bad, df, 'fiscal_period')}")
    bad = has_start & (df["period_start"] > df["period_end"]).to_numpy()
    _require(not bad.any(), f"{what}: period_start > period_end at {_examples(bad, df, 'period_end')}")
    bad = (df["asof"] < df["period_end"]).to_numpy()
    _require(not bad.any(), f"{what}: asof < period_end (look-ahead) at {_examples(bad, df, 'asof')}")
    for col in ("unit", "form", "accn", "source"):
        bad = (df[col].str.strip() == "").to_numpy(dtype=bool)
        _require(not bad.any(), f"{what}: empty {col} at {_examples(bad, df, 'asof')}")
    _check_sorted_unique(df, list(FUND_KEY), what)


def _validate_sic(df: pd.DataFrame) -> pd.DataFrame:
    what = "sic"
    for sid in df["sid"]:
        _check_sid(sid)
    dup = df["sid"].duplicated(keep=False).to_numpy()
    _require(not dup.any(), f"{what}: sid must be unique, duplicates e.g. {_examples(dup, df, 'sid')}")
    bad = ~df["cik"].str.fullmatch(r"\d{10}").to_numpy(dtype=bool)
    _require(not bad.any(), f"{what}: cik must be 10 digits, got {_examples(bad, df, 'cik')}")
    bad = ~(df["sic"].str.fullmatch(r"\d{4}") | (df["sic"] == "")).to_numpy(dtype=bool)
    _require(not bad.any(), f"{what}: sic must be 4 digits or '' (unknown), got {_examples(bad, df, 'sic')}")
    return df.sort_values("sid", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------
# public writers / readers
# --------------------------------------------------------------------------------------------------------
def write_identity(df: pd.DataFrame) -> Path:
    """Validate and atomically write ``identity.parquet`` (one row per sid, sorted by sid on disk)."""
    frame = _validate_identity(_coerce(df, IDENTITY_SPEC, "identity"))
    _require(len(frame) > 0, "identity: empty frame (no silent empties)")
    return _atomic_write_table(_to_table(frame, IDENTITY_SPEC), identity_path())


def read_identity() -> pd.DataFrame:
    """Read ``identity.parquet``; dates are ``datetime64[ns]`` (``NaT`` for null ``delist_date``)."""
    return _from_table(_read_table(identity_path(), "identity"), IDENTITY_SPEC, "identity")


def write_tickers(df: pd.DataFrame) -> Path:
    """Validate and atomically write ``tickers.parquet`` (sorted by sid, from_date, ticker on disk)."""
    frame = _validate_tickers(_coerce(df, TICKERS_SPEC, "tickers"))
    _require(len(frame) > 0, "tickers: empty frame (no silent empties)")
    return _atomic_write_table(_to_table(frame, TICKERS_SPEC), tickers_path())


def read_tickers() -> pd.DataFrame:
    """Read ``tickers.parquet``; ``to_date`` is ``NaT`` while the ticker is still open."""
    return _from_table(_read_table(tickers_path(), "tickers"), TICKERS_SPEC, "tickers")


def write_bars(sid: str, df: pd.DataFrame) -> Path:
    """Validate and atomically write the as-traded daily bars of ``sid``.

    Rules: exact columns, one row per date sorted ascending, prices finite and > 0,
    ``low <= min(open, close)``, ``max(open, close) <= high``, ``volume >= 0``. Raises ``StoreError`` otherwise.
    """
    path = bars_path(sid)
    frame = _coerce(df, BARS_SPEC, f"bars[{sid}]")
    _validate_bars(frame, sid)
    return _atomic_write_table(_to_table(frame, BARS_SPEC), path)


def read_bars(sid: str) -> pd.DataFrame:
    """Read the bars of ``sid`` (raises ``StoreError`` if absent). ``date`` is ``datetime64[ns]`` normalized."""
    return _from_table(_read_table(bars_path(sid), f"bars[{sid}]"), BARS_SPEC, f"bars[{sid}]")


def write_events(sid: str, df: pd.DataFrame) -> Path:
    """Validate and atomically write corporate actions of ``sid`` (an empty frame is allowed).

    ``split`` value = new shares per old share (4.0 for 4-for-1, 0.1 for 1-for-10 reverse); ``dividend`` value =
    cash per share in as-traded terms on the ex-date. Rows sorted by (date, kind), unique per (date, kind).
    """
    path = events_path(sid)
    frame = _coerce(df, EVENTS_SPEC, f"events[{sid}]")
    _validate_events(frame, sid)
    return _atomic_write_table(_to_table(frame, EVENTS_SPEC), path)


def read_events(sid: str) -> pd.DataFrame:
    """Read the events of ``sid``; an absent file gives an empty frame with the right columns."""
    path = events_path(sid)
    if not path.exists():
        return _empty_frame(EVENTS_SPEC)
    return _from_table(_read_table(path, f"events[{sid}]"), EVENTS_SPEC, f"events[{sid}]")


def write_shares(sid: str, df: pd.DataFrame) -> Path:
    """Validate and atomically write shares-outstanding observations of ``sid`` (an empty frame is allowed).

    ``asof`` is the date the number became public (point-in-time key). Rows sorted by (asof, period_end).
    The ``asof >= period_end`` rule is a QA finding, not a writer error.
    """
    path = shares_path(sid)
    frame = _coerce(df, SHARES_SPEC, f"shares[{sid}]")
    _validate_shares(frame, sid)
    return _atomic_write_table(_to_table(frame, SHARES_SPEC), path)


def read_shares(sid: str) -> pd.DataFrame:
    """Read the shares observations of ``sid``; an absent file gives an empty frame with the right columns."""
    path = shares_path(sid)
    if not path.exists():
        return _empty_frame(SHARES_SPEC)
    return _from_table(_read_table(path, f"shares[{sid}]"), SHARES_SPEC, f"shares[{sid}]")


def write_fundamentals(sid: str, df: pd.DataFrame) -> Path:
    """Validate and atomically write the point-in-time fundamentals of ``sid`` (an empty frame is allowed).

    One row per (fact, filing): ``asof`` = filing date (the day the value became public; EDGAR acceptance can be
    after the close, so a decision on day ``t`` should use ``asof <= t-1``), ``period_start`` (null for instant
    concepts), ``period_end``, ``fiscal_period`` (``FUND_PERIODS_*``), ``concept`` (``FUND_CONCEPTS``),
    ``value`` (finite, may be negative), ``unit`` (currency as reported), ``form`` (10-K, 10-Q/A, ...),
    ``accn`` (accession number of the filing), ``source`` (original XBRL tag, e.g. ``us-gaap:Revenues``).
    A restated value is a separate row with a later ``asof``; nothing is overwritten. Rows sorted and unique by
    ``FUND_KEY``; ``asof < period_end`` is an error.
    """
    path = fundamentals_path(sid)
    frame = _coerce(df, FUND_SPEC, f"fundamentals[{sid}]")
    _validate_fundamentals(frame, sid)
    return _atomic_write_table(_to_table(frame, FUND_SPEC), path)


def read_fundamentals(sid: str) -> pd.DataFrame:
    """Read the fundamentals of ``sid``; an absent file gives an empty frame with the right columns."""
    path = fundamentals_path(sid)
    if not path.exists():
        return _empty_frame(FUND_SPEC)
    return _from_table(_read_table(path, f"fundamentals[{sid}]"), FUND_SPEC, f"fundamentals[{sid}]")


def write_sic(df: pd.DataFrame) -> Path:
    """Validate and atomically write ``sic.parquet`` (one row per sid, sorted by sid on disk).

    ``sic`` is the CURRENT SEC submissions value (4 digits; ``''`` = unknown, which must never be read as
    "not financial"); it is not point-in-time. ``fetched_at`` = when the source document was downloaded.
    """
    frame = _validate_sic(_coerce(df, SIC_SPEC, "sic"))
    _require(len(frame) > 0, "sic: empty frame (no silent empties)")
    return _atomic_write_table(_to_table(frame, SIC_SPEC), sic_path())


def read_sic() -> pd.DataFrame:
    """Read ``sic.parquet`` (raises ``StoreError`` if absent)."""
    return _from_table(_read_table(sic_path(), "sic"), SIC_SPEC, "sic")


def list_sids(kind: str = "bars") -> list[str]:
    """Return the sorted sids that have a file of ``kind`` (``'bars'|'events'|'shares'|'fundamentals'``).

    A missing ``bars`` directory raises ``StoreError`` (a store without bars is unusable); a missing
    ``events``/``shares``/``fundamentals`` directory gives ``[]`` (securities may have none).
    """
    if kind not in SID_KINDS:
        raise StoreError(f"kind must be one of {SID_KINDS}, got {kind!r}")
    d = labcfg.data_dir() / kind
    if not d.is_dir():
        if kind == "bars":
            raise StoreError(f"bars directory not found: {d}")
        return []
    return sorted(filename_to_sid(p.stem) for p in d.glob("*.parquet"))


# --------------------------------------------------------------------------------------------------------
# manifest / snapshot id
# --------------------------------------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scan_files() -> dict[str, Path]:
    """Relative posix path -> absolute path of every ``*.parquet`` under the data dir (temp files excluded)."""
    root = labcfg.data_dir()
    if not root.is_dir():
        return {}
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*.parquet")) if p.is_file()}


def snapshot_id_from_hashes(hashes: dict[str, str]) -> str:
    """sha256 over the sorted ``(relative path, file sha256)`` list, one ``"<path>\\t<sha>\\n"`` line each."""
    h = hashlib.sha256()
    for rel in sorted(hashes):
        h.update(f"{rel}\t{hashes[rel]}\n".encode("utf-8"))
    return h.hexdigest()


def compute_snapshot_id() -> str:
    """Recompute the snapshot id from the files currently on disk (does not write anything)."""
    files = _scan_files()
    if not files:
        raise StoreError(f"no parquet files under {labcfg.data_dir()}: cannot compute a snapshot id")
    return snapshot_id_from_hashes({rel: _sha256_file(p) for rel, p in files.items()})


def write_manifest() -> str:
    """Hash every parquet file and write ``MANIFEST.json`` atomically; return the ``snapshot_id``.

    The manifest holds per-file ``sha256``, ``size`` (bytes) and ``rows``, the ``data_grade`` read from
    ``labcfg`` and a ``created_at`` UTC stamp. The ``snapshot_id`` depends only on (path, sha256) pairs.
    """
    files = _scan_files()
    if not files:
        raise StoreError(f"no parquet files under {labcfg.data_dir()}: refusing to write an empty manifest")
    entries: dict[str, dict[str, Any]] = {}
    for rel, p in files.items():
        try:
            rows = pq.ParquetFile(p).metadata.num_rows
        except (OSError, pa.ArrowException) as exc:
            raise StoreError(f"cannot read parquet metadata of {rel}: {exc}") from exc
        entries[rel] = {"sha256": _sha256_file(p), "size": p.stat().st_size, "rows": rows}
    sid = snapshot_id_from_hashes({k: v["sha256"] for k, v in entries.items()})
    doc = {
        "version": MANIFEST_VERSION,
        "snapshot_id": sid,
        "data_grade": labcfg.read_data_grade(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": entries,
    }
    path = manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    log.info("manifest written: %d files, snapshot_id=%s", len(entries), sid)
    return sid


def read_manifest() -> dict[str, Any]:
    """Read ``MANIFEST.json`` (raises ``StoreError`` if absent or malformed)."""
    path = manifest_path()
    if not path.is_file():
        raise StoreError(f"manifest not found: {path} (run write_manifest())")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreError(f"cannot read manifest {path}: {exc}") from exc
    if not isinstance(doc, dict) or "snapshot_id" not in doc or not isinstance(doc.get("files"), dict):
        raise StoreError(f"malformed manifest {path}")
    return doc


def verify_manifest_detail() -> dict[str, list[str]]:
    """Compare the files on disk with the manifest: ``{'changed': [...], 'added': [...], 'removed': [...]}``."""
    doc = read_manifest()
    recorded = {rel: e["sha256"] for rel, e in doc["files"].items()}
    files = _scan_files()
    changed = [rel for rel, p in files.items() if rel in recorded and _sha256_file(p) != recorded[rel]]
    added = [rel for rel in files if rel not in recorded]
    removed = [rel for rel in recorded if rel not in files]
    return {"changed": sorted(changed), "added": sorted(added), "removed": sorted(removed)}


def verify_manifest() -> list[str]:
    """Return the sorted relative paths that changed, were added or were removed since ``write_manifest()``.

    An empty list means the store still matches its manifest (and hence its ``snapshot_id``).
    """
    d = verify_manifest_detail()
    return sorted(set(d["changed"]) | set(d["added"]) | set(d["removed"]))
