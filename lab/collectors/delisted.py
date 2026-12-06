"""Delisted US stocks: free daily-bar collector (SPEC sections 2 and 7).

Yahoo returns nothing for delisted symbols (HTTP 404 "No data found, symbol may be delisted"), so this collector
stitches two free sources, both measured on TWTR/ATVI/XLNX/CELG/MXIM/ALXN/SIVB/YHOO (see
``staging/delist/SOURCES.md`` of the 2026-11-28 round):

1. **Quandl WIKI Prices** (Kaggle mirror ``marketneutral/quandl-wiki-prices-us-equites``, anonymous download,
   one 463 MB zip with ``WIKI_PRICES.csv``; 3,199 tickers, 1962-01-02 .. 2018-03-27). Columns ``open..volume`` are
   **as traded** (unadjusted), ``ex-dividend`` is cash per share as traded on the ex-date, ``split_ratio`` is new
   shares per old share on the split ex-date. This is exactly the store convention, so no conversion is made:
   ``bars`` = raw OHLCV, ``events`` = ``split`` rows from ``split_ratio != 1`` and ``dividend`` rows from
   ``ex-dividend > 0``. The ``adj_*`` columns are not used.
2. **Sina Finance US daily K** (``US_MinKService.getDailyK``, JSONP, no key). Prices and volume are as traded for
   recent decades (TWTR/XLNX/CELG/MXIM/ALXN/SIVB/YHOO match WIKI raw closes, median ratio 1.0000, volume ratio
   1.00), but some names carry an older, *split-adjusted* segment (ATVI 2001-2004 at 0.08-0.28x of WIKI raw, AAPL
   2001-2004 at 0.5x) followed by a multi-year hole, and Sina has **no split/dividend events**.

Stitching rule (per ticker segment)
-----------------------------------
* WIKI is primary for every date it covers. Sina rows are used only for dates **after** the ticker's last WIKI
  bar (normally the dump's end ``WIKI_LAST_DATE``; a ticker whose WIKI series stops earlier is also extended when
  Sina continues -- WIKI stopping is not a delisting -- warning ``wiki_ended_early_extended``). Sina rows before or
  inside the WIKI range are never used.
* Before a Sina tail is accepted, a **seam check** compares the last ``SEAM_DAYS`` common dates: the median
  ``|sina close / wiki close - 1|`` must be <= ``SEAM_CLOSE_TOL`` with at least ``SEAM_MIN_AGREE`` of the days
  within that tolerance, and the median volume ratio must lie in ``SEAM_VOL_RANGE``. Otherwise the ticker FAILS
  (``seam_mismatch``): the Sina basis cannot be trusted for it.
* A ticker that WIKI does not have is taken from Sina alone, flagged ``basis_unverified`` in the status (no
  reference to check the price basis against, no events at all).
* Events exist only where WIKI covers the bars. The status records ``events_until`` (last WIKI date used) and
  ``events_missing_after`` when a Sina tail follows: dividends and splits in the tail are **missing** (never
  fabricated). A Sina-tail move ``|close_t / close_{t-1} - 1| > SPLIT_GATE`` whose open and close ratios both sit
  near the same usual split ratio is a ``suspected_split``: the ticker FAILS (an unrecorded split would
  make the as-traded bars produce a false return) unless ``allow_suspected_splits``; other large moves (SIVB
  2023-03-09, -60 %, open -34 %) are listed as ``large_moves`` and kept.

Every stored bar row carries its source in ``source`` (``quandl_wiki`` or ``sina_dailyk``).

Overlap report: where both sources cover a date, Sina is fetched anyway and compared (``overlap`` in the status,
warning ``wiki_sina_disagree``). WIKI rows are never replaced -- Sina's legacy segments are adjusted -- but WIKI has
isolated bad early bars (YHOO 1996-06-28 / 1996-07-11, ALXN 1996-07-12..19: WIKI ~1.5x the neighbouring and the
Sina closes), which this report and ``lab.qa`` check 3 make visible.

Input (one row per ticker segment, ``read_specs``): ``sid, ticker`` required; optional ``start, end`` (inclusive
ISO dates clipping the segment -- a ticker reused by different companies is separated by these ranges),
``name, exchange, delist_date, delist_reason``. Several rows with the same ``sid`` are ticker changes of one
security (e.g. ``YHOO`` then ``AABA``); their ranges must not overlap. Range guards: when ``end`` is given the
used series must reach within ``RANGE_SLACK_BDAYS`` business days of it (else ``range_mismatch``: wrong company
or missing data); when ``end`` is not given the last bar must be at least ``RANGE_SLACK_BDAYS`` business days old
(else ``not_delisted``) and a Sina tail must have no hole longer than ``REUSE_GAP_BDAYS`` (else
``ambiguous_reuse``: Sina keeps an old and a new company under one symbol, e.g. FB, so an explicit ``end`` is
required).

Identity: every collected sid gets ``delisted=True``, ``delist_date`` = input or the last bar date (``lab.panel``
uses only ``delisted``/``delist_reason``), ``delist_reason`` = input or ``'unknown'``. ``identity.parquet`` and
``tickers.parquet`` are **merged** (rows of other sids are kept). The CLI refuses to run unless ``LAB_DATA_DIR`` is
set explicitly (this collector writes to a staging store, never to the default ``<repo>/lab_data``).

Raw cache: every Sina answer is stored as ``<raw>/sina/<TICKER>_daily.js`` and reused unless ``refresh``; the WIKI
zip lives in ``<raw>/kaggle_wiki/`` with a derived parquet cache next to it. Requests are throttled to at least
``MIN_SLEEP_S`` seconds and use a generic browser User-Agent (no personal data).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import requests

from lab import labcfg, store

log = logging.getLogger(__name__)

SOURCE_WIKI = "quandl_wiki"
SOURCE_SINA = "sina_dailyk"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0 Safari/537.36")
SINA_URL = ("https://stock.finance.sina.com.cn/usstock/api/jsonp.php/var%20_x=/"
            "US_MinKService.getDailyK?symbol={sym}&type=daily")
KAGGLE_WIKI_REF = "marketneutral/quandl-wiki-prices-us-equites"
KAGGLE_DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/{ref}"
WIKI_ZIP_NAME = "quandl-wiki-prices-us-equites.zip"
WIKI_CSV_NAME = "WIKI_PRICES.csv"
WIKI_CACHE_NAME = "wiki_prices.parquet"
WIKI_LAST_DATE = date(2018, 3, 27)     # last date in the dump (measured: 15,389,314 rows, 1962-01-02 .. 2018-03-27)
WIKI_END_SLACK_BDAYS = 3               # a ticker whose last WIKI bar is this close to WIKI_LAST_DATE was still trading

TIMEOUT = (10.0, 90.0)
MAX_RETRIES = 4
BACKOFF_BASE = 2.0
BACKOFF_CAP = 60.0
MIN_SLEEP_S = 1.0                      # floor for every pause between requests

CLIP_REL_TOL = 1e-4                    # OHLC inconsistencies up to this (relative) are clipped, beyond: bad bar
BAD_BAR_MIN_ALLOWED = 3
BAD_BAR_FRACTION = 0.002
SEAM_DAYS = 60
SEAM_CLOSE_TOL = 0.005
SEAM_MIN_AGREE = 0.90
SEAM_VOL_RANGE = (0.8, 1.25)
SEAM_MIN_COMMON = 20
JUMP_LIMIT = 0.40
SPLIT_RATIOS = (2.0, 3.0, 4.0, 5.0, 1.5, 4.0 / 3.0, 5.0 / 4.0, 10.0, 8.0, 7.0, 6.0, 20.0, 15.0, 25.0, 30.0, 50.0)
# (close-ratio tol, open-ratio tol) vs 1/k. Measured on the Sina series of the 9 probe names since 2005: with k >= 2
# every hit was a real split or a real basis jump (AAPL 2014-06-09/2020-08-31, CELG 2006/2014, ALXN 2008 and its
# adjusted-segment edge 2010-07-19, MXIM 2008-10-08 relisting); k < 2 hits with a loose open were all news gaps
# (TWTR 2014-02-06/2016-10-06/2019-10-24, ALXN 2005-11-23, YHOO 2006-07-19, SIVB 2009-04-08), hence the tight open.
SPLIT_TOL_K_GE2 = (0.06, 0.04)
SPLIT_TOL_K_LT2 = (0.04, 0.015)
SPLIT_GATE = 0.15                      # moves beyond this are tested for being an unrecorded split
RANGE_SLACK_BDAYS = 10
REUSE_GAP_BDAYS = 60
LONG_GAP_BDAYS = 10
BASIS_YEAR_TOL = 0.02                  # overlap report: a year whose median Sina/WIKI ratio is off by more = other basis
DISAGREE_TOL = 0.05                    # overlap report: single-date close disagreement worth listing
LIST_CAP = 20
STATUS_NAME = "collect_delisted_status.json"

NO_HISTORY = "no_history_at_source"
TRANSPORT = "transport"
HTTP_ERROR = "http_error"
MALFORMED = "malformed_payload"
BAD_BARS = "bad_bars"
SEAM_MISMATCH = "seam_mismatch"
SUSPECTED_SPLIT = "suspected_split"
RANGE_MISMATCH = "range_mismatch"
NOT_DELISTED = "not_delisted"
AMBIGUOUS_REUSE = "ambiguous_reuse"
BAD_SPEC = "bad_spec"
STORE_ERROR = "store_error"
OTHER = "other"

WIKI_COLUMNS = ("ticker", "date", "open", "high", "low", "close", "volume", "ex-dividend", "split_ratio")
RAW_BAR_COLUMNS = ("date", "open", "high", "low", "close", "volume")


class CollectError(Exception):
    """A fetch/conversion failure of one security; recorded in the status, nothing is written."""

    def __init__(self, msg: str, *, kind: str = OTHER, stats: dict[str, Any] | None = None):
        super().__init__(msg)
        self.kind = kind
        self.stats = dict(stats or {})


@dataclass(frozen=True)
class Segment:
    """One ticker of a security over an optional inclusive date range."""

    ticker: str
    start: date | None = None
    end: date | None = None
    exchange: str = ""


@dataclass
class SecuritySpec:
    """Input for one security: its segments (date order) plus identity fields."""

    sid: str
    segments: list[Segment]
    name: str = ""
    delist_date: date | None = None
    delist_reason: str = "unknown"


@dataclass
class Built:
    """Store-ready frames for one security plus counters (``stats``) and its ticker rows."""

    bars: pd.DataFrame
    events: pd.DataFrame
    tickers: pd.DataFrame
    stats: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------------
def _parse_date(s: Any) -> date | None:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return None
    s = str(s).strip()
    if not s or s.lower() in ("nan", "nat", "none"):
        return None
    return datetime.strptime(s[:10], "%Y-%m-%d").date()


def _bdays(a: date, b: date) -> int:
    """Business days from ``a`` to ``b`` (``numpy.busday_count``; negative when ``b < a``)."""
    return int(np.busday_count(np.datetime64(a, "D"), np.datetime64(b, "D")))


def _d(ts: Any) -> date:
    return pd.Timestamp(ts).date()


def _fmt(ds: Iterable[Any]) -> list[str]:
    return [str(pd.Timestamp(x).date()) for x in ds]


def raw_dir_default() -> Path:
    """Default raw-cache directory: ``<data dir>/../raw`` (staging layout ``staging/delist/{lab_data,raw}``)."""
    return labcfg.data_dir().parent / "raw"


# --------------------------------------------------------------------------------------------------------
# input specs
# --------------------------------------------------------------------------------------------------------
def specs_from_frame(df: pd.DataFrame) -> list[SecuritySpec]:
    """Group ticker-segment rows into ``SecuritySpec``s (input order of first appearance is kept).

    Required columns ``sid, ticker``; optional ``start, end, name, exchange, delist_date, delist_reason``.
    Raises ``CollectError(kind='bad_spec')`` for missing columns, bad dates, ``end < start``, overlapping segments
    of one sid, conflicting identity fields or an unknown ``delist_reason``.
    """
    if not {"sid", "ticker"} <= set(df.columns):
        raise CollectError(f"specs need columns sid,ticker; got {list(df.columns)}", kind=BAD_SPEC)
    out: dict[str, SecuritySpec] = {}
    for i, row in enumerate(df.to_dict("records")):
        sid = str(row["sid"]).strip()
        ticker = str(row["ticker"]).strip().upper()
        if not sid or not ticker or ticker == "NAN":
            raise CollectError(f"spec row {i}: empty sid/ticker", kind=BAD_SPEC)
        try:
            start, end = _parse_date(row.get("start")), _parse_date(row.get("end"))
            ddate = _parse_date(row.get("delist_date"))
        except ValueError as exc:
            raise CollectError(f"spec row {i} ({sid}): bad date ({exc})", kind=BAD_SPEC) from exc
        if start and end and end < start:
            raise CollectError(f"spec row {i} ({sid}): end {end} < start {start}", kind=BAD_SPEC)
        reason = str(row.get("delist_reason") or "").strip()
        reason = "" if reason.lower() == "nan" else reason
        name = str(row.get("name") or "").strip()
        name = "" if name.lower() == "nan" else name
        exch = str(row.get("exchange") or "").strip()
        exch = "" if exch.lower() == "nan" else exch
        if reason and reason not in store.DELIST_REASONS:
            raise CollectError(f"spec row {i} ({sid}): delist_reason {reason!r} not in {store.DELIST_REASONS}",
                               kind=BAD_SPEC)
        seg = Segment(ticker, start, end, exch)
        if sid not in out:
            out[sid] = SecuritySpec(sid, [seg], name, ddate, reason or "unknown")
            continue
        spec = out[sid]
        spec.segments.append(seg)
        for attr, val in (("name", name), ("delist_date", ddate)):
            cur = getattr(spec, attr)
            if val and cur and val != cur:
                raise CollectError(f"{sid}: conflicting {attr} {cur!r} vs {val!r}", kind=BAD_SPEC)
            if val and not cur:
                setattr(spec, attr, val)
        if reason and spec.delist_reason not in ("unknown", reason):
            raise CollectError(f"{sid}: conflicting delist_reason {spec.delist_reason!r} vs {reason!r}",
                               kind=BAD_SPEC)
        if reason:
            spec.delist_reason = reason
    for spec in out.values():
        segs = sorted(spec.segments, key=lambda s: (s.start or date.min))
        for a, b in zip(segs, segs[1:]):
            if a.end is None or b.start is None or b.start <= a.end:
                raise CollectError(f"{spec.sid}: segments {a.ticker} and {b.ticker} need explicit, "
                                   f"non-overlapping ranges", kind=BAD_SPEC)
        spec.segments = segs
    return list(out.values())


def read_specs(path: str | Path) -> list[SecuritySpec]:
    """Read a specs CSV (see ``specs_from_frame``)."""
    return specs_from_frame(pd.read_csv(path, dtype=str, keep_default_na=False))


# --------------------------------------------------------------------------------------------------------
# Sina
# --------------------------------------------------------------------------------------------------------
_JSONP = re.compile(r"var\s+_x\s*=\s*\((.*)\)\s*;?\s*$", re.S)


def parse_sina(text: str, ticker: str) -> pd.DataFrame:
    """Parse a getDailyK JSONP answer into ``date, open, high, low, close, volume`` (float, sorted, raw rows).

    ``var _x=(null);`` (unknown symbol) or an empty list -> ``no_history_at_source``; anything else unparsable ->
    ``malformed_payload``. Values are not cleaned here (see ``clean_bars``)."""
    m = _JSONP.search(text or "")
    if not m:
        raise CollectError(f"{ticker}: Sina answer is not the expected JSONP ({(text or '')[:80]!r})", kind=MALFORMED)
    body = m.group(1).strip()
    if body in ("null", "", "[]"):
        raise CollectError(f"{NO_HISTORY}: {ticker}: Sina has no daily history", kind=NO_HISTORY)
    try:
        rows = json.loads(body)
    except ValueError as exc:
        raise CollectError(f"{ticker}: Sina JSON unparsable: {exc}", kind=MALFORMED) from exc
    if not isinstance(rows, list) or not rows:
        raise CollectError(f"{NO_HISTORY}: {ticker}: Sina has no daily history", kind=NO_HISTORY)
    try:
        df = pd.DataFrame({
            "date": pd.to_datetime([r["d"] for r in rows], format="%Y-%m-%d"),
            "open": pd.to_numeric([r.get("o") for r in rows], errors="coerce"),
            "high": pd.to_numeric([r.get("h") for r in rows], errors="coerce"),
            "low": pd.to_numeric([r.get("l") for r in rows], errors="coerce"),
            "close": pd.to_numeric([r.get("c") for r in rows], errors="coerce"),
            "volume": pd.to_numeric([r.get("v") for r in rows], errors="coerce"),
        })
    except (KeyError, TypeError, ValueError) as exc:
        raise CollectError(f"{ticker}: Sina rows malformed: {exc}", kind=MALFORMED) from exc
    return df.astype({c: "float64" for c in RAW_BAR_COLUMNS[1:]}).sort_values("date", kind="stable") \
             .reset_index(drop=True)


def _sleep(seconds: float, sleep: Callable[[float], None] | None) -> None:
    (sleep or time.sleep)(max(MIN_SLEEP_S, float(seconds)))


def _get(url: str, *, session: requests.Session, what: str, sleep: Callable[[float], None] | None = None,
         stream: bool = False, allow_404: bool = False) -> requests.Response:
    """GET with retries on 429/5xx/timeouts (exponential backoff, floor ``MIN_SLEEP_S``)."""
    last = "no attempt"
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT, stream=stream)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        else:
            if resp.status_code == 429 or resp.status_code >= 500:
                last = f"HTTP {resp.status_code}"
            elif resp.status_code == 404 and allow_404:
                return resp
            elif resp.status_code != 200:
                raise CollectError(f"{what}: HTTP {resp.status_code}", kind=HTTP_ERROR)
            else:
                return resp
        if attempt < MAX_RETRIES:
            wait = min(BACKOFF_CAP, BACKOFF_BASE * (2 ** attempt))
            log.warning("%s: %s, retry %d/%d in %.0fs", what, last, attempt + 1, MAX_RETRIES, wait)
            _sleep(wait, sleep)
    raise CollectError(f"{what}: giving up after {MAX_RETRIES + 1} attempts: {last}", kind=TRANSPORT)


def sina_cache_path(raw_dir: Path, ticker: str) -> Path:
    """Raw cache file of a Sina answer."""
    return Path(raw_dir) / "sina" / f"{ticker.upper().replace('/', '_')}_daily.js"


def sina_cached_text(raw_dir: Path, ticker: str) -> str | None:
    """The cached Sina answer if it is a JSONP answer (a ``null`` answer counts); ``None`` for no file or an
    unparsable body (e.g. a block page), which is then re-fetched instead of being reused forever."""
    path = sina_cache_path(raw_dir, ticker)
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    return text if _JSONP.search(text) else None


def fetch_sina(ticker: str, raw_dir: Path, *, session: requests.Session, refresh: bool = False,
               sleep: Callable[[float], None] | None = None) -> tuple[str, bool]:
    """Return ``(text, from_network)``: the usable cached raw answer or a fresh one (cached atomically)."""
    path = sina_cache_path(raw_dir, ticker)
    if not refresh:
        cached = sina_cached_text(raw_dir, ticker)
        if cached is not None:
            return cached, False
    sym = ticker.strip().lower().replace(".", "$")    # Sina writes share classes as BRK$B
    resp = _get(SINA_URL.format(sym=sym), session=session, what=f"sina {ticker}", sleep=sleep)
    text = resp.text
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return text, True


# --------------------------------------------------------------------------------------------------------
# Quandl WIKI (Kaggle mirror)
# --------------------------------------------------------------------------------------------------------
def wiki_zip_path(raw_dir: Path) -> Path:
    return Path(raw_dir) / "kaggle_wiki" / WIKI_ZIP_NAME


def wiki_cache_path(raw_dir: Path) -> Path:
    return Path(raw_dir) / "kaggle_wiki" / WIKI_CACHE_NAME


def fetch_wiki_zip(raw_dir: Path, *, session: requests.Session) -> Path:
    """Download the Kaggle WIKI zip anonymously (302 to a signed storage URL) unless it is already cached."""
    path = wiki_zip_path(raw_dir)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    resp = _get(KAGGLE_DOWNLOAD.format(ref=KAGGLE_WIKI_REF), session=session, what="kaggle wiki", stream=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                fh.write(chunk)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


_WIKI_SCHEMA = pa.schema([("ticker", pa.string()), ("date", pa.date32()), ("open", pa.float64()),
                          ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
                          ("volume", pa.float64()), ("ex_dividend", pa.float64()), ("split_ratio", pa.float64())])


def build_wiki_cache(zip_path: Path, cache_path: Path, *, chunksize: int = 2_000_000) -> Path:
    """Convert ``WIKI_PRICES.csv`` inside ``zip_path`` into a parquet file (as-traded columns only)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(zip_path) as z, z.open(WIKI_CSV_NAME) as fh, \
                pq.ParquetWriter(tmp, _WIKI_SCHEMA, compression="zstd") as wr:
            for ch in pd.read_csv(fh, usecols=list(WIKI_COLUMNS), dtype={"ticker": str}, chunksize=chunksize):
                ch = ch.rename(columns={"ex-dividend": "ex_dividend"})
                ch["date"] = pd.to_datetime(ch["date"], format="%Y-%m-%d").dt.date
                wr.write_table(pa.Table.from_pandas(ch[[f.name for f in _WIKI_SCHEMA]], schema=_WIKI_SCHEMA,
                                                    preserve_index=False))
        os.replace(tmp, cache_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return cache_path


def load_wiki(raw_dir: Path, tickers: Iterable[str], *, session: requests.Session | None = None,
              download: bool = True) -> dict[str, pd.DataFrame]:
    """``{ticker: frame}`` for the requested tickers present in WIKI (absent tickers are simply missing).

    Frames have ``date`` (datetime64), ``open..volume``, ``ex_dividend``, ``split_ratio``, sorted by date."""
    cache = wiki_cache_path(raw_dir)
    if not cache.is_file():
        zp = wiki_zip_path(raw_dir)
        if not zp.is_file():
            if not download:
                raise CollectError(f"WIKI zip not found: {zp}", kind=NO_HISTORY)
            fetch_wiki_zip(raw_dir, session=session or requests.Session())
        log.info("building WIKI parquet cache from %s", zp)
        build_wiki_cache(zp, cache)
    want = sorted({t.upper() for t in tickers})
    if not want:
        return {}
    tab = pads.dataset(cache, format="parquet").to_table(filter=pads.field("ticker").isin(want))
    df = tab.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    return {t: g.drop(columns="ticker").sort_values("date", kind="stable").reset_index(drop=True)
            for t, g in df.groupby("ticker", sort=True)}


def wiki_events(wiki: pd.DataFrame) -> pd.DataFrame:
    """Store events from a WIKI frame: ``split`` where ``split_ratio != 1``, ``dividend`` where ``ex_dividend > 0``
    (both already as traded). Non-finite/non-positive split ratios raise (the bars could not be trusted)."""
    sr = wiki["split_ratio"].to_numpy(dtype="float64")
    sp = np.isfinite(sr) & (np.abs(sr - 1.0) > 1e-12)
    bad = sp & ~(sr > 0)
    if bad.any():
        raise CollectError(f"WIKI split_ratio <= 0 on {_fmt(wiki['date'][bad])[:5]}", kind=BAD_BARS)
    dv = wiki["ex_dividend"].to_numpy(dtype="float64")
    dm = np.isfinite(dv) & (dv > 0)
    rows = [(d, "split", float(v)) for d, v in zip(wiki["date"][sp], sr[sp])]
    rows += [(d, "dividend", float(v)) for d, v in zip(wiki["date"][dm], dv[dm])]
    rows.sort(key=lambda r: (r[0], r[1]))
    return pd.DataFrame({"date": pd.Series([r[0] for r in rows], dtype="datetime64[ns]"),
                         "kind": pd.Series([r[1] for r in rows], dtype=object),
                         "value": pd.Series([r[2] for r in rows], dtype="float64")})


# --------------------------------------------------------------------------------------------------------
# cleaning, seam, jumps (pure)
# --------------------------------------------------------------------------------------------------------
def clean_bars(df: pd.DataFrame, what: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop unusable rows of a raw ``date, open..volume`` frame; never repairs prices beyond ``CLIP_REL_TOL``.

    Null close/OHL/volume rows are dropped and counted; duplicate dates keep the last row; bad bars (non-positive
    or non-finite prices, negative volume, OHLC inconsistency beyond ``CLIP_REL_TOL``) are dropped while there are
    at most ``max(BAD_BAR_MIN_ALLOWED, BAD_BAR_FRACTION * rows)`` of them, otherwise ``bad_bars`` is raised; smaller
    inconsistencies are clipped (high raised / low lowered to the open-close range)."""
    st: dict[str, Any] = {"raw_rows": int(len(df))}
    df = df[list(RAW_BAR_COLUMNS)].copy()
    m = df[["open", "high", "low", "close", "volume"]].isna().any(axis=1)
    st["null_rows"] = int(m.sum())
    df = df[~m]
    dup = df["date"].duplicated(keep="last")
    st["duplicate_dates"] = int(dup.sum())
    df = df[~dup].sort_values("date", kind="stable").reset_index(drop=True)
    px = df[["open", "high", "low", "close"]].to_numpy(dtype="float64")
    vol = df["volume"].to_numpy(dtype="float64")
    bad = ~(np.isfinite(px) & (px > 0)).all(axis=1) | ~(np.isfinite(vol) & (vol >= 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        hi_need, lo_need = np.maximum(px[:, 0], px[:, 3]), np.minimum(px[:, 0], px[:, 3])
        hi_rel = np.where(px[:, 1] < hi_need, (hi_need - px[:, 1]) / hi_need, 0.0)
        lo_rel = np.where(px[:, 2] > lo_need, (px[:, 2] - lo_need) / lo_need, 0.0)
    viol = (hi_rel > CLIP_REL_TOL) | (lo_rel > CLIP_REL_TOL)
    bad = bad | viol
    allowed = max(BAD_BAR_MIN_ALLOWED, BAD_BAR_FRACTION * max(1, st["raw_rows"]))
    st.update(dropped_bad_bars=int(bad.sum()), dropped_bad_bar_dates=_fmt(df["date"][bad])[:LIST_CAP],
              bad_bars_allowed=float(allowed))
    if bad.sum() > allowed:
        raise CollectError(f"{what}: {int(bad.sum())} bad bars exceed the allowed {allowed:.1f}, e.g. "
                           f"{st['dropped_bad_bar_dates'][:5]}", kind=BAD_BARS, stats=st)
    keep = ~bad
    df = df[keep].reset_index(drop=True)
    px, hi_need, lo_need = px[keep], hi_need[keep], lo_need[keep]
    st["ohlc_clips"] = int(((px[:, 1] < hi_need) | (px[:, 2] > lo_need)).sum())
    df["high"] = np.maximum(px[:, 1], hi_need)
    df["low"] = np.minimum(px[:, 2], lo_need)
    st["zero_volume_bars"] = int((df["volume"] == 0).sum())
    return df, st


def seam_check(wiki: pd.DataFrame, sina: pd.DataFrame, *, days: int = SEAM_DAYS) -> dict[str, Any]:
    """Compare the last ``days`` common dates of WIKI and Sina (closes and volumes). Raises ``seam_mismatch`` when
    the Sina basis disagrees; returns the measured numbers otherwise."""
    a = wiki.set_index("date")[["close", "volume"]]
    b = sina.set_index("date")[["close", "volume"]]
    j = a.join(b, how="inner", lsuffix="_w", rsuffix="_s").tail(days)
    st: dict[str, Any] = {"seam_common_days": int(len(j))}
    if len(j) < SEAM_MIN_COMMON:
        raise CollectError(f"only {len(j)} common WIKI/Sina dates at the seam (need {SEAM_MIN_COMMON})",
                           kind=SEAM_MISMATCH, stats=st)
    dev = (j["close_s"] / j["close_w"] - 1.0).abs()
    with np.errstate(invalid="ignore", divide="ignore"):
        vr = (j["volume_s"] / j["volume_w"]).replace([np.inf, -np.inf], np.nan).dropna()
    st.update(seam_close_dev_median=float(dev.median()), seam_close_agree=float((dev <= SEAM_CLOSE_TOL).mean()),
              seam_volume_ratio_median=float(vr.median()) if len(vr) else float("nan"),
              seam_first=str(j.index[0].date()), seam_last=str(j.index[-1].date()))
    ok = (st["seam_close_dev_median"] <= SEAM_CLOSE_TOL and st["seam_close_agree"] >= SEAM_MIN_AGREE
          and len(vr) > 0 and SEAM_VOL_RANGE[0] <= st["seam_volume_ratio_median"] <= SEAM_VOL_RANGE[1])
    if not ok:
        raise CollectError(f"Sina disagrees with WIKI at the seam: {st}", kind=SEAM_MISMATCH, stats=st)
    return st


def _near_split_ratio(r: float, ro: float) -> float | None:
    """The price ratio ``1/k`` (forward split k-for-1) or ``k`` (reverse split, only ``k >= 2``: 4-for-5 reverse
    splits do not occur in practice, +25 % news days do) matched by close ratio ``r`` and open ratio ``ro`` within
    the tolerances for that ``k`` (``SPLIT_TOL_K_GE2`` / ``SPLIT_TOL_K_LT2``); ``None`` if no ``k`` matches."""
    for k in SPLIT_RATIOS:
        ct, ot = SPLIT_TOL_K_GE2 if k >= 2.0 else SPLIT_TOL_K_LT2
        for cand in ((1.0 / k, k) if k >= 2.0 else (1.0 / k,)):
            if abs(r / cand - 1.0) <= ct and abs(ro / cand - 1.0) <= ot:
                return cand
    return None


def classify_jumps(bars: pd.DataFrame, mask: np.ndarray | None = None) -> tuple[list[dict], list[dict]]:
    """Return ``(suspected_splits, large_moves)`` among the rows ``t`` selected by ``mask``.

    Split-like (checked for every move ``|close_t/close_{t-1} - 1| > SPLIT_GATE``, so 3:2, 4:3 and 5:4 splits are
    caught too): ``close_t/close_{t-1}`` and ``open_t/close_{t-1}`` both lie near ``1/k`` (or ``k`` for a reverse
    split, ``k >= 2``) for a usual split ratio ``k``, with a tighter open tolerance for ``k < 2`` (see
    ``SPLIT_TOL_K_LT2``) (a split opens at the new basis; a news gap rarely opens at exactly 1/k: TWTR 2019-10-24 closed at
    0.792 but opened at 0.821, not a 5:4 split). Other moves beyond ``JUMP_LIMIT`` are ``large_moves``. This is a
    heuristic: a split on a day with a large overnight move can be missed, and a news gap can still match."""
    c = bars["close"].to_numpy(dtype="float64")
    o = bars["open"].to_numpy(dtype="float64")
    sus, big = [], []
    for t in range(1, len(c)):
        if mask is not None and not mask[t]:
            continue
        r, ro = c[t] / c[t - 1], o[t] / c[t - 1]
        if abs(r - 1.0) <= SPLIT_GATE:
            continue
        rec = {"date": str(pd.Timestamp(bars["date"].iloc[t]).date()), "close_ratio": round(float(r), 4),
               "open_ratio": round(float(ro), 4)}
        k = _near_split_ratio(r, ro)
        if k is not None:
            rec["implied_split"] = round(1.0 / k, 4)
            sus.append(rec)
        elif abs(r - 1.0) > JUMP_LIMIT:
            big.append(rec)
    return sus, big


def _long_gaps(dates: pd.Series, limit: int) -> list[tuple[str, str, int]]:
    d = dates.to_numpy(dtype="datetime64[D]")
    if len(d) < 2:
        return []
    g = np.busday_count(d[:-1], d[1:])
    idx = np.nonzero(g > limit)[0]
    return [(str(d[i]), str(d[i + 1]), int(g[i])) for i in idx]


# --------------------------------------------------------------------------------------------------------
# building one security (pure given its source frames)
# --------------------------------------------------------------------------------------------------------
def _clip(df: pd.DataFrame, start: date | None, end: date | None) -> pd.DataFrame:
    m = np.ones(len(df), dtype=bool)
    if start:
        m &= (df["date"] >= pd.Timestamp(start)).to_numpy()
    if end:
        m &= (df["date"] <= pd.Timestamp(end)).to_numpy()
    return df[m].reset_index(drop=True)


def overlap_diagnostics(wiki_bars: pd.DataFrame, sina: pd.DataFrame) -> dict[str, Any]:
    """WIKI vs Sina closes on their common dates (report only, nothing is changed).

    ``basis_mismatch_years``: calendar years whose median Sina/WIKI close ratio is off by more than
    ``BASIS_YEAR_TOL`` (Sina's split-adjusted legacy segments). ``disagree_dates``: dates in the other years where
    the closes differ by more than ``DISAGREE_TOL`` -- isolated bad bars of either source (e.g. WIKI YHOO
    1996-06-28 29.00 vs Sina 21.00 with neighbours ~21)."""
    a = wiki_bars.set_index("date")["close"]
    b = sina.set_index("date")["close"]
    a, b = a.align(b, join="inner")
    out: dict[str, Any] = {"common_days": int(len(a))}
    if not len(a):
        return out
    r = (b / a).replace([np.inf, -np.inf], np.nan)
    yr = r.groupby(r.index.year).median()
    bad_years = [int(y) for y, v in yr.items() if not (abs(v - 1.0) <= BASIS_YEAR_TOL)]
    ok = ~pd.Index(r.index.year).isin(bad_years)
    dev = (r[ok] - 1.0).abs()
    dis = dev[dev > DISAGREE_TOL]
    out.update(agree_0p5pct=float((dev <= 0.005).mean()) if len(dev) else float("nan"),
               basis_mismatch_years=bad_years, n_disagree=int(len(dis)), disagree_dates=_fmt(dis.index)[:LIST_CAP])
    return out


def build_segment(seg: Segment, wiki: pd.DataFrame | None, sina_text: Callable[[], str] | None, *,
                  today: date, allow_suspected_splits: bool = False,
                  diagnose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Bars (with ``source``) and events of one ticker segment. ``sina_text`` is called when a Sina tail (or a
    Sina-only series) is needed, and -- if ``diagnose`` -- for the WIKI/Sina overlap report. Raises
    ``CollectError`` with the failure classes of the module doc."""
    st: dict[str, Any] = {"ticker": seg.ticker}
    parts: list[pd.DataFrame] = []
    events = wiki_events(wiki.iloc[0:0]) if wiki is not None else None
    need_sina, sina_from = True, seg.start
    wiki_used_last: date | None = None
    if wiki is not None and len(wiki):
        w_full_last = _d(wiki["date"].iloc[-1])
        w = _clip(wiki, seg.start, seg.end)
        st["wiki_rows_in_range"] = int(len(w))
        if len(w):
            wb, wst = clean_bars(w, f"{seg.ticker}/wiki")
            st["wiki"] = wst
            wb["source"] = SOURCE_WIKI
            parts.append(wb)
            wiki_used_last = _d(wb["date"].iloc[-1])
            events = wiki_events(w)
        # WIKI stopping is not a delisting (dropped coverage, renames): Sina is consulted for any later rows
        need_sina = seg.end is None or seg.end > w_full_last
        if _bdays(w_full_last, WIKI_LAST_DATE) > WIKI_END_SLACK_BDAYS:
            st["wiki_ended_early"] = True
        sina_from = w_full_last
        st["wiki_last"] = str(w_full_last)
    else:
        st["wiki_rows_in_range"] = 0
    s_cache: dict[str, pd.DataFrame] = {}

    def sina_frame() -> pd.DataFrame:
        if "df" not in s_cache:
            s = parse_sina(sina_text(), seg.ticker)
            s_cache["df"] = s[s["date"] < pd.Timestamp(today)].reset_index(drop=True)  # never today's partial bar
        return s_cache["df"]

    if parts and sina_text is not None and diagnose:
        # diagnostic only: WIKI rows are never replaced, disagreements are reported (WIKI has bad early bars)
        try:
            st["overlap"] = overlap_diagnostics(parts[0], sina_frame())
        except CollectError as exc:
            st["overlap"] = {"error": f"{exc.kind}: {exc}"}
    if need_sina:
        if sina_text is None:
            if not parts:
                raise CollectError(f"{seg.ticker}: not in WIKI and Sina disabled", kind=NO_HISTORY, stats=st)
            st["sina_skipped"] = True
        else:
            if not parts:
                st["basis_unverified"] = True
            s_raw = sina_frame()
            st["sina_raw_rows"] = int(len(s_raw))
            st["sina_raw_first"] = str(s_raw["date"].iloc[0].date()) if len(s_raw) else None
            st["sina_raw_last"] = str(s_raw["date"].iloc[-1].date()) if len(s_raw) else None
            if parts:
                tail = s_raw[s_raw["date"] > pd.Timestamp(sina_from)]
            else:
                tail = s_raw if seg.start is None else s_raw[s_raw["date"] >= pd.Timestamp(seg.start)]
            if seg.end:
                st["sina_rows_after_end"] = int((tail["date"] > pd.Timestamp(seg.end)).sum())
                tail = tail[tail["date"] <= pd.Timestamp(seg.end)]
            if len(tail) and parts:
                st.update(seam_check(wiki, s_raw))       # only when a tail is actually used
            if len(tail):
                sb, sst = clean_bars(tail, f"{seg.ticker}/sina")
                st["sina"] = sst
                if seg.end is None:
                    joined = sb["date"] if not parts else pd.concat(
                        [pd.Series([pd.Timestamp(sina_from)]), sb["date"]], ignore_index=True)
                    holes = _long_gaps(joined, REUSE_GAP_BDAYS)
                    if holes:
                        raise CollectError(f"{seg.ticker}: Sina series has a hole of {holes[0][2]} business days "
                                           f"({holes[0][0]} -> {holes[0][1]}); the symbol may have been reused: "
                                           f"give an explicit end date", kind=AMBIGUOUS_REUSE, stats=st)
                sb["source"] = SOURCE_SINA
                parts.append(sb)
                if wiki_used_last is not None:
                    st["events_until"] = str(wiki_used_last)
                    st["events_missing_after"] = str(wiki_used_last)
                else:
                    st["events_missing_after"] = "all"
    if not parts:
        raise CollectError(f"{seg.ticker}: no bars in range {seg.start}..{seg.end}", kind=RANGE_MISMATCH, stats=st)
    bars = pd.concat(parts, ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)
    if bars["date"].duplicated().any():
        raise AssertionError("stitch produced duplicate dates")  # Sina rows are strictly after the WIKI rows
    # jumps where the bar of day t came from Sina (the seam day included): no events there to explain them
    sina_mask = (bars["source"] == SOURCE_SINA).to_numpy()
    sus, big = classify_jumps(bars, sina_mask)
    st["suspected_splits"], st["large_moves"] = sus[:LIST_CAP], big[:LIST_CAP]
    if sus and not allow_suspected_splits:
        raise CollectError(f"{seg.ticker}: split-like price jumps without a split event in the Sina rows: "
                           f"{sus[:3]}", kind=SUSPECTED_SPLIT, stats=st)
    first, last = _d(bars["date"].iloc[0]), _d(bars["date"].iloc[-1])
    if seg.end is not None and _bdays(last, seg.end) > RANGE_SLACK_BDAYS:
        raise CollectError(f"{seg.ticker}: series ends {last}, more than {RANGE_SLACK_BDAYS} business days before "
                           f"the stated end {seg.end} (wrong company or missing data)", kind=RANGE_MISMATCH, stats=st)
    if seg.start is not None and _bdays(seg.start, first) > RANGE_SLACK_BDAYS:
        st["starts_late"] = str(first)
    st.update(rows=int(len(bars)), first_date=str(first), last_date=str(last),
              rows_wiki=int((~sina_mask).sum()), rows_sina=int(sina_mask.sum()),
              long_gaps=_long_gaps(bars["date"], LONG_GAP_BDAYS)[:LIST_CAP])
    if events is None:
        events = pd.DataFrame({"date": pd.Series([], dtype="datetime64[ns]"), "kind": pd.Series([], dtype=object),
                               "value": pd.Series([], dtype="float64")})
    return bars, events, st


def build_security(spec: SecuritySpec, wiki: dict[str, pd.DataFrame],
                   sina_text: Callable[[str], str] | None, *, today: date, fetched_at: datetime,
                   allow_suspected_splits: bool = False) -> Built:
    """Stitch every segment of ``spec`` and return store-ready frames (pure apart from ``sina_text``)."""
    bars_l, ev_l, trows, segstats = [], [], [], []
    for seg in spec.segments:
        getter = (lambda t=seg.ticker: sina_text(t)) if sina_text is not None else None
        b, e, st = build_segment(seg, wiki.get(seg.ticker), getter, today=today,
                                 allow_suspected_splits=allow_suspected_splits)
        bars_l.append(b)
        ev_l.append(e)
        segstats.append(st)
        trows.append({"sid": spec.sid, "ticker": seg.ticker, "exchange": seg.exchange,
                      "from_date": b["date"].iloc[0], "to_date": b["date"].iloc[-1]})
    bars = pd.concat(bars_l, ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)
    if bars["date"].duplicated().any():
        raise CollectError(f"{spec.sid}: segments overlap in their bars", kind=BAD_SPEC)
    last = _d(bars["date"].iloc[-1])
    if spec.segments[-1].end is None and _bdays(last, today) <= RANGE_SLACK_BDAYS:
        raise CollectError(f"{spec.sid}: last bar {last} is recent: the ticker still trades (or was reused); "
                           f"not stored as delisted", kind=NOT_DELISTED, stats={"segments": segstats})
    events = pd.concat(ev_l, ignore_index=True)
    events = events.sort_values(["date", "kind"], kind="stable").reset_index(drop=True)
    fa = pd.Timestamp(fetched_at)
    fa = fa.tz_localize("UTC") if fa.tzinfo is None else fa.tz_convert("UTC")
    bars = pd.DataFrame({"date": bars["date"].to_numpy(dtype="datetime64[ns]"),
                         **{c: bars[c].to_numpy(dtype="float64") for c in ("open", "high", "low", "close",
                                                                            "volume")},
                         "source": bars["source"].astype(object).to_numpy(), "fetched_at": fa})
    stats = {"segments": segstats, "rows": int(len(bars)), "first_date": str(bars["date"].iloc[0].date()),
             "last_date": str(last), "n_splits": int((events["kind"] == "split").sum()),
             "n_dividends": int((events["kind"] == "dividend").sum()),
             "sources": sorted(set(bars["source"]))}
    warn = [k for k in ("basis_unverified", "events_missing_after", "starts_late") if any(k in s for s in segstats)]
    if any(s.get("large_moves") for s in segstats):
        warn.append("large_moves")
    if any(s.get("suspected_splits") for s in segstats):
        warn.append("suspected_splits_allowed")
    if any(s.get("long_gaps") for s in segstats):
        warn.append("long_gaps")
    if any(s.get("wiki_ended_early") and s.get("rows_sina") for s in segstats):
        warn.append("wiki_ended_early_extended")
    if any((s.get("overlap") or {}).get("n_disagree") for s in segstats):
        warn.append("wiki_sina_disagree")
    if warn:
        stats["warnings"] = warn
    return Built(bars=bars, events=events, tickers=pd.DataFrame(trows), stats=stats)


# --------------------------------------------------------------------------------------------------------
# store writes (identity/tickers are merged, never replaced wholesale)
# --------------------------------------------------------------------------------------------------------
def identity_row(spec: SecuritySpec, built: Built) -> dict[str, Any]:
    last = built.bars["date"].iloc[-1]
    return {"sid": spec.sid, "name": spec.name, "first_date": built.bars["date"].iloc[0], "last_date": last,
            "delisted": True, "delist_date": pd.Timestamp(spec.delist_date) if spec.delist_date else last,
            "delist_reason": spec.delist_reason or "unknown", "source": "+".join(built.stats["sources"])}


def merge_identity(rows: Sequence[dict[str, Any]]) -> None:
    """Upsert identity rows by ``sid`` (other sids in the file are kept)."""
    new = pd.DataFrame(list(rows), columns=list(store.IDENTITY_COLUMNS))
    new["delisted"] = new["delisted"].astype(bool)
    if store.identity_path().is_file():
        old = store.read_identity()
        new = pd.concat([old[~old["sid"].isin(new["sid"])], new], ignore_index=True)
    store.write_identity(new)


def merge_tickers(sid: str, rows: pd.DataFrame) -> None:
    """Replace the ticker rows of ``sid`` (other sids in the file are kept)."""
    new = rows[list(store.TICKERS_COLUMNS)]
    if store.tickers_path().is_file():
        old = store.read_tickers()
        new = pd.concat([old[old["sid"] != sid], new], ignore_index=True)
    store.write_tickers(new)


def write_security(spec: SecuritySpec, built: Built) -> None:
    """Write bars, events, then merge identity and tickers (each write atomic and validated by ``lab.store``)."""
    store.write_bars(spec.sid, built.bars)
    store.write_events(spec.sid, built.events)
    merge_identity([identity_row(spec, built)])
    merge_tickers(spec.sid, built.tickers)


# --------------------------------------------------------------------------------------------------------
# status + orchestration
# --------------------------------------------------------------------------------------------------------
def status_path() -> Path:
    return labcfg.data_dir() / STATUS_NAME


def load_status() -> dict[str, Any]:
    p = status_path()
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CollectError(f"cannot read status file {p}: {exc}") from exc
    if not isinstance(doc, dict):
        raise CollectError(f"malformed status file {p}")
    return doc


def save_status(doc: dict[str, Any]) -> None:
    p = status_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str), encoding="utf-8")
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()


def run(specs: Sequence[SecuritySpec], *, raw_dir: Path, session: requests.Session | None = None,
        sleep_s: float = MIN_SLEEP_S, refresh: bool = False, use_sina: bool = True, resume: bool = False,
        limit: int | None = None, allow_suspected_splits: bool = False, now: datetime | None = None,
        sleep: Callable[[float], None] | None = None) -> tuple[int, int, int]:
    """Collect ``specs`` sequentially, checkpointing the status after each security. Returns ``(ok, failed,
    skipped)``. Network pauses are ``max(sleep_s, MIN_SLEEP_S)`` and happen only before real requests."""
    now = now or datetime.now(timezone.utc)
    today = now.date()
    sess = session or requests.Session()
    status = load_status()
    todo = [s for s in specs if not (resume and status.get(s.sid, {}).get("ok"))]
    skipped = len(specs) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    wiki = load_wiki(raw_dir, {seg.ticker for s in todo for seg in s.segments}, session=sess)
    calls = {"n": 0}

    def sina_text(ticker: str) -> str:
        if not refresh:
            cached = sina_cached_text(raw_dir, ticker)
            if cached is not None:
                return cached
        if calls["n"]:
            _sleep(sleep_s, sleep)
        calls["n"] += 1
        return fetch_sina(ticker, raw_dir, session=sess, refresh=True, sleep=sleep)[0]

    n_ok = n_fail = 0
    for i, spec in enumerate(todo):
        rec: dict[str, Any] = {"ok": False, "tickers": [s.ticker for s in spec.segments],
                               "fetched_at": now.isoformat(timespec="seconds")}
        try:
            built = build_security(spec, wiki, sina_text if use_sina else None, today=today, fetched_at=now,
                                   allow_suspected_splits=allow_suspected_splits)
            write_security(spec, built)
            rec.update(built.stats)
            rec["ok"] = True
            n_ok += 1
        except CollectError as exc:
            rec.update(failure_class=exc.kind, reason=f"{type(exc).__name__}: {exc}")
            if exc.stats:
                rec["detail"] = exc.stats
            n_fail += 1
            log.error("%s failed [%s]: %s", spec.sid, exc.kind, exc)
        except store.StoreError as exc:
            rec.update(failure_class=STORE_ERROR, reason=f"{type(exc).__name__}: {exc}")
            n_fail += 1
            log.error("%s failed [%s]: %s", spec.sid, STORE_ERROR, exc)
        status[spec.sid] = rec
        save_status(status)
        log.info("[%d/%d] %s %s", i + 1, len(todo), spec.sid, "ok" if rec["ok"] else "FAILED")
    return n_ok, n_fail, skipped


def main(argv: list[str] | None = None) -> int:
    """CLI; exit code 1 if any security failed or the run was refused."""
    ap = argparse.ArgumentParser(prog="python -m lab.collectors.delisted",
                                 description="delisted US daily bars: Quandl WIKI (Kaggle mirror) + Sina tail")
    ap.add_argument("--specs", required=True, help="CSV: sid,ticker[,start,end,name,exchange,delist_date,delist_reason]")
    ap.add_argument("--raw-dir", default=None, help="raw cache dir (default <LAB_DATA_DIR>/../raw)")
    ap.add_argument("--sleep", type=float, default=MIN_SLEEP_S, help=f"seconds between requests (>= {MIN_SLEEP_S})")
    ap.add_argument("--refresh", action="store_true", help="re-download Sina answers even when cached")
    ap.add_argument("--no-sina", action="store_true", help="WIKI only (no Sina tail, no Sina-only names)")
    ap.add_argument("--resume", action="store_true", help="skip sids already ok in the status file")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--allow-suspected-splits", action="store_true",
                    help="store Sina rows with split-like jumps (bars stay as traded, the split stays missing)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not os.environ.get(labcfg.ENV_DATA_DIR, "").strip():
        print("refused: set LAB_DATA_DIR explicitly (staging store); this collector never writes the default store",
              file=sys.stderr)
        return 1
    if labcfg.data_dir() == labcfg.REPO_ROOT / "lab_data":
        print("refused: LAB_DATA_DIR points at <repo>/lab_data", file=sys.stderr)
        return 1
    try:
        specs = read_specs(args.specs)
        if not specs:
            raise CollectError("no securities in the specs file", kind=BAD_SPEC)
        raw = Path(args.raw_dir) if args.raw_dir else raw_dir_default()
        n_ok, n_fail, n_skip = run(specs, raw_dir=raw, sleep_s=args.sleep, refresh=args.refresh,
                                   use_sina=not args.no_sina, resume=args.resume, limit=args.limit,
                                   allow_suspected_splits=args.allow_suspected_splits)
    except (CollectError, store.StoreError) as exc:
        print(f"delisted collector aborted: {exc}", file=sys.stderr)
        return 1
    print(f"delisted collector: ok={n_ok} failed={n_fail} skipped={n_skip} status={status_path()}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
