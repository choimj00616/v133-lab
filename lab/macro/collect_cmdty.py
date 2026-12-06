"""Free daily commodity data collector (macro lane, raw layer).

    python -m lab.macro.collect_cmdty [--out /opt/v133_lab/lab_data_macro/raw/cmdty]

Datasets written under ``--out`` (all parquet, one file per instrument):

``etc_lse/<TICKER>.parquet``   WisdomTree (ex ETF Securities) single-commodity ETCs, London USD lines, Yahoo history
                               from 2008-01-02.  Fully collateralised trackers of Bloomberg commodity sub-index
                               *total return* (or physical metal): the contract roll is inside the product, so
                               close-to-close changes are investable.  PRIMARY roll-correct dataset.
``etc_mil/<TICKER>.parquet``   The same securities on Borsa Italiana, **EUR-priced** (EUR/USD is mixed into the price;
                               multiply by EURUSD of the same day to get a USD series).  Yahoo's London history is
                               rounded to coarse steps before 2019 for many tickers and missing for some; the Milan
                               history is quoted to the cent from 2008.
``etf/<TICKER>.parquet``       US-listed commodity ETFs/ETNs (investable; roll included).  Yahoo keeps no history
                               for delisted ones -> survivors only; the dead tickers are still requested on every
                               run and recorded under ``failed`` in the manifest.
``fut_front/<ROOT>.parquet``   Yahoo continuous front futures ``<ROOT>=F``.  NOT roll-adjusted: the change on the
                               first day of a new contract contains the price gap between two contracts.
                               Secondary / diagnostic dataset.
``fut_contracts/<ROOT>/<SYM>.parquet``  Individual contracts that Yahoo still serves (live ones and a few recently
                               expired).  Yahoo deletes a contract some weeks after expiry, so past years cannot be
                               rebuilt, but running this collector regularly accumulates a contract-level archive:
                               files of contracts that no longer resolve are KEPT (manifest entry ``stale: true``).
``index/SPGSCI.parquet``       ``^SPGSCI`` (broad S&P GSCI *spot* index) -- the only commodity index with history.
``index_snap/gsci_quotes.parquet``  Append-only daily snapshot (asof_date, symbol, price, market_time) of the S&P GSCI
                               single-commodity ER/TR index quotes: Yahoo serves their current value but no history.
``eia_fut/<SERIES>.parquet``   EIA "futures contract 1..4" daily settlements for WTI, natural gas, heating oil, RBOB
                               (date, value).  EIA stopped the series on 2024-04-05; contracts 1 and 2 on the same day
                               allow roll-correct energy returns back to the 1980s/90s (not computed here).

Columns of every Yahoo file: ``date`` (exchange-local session date), ``open, high, low, close`` (as served: split-
adjusted, not dividend-adjusted), ``adj_close`` (Yahoo adjusted close = total return basis), ``volume``.
Hygiene (counted in the manifest, nothing is repaired or invented): rows with a null close are dropped, duplicate
dates keep the last row, the bar of the current exchange-local day is dropped (possibly unfinished).

``MANIFEST.json``: ``collected`` (UTC), ``files`` {relative path: sha256, rows, first_date, last_date, source_url,
symbol, name, currency, ...}, ``failed`` {dataset/symbol: reason}.  The manifest is merged with the previous one so
that kept (stale) contract files stay described.

This module downloads and stores prices only.  It computes no returns, no performance and no ranking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import struct
import sys
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote as urlquote
from zoneinfo import ZoneInfo

import pandas as pd
import requests

log = logging.getLogger(__name__)

DEFAULT_OUT = "/opt/v133_lab/lab_data_macro/raw/cmdty"
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d&events=div,splits"
EIA_URL = "https://www.eia.gov/dnav/{area}/hist_xls/{series}d.xls"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0 Safari/537.36")
TIMEOUT = (10.0, 60.0)
MAX_RETRIES = 5
BACKOFF_BASE = 2.0
BACKOFF_CAP = 60.0
MIN_INTERVAL = 0.45            # seconds between requests (single connection, sequential)
PERIOD1 = 0                    # 1970-01-01: ask for everything Yahoo has
BAR_COLUMNS = ["date", "open", "high", "low", "close", "adj_close", "volume"]

# --- instrument lists ---------------------------------------------------------------------------------------------
# US-listed commodity ETFs/ETNs.  The second block are tickers known to be delisted/redeemed; they are kept in the
# list on purpose so every run documents that Yahoo has no history for them (survivorship).
ETF_TICKERS = [
    "GLD", "IAU", "SGOL", "SLV", "SIVR", "PPLT", "PALL", "GLTR", "CPER", "USO", "USL", "DBO", "BNO", "UNG", "UNL",
    "UGA", "DBA", "DBB", "DBE", "DBP", "DBC", "GSG", "PDBC", "DJP", "COMT", "BCI", "CMDY", "USCI", "FTGC",
    "CORN", "WEAT", "SOYB", "CANE", "TAGS",
    # dead / no history at Yahoo (verified 2026-12-05):
    "JO", "NIB", "BAL", "COW", "SGG", "JJC", "JJN", "JJG", "DBS", "DGL", "JJU", "JJT", "JJM", "JJS", "JJA", "JJE",
    "JJP", "OIL", "GAZ", "RJI", "RJA", "RJN", "RJZ",
]
# WisdomTree ETCs, London Stock Exchange USD lines: ticker -> commodity
ETC_LSE = {
    "CRUD.L": "WTI crude oil", "BRNT.L": "Brent crude oil", "NGAS.L": "natural gas", "UGAS.L": "gasoline",
    "HEAT.L": "heating oil", "COPA.L": "copper", "ALUM.L": "aluminium", "NICK.L": "nickel", "ZINC.L": "zinc",
    "LEED.L": "lead", "TINM.L": "tin", "BULL.L": "gold (futures)", "SLVR.L": "silver (futures)",
    "PHAU.L": "gold (physical)", "PHAG.L": "silver (physical)", "PHPT.L": "platinum (physical)",
    "PHPD.L": "palladium (physical)", "PHPM.L": "precious metals basket (physical)",
    "CORN.L": "corn", "WEAT.L": "wheat", "SOYB.L": "soybeans", "SOYO.L": "soybean oil", "COFF.L": "coffee",
    "COCO.L": "cocoa", "COTN.L": "cotton", "SUGA.L": "sugar", "HOGS.L": "lean hogs", "CATL.L": "live cattle",
    "CARB.L": "carbon (EUA)", "AIGC.L": "broad commodities", "AIGA.L": "agriculture", "AIGE.L": "energy",
    "AIGI.L": "industrial metals", "AIGP.L": "precious metals", "AIGL.L": "livestock", "AIGS.L": "softs",
    "AIGG.L": "grains", "AIGO.L": "petroleum",
}
# The same securities on Borsa Italiana (Milan), EUR-priced.  Yahoo's London USD history is rounded to coarse price
# steps before 2019 for many tickers (QA_REPORT.md), the Milan history is quoted to the cent from 2008, so both are kept.
# HEAT/LEED/CATL have no Milan symbol at Yahoo (verified 2026-12-05); they stay listed so each run records it.
ETC_MIL = {k.replace(".L", ".MI"): v for k, v in ETC_LSE.items()}
# futures root -> Yahoo exchange suffix of the individual contracts
FUT_ROOTS = {
    "CL": "NYM", "BZ": "NYM", "NG": "NYM", "HO": "NYM", "RB": "NYM", "GC": "CMX", "SI": "CMX", "HG": "CMX",
    "PL": "NYM", "PA": "NYM", "ZC": "CBT", "ZW": "CBT", "ZS": "CBT", "ZL": "CBT", "ZM": "CBT", "KC": "NYB",
    "SB": "NYB", "CC": "NYB", "CT": "NYB", "LE": "CME", "HE": "CME", "GF": "CME", "OJ": "NYB",
}
MONTH_CODES = "FGHJKMNQUVXZ"   # Jan..Dec
INDEX_HISTORY = {"SPGSCI": "^SPGSCI"}
# S&P GSCI indices that resolve at Yahoo with a current quote but no history (P = excess return, TR = total return)
GSCI_SNAPSHOT = [
    "^SPGSCIP", "^SPGSCITR", "^SPGSCLP", "^SPGSCLTR", "^SPGSBRP", "^SPGSNGP", "^SPGSHOP", "^SPGSHUP", "^SPGSGOP",
    "^SPGSGCP", "^SPGSGCTR", "^SPGSSIP", "^SPGSPLP", "^SPGSPAP", "^SPGSICP", "^SPGSHGP", "^SPGSIAP", "^SPGSIKP",
    "^SPGSIZP", "^SPGSILP", "^SPGSCNP", "^SPGSWHP", "^SPGSKWP", "^SPGSSOP", "^SPGSSBP", "^SPGSKCP", "^SPGSCCP",
    "^SPGSCTP", "^SPGSLCP", "^SPGSLHP", "^SPGSFCP", "^SPGSENP", "^SPGSAGP", "^SPGSINP", "^SPGSPMP", "^SPGSLVP",
]
# EIA daily futures series: file stem -> (dnav area, description)
EIA_SERIES: dict[str, tuple[str, str]] = {}
for _k in (1, 2, 3, 4):
    EIA_SERIES[f"RCLC{_k}"] = ("pet", f"WTI crude oil (Cushing) futures contract {_k}, USD/bbl")
    EIA_SERIES[f"RNGC{_k}"] = ("ng", f"Henry Hub natural gas futures contract {_k}, USD/MMBtu")
    EIA_SERIES[f"EER_EPD2F_PE{_k}_Y35NY_DPG"] = ("pet", f"NY Harbor No.2 heating oil futures contract {_k}, USD/gal")
    EIA_SERIES[f"EER_EPMRR_PE{_k}_Y35NY_DPG"] = ("pet", f"NY Harbor RBOB gasoline futures contract {_k}, USD/gal")


class FetchError(Exception):
    """A download that did not yield usable data. ``kind``: not_found | no_history | transport | http_error | malformed."""

    def __init__(self, msg: str, kind: str = "other"):
        super().__init__(msg)
        self.kind = kind


# --- pure functions (unit-tested without network) -----------------------------------------------------------------
def chart_url(symbol: str, period2: int, period1: int = PERIOD1) -> str:
    return CHART_URL.format(sym=urlquote(symbol, safe=""), p1=int(period1), p2=int(period2))


def _local_dates(timestamps: Iterable[int], meta: dict[str, Any]) -> list[date]:
    tzname = meta.get("exchangeTimezoneName")
    tz: Any
    try:
        tz = ZoneInfo(tzname) if tzname else None
    except Exception:
        tz = None
    if tz is None:
        tz = timezone(timedelta(seconds=int(meta.get("gmtoffset") or 0)))
    return [datetime.fromtimestamp(int(t), tz).date() for t in timestamps]


def _today_local(meta: dict[str, Any], now: datetime) -> date:
    return _local_dates([int(now.timestamp())], meta)[0]


def parse_chart(payload: Any, *, now: datetime | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Yahoo chart JSON -> (bars frame with BAR_COLUMNS, info dict).

    Raises FetchError(kind='not_found') for Yahoo's error answer, 'no_history' when the symbol resolves without
    any usable bar, 'malformed' for an unexpected shape."""
    now = now or datetime.now(timezone.utc)
    try:
        chart = payload["chart"]
        err, result = chart.get("error"), chart.get("result")
    except (TypeError, KeyError, AttributeError) as e:
        raise FetchError(f"no chart object: {e!r}", "malformed")
    if err or not result:
        desc = (err or {}).get("description") if isinstance(err, dict) else str(err)
        raise FetchError(f"yahoo error: {desc}", "not_found")
    try:
        res = result[0]
        meta = res.get("meta") or {}
        ts = res.get("timestamp") or []
        ind = res.get("indicators") or {}
        quote = (ind.get("quote") or [{}])[0] or {}
        adj = ((ind.get("adjclose") or [{}])[0] or {}).get("adjclose")
    except (TypeError, IndexError, AttributeError) as e:
        raise FetchError(f"unexpected result shape: {e!r}", "malformed")
    info: dict[str, Any] = {
        "symbol": meta.get("symbol"), "name": meta.get("shortName") or meta.get("longName"),
        "currency": meta.get("currency"), "instrument_type": meta.get("instrumentType"),
        "exchange": meta.get("exchangeName"), "timezone": meta.get("exchangeTimezoneName"),
        "granularity": meta.get("dataGranularity"), "quote_price": meta.get("regularMarketPrice"),
        "quote_time": meta.get("regularMarketTime"), "raw_rows": len(ts),
    }
    if not ts:
        raise FetchError("symbol resolves but has no history", "no_history")
    n = len(ts)
    cols: dict[str, Any] = {}
    for k in ("open", "high", "low", "close", "volume"):
        v = quote.get(k)
        if v is None:
            v = [None] * n
        if len(v) != n:
            raise FetchError(f"length mismatch in {k}: {len(v)} != {n}", "malformed")
        cols[k] = pd.to_numeric(pd.Series(v, dtype="object"), errors="coerce").astype("float64")
    if adj is None:
        cols["adj_close"] = cols["close"].copy()
        info["adj_close_source"] = "close (no adjclose in payload)"
    else:
        if len(adj) != n:
            raise FetchError(f"length mismatch in adjclose: {len(adj)} != {n}", "malformed")
        cols["adj_close"] = pd.to_numeric(pd.Series(adj, dtype="object"), errors="coerce").astype("float64")
        info["adj_close_source"] = "adjclose"
    df = pd.DataFrame(cols)
    df.insert(0, "date", _local_dates(ts, meta))
    null_close = df["close"].isna()
    info["dropped_null_close"] = int(null_close.sum())
    df = df[~null_close]
    today = _today_local(meta, now)
    cur = df["date"] >= today
    info["dropped_current_day"] = int(cur.sum())
    df = df[~cur]
    dup = df.duplicated("date", keep="last")
    info["dropped_duplicate_dates"] = int(dup.sum())
    df = df[~dup].sort_values("date")
    info["null_adj_close"] = int(df["adj_close"].isna().sum())
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ms]")
    df = df[BAR_COLUMNS].reset_index(drop=True)
    if df.empty:
        raise FetchError("no usable bar (all closes null or current day only)", "no_history")
    return df, info


def parse_quote(payload: Any) -> dict[str, Any]:
    """Current quote (price + market time) from a chart answer; used for the history-less GSCI index symbols."""
    try:
        chart = payload["chart"]
        if chart.get("error") or not chart.get("result"):
            raise FetchError(f"yahoo error: {chart.get('error')}", "not_found")
        meta = chart["result"][0]["meta"]
    except (TypeError, KeyError, IndexError, AttributeError) as e:
        raise FetchError(f"unexpected shape: {e!r}", "malformed")
    price, t = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    if price is None or t is None:
        raise FetchError("no quote in meta", "no_history")
    return {"symbol": meta.get("symbol"), "name": meta.get("shortName") or meta.get("longName"),
            "price": float(price), "market_time": datetime.fromtimestamp(int(t), timezone.utc)}


def contract_symbols(root: str, suffix: str, today: date, months_back: int = 3, months_ahead: int = 14) -> list[str]:
    """Yahoo symbols of the contracts with delivery month in [today - months_back, today + months_ahead]."""
    out = []
    base = today.year * 12 + (today.month - 1)
    for k in range(-months_back, months_ahead + 1):
        y, m = divmod(base + k, 12)
        out.append(f"{root}{MONTH_CODES[m]}{y % 100:02d}.{suffix}")
    return out


def _ole_stream(blob: bytes, names: tuple[str, ...] = ("Workbook", "Book")) -> bytes:
    """Minimal OLE2 compound-file reader: returns the named stream (no mini-stream support)."""
    if blob[:8] != bytes.fromhex("D0CF11E0A1B11AE1"):
        raise FetchError("not an OLE2 (.xls) file", "malformed")
    try:
        ssz = 1 << struct.unpack_from("<H", blob, 30)[0]
        nfat = struct.unpack_from("<I", blob, 44)[0]
        dirstart = struct.unpack_from("<I", blob, 48)[0]
        minicut = struct.unpack_from("<I", blob, 56)[0]
        difstart, ndif = struct.unpack_from("<II", blob, 68)
        per = ssz // 4

        def sec(i: int) -> bytes:
            b = blob[(i + 1) * ssz:(i + 2) * ssz]
            if len(b) != ssz:
                raise FetchError("sector outside file", "malformed")
            return b

        difat = list(struct.unpack_from("<109I", blob, 76))
        s, guard = difstart, 0
        while ndif and s < 0xFFFFFFFA and guard < 10000:
            d = struct.unpack(f"<{per}I", sec(s))
            difat += d[:-1]
            s, ndif, guard = d[-1], ndif - 1, guard + 1
        fat: list[int] = []
        for s in difat[:nfat]:
            if s < 0xFFFFFFFA:
                fat += struct.unpack(f"<{per}I", sec(s))

        def chain(s: int) -> bytes:
            out, seen = [], set()
            while s < 0xFFFFFFFA and s not in seen:
                seen.add(s)
                out.append(sec(s))
                s = fat[s]
            return b"".join(out)

        d = chain(dirstart)
        for i in range(0, len(d) - 127, 128):
            e = d[i:i + 128]
            nl = struct.unpack_from("<H", e, 64)[0]
            name = e[:max(nl - 2, 0)].decode("utf-16-le", "replace")
            if name in names:
                start, size = struct.unpack_from("<I", e, 116)[0], struct.unpack_from("<I", e, 120)[0]
                if size < minicut:
                    raise FetchError("workbook stored in mini-stream (unsupported)", "malformed")
                return chain(start)[:size]
    except (struct.error, IndexError) as e:
        raise FetchError(f"broken OLE2 structure: {e!r}", "malformed")
    raise FetchError("no workbook stream", "malformed")


def _rk(v: int) -> float:
    div = 100.0 if v & 1 else 1.0
    if v & 2:
        x = float(struct.unpack("<i", struct.pack("<I", v))[0] >> 2)
    else:
        x = struct.unpack("<d", b"\0\0\0\0" + struct.pack("<I", v & 0xFFFFFFFC))[0]
    return x / div


def biff_numeric_cells(workbook: bytes) -> Iterable[tuple[int, int, int, float]]:
    """Yield (substream index, row, col, value) for the numeric cells (NUMBER, RK, MULRK) of a BIFF8 stream.
    Substream 0 is the workbook globals; worksheets start at 1."""
    pos, sub = 0, -1
    while pos + 4 <= len(workbook):
        op, ln = struct.unpack_from("<HH", workbook, pos)
        body = workbook[pos + 4:pos + 4 + ln]
        pos += 4 + ln
        if op == 0x0809:
            sub += 1
        elif op == 0x0203 and ln >= 14:
            r, c = struct.unpack_from("<HH", body)
            yield sub, r, c, struct.unpack_from("<d", body, 6)[0]
        elif op == 0x027E and ln >= 10:
            r, c = struct.unpack_from("<HH", body)
            yield sub, r, c, _rk(struct.unpack_from("<I", body, 6)[0])
        elif op == 0x00BD and ln >= 12:
            r, c = struct.unpack_from("<HH", body)
            for k in range((ln - 6) // 6):
                yield sub, r, c + k, _rk(struct.unpack_from("<I", body, 4 + 6 * k + 2)[0])


def parse_eia_xls(blob: bytes) -> pd.DataFrame:
    """EIA dnav 'hist_xls' workbook -> frame (date, value): rows whose column A is an Excel date serial
    (1900 date system) and column B a number, taken from the last worksheet that has such rows ('Data 1')."""
    rows: dict[tuple[int, int], dict[int, float]] = {}
    for sub, r, c, v in biff_numeric_cells(_ole_stream(blob)):
        if c in (0, 1):
            rows.setdefault((sub, r), {})[c] = v
    good = [(k, v) for k, v in rows.items() if 0 in v and 1 in v and 20000 <= v[0] < 80000 and v[0] == int(v[0])]
    if not good:
        raise FetchError("no (date, value) rows in workbook", "no_history")
    sheet = max(k[0] for k, _ in good)
    recs = sorted((v[0], v[1]) for k, v in good if k[0] == sheet)
    epoch = date(1899, 12, 30)
    df = pd.DataFrame({"date": [epoch + timedelta(days=int(a)) for a, _ in recs], "value": [float(b) for _, b in recs]})
    df = df[~df.duplicated("date", keep="last")].sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ms]")
    return df


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_json_atomic(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def file_entry(df: pd.DataFrame, path: Path, source_url: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    e: dict[str, Any] = {
        "sha256": sha256_file(path), "rows": int(len(df)),
        "first_date": None if df.empty else pd.Timestamp(df["date"].iloc[0]).date().isoformat(),
        "last_date": None if df.empty else pd.Timestamp(df["date"].iloc[-1]).date().isoformat(),
        "source_url": source_url,
    }
    e.update(extra or {})
    return e


def merge_manifest(old: dict[str, Any] | None, new_files: dict[str, Any], failed: dict[str, Any], out: Path,
                   collected: str, attempted_datasets: set[str]) -> dict[str, Any]:
    """New manifest = this run's files + previous entries whose file still exists and was not rewritten.
    Kept entries are marked ``stale: true`` (with the previous ``collected`` time) when their dataset was attempted
    in this run, i.e. the source no longer served the instrument."""
    files = dict(new_files)
    for rel, entry in ((old or {}).get("files") or {}).items():
        if rel in files or not (out / rel).is_file():
            continue
        kept = dict(entry)
        kept.setdefault("collected", (old or {}).get("collected"))
        if rel.split("/", 1)[0] in attempted_datasets:
            kept["stale"] = True
        files[rel] = kept
    failed = dict(failed)
    for key, entry in ((old or {}).get("failed") or {}).items():       # keep failures of datasets not attempted now
        if key.split("/", 1)[0] not in attempted_datasets:
            failed.setdefault(key, entry)
    return {"collected": collected, "source": "yahoo chart API v8 (query1.finance.yahoo.com); EIA dnav hist_xls",
            "note": "raw prices only; no returns or performance computed by the collector",
            "files": files, "failed": failed}


# --- network -------------------------------------------------------------------------------------------------------
class Fetcher:
    """Sequential HTTP GET with a minimum interval between requests and retries with exponential backoff."""

    def __init__(self, session: Any = None, sleep: Callable[[float], None] = time.sleep,
                 min_interval: float = MIN_INTERVAL):
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
        self.sleep, self.min_interval, self._last, self.requests = sleep, min_interval, 0.0, 0

    def get(self, url: str) -> Any:
        last = "?"
        for attempt in range(MAX_RETRIES + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1
            try:
                r = self.session.get(url, timeout=TIMEOUT)
            except requests.RequestException as e:
                last = repr(e)
            else:
                if r.status_code in (200, 404):
                    return r
                last = f"HTTP {r.status_code}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise FetchError(last, "http_error")
            if attempt < MAX_RETRIES:
                self.sleep(min(BACKOFF_CAP, BACKOFF_BASE * 2 ** attempt))
        raise FetchError(f"retries exhausted: {last}", "transport")

    def chart(self, symbol: str, period2: int) -> tuple[Any, str]:
        url = chart_url(symbol, period2)
        r = self.get(url)
        try:
            return r.json(), url
        except ValueError:
            raise FetchError(f"HTTP {r.status_code}, body is not JSON", "not_found" if r.status_code == 404 else "malformed")


def collect(out: Path, *, fetcher: Fetcher | None = None, now: datetime | None = None, datasets: set[str] | None = None,
            months_back: int = 3, months_ahead: int = 14) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    fetcher = fetcher or Fetcher()
    period2 = int(now.timestamp()) + 86400
    all_sets = {"etc_lse", "etc_mil", "etf", "fut_front", "fut_contracts", "index", "index_snap", "eia_fut"}
    datasets = set(datasets or all_sets) & all_sets
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    failed: dict[str, Any] = {}

    def yahoo(dataset: str, symbol: str, rel: str, extra: dict[str, Any] | None = None, quiet404: bool = False) -> None:
        try:
            payload, url = fetcher.chart(symbol, period2)
            df, info = parse_chart(payload, now=now)
            path = out / rel
            write_parquet_atomic(df, path)
            files[rel] = file_entry(df, path, url, {**info, **(extra or {}), "collected": now.isoformat(timespec="seconds")})
            log.info("%-14s %-12s %5d rows %s..%s", dataset, symbol, len(df), files[rel]["first_date"], files[rel]["last_date"])
        except FetchError as e:
            if not (quiet404 and e.kind == "not_found"):
                failed[f"{dataset}/{symbol}"] = {"kind": e.kind, "reason": str(e)}
                log.warning("%-14s %-12s FAILED %s: %s", dataset, symbol, e.kind, e)
        except Exception as e:                                   # one bad symbol must not stop the run
            failed[f"{dataset}/{symbol}"] = {"kind": "other", "reason": repr(e)}
            log.exception("%s %s", dataset, symbol)

    if "etc_lse" in datasets:
        for sym, what in ETC_LSE.items():
            yahoo("etc_lse", sym, f"etc_lse/{sym}.parquet", {"commodity": what})
    if "etc_mil" in datasets:
        for sym, what in ETC_MIL.items():
            yahoo("etc_mil", sym, f"etc_mil/{sym}.parquet", {"commodity": what})
    if "etf" in datasets:
        for sym in ETF_TICKERS:
            yahoo("etf", sym, f"etf/{sym}.parquet")
    if "fut_front" in datasets:
        for root in FUT_ROOTS:
            yahoo("fut_front", f"{root}=F", f"fut_front/{root}.parquet", {"root": root, "roll_adjusted": False})
    if "index" in datasets:
        for stem, sym in INDEX_HISTORY.items():
            yahoo("index", sym, f"index/{stem}.parquet")
    if "fut_contracts" in datasets:
        today = now.date()
        for root, suffix in FUT_ROOTS.items():
            for sym in contract_symbols(root, suffix, today, months_back, months_ahead):
                yahoo("fut_contracts", sym, f"fut_contracts/{root}/{sym}.parquet", {"root": root}, quiet404=True)
    if "index_snap" in datasets:
        rows = []
        for sym in GSCI_SNAPSHOT:
            try:
                payload, _ = fetcher.chart(sym, period2)
                q = parse_quote(payload)
                rows.append({"asof_date": pd.Timestamp(q["market_time"].date()), "symbol": q["symbol"] or sym,
                             "name": q["name"], "price": q["price"],
                             "market_time": pd.Timestamp(q["market_time"]).tz_localize(None)})
            except FetchError as e:
                failed[f"index_snap/{sym}"] = {"kind": e.kind, "reason": str(e)}
            except Exception as e:
                failed[f"index_snap/{sym}"] = {"kind": "other", "reason": repr(e)}
        rel = "index_snap/gsci_quotes.parquet"
        try:
            if rows:
                snap = pd.DataFrame(rows)
                snap["asof_date"] = snap["asof_date"].astype("datetime64[ms]")
                snap["market_time"] = snap["market_time"].astype("datetime64[ms]")
                if (out / rel).is_file():
                    snap = pd.concat([pd.read_parquet(out / rel), snap], ignore_index=True)
                snap = snap.drop_duplicates(["asof_date", "symbol"], keep="last").sort_values(["asof_date", "symbol"])
                snap = snap.reset_index(drop=True)
                write_parquet_atomic(snap, out / rel)
                e = file_entry(snap.rename(columns={"asof_date": "date"}), out / rel, chart_url("<symbol>", period2),
                               {"symbols": len(set(snap["symbol"])), "collected": now.isoformat(timespec="seconds"),
                                "kind": "append-only quote snapshot (no history at source)"})
                files[rel] = e
                log.info("index_snap     %d symbols, %d rows total", len(rows), len(snap))
        except Exception as e:
            failed[rel] = {"kind": "other", "reason": repr(e)}
            log.exception("index_snap")
    if "eia_fut" in datasets:
        for series, (area, what) in EIA_SERIES.items():
            url = EIA_URL.format(area=area, series=series)
            rel = f"eia_fut/{series}.parquet"
            try:
                r = fetcher.get(url)
                if r.status_code != 200:
                    raise FetchError(f"HTTP {r.status_code}", "not_found")
                df = parse_eia_xls(r.content)
                write_parquet_atomic(df, out / rel)
                files[rel] = file_entry(df, out / rel, url, {"description": what, "collected": now.isoformat(timespec="seconds")})
                log.info("eia_fut        %-28s %5d rows %s..%s", series, len(df), files[rel]["first_date"], files[rel]["last_date"])
            except FetchError as e:
                failed[f"eia_fut/{series}"] = {"kind": e.kind, "reason": str(e)}
                log.warning("eia_fut %s FAILED %s: %s", series, e.kind, e)
            except Exception as e:
                failed[f"eia_fut/{series}"] = {"kind": "other", "reason": repr(e)}
                log.exception("eia_fut %s", series)

    mpath = out / "MANIFEST.json"
    old = None
    if mpath.is_file():
        try:
            old = json.loads(mpath.read_text(encoding="utf-8"))
        except ValueError:
            log.warning("previous MANIFEST.json unreadable; starting a new one")
    manifest = merge_manifest(old, files, failed, out, now.isoformat(timespec="seconds"), datasets)
    manifest["requests"] = fetcher.requests
    write_json_atomic(manifest, mpath)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--only", default="", help="comma list of datasets (etc_lse,etc_mil,etf,fut_front,"
                                                "fut_contracts,index,index_snap,eia_fut); default all")
    ap.add_argument("--months-back", type=int, default=3)
    ap.add_argument("--months-ahead", type=int, default=14)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    only = {s.strip() for s in a.only.split(",") if s.strip()} or None
    m = collect(Path(a.out), datasets=only, months_back=a.months_back, months_ahead=a.months_ahead)
    log.info("done: %d files, %d failed, %d requests -> %s", len(m["files"]), len(m["failed"]), m["requests"], a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
