"""Point-in-time NASDAQ / other-exchange listings from Wayback copies of Nasdaq's symbol-directory files.

Sources (all pipe-delimited, one header line, a ``File Creation Time: MMDDYYYYHH:MM|||`` footer line):

* ``nasdaqlisted.txt``  -- every NASDAQ-listed security          -> ``exchange = NASDAQ``
* ``otherlisted.txt``   -- NYSE / NYSE American / Arca / BATS ... -> ``exchange`` from the Exchange column
* ``nasdaqtraded.txt``  -- supplementary: all securities traded on Nasdaq with a ``Listing Exchange`` column
  (captures in 2014-2015 where otherlisted has none). Labelled ``source = nasdaqtraded``.

Pipeline: CDX listing (one query per file and URL variant) -> fetch ``web/<ts>id_/<original>`` with a throttle and
retry/backoff -> cache the raw bytes, one file per snapshot, never refetched -> parse by header NAME (formats differ
across years) -> two parquets plus ``status.json``.

Silent failures are bugs: every snapshot that could not be fetched or parsed (or is truncated: no footer) is listed
in ``status.json`` (``failed``), warnings (mismatching rows, footer/capture date gap, duplicate file dates) are
listed too, and the CLI exits non-zero if anything failed. A failed fetch is never cached, so a rerun retries it.

``snapshot_date`` is the date in the file's own ``File Creation Time`` footer (the true as-of date); the Wayback
capture timestamp is kept in ``wayback_ts``.  ``etf`` / ``test_issue`` are nullable booleans: ``<NA>`` where the
format of that year has no such column (the old nasdaqlisted had no ETF column, so its "non-ETF" counts include ETFs).

Run: ``python -m lab.collectors.nasdaq_listings`` (``--help`` for options).  Network is only touched through
``Fetcher`` (inject a fake session in tests).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

USER_AGENT = "lab-research-bot"
DEFAULT_DIR = Path(r"C:\work\Desktop\v133-evo-audit\staging\listings")
CDX_URL = "http://web.archive.org/cdx/search/cdx"
REPLAY = "https://web.archive.org/web/{ts}id_/{original}"
MIN_INTERVAL_S = 1.2           # throttle between ANY two requests (spec: >= 1 s)
MAX_TRIES = 6
BACKOFF_S = (5, 10, 20, 40, 80, 160)

# source -> URL variants given to CDX. CDX already merges http/https, www., :80 and path case; the ftp:// scheme is a
# separate capture series (one real 226 capture in 2020).  The http(s) captures of the ftp host are 302s to a 404
# page and are excluded by the status filter.
SOURCES: dict[str, list[str]] = {
    "nasdaqlisted": ["nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
                     "ftp://ftp.nasdaqtrader.com/SymbolDirectory/nasdaqlisted.txt"],
    "otherlisted": ["nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
                    "ftp://ftp.nasdaqtrader.com/SymbolDirectory/otherlisted.txt"],
    "nasdaqtraded": ["nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt",
                     "ftp://ftp.nasdaqtrader.com/SymbolDirectory/nasdaqtraded.txt"],
}

EXCHANGE_NAMES = {"Q": "NASDAQ", "N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Z": "Cboe BZX",
                  "V": "IEX"}

OUT_COLUMNS = ["snapshot_date", "wayback_ts", "source", "exchange", "exchange_code", "ticker", "ticker_norm",
               "name", "etf", "test_issue", "market_category", "financial_status", "cqs_symbol", "nasdaq_symbol"]

FOOTER_RE = re.compile(r"^File Creation Time:\s*(\d{2})(\d{2})(\d{4})(\d{2}):(\d{2})")


class ListingsError(Exception):
    """Fetch or parse failure of one snapshot (reason in the message)."""


# --------------------------------------------------------------------------------------------------------------
# parsing (pure functions)
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Parsed:
    rows: list[dict]
    file_date: date
    file_time: str
    n_bad_rows: int
    header: list[str]


def _decode(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def looks_like_listing(raw: bytes) -> bool:
    """Cheap validity check used BEFORE caching: first non-empty line is a pipe header with 'Security Name'
    (rejects the Wayback 'temporarily offline' / 404 HTML pages)."""
    for line in _decode(raw[:4096]).splitlines():
        line = line.strip()
        if line:
            return "|" in line and "Security Name" in line and not line.startswith("<")
    return False


def _yn(v: str | None):
    if v is None:
        return pd.NA
    v = v.strip().upper()
    if v == "Y":
        return True
    if v == "N":
        return False
    return pd.NA


def norm_ticker(sym: str) -> str:
    """Yahoo-style class-share notation: ``BRK.B`` / ``BRK B`` -> ``BRK-B``; other characters are kept."""
    return re.sub(r"[ .]", "-", sym.strip().upper())


def parse_listing(raw: bytes, source: str) -> Parsed:
    """Parse one raw file.  Raises ``ListingsError`` for an unknown header, a missing footer (truncated capture) or
    a footer that is not a date.  Rows whose field count differs from the header are dropped and counted."""
    if source not in SOURCES:
        raise ListingsError(f"unknown source {source!r}")
    lines = [l.strip() for l in _decode(raw).splitlines()]
    lines = [l for l in lines if l]
    if not lines or "|" not in lines[0]:
        raise ListingsError("no header line")
    header = [h.strip() for h in lines[0].split("|")]
    hl = [h.lower() for h in header]
    if "security name" not in hl:
        raise ListingsError(f"unrecognised header: {lines[0][:120]!r}")
    # footer: last non-empty line
    m = FOOTER_RE.match(lines[-1])
    if not m:
        raise ListingsError("footer 'File Creation Time' missing (truncated capture?)")
    mm, dd, yyyy, hh, mi = (int(x) for x in m.groups())
    try:
        fdate = date(yyyy, mm, dd)
    except ValueError as e:
        raise ListingsError(f"footer date invalid: {lines[-1][:60]!r}") from e
    ftime = f"{hh:02d}:{mi:02d}"
    idx = {h: i for i, h in enumerate(hl)}

    def col(*names):
        for n in names:
            if n in idx:
                return idx[n]
        return None

    c_sym = col("act symbol", "symbol") if source != "nasdaqtraded" else col("symbol")
    c_name = col("security name")
    c_cat = col("market category")
    c_test = col("test issue")
    c_fin = col("financial status")
    c_etf = col("etf")
    c_exch = col("listing exchange") if source == "nasdaqtraded" else col("exchange")
    c_cqs = col("cqs symbol")
    c_nsym = col("nasdaq symbol")
    c_traded = col("nasdaq traded")
    if c_sym is None or c_name is None:
        raise ListingsError(f"header lacks symbol/name columns: {header}")
    if source == "otherlisted" and c_exch is None:
        raise ListingsError(f"otherlisted header lacks Exchange: {header}")
    if source == "nasdaqtraded" and c_exch is None:
        raise ListingsError(f"nasdaqtraded header lacks Listing Exchange: {header}")
    n = len(header)

    def get(f, i):
        return f[i].strip() if i is not None and i < len(f) else None

    rows: list[dict] = []
    bad = 0
    for line in lines[1:-1]:
        f = line.split("|")
        if len(f) != n:
            bad += 1
            continue
        sym = get(f, c_sym)
        if not sym:
            bad += 1
            continue
        if source == "nasdaqlisted":
            code, exch = "Q", "NASDAQ"
        else:
            code = get(f, c_exch) or ""
            exch = EXCHANGE_NAMES.get(code, f"OTHER:{code}")
        if source == "nasdaqtraded" and c_traded is not None and (get(f, c_traded) or "").upper() == "N":
            pass  # kept: the flag only says it is not tradable on Nasdaq's own books
        rows.append({
            "exchange": exch, "exchange_code": code, "ticker": sym, "ticker_norm": norm_ticker(sym),
            "name": get(f, c_name), "etf": _yn(get(f, c_etf)), "test_issue": _yn(get(f, c_test)),
            "market_category": (get(f, c_cat) or None), "financial_status": (get(f, c_fin) or None),
            "cqs_symbol": (get(f, c_cqs) or None), "nasdaq_symbol": (get(f, c_nsym) or None),
        })
    if not rows:
        raise ListingsError("no data rows")
    return Parsed(rows=rows, file_date=fdate, file_time=ftime, n_bad_rows=bad, header=header)


# --------------------------------------------------------------------------------------------------------------
# network (only here)
# --------------------------------------------------------------------------------------------------------------
class Fetcher:
    """Throttled GET with retry/backoff.  ``session`` needs ``.get(url, params=, headers=, timeout=,
    allow_redirects=)`` (a ``requests.Session`` or a fake)."""

    def __init__(self, session=None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, min_interval: float = MIN_INTERVAL_S,
                 backoff: Iterable[float] = BACKOFF_S):
        if session is None:
            import requests
            session = requests.Session()
        self.session, self._sleep, self._clock = session, sleep, clock
        self.min_interval, self.backoff = min_interval, tuple(backoff)
        self._last = None
        self.n_requests = 0

    def _throttle(self):
        if self._last is not None:
            wait = self.min_interval - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def get(self, url: str, params: dict | None = None, validate: Callable[[bytes], bool] | None = None,
            timeout: float = 120.0, tries: int = MAX_TRIES) -> bytes:
        """Return the body of a HTTP 200 answer that passes ``validate``; retry (backoff) on transport errors,
        429/5xx, and invalid bodies (Wayback 'temporarily offline' pages).  Redirects are NOT followed (a redirect
        can silently land on a different capture).  Raises ``ListingsError`` when retries are exhausted or on a
        definitive non-200 (4xx other than 429, 3xx)."""
        last = "no attempt"
        for attempt in range(tries):
            self._throttle()
            self.n_requests += 1
            try:
                r = self.session.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout,
                                     allow_redirects=False)
            except Exception as e:  # noqa: BLE001 - transport errors of any kind are retried
                last = f"transport: {type(e).__name__}: {str(e)[:120]}"
            else:
                code = r.status_code
                if code == 200:
                    body = r.content
                    if validate is None or validate(body):
                        return body
                    last = "200 but body failed validation (error page?)"
                elif code == 429 or code >= 500:
                    last = f"HTTP {code}"
                else:
                    raise ListingsError(f"HTTP {code}")
            if attempt < tries - 1:
                self._sleep(self.backoff[min(attempt, len(self.backoff) - 1)])
        raise ListingsError(f"retries exhausted: {last}")


def cdx_list(fetcher: Fetcher, url: str) -> list[dict]:
    """All 2xx captures of ``url`` (CDX merges scheme/www/port/case variants).  Empty body = zero rows; an HTML body
    (outage) is retried by ``Fetcher`` and raises when it persists."""
    params = {"url": url, "output": "json", "fl": "timestamp,original,statuscode,digest,length",
              "filter": "statuscode:2..", "limit": "20000"}

    def ok(b: bytes) -> bool:
        s = b.strip()
        return s == b"" or s.startswith(b"[")

    body = fetcher.get(CDX_URL, params=params, validate=ok).strip()
    if not body:
        return []
    data = json.loads(body)
    return [dict(zip(data[0], r)) for r in data[1:]]


def collect_cdx(fetcher: Fetcher, out_dir: Path, status: dict) -> dict[str, list[dict]]:
    """CDX rows per source (de-duplicated by timestamp).  On CDX failure the previously saved listing is used and the
    failure is recorded in the status (never silent)."""
    result: dict[str, list[dict]] = {}
    for src, urls in SOURCES.items():
        seen, rows = set(), []
        cache = out_dir / f"cdx_{src}.json"
        try:
            for u in urls:
                for r in cdx_list(fetcher, u):
                    if r["timestamp"] not in seen:
                        seen.add(r["timestamp"])
                        rows.append(r)
            cache.write_text(json.dumps(rows), encoding="utf-8")
        except (ListingsError, ValueError) as e:
            status["cdx_errors"].append({"source": src, "error": str(e)})
            rows = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else []
        result[src] = sorted(rows, key=lambda r: r["timestamp"])
    return result


def url_variants(original: str) -> list[str]:
    """The CDX ``original`` first, then scheme/www/port variants of it (Wayback sometimes redirects the replay of
    one spelling to a different capture while another spelling serves the right one)."""
    m = re.match(r"^(\w+)://([^/]+)(/.*)$", original)
    if not m:
        return [original]
    scheme, host, path = m.groups()
    bare = host.replace(":80", "").replace(":443", "")
    hosts = [host, bare, bare[4:] if bare.startswith("www.") else "www." + bare]
    out = []
    for sch in ([scheme] + (["https", "http"] if scheme in ("http", "https") else [])):
        for h in hosts:
            u = f"{sch}://{h}{path}"
            if u not in out:
                out.append(u)
    return out


def raw_path(raw_dir: Path, src: str, ts: str) -> Path:
    return raw_dir / f"{src}_{ts}.txt"


def fetch_snapshots(fetcher: Fetcher, cdx: dict[str, list[dict]], raw_dir: Path, status: dict,
                    max_fetch: int | None = None) -> None:
    """Fetch every capture not yet cached.  Only validated bodies are written (atomically); failures go to
    ``status['failed']`` and are retried on the next run."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for src, rows in cdx.items():
        for r in rows:
            p = raw_path(raw_dir, src, r["timestamp"])
            if p.exists():
                continue
            if max_fetch is not None and fetched >= max_fetch:
                status["not_attempted"].append({"source": src, "ts": r["timestamp"]})
                continue
            fetched += 1
            body, errs = None, []
            for i, u in enumerate(url_variants(r["original"])):
                try:
                    body = fetcher.get(REPLAY.format(ts=r["timestamp"], original=u), validate=looks_like_listing,
                                       tries=MAX_TRIES if i == 0 else 2)
                    break
                except ListingsError as e:
                    errs.append(f"{u}: {e}")
            if body is None:
                status["failed"].append({"source": src, "ts": r["timestamp"], "stage": "fetch",
                                         "error": errs[0] if len(errs) == 1 else
                                         f"all {len(errs)} URL variants failed; first: {errs[0]}; last: {errs[-1]}"})
                continue
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(body)
            os.replace(tmp, p)
            status["fetched_now"] += 1


# --------------------------------------------------------------------------------------------------------------
# build outputs
# --------------------------------------------------------------------------------------------------------------
def build_tables(cdx: dict[str, list[dict]], raw_dir: Path, status: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all cached raw files into (nasdaq_listings, other_listings).  Snapshots whose file date duplicates an
    earlier snapshot of the same source are dropped (and listed); parse failures are listed in ``status``."""
    nas_parts, oth_parts = [], []
    snaps = []
    for src, rows in cdx.items():
        seen_dates: dict[date, str] = {}
        for r in rows:
            ts = r["timestamp"]
            p = raw_path(raw_dir, src, ts)
            if not p.exists():
                continue  # fetch failure already recorded
            try:
                pr = parse_listing(p.read_bytes(), src)
            except ListingsError as e:
                status["failed"].append({"source": src, "ts": ts, "stage": "parse", "error": str(e)})
                continue
            wb = datetime.strptime(ts[:8], "%Y%m%d").date()
            gap = (wb - pr.file_date).days
            warns = []
            if pr.n_bad_rows:
                warns.append(f"{pr.n_bad_rows} malformed rows dropped")
            if gap < 0 or gap > 14:
                warns.append(f"footer date {pr.file_date} vs capture {wb}: {gap} days")
            if pr.n_bad_rows > max(5, 0.01 * len(pr.rows)):
                status["failed"].append({"source": src, "ts": ts, "stage": "parse",
                                         "error": f"too many malformed rows ({pr.n_bad_rows})"})
                continue
            if pr.file_date in seen_dates:
                status["duplicates"].append({"source": src, "ts": ts, "file_date": str(pr.file_date),
                                             "same_as": seen_dates[pr.file_date]})
                continue
            seen_dates[pr.file_date] = ts
            df = pd.DataFrame(pr.rows)
            df.insert(0, "source", src)
            df.insert(0, "wayback_ts", ts)
            df.insert(0, "snapshot_date", pd.Timestamp(pr.file_date))
            nas = df[df["exchange"] == "NASDAQ"]
            oth = df[df["exchange"] != "NASDAQ"]
            if src != "otherlisted" and len(nas):
                nas_parts.append(nas)
            if src != "nasdaqlisted" and len(oth):
                oth_parts.append(oth)
            has_etf = bool(df["etf"].notna().any())
            snaps.append({"source": src, "wayback_ts": ts, "snapshot_date": str(pr.file_date),
                          "rows": len(pr.rows), "rows_nasdaq": int(len(nas)), "has_etf_column": has_etf,
                          "n_bad_rows": pr.n_bad_rows, "warnings": warns})
            if warns:
                status["warnings"].append({"source": src, "ts": ts, "warnings": warns})
    status["snapshots"] = snaps

    def finish(parts):
        if not parts:
            return pd.DataFrame({c: pd.Series(dtype="object") for c in OUT_COLUMNS})
        d = pd.concat(parts, ignore_index=True)[OUT_COLUMNS]
        d["etf"] = d["etf"].astype("boolean")
        d["test_issue"] = d["test_issue"].astype("boolean")
        return d.sort_values(["snapshot_date", "source", "ticker"], kind="stable").reset_index(drop=True)

    return finish(nas_parts), finish(oth_parts)


def new_status() -> dict:
    return {"run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cdx_errors": [], "failed": [],
            "not_attempted": [], "duplicates": [], "warnings": [], "fetched_now": 0, "snapshots": []}


def run(out_dir: Path = DEFAULT_DIR, session=None, fetcher: Fetcher | None = None, no_fetch: bool = False,
        max_fetch: int | None = None) -> dict:
    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    status = new_status()
    fetcher = fetcher or Fetcher(session)
    if no_fetch:
        cdx = {s: (json.loads((out_dir / f"cdx_{s}.json").read_text(encoding="utf-8"))
                   if (out_dir / f"cdx_{s}.json").exists() else []) for s in SOURCES}
    else:
        cdx = collect_cdx(fetcher, out_dir, status)
        fetch_snapshots(fetcher, cdx, raw_dir, status, max_fetch)
    nas, oth = build_tables(cdx, raw_dir, status)
    nas.to_parquet(out_dir / "nasdaq_listings.parquet", index=False)
    oth.to_parquet(out_dir / "other_listings.parquet", index=False)
    status["cdx_counts"] = {s: len(r) for s, r in cdx.items()}
    status["rows"] = {"nasdaq_listings": len(nas), "other_listings": len(oth)}
    status["n_failed"] = len(status["failed"])
    status["requests"] = fetcher.n_requests
    (out_dir / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    return status


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--no-fetch", action="store_true", help="rebuild parquets from cached CDX + raw only")
    ap.add_argument("--max-fetch", type=int, default=None, help="fetch at most N missing snapshots this run")
    ap.add_argument("--coverage", action="store_true", help="also write COVERAGE.md next to the parquets")
    a = ap.parse_args(argv)
    st = run(Path(a.out_dir), no_fetch=a.no_fetch, max_fetch=a.max_fetch)
    print(json.dumps({k: st[k] for k in ("cdx_counts", "rows", "fetched_now", "n_failed", "requests")}))
    if a.coverage:
        from lab.collectors import nasdaq_listings_coverage as C
        C.main(["--out-dir", a.out_dir])
    if st["cdx_errors"] or st["failed"] or st["not_attempted"]:
        print(f"FAILURES: cdx_errors={len(st['cdx_errors'])} failed={len(st['failed'])} "
              f"not_attempted={len(st['not_attempted'])} -> see status.json", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
