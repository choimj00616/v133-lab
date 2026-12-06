"""Import identity, tickers and shares-outstanding history from the data already downloaded by the old
``terminal`` project (READ-ONLY use of that folder; no network).

Run::

    python -m lab.collectors.terminal_import [--exchange NASDAQ] [--limit N] [--dry-run]

What it reads (``<terminal data dir>``, default ``~/terminal/data``, override with env ``LAB_TERMINAL_DATA_DIR``)
-------------------------------------------------------------------------------------------------------------
* ``ledger.parquet``        cik, ticker, exchange, ... one row per (CIK, listed ticker) as of 2026-07-31.
* ``live_snapshot.parquet`` one row per CIK: the *primary* ticker, close, shares, mcap as of 2026-07-31.
* ``raw_cache*.duckdb``     Yahoo daily bars (2016-01-04..2026-07-31); only min/max bar date per CIK is used.
* ``cache.sqlite``          SEC EDGAR raw JSON keyed by URL-ish key; ``edgar::companyfacts::<CIK10>`` is looked up
                            by primary key (never scanned).

What it writes (lab store, via ``lab.store`` writers only)
----------------------------------------------------------
* ``identity``  one row per listed ticker, sid ``US:<CIK10>:<TICKER>``; ``delisted=False`` (survivors-only
  source, NOT a real statement that nothing delisted), ``source='terminal_snapshot_20260731'``.
  ``first_date``/``last_date`` = first/last Yahoo bar date of the CIK when the CIK's *primary* ticker has bars
  (this is price-coverage start, 2016-01-04 at the earliest, NOT the listing date). Securities without bars
  (secondary tickers such as preferreds/warrants/second classes, and primaries Yahoo returned nothing for) get
  the placeholder ``first_date = last_date = 2026-07-31`` (the store requires non-null dates and
  ``last_date >= first_date``); the bars collector must overwrite these.
* ``tickers``   ``sid, ticker, exchange, from_date=identity.first_date, to_date=None``.  The exchange label is the
  2026-07-31 submissions value and is **not point-in-time** (a company that moved listing is mislabelled in
  the past); ``from_date`` is not the listing date either.
* ``shares/<sid>.parquet``  PIT shares-outstanding observations from companyfacts (see below). Every sid of the
  same CIK receives the same *company-level* series (no per-class split is invented); the report lists those
  CIKs with ``company_level = true``.

Shares observation rules (``select_observations`` / ``sanity_scan``)
-------------------------------------------------------------------
Concept priority (``source`` column keeps the concept so users can tell the quality):
``dei:EntityCommonStockSharesOutstanding`` (cover page, freshest) > ``us-gaap:CommonStockSharesOutstanding``
(balance sheet) > ``us-gaap:WeightedAverageNumberOfSharesOutstandingBasic`` (a period AVERAGE, not a point-in-time
count; weakest). All three concepts are pooled; observation key = (``asof`` = fact ``filed``, ``period_end`` =
fact ``end``). Non-positive values and ``filed < end`` rows are dropped (counted). Rows with identical key and
value are merged; for a key with several values the winner is, in order: best concept, shortest duration (a
10-Q's quarterly average beats its year-to-date average), latest accession number, larger value; each such key is
counted as a conflict (split by cause). Sanity scan on the merged, sorted series: a value exactly-ish
1,000x / 1,000,000x smaller than BOTH neighbours (within +-25 %) is scaled up and marked ``|rescaledx1000`` in
``source``; any remaining adjacent change of more than 50x is only counted/flagged. No split events exist at
import time, so a genuine split of more than 50x cannot be told apart and is flagged too.

Use note: rows of one filing carry the same ``asof`` and several ``period_end`` (a 10-Q repeats the prior
year-end balance); the store sorts by (asof, period_end), so "the last row with asof <= t" is the newest period
of the newest filing. An amended filing that only restates an old period can regress that rule; the report
counts such "stale" rows (``stale_restated_rows``).

Not done here: ``write_manifest`` (snapshot hashing is a separate step), per-class share splits, split
adjustment (shares are as reported, i.e. as of ``period_end``; the panel adjusts for later splits).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from lab import labcfg, store

log = logging.getLogger(__name__)

SOURCE_TAG = "terminal_snapshot_20260731"
SNAPSHOT_DATE = date(2026, 7, 31)
PLACEHOLDER_DATE = SNAPSHOT_DATE
ENV_TERMINAL_DIR = "LAB_TERMINAL_DATA_DIR"
REPORT_NAME = "terminal_import_report.json"
DRYRUN_REPORT_NAME = "terminal_import_report.dryrun.json"
NOT_FOUND_SENTINEL = b"\x00not-found\x00"

#: Concept priority, best first. ``(namespace, concept)``.
CONCEPTS: tuple[tuple[str, str], ...] = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
)
SOURCE_NAMES: tuple[str, ...] = tuple(f"{ns}:{c}" for ns, c in CONCEPTS)

JUMP_FACTOR = 50.0
RESCALE_FACTORS: tuple[float, ...] = (1_000.0, 1_000_000.0)
RESCALE_TOL = 0.25            # scaled value must be within +-25 % of both neighbours
MCAP_DEVIATION = 0.30
YEARS = tuple(range(2010, 2027))
TOP_N = 20


class ImportErrorLab(Exception):
    """Raised for unusable inputs (missing source files etc.); never swallowed."""


# --------------------------------------------------------------------------------------------------------
# pure parsing / selection
# --------------------------------------------------------------------------------------------------------
@dataclass
class Obs:
    """One raw companyfacts share entry after basic validation."""

    asof: date
    period_end: date
    shares: float
    rank: int                 # index into CONCEPTS (0 = best)
    duration: int             # days between ``start`` and ``end``; 0 for instants
    accn: str


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str) or len(value) != 10:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def parse_companyfacts(doc: Mapping[str, Any]) -> tuple[list[Obs], Counter]:
    """Extract share observations of the three concepts from one ``companyfacts`` document.

    Returns ``(observations, stats)``. ``stats`` counts: ``entries`` (all entries seen), ``malformed`` (bad
    dates / non-numeric value), ``non_positive`` (value <= 0), ``asof_before_period_end`` (filed < end, dropped),
    ``non_shares_unit_entries`` (entries under a unit other than ``shares``, ignored). Pure; no I/O.
    """
    stats: Counter = Counter()
    out: list[Obs] = []
    facts = doc.get("facts") if isinstance(doc, Mapping) else None
    if not isinstance(facts, Mapping):
        stats["no_facts"] += 1
        return out, stats
    for rank, (ns, concept) in enumerate(CONCEPTS):
        node = (facts.get(ns) or {}).get(concept) if isinstance(facts.get(ns), Mapping) else None
        if not isinstance(node, Mapping):
            continue
        units = node.get("units")
        if not isinstance(units, Mapping):
            continue
        for unit, entries in units.items():
            if not isinstance(entries, list):
                continue
            if unit != "shares":
                stats["non_shares_unit_entries"] += len(entries)
                continue
            for e in entries:
                stats["entries"] += 1
                if not isinstance(e, Mapping):
                    stats["malformed"] += 1
                    continue
                filed, end = _parse_date(e.get("filed")), _parse_date(e.get("end"))
                val = e.get("val")
                if (filed is None or end is None or isinstance(val, bool)
                        or not isinstance(val, (int, float)) or not math.isfinite(val)):
                    stats["malformed"] += 1
                    continue
                if val <= 0:
                    stats["non_positive"] += 1
                    continue
                if filed < end:
                    stats["asof_before_period_end"] += 1
                    continue
                start = _parse_date(e.get("start"))
                dur = (end - start).days if start is not None and start <= end else 0
                out.append(Obs(filed, end, float(val), rank, dur, str(e.get("accn", ""))))
    return out, stats


def select_observations(obs: Iterable[Obs]) -> tuple[list[dict[str, Any]], Counter]:
    """Collapse raw observations to one row per (asof, period_end), sorted ascending by that key.

    Winner per key: best concept, then shortest duration, then greatest accession number, then larger value.
    Counters: ``keys`` (output rows), ``merged_same_value`` (extra rows with the winner's value, dropped),
    ``conflict_keys`` (keys whose candidates disagree on value) split into ``conflict_cross_concept``,
    ``conflict_duration`` (same concept, different period length, typically YTD vs quarter averages) and
    ``conflict_same_concept`` (same concept and duration but different values: amendments, per-class facts,
    typos), and ``conflict_rows_dropped``. Each output dict: asof, period_end, shares, source (concept name).
    """
    stats: Counter = Counter()
    groups: dict[tuple[date, date], list[Obs]] = {}
    for o in obs:
        groups.setdefault((o.asof, o.period_end), []).append(o)
    rows: list[dict[str, Any]] = []
    for key in sorted(groups):
        cands = groups[key]
        ordered = sorted(cands, key=lambda c: c.shares, reverse=True)
        ordered = sorted(ordered, key=lambda c: c.accn, reverse=True)
        ordered = sorted(ordered, key=lambda c: (c.rank, c.duration))
        win = ordered[0]
        same = [c for c in cands if c.shares == win.shares]
        losers = [c for c in cands if c.shares != win.shares]
        stats["merged_same_value"] += len(same) - 1
        if losers:
            stats["conflict_keys"] += 1
            stats["conflict_rows_dropped"] += len(losers)
            if any(c.rank == win.rank and c.duration == win.duration for c in losers):
                stats["conflict_same_concept"] += 1
            elif any(c.rank == win.rank for c in losers):
                stats["conflict_duration"] += 1
            else:
                stats["conflict_cross_concept"] += 1
        rows.append({"asof": key[0], "period_end": key[1], "shares": win.shares, "source": SOURCE_NAMES[win.rank]})
    stats["keys"] = len(rows)
    return rows, stats


def _ratio(a: float, b: float) -> float:
    return a / b


def sanity_scan(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rescale unambiguous unit errors and flag >50x jumps in a sorted series (input is not modified).

    Rescale: ``shares * K`` (K = 1e3 or 1e6) lies within ``RESCALE_TOL`` of BOTH neighbours (needs two
    neighbours) -> value scaled, ``source`` gets the suffix ``|rescaledx<K>``. Evaluated on the original neighbours.
    Afterwards every adjacent pair with a change of more than ``JUMP_FACTOR`` (either direction) is a *jump*;
    a row whose two adjacent changes are both jumps in opposite directions is a *spike*, otherwise a *level
    shift*. Jumps are only reported. Returns ``(rows, info)`` with ``info`` keys ``rescaled`` (list of
    dicts: asof, period_end, factor, before, after), ``jumps`` (list: asof_from, asof_to, from, to, kind),
    ``n_spikes``, ``n_level_shifts``.
    """
    new = [dict(r) for r in rows]
    vals = [float(r["shares"]) for r in rows]
    rescaled: list[dict[str, Any]] = []
    for i in range(1, len(rows) - 1):
        p, n, v = vals[i - 1], vals[i + 1], vals[i]
        for k in RESCALE_FACTORS:
            lo, hi = 1.0 - RESCALE_TOL, 1.0 + RESCALE_TOL
            if lo <= v * k / p <= hi and lo <= v * k / n <= hi:
                new[i]["shares"] = v * k
                new[i]["source"] = f"{rows[i]['source']}|rescaledx{int(k)}"
                rescaled.append({"asof": rows[i]["asof"], "period_end": rows[i]["period_end"], "factor": k,
                                 "before": v, "after": v * k})
                break
    cur = [float(r["shares"]) for r in new]
    jumps: list[dict[str, Any]] = []
    is_jump = []
    for i in range(1, len(cur)):
        r = cur[i] / cur[i - 1]
        j = r > JUMP_FACTOR or r < 1.0 / JUMP_FACTOR
        is_jump.append(j)
        if j:
            jumps.append({"asof_from": new[i - 1]["asof"], "asof_to": new[i]["asof"], "from": cur[i - 1],
                          "to": cur[i], "kind": "level_shift"})
    n_spikes = 0
    for i in range(1, len(cur) - 1):  # row i has adjacent changes is_jump[i-1] (in) and is_jump[i] (out)
        if is_jump[i - 1] and is_jump[i]:
            up_in, up_out = cur[i] > cur[i - 1], cur[i + 1] > cur[i]
            if up_in != up_out:
                n_spikes += 1
                for jmp in jumps:
                    if jmp["asof_to"] == new[i]["asof"] and jmp["to"] == cur[i]:
                        jmp["kind"] = "spike_in"
                    if jmp["asof_from"] == new[i]["asof"] and jmp["from"] == cur[i]:
                        jmp["kind"] = "spike_out"
    n_shift = sum(1 for j in jumps if j["kind"] == "level_shift")
    return new, {"rescaled": rescaled, "jumps": jumps, "n_spikes": n_spikes, "n_level_shifts": n_shift}


def stale_rows(rows: list[dict[str, Any]]) -> int:
    """Count rows whose ``period_end`` is older than the newest period_end already published by an EARLIER asof."""
    cnt, running, i = 0, None, 0
    while i < len(rows):
        j = i
        while j < len(rows) and rows[j]["asof"] == rows[i]["asof"]:
            j += 1
        for r in rows[i:j]:
            if running is not None and r["period_end"] < running:
                cnt += 1
        top = max(r["period_end"] for r in rows[i:j])
        running = top if running is None else max(running, top)
        i = j
    return cnt


@dataclass
class SeriesResult:
    """Result of processing one company's facts document."""

    rows: list[dict[str, Any]]
    stats: Counter = field(default_factory=Counter)
    rescaled: list[dict[str, Any]] = field(default_factory=list)
    jumps: list[dict[str, Any]] = field(default_factory=list)
    n_spikes: int = 0
    n_level_shifts: int = 0
    stale: int = 0

    def frame(self) -> pd.DataFrame:
        """Shares frame in the store schema (``asof, period_end, shares, source``)."""
        if not self.rows:
            return pd.DataFrame({"asof": pd.Series([], dtype="datetime64[ns]"),
                                 "period_end": pd.Series([], dtype="datetime64[ns]"),
                                 "shares": pd.Series([], dtype="float64"), "source": pd.Series([], dtype=object)})
        df = pd.DataFrame(self.rows, columns=["asof", "period_end", "shares", "source"])
        df["asof"] = pd.to_datetime(df["asof"])
        df["period_end"] = pd.to_datetime(df["period_end"])
        return df.sort_values(["asof", "period_end"], kind="stable").reset_index(drop=True)


def build_company_series(doc: Mapping[str, Any]) -> SeriesResult:
    """Full pure pipeline for one companyfacts document: parse -> select -> sanity scan."""
    obs, st = parse_companyfacts(doc)
    rows, st2 = select_observations(obs)
    rows, info = sanity_scan(rows)
    stats = Counter(st)
    stats.update(st2)
    stats["rescaled"] = len(info["rescaled"])
    return SeriesResult(rows=rows, stats=stats, rescaled=info["rescaled"], jumps=info["jumps"],
                        n_spikes=info["n_spikes"], n_level_shifts=info["n_level_shifts"], stale=stale_rows(rows))


# --------------------------------------------------------------------------------------------------------
# listing / identity assembly (pure given DataFrames)
# --------------------------------------------------------------------------------------------------------
def make_sid(cik: int, ticker: str) -> str:
    """``US:<CIK zero-padded to 10>:<TICKER>``."""
    return f"US:{int(cik):010d}:{ticker}"


def build_listing(ledger: pd.DataFrame, snapshot: pd.DataFrame, exchange: str | None) -> pd.DataFrame:
    """One row per (cik, ticker) on ``exchange`` (``None`` = NASDAQ and NYSE).

    Columns: ``cik, ticker, exchange`` (upper case), ``is_primary`` (ticker equals the snapshot's ticker of that
    CIK), ``n_tickers_all`` (listed tickers of the CIK on any exchange in the ledger), ``n_tickers_sel`` (on the
    selected exchange). Empty tickers are dropped; duplicates removed.
    """
    led = ledger[["cik", "ticker", "exchange"]].copy()
    led["ticker"] = led["ticker"].fillna("").astype(str).str.strip()
    led["exchange"] = led["exchange"].fillna("").astype(str).str.strip().str.upper()
    led = led[led["ticker"] != ""].drop_duplicates(["cik", "ticker"])
    all_cnt = led.groupby("cik")["ticker"].nunique()
    if exchange is None:
        sel = led[led["exchange"].isin(["NASDAQ", "NYSE"])]
    else:
        sel = led[led["exchange"] == exchange.upper()]
    sel = sel.copy()
    prim = snapshot[["cik", "ticker"]].rename(columns={"ticker": "primary"})
    sel = sel.merge(prim, on="cik", how="left")
    sel["is_primary"] = sel["ticker"] == sel["primary"]
    sel = sel.drop(columns="primary")
    sel["n_tickers_all"] = sel["cik"].map(all_cnt).astype(int)
    sel["n_tickers_sel"] = sel.groupby("cik")["ticker"].transform("nunique").astype(int)
    return sel.sort_values(["cik", "ticker"]).reset_index(drop=True)


def build_identity_tables(listing: pd.DataFrame, names: Mapping[int, str],
                          coverage: Mapping[int, tuple[date, date, int]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the ``identity`` and ``tickers`` frames from the listing.

    Price coverage (min/max bar date of the CIK) is applied only to ``is_primary`` rows; everything else gets the
    placeholder dates (see module docstring).
    """
    rows_i, rows_t = [], []
    for r in listing.itertuples(index=False):
        sid = make_sid(r.cik, r.ticker)
        cov = coverage.get(int(r.cik)) if r.is_primary else None
        first, last = (cov[0], cov[1]) if cov else (PLACEHOLDER_DATE, PLACEHOLDER_DATE)
        rows_i.append({"sid": sid, "name": names.get(int(r.cik)) or r.ticker, "first_date": first,
                       "last_date": last, "delisted": False, "delist_date": None, "delist_reason": "",
                       "source": SOURCE_TAG})
        rows_t.append({"sid": sid, "ticker": r.ticker, "exchange": r.exchange, "from_date": first, "to_date": None})
    ident = pd.DataFrame(rows_i)
    tick = pd.DataFrame(rows_t)
    for col in ("first_date", "last_date"):
        ident[col] = pd.to_datetime(ident[col])
    ident["delist_date"] = pd.to_datetime(ident["delist_date"])
    ident["delisted"] = ident["delisted"].astype(bool)
    tick["from_date"] = pd.to_datetime(tick["from_date"])
    tick["to_date"] = pd.to_datetime(tick["to_date"])
    return ident, tick


def mcap_deviation(shares: float, close: float, snap_mcap: float) -> float | None:
    """Relative deviation ``implied/snapshot - 1`` of ``shares*close`` from the snapshot market cap (``None`` if
    any input is unusable)."""
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (shares, close, snap_mcap)):
        return None
    return shares * close / snap_mcap - 1.0


# --------------------------------------------------------------------------------------------------------
# I/O on the terminal data folder (read only)
# --------------------------------------------------------------------------------------------------------
def terminal_dir() -> Path:
    """Terminal data folder: env ``LAB_TERMINAL_DATA_DIR`` or ``~/terminal/data``."""
    env = os.environ.get(ENV_TERMINAL_DIR, "").strip()
    return Path(env) if env else Path.home() / "terminal" / "data"


class CacheReader:
    """Read-only key lookups in ``cache.sqlite`` (primary-key lookups only; never scans the table)."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise ImportErrorLab(f"cache.sqlite not found: {path}")
        self._con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)

    def get(self, key: str) -> bytes | None:
        row = self._con.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return None if row is None else bytes(row[0])

    def get_json(self, key: str) -> tuple[dict[str, Any] | None, str]:
        """Return ``(document, status)``; status in ``ok|missing|not_found_sentinel|bad_json``."""
        raw = self.get(key)
        if raw is None:
            return None, "missing"
        if raw == NOT_FOUND_SENTINEL:
            return None, "not_found_sentinel"
        try:
            doc = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return None, "bad_json"
        if not isinstance(doc, dict):
            return None, "bad_json"
        return doc, "ok"

    def close(self) -> None:
        self._con.close()


def read_price_coverage(tdir: Path) -> dict[int, tuple[date, date, int]]:
    """``cik -> (first bar date, last bar date, n bars)`` over every ``raw_cache*.duckdb`` (read only).

    Bar timestamps are UTC instants of the US open (13:30/14:30 UTC), so the UTC calendar date is the exchange
    date. Min/max over the union of the five files; bar counts are not de-duplicated across files (informational).
    """
    files = sorted(tdir.glob("raw_cache*.duckdb"))
    if not files:
        return {}
    import duckdb  # local import: only needed here

    cov: dict[int, list[Any]] = {}
    for f in files:
        con = duckdb.connect(str(f), read_only=True)
        try:
            rows = con.execute(
                "SELECT cik, min(CAST(ts AT TIME ZONE 'UTC' AS DATE)), max(CAST(ts AT TIME ZONE 'UTC' AS DATE)), "
                "count(*) FROM price_bars GROUP BY cik").fetchall()
        finally:
            con.close()
        for cik, lo, hi, n in rows:
            cur = cov.get(int(cik))
            if cur is None:
                cov[int(cik)] = [lo, hi, int(n)]
            else:
                cur[0], cur[1], cur[2] = min(cur[0], lo), max(cur[1], hi), max(cur[2], int(n))
    return {k: (v[0], v[1], v[2]) for k, v in cov.items()}


# --------------------------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------------------------
def _iso(d: Any) -> str | None:
    return None if d is None else d.isoformat()


def _json_default(o: Any) -> Any:
    if isinstance(o, (date, datetime, pd.Timestamp)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=1, default=_json_default, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run_import(tdir: Path, exchange: str | None = "NASDAQ", limit: int | None = None,
               dry_run: bool = False) -> dict[str, Any]:
    """Run the import and return the report dict (also written to ``<data dir>/terminal_import_report.json``;
    a dry run writes ``terminal_import_report.dryrun.json`` and nothing into the store).

    ``limit``: keep only the ``limit`` CIKs with the largest snapshot market cap (so a small test run contains
    recognisable large names).
    """
    t0 = time.time()
    for name in ("ledger.parquet", "live_snapshot.parquet", "cache.sqlite"):
        if not (tdir / name).is_file():
            raise ImportErrorLab(f"missing source file: {tdir / name}")
    ledger = pd.read_parquet(tdir / "ledger.parquet")
    snap = pd.read_parquet(tdir / "live_snapshot.parquet")
    listing = build_listing(ledger, snap, exchange)
    if listing.empty:
        raise ImportErrorLab(f"no listed tickers for exchange {exchange!r}")
    snap_by_cik = snap.drop_duplicates("cik").set_index("cik")
    if limit is not None:
        rank = snap_by_cik["mcap"].fillna(0.0).sort_values(ascending=False)
        keep = [c for c in rank.index if c in set(listing["cik"])][: int(limit)]
        listing = listing[listing["cik"].isin(keep)].reset_index(drop=True)
    ciks = sorted(set(int(c) for c in listing["cik"]))

    coverage = read_price_coverage(tdir)
    reader = CacheReader(tdir / "cache.sqlite")
    series: dict[int, SeriesResult] = {}
    names: dict[int, str] = {}
    cf_status: Counter = Counter()
    totals: Counter = Counter()
    try:
        for n, cik in enumerate(ciks, 1):
            doc, status = reader.get_json(f"edgar::companyfacts::{cik:010d}")
            cf_status[status] += 1
            if doc is not None:
                res = build_company_series(doc)
                series[cik] = res
                totals.update(res.stats)
                nm = doc.get("entityName")
                if isinstance(nm, str) and nm.strip():
                    names[cik] = nm.strip()
            if cik not in names:
                sub, _ = reader.get_json(f"edgar::submissions::{cik:010d}")
                if sub and isinstance(sub.get("name"), str) and sub["name"].strip():
                    names[cik] = sub["name"].strip()
            if n % 500 == 0:
                log.info("processed %d/%d CIKs (%.0fs)", n, len(ciks), time.time() - t0)
    finally:
        reader.close()

    ident, tick = build_identity_tables(listing, names, coverage)
    sids_by_cik: dict[int, list[str]] = {}
    for r in listing.itertuples(index=False):
        sids_by_cik.setdefault(int(r.cik), []).append(make_sid(r.cik, r.ticker))

    report = _build_report(tdir, exchange, limit, dry_run, listing, snap_by_cik, series, ident, coverage,
                           sids_by_cik, cf_status, totals)

    if not dry_run:
        store.write_identity(ident)
        store.write_tickers(tick)
        n_written = 0
        for cik, res in series.items():
            if not res.rows:
                continue
            df = res.frame()
            for sid in sids_by_cik[cik]:
                store.write_shares(sid, df)
                n_written += 1
        report["counts"]["shares_files_written"] = n_written
    report["runtime_seconds"] = round(time.time() - t0, 1)
    out = labcfg.data_dir() / (DRYRUN_REPORT_NAME if dry_run else REPORT_NAME)
    _write_report(out, report)
    report["report_path"] = str(out)
    return report


def _build_report(tdir: Path, exchange: str | None, limit: int | None, dry_run: bool, listing: pd.DataFrame,
                  snap_by_cik: pd.DataFrame, series: Mapping[int, SeriesResult], ident: pd.DataFrame,
                  coverage: Mapping[int, tuple[date, date, int]], sids_by_cik: Mapping[int, list[str]],
                  cf_status: Counter, totals: Counter) -> dict[str, Any]:
    n_sids = len(listing)
    has_rows = {c for c, r in series.items() if r.rows}
    sids_with = sum(len(sids_by_cik[c]) for c in has_rows)
    prim = listing[listing["is_primary"]]
    prim_with = int(prim["cik"].isin(has_rows).sum())
    priced = prim[prim["cik"].isin(coverage.keys())]

    # first asof year, coverage by year
    first_year: Counter = Counter()
    sid_years: dict[str, set[int]] = {}
    sid_first_asof_year: dict[str, int] = {}
    for c in has_rows:
        yrs = {r["asof"].year for r in series[c].rows}
        fy = min(yrs)
        for sid in sids_by_cik[c]:
            sid_years[sid] = yrs
            sid_first_asof_year[sid] = fy
            first_year[fy] += 1
    prim_sids = [make_sid(r.cik, r.ticker) for r in priced.itertuples(index=False)]
    first_bar_year = {make_sid(r.cik, r.ticker): coverage[int(r.cik)][0].year
                      for r in priced.itertuples(index=False)}
    by_year: dict[str, Any] = {}
    all_sids = [make_sid(r.cik, r.ticker) for r in listing.itertuples(index=False)]
    for y in YEARS:
        in_year = sum(1 for s in all_sids if y in sid_years.get(s, ()))
        known = sum(1 for s in all_sids if s in sid_first_asof_year and sid_first_asof_year[s] <= y)
        entry: dict[str, Any] = {"n_sids": n_sids, "obs_asof_in_year": in_year,
                                 "frac_obs_asof_in_year": round(in_year / n_sids, 4),
                                 "known_by_year_end": known, "frac_known_by_year_end": round(known / n_sids, 4)}
        alive = [s for s in prim_sids if first_bar_year[s] <= y]
        if alive:
            entry["priced_primary_alive_n"] = len(alive)
            entry["priced_primary_alive_frac_in_year"] = round(
                sum(1 for s in alive if y in sid_years.get(s, ())) / len(alive), 4)
            entry["priced_primary_alive_frac_known"] = round(
                sum(1 for s in alive if s in sid_first_asof_year and sid_first_asof_year[s] <= y) / len(alive), 4)
        by_year[str(y)] = entry

    # implied mcap, deviations, top list (company level, primary ticker, snapshot close)
    top, dev = [], []
    for r in prim.itertuples(index=False):
        c = int(r.cik)
        res = series.get(c)
        if not res or not res.rows or c not in snap_by_cik.index:
            continue
        last = res.rows[-1]
        s = snap_by_cik.loc[c]
        implied = last["shares"] * float(s["close"]) if pd.notna(s["close"]) else float("nan")
        top.append({"cik": c, "ticker": r.ticker, "shares": last["shares"], "asof": last["asof"],
                    "period_end": last["period_end"], "source": last["source"], "close": float(s["close"]),
                    "implied_mcap": implied, "snapshot_mcap": None if pd.isna(s["mcap"]) else float(s["mcap"])})
        d = mcap_deviation(last["shares"], float(s["close"]), float(s["mcap"]) if pd.notna(s["mcap"]) else float("nan"))
        if d is not None and abs(d) > MCAP_DEVIATION:
            dev.append({"cik": c, "ticker": r.ticker, "deviation": round(d, 4), "implied_mcap": implied,
                        "snapshot_mcap": float(s["mcap"]), "shares": last["shares"], "asof": last["asof"],
                        "source": last["source"], "snapshot_shares": None if pd.isna(s["shares"]) else float(s["shares"]),
                        "n_sids": len(sids_by_cik[c])})
    top = sorted((t for t in top if math.isfinite(t["implied_mcap"])), key=lambda t: -t["implied_mcap"])[:TOP_N]
    dev.sort(key=lambda d: -(d["snapshot_mcap"] or 0.0))

    multi = []
    for c, sids in sids_by_cik.items():
        if len(sids) > 1:
            sub = listing[listing["cik"] == c]
            multi.append({"cik": c, "sids": sids, "tickers": list(sub["ticker"]), "company_level": True,
                          "n_tickers_all_exchanges": int(sub["n_tickers_all"].iloc[0]),
                          "has_shares": c in has_rows,
                          "snapshot_mcap": None if c not in snap_by_cik.index or pd.isna(snap_by_cik.loc[c, "mcap"])
                          else float(snap_by_cik.loc[c, "mcap"])})
    multi.sort(key=lambda m: -(m["snapshot_mcap"] or 0.0))

    rescaled = [{"cik": c, "ticker": sids_by_cik[c][0].split(":")[-1], **{k: v for k, v in x.items()}}
                for c, r in series.items() for x in r.rescaled]
    jumps = [{"cik": c, "ticker": sids_by_cik[c][0].split(":")[-1], **j} for c, r in series.items() for j in r.jumps]
    prim_tickers = {int(r.cik): r.ticker for r in prim.itertuples(index=False)}
    snapshot_not_in_listing = sorted(
        int(c) for c in set(listing["cik"]) if c not in prim_tickers)

    counts = {
        "sids": n_sids, "ciks": len(sids_by_cik), "primary_sids": len(prim), "secondary_sids": n_sids - len(prim),
        "sids_with_shares": sids_with, "sids_without_shares": n_sids - sids_with,
        "primary_sids_with_shares": prim_with, "ciks_with_shares": len(has_rows),
        "ciks_companyfacts_status": dict(cf_status), "ciks_companyfacts_ok_but_no_share_concept":
            sum(1 for c, r in series.items() if not r.rows),
        "sids_with_price_coverage": int(len(priced)), "sids_with_placeholder_dates":
            int((ident["first_date"] == pd.Timestamp(PLACEHOLDER_DATE)).sum()),
        "multi_ticker_ciks": len(multi), "ciks_not_primary_in_snapshot": len(snapshot_not_in_listing),
        "deviating_mcap_ciks": len(dev),
        "source_concept_rows": dict(Counter(r["source"].split("|")[0] for s in series.values() for r in s.rows)),
    }
    keys = ["entries", "malformed", "non_positive", "asof_before_period_end", "non_shares_unit_entries",
            "merged_same_value", "conflict_keys", "conflict_cross_concept", "conflict_duration",
            "conflict_same_concept", "conflict_rows_dropped", "keys", "rescaled"]
    sanity = {k: int(totals.get(k, 0)) for k in keys}
    sanity.update({"jumps_gt50x": len(jumps), "spikes": sum(r.n_spikes for r in series.values()),
                   "level_shifts": sum(r.n_level_shifts for r in series.values()),
                   "stale_restated_rows": sum(r.stale for r in series.values()),
                   "ciks_with_jump_flag": len({j["cik"] for j in jumps})})
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": SOURCE_TAG, "terminal_dir": str(tdir), "exchange_filter": exchange or "NASDAQ+NYSE",
        "limit": limit, "dry_run": dry_run,
        "notes": ["exchange labels are the 2026-07-31 SEC submissions values, NOT point-in-time",
                  "identity first/last dates are Yahoo price coverage (2016+), not listing dates; sids without "
                  f"bars carry the placeholder {PLACEHOLDER_DATE.isoformat()}",
                  "shares are company-level for every sid of a CIK (company_level=true); no per-class split",
                  "'weighted average' source rows are period averages, not point-in-time counts"],
        "counts": counts, "sanity_filters": sanity,
        "first_asof_year_distribution": {str(k): v for k, v in sorted(first_year.items())},
        "coverage_by_year": by_year,
        "top20_by_implied_mcap": top,
        "multi_ticker_ciks": multi,
        "deviating_mcap_ciks": dev,
        "rescaled_observations": rescaled,
        "jump_flags": jumps,
    }


def shares_selfcheck(sids: Iterable[str] | None = None) -> dict[str, Any]:
    """Read every shares file back through the store and run ``qa.check_shares`` (the shares part of QA; the full
    ``qa.run_qa`` needs bars). Returns counts: ``files``, ``rows``, ``findings`` (list of qa findings repr),
    ``bars_available`` (bool; ``list_sids('bars')`` raising ``StoreError`` is reported, not hidden)."""
    from lab import qa  # local import: keeps the importer usable if qa changes

    try:
        bars = store.list_sids("bars")
        bars_ok = True
    except store.StoreError as exc:
        bars, bars_ok = [], False
        log.warning("bars not available: %s", exc)
    sid_list = sorted(sids) if sids is not None else store.list_sids("shares")
    rows, findings = 0, []
    for sid in sid_list:
        df = store.read_shares(sid)
        rows += len(df)
        findings += [repr(f) for f in qa.check_shares(sid, df)]
    return {"files": len(sid_list), "rows": rows, "findings": findings, "bars_available": bars_ok,
            "n_bars_files": len(bars)}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code (0 ok, 2 unusable input)."""
    ap = argparse.ArgumentParser(prog="python -m lab.collectors.terminal_import", description=__doc__.split("\n")[0])
    ap.add_argument("--exchange", default="NASDAQ", help="NASDAQ (default), NYSE, or ALL (= NASDAQ+NYSE)")
    ap.add_argument("--limit", type=int, default=None, help="only the N CIKs with the largest snapshot market cap")
    ap.add_argument("--dry-run", action="store_true", help="parse everything, write no store files")
    ap.add_argument("--terminal-dir", default=None, help="override the terminal data folder (read only)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    exch = None if args.exchange.upper() == "ALL" else args.exchange.upper()
    tdir = Path(args.terminal_dir) if args.terminal_dir else terminal_dir()
    try:
        rep = run_import(tdir, exch, args.limit, args.dry_run)
    except ImportErrorLab as exc:
        sys.stderr.write(f"terminal_import: {exc}\n")
        return 2
    c = rep["counts"]
    sys.stdout.write(
        f"{'DRY RUN ' if args.dry_run else ''}sids={c['sids']} with_shares={c['sids_with_shares']} "
        f"multi_ticker_ciks={c['multi_ticker_ciks']} deviating={c['deviating_mcap_ciks']} "
        f"runtime={rep['runtime_seconds']}s report={rep['report_path']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
