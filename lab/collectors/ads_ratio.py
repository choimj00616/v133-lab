"""Lab-owned ADS ratio table: ordinary shares per ADS, derived from a price-consistent reference (Yahoo).

Run::

    python -m lab.collectors.ads_ratio --raw-shares-dir <dir with the RAW shares/*.parquet> [--no-fetch] [--limit N]

Problem
-------
The SEC share counts in ``shares/<sid>.parquet`` are ordinary shares, but for ADS issuers (ONC, ZLAB, AKTX, ...)
the traded price is per ADS, so ``price * SEC shares`` overstates the market cap by the ADS ratio. The terminal
folder's ``adr_ratios.csv`` has a single verified row (ONC).

Method (all steps are data-cleaning, nothing here is a signal)
--------------------------------------------------------------
1. For every sid with a shares file fetch a *current* reference share count that is consistent with the traded
   price from Yahoo (``yfinance``): ``fast_info.shares`` (field ``fast_info.shares``), else ``info['sharesOutstanding']``
   (``info.sharesOutstanding``), else ``market_cap / last_price`` (``cap_over_price``). The raw answers (shares,
   market cap, last price, field used, errors, fetch time) are cached in ``<data dir>/yahoo_ref_shares.json``;
   re-runs only fetch tickers without a successful entry. Failures are stored with their error text and listed in
   the report, never skipped silently. Calls are throttled (>= 0.4 s between network calls, generic browser UA).
2. ``sec_shares`` = the latest *instant-concept* observation of the RAW series (``dei:EntityCommonStockSharesOutstanding``
   or ``us-gaap:CommonStockSharesOutstanding``; latest ``asof``, ties -> latest ``period_end``; the importer's own
   value, no cleaning, no ADS division). ``ratio_raw = sec_shares / yahoo_shares``.
3. Classification (``classify``):
   * ``consistent``       ``0.8 <= ratio_raw <= 1.25``                      -> ratio 1 (nothing to do);
   * ``ads_ratio``        ``ratio_raw`` within 6 % of a value in ``ADS_RATIOS`` (2 ... 2000, plus 1/2 and 1/4) AND the
                          issuer looks foreign (name contains plc/Ltd/Limited/N.V./S.A./AG/SE/ADS/ADR) AND the CIK
                          has only one sid with shares (a CIK with several share classes is never corrected: Yahoo
                          counts one class) -> ratio = that value;
   * ``ads_ratio_derived`` (an addition, less certain): foreign name, single class, ``ratio_raw`` above the largest
                          table value (2000 + 6 %): no ADS programme in the table fits, but an unscaled ordinary-share
                          count would be absurd, so the ratio is the measured ``ratio_raw`` itself (3 significant
                          digits). By construction this makes the implied cap equal Yahoo's cap; if Yahoo's count is
                          stale the correction is only as good as that count. Listed separately in the report.
   * ``minor_deviation``  not matched above but ``0.5 <= ratio_raw <= 2`` -> not corrected;
   * ``unresolved``       everything else (multi-class companies such as CME/IBKR/AFRM/FOX, stale or wrong
                          references, unusual ADS ratios) -> listed in the report, NOT corrected;
   * ``no_yahoo`` / ``no_sec``  reference or SEC count missing.
4. Outputs: ``<data dir>/ads_ratios_lab.csv`` (sid, cik, ticker, ratio, ratio_raw, sec_shares, yahoo_shares,
   yahoo_field, fetched_at, rule; one row per sid) and ``<data dir>/ads_ratio_report.json`` (class counts, corrected
   names, the 30 largest unresolved, anchor measurements, failures).
   ``lab.collectors.shares_clean`` divides the shares of the ``ads_ratio`` and ``ads_ratio_derived`` rows by their ratio.

IMPORTANT ASSUMPTIONS
---------------------
* The ratio is a PRESENT-DAY value applied to ALL history. ADS ratios do change (re-ratios, e.g. when an ADS
  programme is restructured); the table cannot see that. This is an assumption, not a measurement.
* This is a static data-cleaning correction of the share-count unit, not a signal input and it must never be
  tuned against returns.
* The Yahoo reference is itself imperfect (stale counts, one class only for dual-class names); ``unresolved`` rows
  are reported and left alone.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from lab import labcfg, store

log = logging.getLogger(__name__)

CACHE_NAME = "yahoo_ref_shares.json"
CSV_NAME = "ads_ratios_lab.csv"
REPORT_NAME = "ads_ratio_report.json"

CONSISTENT_LO, CONSISTENT_HI = 0.8, 1.25
LOOSE_LO, LOOSE_HI = 0.5, 2.0
RATIO_TOL = 0.06
ADS_RATIOS: tuple[float, ...] = (0.25, 0.5, 2, 3, 4, 5, 6, 8, 10, 12, 13, 15, 16, 20, 24, 25, 30, 40, 50, 60, 80,
                                 100, 150, 200, 300, 500, 1000, 2000)
CALL_GAP_S = 0.4
TICKER_GAP_S = 0.5
INSTANT_CONCEPTS = ("dei:EntityCommonStockSharesOutstanding", "us-gaap:CommonStockSharesOutstanding")
ANCHORS: dict[str, float] = {"ONC": 13.0, "PDD": 4.0, "JD": 2.0, "BIDU": 8.0, "NTES": 5.0, "AZN": 0.5, "ASML": 1.0,
                             "ARM": 1.0}
_FOREIGN_RE = re.compile(r"(\bPLC\b|\bLTD\b|\bLIMITED\b|\bN\.?\s?V\.?(?=\W|$)|\bS\.?\s?A\.?(?=\W|$)|\bAG\b|\bSE\b|\bADS\b|\bADR\b)",
                         re.IGNORECASE)


# --------------------------------------------------------------------------------------------------------
# pure functions
# --------------------------------------------------------------------------------------------------------
def looks_foreign(name: str) -> bool:
    """Name contains plc / Ltd / Limited / N.V. / S.A. / AG / SE / ADS / ADR (``Holdings Ltd`` is covered by Ltd)."""
    return bool(_FOREIGN_RE.search(str(name or "")))


def match_ads_ratio(ratio_raw: float, tol: float = RATIO_TOL, candidates: Iterable[float] = ADS_RATIOS) -> float | None:
    """The candidate within ``tol`` (relative) of ``ratio_raw`` (nearest wins), else None."""
    best, best_err = None, None
    for c in candidates:
        err = abs(ratio_raw / c - 1.0)
        if err <= tol and (best_err is None or err < best_err):
            best, best_err = float(c), err
    return best


def classify(ratio_raw: float | None, name: str, multi_class: bool = False) -> tuple[str, float]:
    """Return ``(rule, ratio)``; see the module docstring. ``ratio`` is 1.0 unless rule is ``ads_ratio``."""
    if ratio_raw is None or not math.isfinite(ratio_raw) or ratio_raw <= 0:
        return "unresolved", 1.0
    if CONSISTENT_LO <= ratio_raw <= CONSISTENT_HI:
        return "consistent", 1.0
    m = match_ads_ratio(ratio_raw)
    if m is not None and looks_foreign(name) and not multi_class:
        return "ads_ratio", m
    if (looks_foreign(name) and not multi_class and ratio_raw > max(ADS_RATIOS) * (1.0 + RATIO_TOL)):
        return "ads_ratio_derived", float(f"{ratio_raw:.3g}")        # beyond the table: ratio = the measured one
    if LOOSE_LO <= ratio_raw <= LOOSE_HI:
        return "minor_deviation", 1.0
    return "unresolved", 1.0


def latest_instant_shares(df: pd.DataFrame) -> dict[str, Any] | None:
    """Latest instant-concept row of a RAW series (latest ``asof``, ties -> latest ``period_end``), or None."""
    if len(df) == 0:
        return None
    base = df["source"].astype(str).str.split("|").str[0]
    sub = df[base.isin(INSTANT_CONCEPTS)]
    if len(sub) == 0:
        return None
    sub = sub.sort_values(["asof", "period_end"], kind="mergesort")
    row = sub.iloc[-1]
    return {"shares": float(row["shares"]), "asof": pd.Timestamp(row["asof"]).date().isoformat(),
            "source": str(row["source"])}


def yahoo_symbol(ticker: str) -> str:
    """Yahoo spelling of a ticker (share-class dot -> dash)."""
    return ticker.replace(".", "-")


def reference_shares(rec: Mapping[str, Any]) -> tuple[float | None, str]:
    """Pick the reference count of a cache record: fast_info shares, info shares, market_cap / last_price."""
    if rec.get("error") and not rec.get("shares") and not rec.get("info_shares") and not rec.get("market_cap"):
        return None, "error"
    for key, field in (("shares", "fast_info.shares"), ("info_shares", "info.sharesOutstanding")):
        v = rec.get(key)
        if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
            return float(v), field
    cap, px = rec.get("market_cap"), rec.get("last_price")
    if (isinstance(cap, (int, float)) and isinstance(px, (int, float)) and math.isfinite(cap) and math.isfinite(px)
            and cap > 0 and px > 0):
        return float(cap) / float(px), "cap_over_price"
    return None, "none"


def build_rows(sec: Mapping[str, Mapping[str, Any]], cache: Mapping[str, Mapping[str, Any]],
               names: Mapping[str, str], multi_class_ciks: set[str]) -> list[dict[str, Any]]:
    """One output row per sid in ``sec`` (sid -> latest raw instant info or None)."""
    rows = []
    for sid in sorted(sec):
        parts = sid.split(":")
        cik, tk = (parts[1], ":".join(parts[2:])) if len(parts) >= 3 else (sid, sid)
        s = sec[sid]
        rec = cache.get(tk, {})
        ys, field = reference_shares(rec) if rec else (None, "not_fetched")
        row = {"sid": sid, "cik": cik, "ticker": tk, "ratio": 1.0, "ratio_raw": None,
               "sec_shares": s["shares"] if s else None, "sec_asof": s["asof"] if s else None,
               "yahoo_shares": ys, "yahoo_field": field, "yahoo_cap": rec.get("market_cap") if rec else None,
               "yahoo_price": rec.get("last_price") if rec else None,
               "fetched_at": rec.get("fetched_at", "") if rec else "", "rule": "", "name": names.get(sid, "")}
        if s is None:
            row["rule"] = "no_sec"
        elif ys is None:
            row["rule"] = "no_yahoo"
        else:
            row["ratio_raw"] = s["shares"] / ys
            row["rule"], row["ratio"] = classify(row["ratio_raw"], row["name"], cik in multi_class_ciks)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------------
# Yahoo fetch (network; injectable for tests)
# --------------------------------------------------------------------------------------------------------
def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def yfinance_fetch(symbol: str, gap: float = CALL_GAP_S) -> dict[str, Any]:
    """Fetch raw reference fields for one symbol with yfinance. Never raises: errors go into ``error``."""
    import yfinance as yf
    rec: dict[str, Any] = {"symbol": symbol, "shares": None, "market_cap": None, "last_price": None,
                           "info_shares": None, "error": ""}
    errs: list[str] = []
    try:
        fi = yf.Ticker(symbol).fast_info
        for key, attr in (("shares", "shares"), ("last_price", "last_price"), ("market_cap", "market_cap")):
            try:
                rec[key] = _num(getattr(fi, attr))
            except Exception as exc:                                  # recorded, not swallowed
                errs.append(f"fast_info.{attr}: {type(exc).__name__}: {str(exc)[:80]}")
            time.sleep(gap if key == "shares" else 0.0)
    except Exception as exc:
        errs.append(f"fast_info: {type(exc).__name__}: {str(exc)[:80]}")
    if not rec["shares"] or not rec["market_cap"]:
        time.sleep(gap)
        try:
            info = yf.Ticker(symbol).info
            rec["info_shares"] = _num(info.get("sharesOutstanding"))
            if rec["market_cap"] is None:
                rec["market_cap"] = _num(info.get("marketCap"))
            if rec["last_price"] is None:
                rec["last_price"] = _num(info.get("currentPrice") or info.get("regularMarketPrice"))
        except Exception as exc:
            errs.append(f"info: {type(exc).__name__}: {str(exc)[:80]}")
    rec["error"] = "; ".join(errs)
    return rec


def _is_success(rec: Mapping[str, Any]) -> bool:
    return reference_shares(rec)[0] is not None


def load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    return dict(d.get("tickers", {}))


def save_cache(path: Path, tickers: Mapping[str, Any]) -> None:
    """Atomic UTF-8 write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps({"updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "tickers": dict(tickers)}, indent=0, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def fetch_all(tickers: Iterable[str], cache_path: Path, fetcher: Callable[[str], dict[str, Any]] = yfinance_fetch,
              sleep: float = TICKER_GAP_S, retry_failed: bool = True, limit: int | None = None,
              save_every: int = 40) -> dict[str, Any]:
    """Fill the cache for ``tickers`` (skips successful entries; failures are retried once per call and recorded)."""
    cache = load_cache(cache_path)
    todo = [t for t in tickers if t not in cache or (retry_failed and not _is_success(cache[t]))]
    if limit is not None:
        todo = todo[:limit]
    n = 0
    for t in todo:
        rec = fetcher(yahoo_symbol(t))
        rec["fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cache[t] = rec
        n += 1
        if n % save_every == 0:
            save_cache(cache_path, cache)
            log.info("fetched %d / %d", n, len(todo))
        time.sleep(sleep)
    save_cache(cache_path, cache)
    return cache


# --------------------------------------------------------------------------------------------------------
# store-level
# --------------------------------------------------------------------------------------------------------
def read_raw_dir(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Read every ``*.parquet`` of a raw shares directory (sid from the file name)."""
    out = {}
    for p in sorted(raw_dir.glob("*.parquet")):
        df = pd.read_parquet(p)
        for c in ("asof", "period_end"):
            df[c] = pd.to_datetime(df[c])
        out[store.filename_to_sid(p.stem)] = df
    return out


def build_report(rows: list[dict[str, Any]], cache: Mapping[str, Any], dry_missing: list[str]) -> dict[str, Any]:
    by = pd.DataFrame(rows)
    counts = by["rule"].value_counts().to_dict() if len(by) else {}
    ads = by[by["rule"].isin(["ads_ratio", "ads_ratio_derived"])].sort_values("sec_shares", ascending=False)
    unres = by[by["rule"] == "unresolved"].copy()
    unres["sec_cap"] = unres["sec_shares"] * unres["yahoo_price"]
    unres = unres.sort_values("sec_cap", ascending=False)
    anchors = {}
    for tk, expect in ANCHORS.items():
        r = by[by["ticker"] == tk]
        if len(r):
            x = r.iloc[0]
            anchors[tk] = {"expected": expect, "ratio_raw": None if pd.isna(x["ratio_raw"]) else float(x["ratio_raw"]),
                           "rule": x["rule"], "ratio_applied": float(x["ratio"])}
        else:
            anchors[tk] = {"expected": expect, "in_store": False}
    def rec(x):
        return {k: (None if (isinstance(x[k], float) and not math.isfinite(x[k])) else x[k])
                for k in ("sid", "ticker", "name", "ratio_raw", "sec_shares", "yahoo_shares", "yahoo_field", "ratio")}
    failures = {t: r.get("error", "") for t, r in cache.items() if not _is_success(r)}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "class_counts": counts, "n_sids": len(rows),
        "ads_corrected": [{**rec(x), "rule": x["rule"]} for _, x in ads.iterrows()],
        "unresolved_top30_by_sec_shares_x_price": [{**rec(x), "sec_cap": None if pd.isna(x["sec_cap"]) else float(x["sec_cap"])}
                                                   for _, x in unres.head(30).iterrows()],
        "unresolved_all": [rec(x) for _, x in unres.iterrows()],
        "anchors": anchors, "yahoo_failures": failures, "n_yahoo_failures": len(failures),
        "tickers_not_fetched": dry_missing,
        "assumptions": ["ratio is a present-day value applied to all history",
                        "static data-cleaning correction, not a signal input",
                        "sec_shares = latest RAW instant count of the importer (no cleaning)"],
    }


def run(raw_dir: Path, fetch: bool = True, limit: int | None = None, sleep: float = TICKER_GAP_S,
        fetcher: Callable[[str], dict[str, Any]] = yfinance_fetch) -> dict[str, Any]:
    """Build ``ads_ratios_lab.csv`` and ``ads_ratio_report.json`` in the data dir; returns the report."""
    raw = read_raw_dir(raw_dir)
    if not raw:
        raise store.StoreError(f"no raw shares files in {raw_dir}")
    ident = store.read_identity()
    from lab.collectors import shares_clean as _sc          # rule 1 decides which sids are worth a reference
    dec = _sc.classify_secondaries(ident)
    raw = {s: d for s, d in raw.items() if dec.get(s) is None or dec[s].action == "keep"}
    names = dict(zip(ident["sid"], ident["name"]))
    sec = {sid: latest_instant_shares(df) for sid, df in raw.items()}
    by_cik: dict[str, int] = {}
    for sid in raw:
        by_cik[sid.split(":")[1]] = by_cik.get(sid.split(":")[1], 0) + 1
    multi = {c for c, n in by_cik.items() if n > 1}
    tickers = sorted({sid.split(":", 2)[2] for sid in raw})
    ddir = labcfg.data_dir()
    cache_path = ddir / CACHE_NAME
    cache = fetch_all(tickers, cache_path, fetcher, sleep, limit=limit) if fetch else load_cache(cache_path)
    rows = build_rows(sec, cache, names, multi)
    cols = ["sid", "cik", "ticker", "ratio", "ratio_raw", "sec_shares", "yahoo_shares", "yahoo_field", "fetched_at", "rule"]
    pd.DataFrame(rows)[cols].to_csv(ddir / CSV_NAME, index=False)
    rep = build_report(rows, cache, [t for t in tickers if t not in cache])
    (ddir / REPORT_NAME).write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.collectors.ads_ratio", description=__doc__.split("\n")[0])
    ap.add_argument("--raw-shares-dir", required=True, help="directory with the RAW (uncleaned) shares/*.parquet")
    ap.add_argument("--no-fetch", action="store_true", help="use the cache only (no network)")
    ap.add_argument("--limit", type=int, default=None, help="fetch at most N tickers this run")
    ap.add_argument("--sleep", type=float, default=TICKER_GAP_S)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        rep = run(Path(args.raw_shares_dir), not args.no_fetch, args.limit, args.sleep)
    except store.StoreError as exc:
        sys.stderr.write(f"ads_ratio: {exc}\n")
        return 2
    sys.stdout.write(f"classes={rep['class_counts']} yahoo_failures={rep['n_yahoo_failures']} "
                     f"not_fetched={len(rep['tickers_not_fetched'])}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
