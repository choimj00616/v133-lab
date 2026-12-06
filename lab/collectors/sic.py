"""Static per-sid SIC table ``<data dir>/sic.parquet`` (current SEC value, NOT point-in-time).

Run::

    python -m lab.collectors.sic --identity PATH [--excluded CSV] [--terminal-dir DIR]
                                 [--fetch-missing --raw-dir DIR]

Source, in order:
1. ``edgar::submissions::<CIK10>`` documents in the terminal ``cache.sqlite`` (read only; fields ``sic``,
   ``sicDescription``). ``fetched_at`` = modification time of ``cache.sqlite`` (the cache stores no per-key time;
   the file was last written 2026-08-04, so this is an upper bound of the download time).
2. Only with ``--fetch-missing``: CIKs whose cached document is absent or has an empty ``sic`` are requested from
   ``https://data.sec.gov/submissions/CIK##########.json`` with a generic User-Agent (``USER_AGENT``), at most
   ``MAX_RPS`` requests per second; the raw JSON is kept under ``--raw-dir`` and reused on a rerun. An HTTP
   403/429 stops all further requests (reported, exit code 1).

A CIK with no SIC anywhere gets ``sic = ''`` (unknown). Consumers must treat '' as unknown, never as
"not a financial company". The SIC code is today's classification; a company that changed industry carries its
current code for its whole history.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import pandas as pd

from lab import labcfg, store
from lab.collectors.fundamentals import load_sids, sid_cik
from lab.collectors.terminal_import import CacheReader, ImportErrorLab, terminal_dir

log = logging.getLogger(__name__)

USER_AGENT = "lab-research-bot admin@example.org"
SEC_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
MAX_RPS = 4.0
SRC_CACHE = "terminal_cache_submissions"
SRC_SEC = "sec_submissions"
REPORT_NAME = "sic_report.json"


class SecRefused(Exception):
    """SEC answered 403/429: stop downloading."""


def sic_fields(doc: Mapping[str, Any] | None) -> tuple[str, str]:
    """``(sic, description)`` of a submissions document; ``('', '')`` when absent/invalid."""
    if not isinstance(doc, Mapping):
        return "", ""
    sic = str(doc.get("sic") or "").strip()
    desc = str(doc.get("sicDescription") or "").strip()
    if not (len(sic) == 4 and sic.isdigit()) or sic == "0000":   # SEC uses 0000 as a placeholder
        return "", ""
    return sic, desc


def build_table(sids: Iterable[str], cached: Callable[[int], Mapping[str, Any] | None], cache_time: pd.Timestamp,
                fetch: Callable[[int], tuple[Mapping[str, Any] | None, pd.Timestamp]] | None = None
                ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble the sic frame (store schema). ``cached(cik)`` returns the cached submissions doc or ``None``;
    ``fetch(cik)`` (optional) returns ``(doc, fetched_at)`` from SEC and may raise ``SecRefused``."""
    by_cik: dict[int, list[str]] = {}
    for s in sids:
        by_cik.setdefault(sid_cik(s), []).append(s)
    rows, info = [], {"from_cache": 0, "from_sec": 0, "unknown": 0, "sec_requests": 0, "sec_refused": None,
                      "unknown_ciks": []}
    refused = False
    for cik in sorted(by_cik):
        sic, desc = sic_fields(cached(cik))
        src, ts = SRC_CACHE, cache_time
        if not sic and fetch is not None and not refused:
            try:
                info["sec_requests"] += 1
                doc, ts2 = fetch(cik)
                s2, d2 = sic_fields(doc)
                if s2:
                    sic, desc, src, ts = s2, d2, SRC_SEC, ts2
            except SecRefused as exc:
                refused, info["sec_refused"] = True, str(exc)
        if sic:
            info["from_sec" if src == SRC_SEC else "from_cache"] += 1
        else:
            info["unknown"] += 1
            info["unknown_ciks"].append(cik)
            desc = ""
        for s in by_cik[cik]:
            rows.append({"sid": s, "cik": f"{cik:010d}", "sic": sic, "sic_description": desc,
                         "source": src if sic else "unknown", "fetched_at": ts})
    df = pd.DataFrame(rows, columns=list(store.SIC_COLUMNS))
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True)
    return df, info


def make_fetcher(raw_dir: Path) -> Callable[[int], tuple[Mapping[str, Any] | None, pd.Timestamp]]:
    """SEC submissions fetcher with a raw-JSON cache in ``raw_dir`` and a ``MAX_RPS`` throttle."""
    import requests  # network only here

    raw_dir.mkdir(parents=True, exist_ok=True)
    last = [0.0]
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})

    def fetch(cik: int) -> tuple[Mapping[str, Any] | None, pd.Timestamp]:
        path = raw_dir / f"CIK{cik:010d}.json"
        if path.is_file():
            ts = pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")
            return json.loads(path.read_text(encoding="utf-8")), ts
        wait = 1.0 / MAX_RPS - (time.monotonic() - last[0])
        if wait > 0:
            time.sleep(wait)
        last[0] = time.monotonic()
        r = sess.get(SEC_URL.format(cik=cik), timeout=30)
        if r.status_code in (403, 429):
            raise SecRefused(f"HTTP {r.status_code} for CIK {cik}")
        if r.status_code == 404:
            return None, pd.Timestamp.now(tz="UTC")
        r.raise_for_status()
        path.write_bytes(r.content)
        return r.json(), pd.Timestamp.now(tz="UTC")

    return fetch


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (0 ok, 1 SEC refused, 2 unusable input)."""
    ap = argparse.ArgumentParser(prog="python -m lab.collectors.sic", description=__doc__.split("\n")[0])
    ap.add_argument("--identity", required=True)
    ap.add_argument("--excluded", default=None)
    ap.add_argument("--terminal-dir", default=None)
    ap.add_argument("--fetch-missing", action="store_true", help="ask SEC for CIKs without a cached SIC")
    ap.add_argument("--raw-dir", default=None, help="raw JSON cache for SEC downloads (required with --fetch-missing)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tdir = Path(args.terminal_dir) if args.terminal_dir else terminal_dir()
    if args.fetch_missing and not args.raw_dir:
        sys.stderr.write("sic: --fetch-missing needs --raw-dir\n")
        return 2
    try:
        sids, _ = load_sids(Path(args.identity), Path(args.excluded) if args.excluded else None)
        reader = CacheReader(tdir / "cache.sqlite")
    except ImportErrorLab as exc:
        sys.stderr.write(f"sic: {exc}\n")
        return 2
    cache_time = pd.Timestamp((tdir / "cache.sqlite").stat().st_mtime, unit="s", tz="UTC").floor("s")
    try:
        df, info = build_table(sids, lambda c: reader.get_json(f"edgar::submissions::{c:010d}")[0], cache_time,
                               make_fetcher(Path(args.raw_dir)) if args.fetch_missing else None)
    finally:
        reader.close()
    store.write_sic(df)
    info.update({"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sids": len(df),
                 "ciks": int(df["cik"].nunique()), "cache_time": cache_time.isoformat(),
                 "financial_6000_6999_sids": int(df["sic"].str.match(r"6\d{3}").sum())})
    out = labcfg.data_dir() / REPORT_NAME
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    sys.stdout.write(f"sic: sids={len(df)} cache={info['from_cache']} sec={info['from_sec']} "
                     f"unknown={info['unknown']} refused={info['sec_refused']}\n")
    return 1 if info["sec_refused"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
