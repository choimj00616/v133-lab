"""Import Bybit USDT-perp history copied from the old server (READ-ONLY use of the raw folder; no network).

Run::

    python -m lab.collectors.import_crypto --raw-dir <staging/crypto/raw> [--intervals 4h,1d] [--limit N] [--dry-run]

Input (``--raw-dir``; layout of ``/opt/v133_evo/data/hist``, see ``staging/crypto/INVENTORY.md``)
------------------------------------------------------------------------------------------------
* ``kline_60/<SYM>.parquet``: ``ts`` int64 epoch ms (bar open, UTC), ``open high low close volume turnover``.
* ``funding/<SYM>.parquet``: ``ts`` int64 epoch ms (settlement), ``rate`` (per settlement, positive = longs pay).
* ``instruments.parquet``: ``symbol, launch_ms, funding_interval_min, turnover24h, status, symbol_type``. Only
  ``symbol``, ``launch_ms`` and ``symbol_type`` are used; ``turnover24h``/``status`` are today's snapshot and would
  be look-ahead.

Output (crypto store via ``lab.store_crypto`` writers only): ``crypto_identity`` (one row per imported symbol, sid
``CRYPTO:BYBIT:<SYM>``), ``bars_<iv>/`` resampled from cleaned 1h bars (``--intervals``; ``1h`` may be added),
``funding/``, and ``DATA_GRADE = survivors_only``: the source lists only currently-trading instruments (2026-11-28:
839 of 839 ``Trading``), so ``delisted`` is ``False`` for every row -- NOT a statement that nothing delisted.
Symbols present in ``kline_60`` but missing from ``instruments`` (removed from the list; e.g. STORJUSDT, TOWNSUSDT
on 2026-11-27) have unknown type and are skipped unless ``--include-unlisted`` (then ``symbol_type='unlisted'``,
still ``delisted=False`` because delisting is unconfirmed).
Kept types: ``labcfg.CRYPTO_SYMBOL_TYPES``. A symbol without a funding file is a failure (counted, exit code 1).

The status JSON (``<crypto data dir>/import_crypto_status.json``) holds every count (rows dropped by
``clean_hourly``, incomplete bars per interval, skipped types, failures). Not done here: ``write_manifest``.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lab import labcfg, store_crypto
from lab.store import StoreError

log = logging.getLogger(__name__)
EXCHANGE = "BYBIT"
SOURCE = "bybit_v5_via_v133evo_hist"


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise StoreError(f"raw file not found: {path}")
    return pq.read_table(path).to_pandas()


def load_instruments(raw_dir: Path) -> pd.DataFrame:
    """Instruments table with ``symbol, launch_ms, symbol_type`` (raises if absent or malformed)."""
    ins = _read_parquet(raw_dir / "instruments.parquet")
    for c in ("symbol", "launch_ms", "symbol_type"):
        if c not in ins.columns:
            raise StoreError(f"instruments.parquet missing column {c!r}")
    if ins["symbol"].duplicated().any():
        raise StoreError("instruments.parquet: duplicate symbols")
    return ins


def import_symbol(raw_dir: Path, symbol: str, intervals: tuple[str, ...], *, dry_run: bool) -> dict:
    """Import one symbol's bars and funding; returns its counts. Raises ``StoreError`` on unusable input."""
    sid = store_crypto.make_sid(EXCHANGE, symbol)
    h1 = store_crypto.hourly_from_raw(_read_parquet(raw_dir / "kline_60" / f"{symbol}.parquet"), SOURCE)
    h1, clean = store_crypto.clean_hourly(h1)
    if len(h1) == 0:
        raise StoreError(f"{symbol}: no valid hourly bars after cleaning ({clean})")
    fpath = raw_dir / "funding" / f"{symbol}.parquet"
    fund = store_crypto.funding_from_raw(_read_parquet(fpath), SOURCE)
    fms = store_crypto._ts_ms(fund["ts"])   # unit-safe (pandas 3 may store us/s resolution)
    gap_ms = int(labcfg.CRYPTO_FUNDING_MAX_GAP_HOURS) * store_crypto.MS_PER_HOUR
    out = {"sid": sid, "clean": clean, "n_hourly": int(len(h1)), "n_funding": int(len(fund)),
           "n_funding_gaps": int(np.sum(np.diff(fms) > gap_ms)) if fms.size > 1 else 0,
           "first_ts": str(h1["ts"].iloc[0]), "last_ts": str(h1["ts"].iloc[-1]),
           "last_funding_ts": str(fund["ts"].iloc[-1])}
    for iv in intervals:
        bars = store_crypto.resample_hourly(h1, iv)
        out[f"n_{iv}"] = int(len(bars))
        out[f"n_{iv}_incomplete"] = int((~bars["complete"]).sum())
        if dry_run:
            store_crypto.validate_bars(sid, iv, bars)        # same checks, nothing written
        else:
            store_crypto.write_bars(sid, iv, bars)
    if dry_run:
        store_crypto.validate_funding(sid, fund)
    else:
        store_crypto.write_funding(sid, fund)
    return out


def run_import(raw_dir: str | Path, *, intervals: tuple[str, ...] = ("4h", "1d"), limit: int | None = None,
               include_unlisted: bool = False, dry_run: bool = False) -> dict:
    """Import everything; returns the status dict (``exit_code`` 0 ok, 1 when any symbol failed)."""
    raw_dir = Path(raw_dir)
    ins = load_instruments(raw_dir)
    kdir = raw_dir / "kline_60"
    if not kdir.is_dir():
        raise StoreError(f"kline_60 directory not found: {kdir}")
    files = sorted(p.stem for p in kdir.glob("*.parquet"))
    if not files:
        raise StoreError(f"no kline files in {kdir}")
    by_sym = ins.set_index("symbol")
    keep_types = set(labcfg.CRYPTO_SYMBOL_TYPES)
    status = {"raw_dir": str(raw_dir), "intervals": list(intervals), "dry_run": dry_run, "n_kline_files": len(files),
              "skipped_type": {}, "skipped_unlisted": [], "failed": {}, "symbols": {}}
    rows = []
    todo = []
    for sym in files:
        if sym in by_sym.index:
            st = str(by_sym.loc[sym, "symbol_type"])
            if st not in keep_types:
                status["skipped_type"][st] = status["skipped_type"].get(st, 0) + 1
                continue
            launch = int(by_sym.loc[sym, "launch_ms"])
        elif include_unlisted:
            st, launch = "unlisted", None
        else:
            status["skipped_unlisted"].append(sym)
            continue
        todo.append((sym, st, launch))
    if limit is not None:
        todo = todo[: int(limit)]
    for sym, st, launch in todo:
        try:
            status["symbols"][sym] = import_symbol(raw_dir, sym, intervals, dry_run=dry_run)
        except (StoreError, ValueError, OSError) as exc:
            status["failed"][sym] = f"{type(exc).__name__}: {exc}"
            log.error("import %s failed: %s", sym, exc)
            continue
        rows.append({"sid": store_crypto.make_sid(EXCHANGE, sym), "exchange": EXCHANGE, "symbol": sym,
                     "symbol_type": st, "launch_ts": launch, "delisted": False, "delist_ts": None, "source": SOURCE})
    if not rows:
        raise StoreError("no symbol imported")
    ident = pd.DataFrame(rows)
    ms = ident["launch_ts"]
    launch_ts = pd.Series(pd.NaT, index=ident.index, dtype="datetime64[ns, UTC]")
    have = ms.notna()
    if have.any():
        launch_ts[have] = store_crypto.ms_to_utc(ms[have].astype("int64").to_numpy()).to_numpy()
    ident["launch_ts"] = launch_ts
    ident["delist_ts"] = pd.Series(pd.NaT, index=ident.index, dtype="datetime64[ns, UTC]")
    if not dry_run:
        store_crypto.write_identity(ident)
        labcfg.crypto_data_dir().mkdir(parents=True, exist_ok=True)
        labcfg.crypto_data_grade_file().write_text("survivors_only\n", encoding="utf-8")
    status.update({"n_imported": len(rows), "n_failed": len(status["failed"]), "data_grade": "survivors_only",
                   "exit_code": 1 if status["failed"] else 0})
    if not dry_run:
        p = labcfg.crypto_data_dir() / "import_crypto_status.json"
        p.write_text(json.dumps(status, indent=1, sort_keys=True), encoding="utf-8")
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.collectors.import_crypto", description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--intervals", default="4h,1d")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--include-unlisted", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ivs = tuple(x.strip() for x in a.intervals.split(",") if x.strip())
    try:
        st = run_import(a.raw_dir, intervals=ivs, limit=a.limit, include_unlisted=a.include_unlisted,
                        dry_run=a.dry_run)
    except StoreError as exc:
        log.error("import_crypto: %s", exc)
        return 2
    log.info("import_crypto: imported=%d failed=%d skipped_type=%s skipped_unlisted=%d", st["n_imported"],
             st["n_failed"], st["skipped_type"], len(st["skipped_unlisted"]))
    return int(st["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
