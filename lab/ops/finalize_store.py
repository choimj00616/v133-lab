"""Finalize a lab store after bars and cleaned shares are in place (idempotent).

Run on the machine that holds the bars (the server)::

    LAB_DATA_DIR=/opt/v133_lab/lab_data python -m lab.ops.finalize_store [--dry-run]

Steps
-----
1. Hedge row: add ``US:HEDGE:QQQ`` to ``identity`` and ``tickers`` when missing (the panel requires an identity row for
   every sid with bars). The QQQ ETF is a hedge instrument, never a universe member (it has no shares file).
2. Dates: for every sid WITH bars set ``identity.first_date``/``last_date`` to its first/last bar date, and
   ``tickers.from_date`` of its open ticker row to the first bar date. Sids without bars keep the importer's values
   (placeholders). These dates are descriptive only; panel, universe and signals do not read them.
   Do NOT run ``lab.collectors.shares_clean`` on a store finalized this way: its rule 1 uses the importer's
   placeholder dates as "no price coverage in the terminal snapshot". Re-clean on the PC copy instead.
3. ``DATA_GRADE`` = ``survivors_only`` (delisted securities are not collected).
4. ``MANIFEST.json`` via ``store.write_manifest()``; prints the snapshot id.
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from lab import labcfg, store

log = logging.getLogger(__name__)

HEDGE_SID = "US:HEDGE:QQQ"
HEDGE_NAME = "INVESCO QQQ TRUST (hedge instrument)"
SOURCE = "lab_finalize_store"


def bar_ranges(sids: list[str]) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """sid -> (first bar date, last bar date)."""
    out: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    for s in sids:
        b = store.read_bars(s)
        if len(b) == 0:
            raise store.StoreError(f"{s}: empty bars file")
        out[s] = (pd.Timestamp(b["date"].iloc[0]), pd.Timestamp(b["date"].iloc[-1]))
    return out


def finalize(dry_run: bool = False) -> dict:
    ident = store.read_identity()
    tick = store.read_tickers()
    bar_sids = store.list_sids(kind="bars")
    ranges = bar_ranges(bar_sids)
    summary: dict = {"n_identity_in": len(ident), "n_tickers_in": len(tick), "n_bar_sids": len(bar_sids)}

    if HEDGE_SID in ranges and HEDGE_SID not in set(ident["sid"]):
        f, l = ranges[HEDGE_SID]
        ident = pd.concat([ident, pd.DataFrame([{
            "sid": HEDGE_SID, "name": HEDGE_NAME, "first_date": f, "last_date": l, "delisted": False,
            "delist_date": pd.NaT, "delist_reason": "", "source": SOURCE}])], ignore_index=True)
        summary["hedge_identity_added"] = True
    if HEDGE_SID in ranges and HEDGE_SID not in set(tick["sid"]):
        f, _ = ranges[HEDGE_SID]
        tick = pd.concat([tick, pd.DataFrame([{
            "sid": HEDGE_SID, "ticker": "QQQ", "exchange": "NASDAQ", "from_date": f, "to_date": pd.NaT}])],
            ignore_index=True)
        summary["hedge_ticker_added"] = True

    missing = sorted(s for s in bar_sids if s not in set(ident["sid"]))
    if missing:
        raise store.StoreError(f"{len(missing)} sids with bars have no identity row, e.g. {missing[:5]}")

    changed = 0
    fd = ident["first_date"].copy()
    ld = ident["last_date"].copy()
    for i, s in enumerate(ident["sid"]):
        if s in ranges:
            f, l = ranges[s]
            if fd.iloc[i] != f or ld.iloc[i] != l:
                changed += 1
            fd.iloc[i], ld.iloc[i] = f, l
    ident["first_date"], ident["last_date"] = fd, ld
    summary["identity_dates_changed"] = changed

    open_rows = tick["to_date"].isna()
    t_changed = 0
    frm = tick["from_date"].copy()
    for i, (s, is_open) in enumerate(zip(tick["sid"], open_rows)):
        if is_open and s in ranges and frm.iloc[i] != ranges[s][0]:
            frm.iloc[i] = ranges[s][0]
            t_changed += 1
    tick["from_date"] = frm
    summary["ticker_from_dates_changed"] = t_changed
    summary["identity_first_date_min"] = str(ident["first_date"].min().date())
    summary["n_shares_files"] = len(store.list_sids(kind="shares"))

    if dry_run:
        summary["dry_run"] = True
        return summary
    store.write_identity(ident)
    store.write_tickers(tick)
    labcfg.write_data_grade("survivors_only")
    summary["data_grade"] = labcfg.read_data_grade()
    summary["snapshot_id"] = store.write_manifest()
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = finalize(dry_run=args.dry_run)
    for k, v in s.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
