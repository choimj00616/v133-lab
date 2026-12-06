"""Build the selection-only research file that every track-B search process reads (and nothing else).

Why: ``lab.ledger`` documents that anyone holding a full ``Panel`` can slice validation/sealed rows without the
ledger. Track B closes that hole by construction: this module is the only track-B code that touches the store. It
builds the full panel, cuts it with ``Ledger.selection_panel`` (rows after the selection end never leave this
function), computes the point-in-time universe and the hedge returns on the cut panel (both causal, so identical to
the full-panel values on those rows) and writes one ``.npz``. Search workers load only that file and
``load_selection`` refuses a file whose last date is after the market's selection end.

Output: ``<LAB_DATA_DIR>/search/sel_<market>_<snapshot[:12]>.npz`` + ``.json`` (metadata).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lab import labcfg
from lab import ledger as L
from lab.panel import Panel, load_panel, save_panel

log = logging.getLogger(__name__)

#: Universe constants of the frozen track-A runner (``track_a.portfolio_constants``), reused unchanged.
UNIVERSE = {"n": 300, "refresh": 21, "min_history": 252, "min_dollar_volume": 1.0e6, "min_turnover": 2.0e-4,
            "screen_window": 63, "screen_min_obs": 20}


class SelectionFileError(RuntimeError):
    """The research file is missing, stale, or extends past the selection window."""


#: Fundamental arrays cover panel rows >= eval-start row - FUND_WARMUP_ROWS (decision rows of every grid).
FUND_WARMUP_ROWS = 300
#: First row of the search selection files (track C anchor ``2000-01-03``).
PANEL_START = "2000-01-03"


@dataclass(frozen=True)
class Selection:
    panel: Panel                 # rows <= selection end; eval_start/eval_end = selection window
    universe: np.ndarray         # (T, N) bool
    hedge: np.ndarray            # (T,) hedge total returns (panel.ret convention)
    meta: dict
    fund: dict | None = None     # {key: (T, U_f) float, NaN before fund_row0}, see lab.search.fund
    fund_cols: np.ndarray | None = None   # (U_f,) panel columns of the fund arrays
    financial: np.ndarray | None = None   # (N,) bool: current SIC 6000-6999 (static, not point-in-time)


def fund_arrays(panel: Panel, universe: np.ndarray) -> tuple[np.ndarray, int, dict[str, np.ndarray], np.ndarray]:
    """(cols, row0, {key: (T - row0, U) float32}, financial (N,) bool) from the store (rows <= panel end)."""
    from lab import store
    from lab.search import fund as FD
    r0 = int(np.searchsorted(panel.dates, panel.eval_start))
    row0 = max(1, r0 - FUND_WARMUP_ROWS)
    cols = np.flatnonzero(universe[row0:].any(axis=0))
    rows = np.arange(row0, panel.T)
    keys = FD.array_keys()
    out = {k: np.full((rows.size, cols.size), np.nan, dtype=np.float32) for k in keys}
    for j, c in enumerate(cols):
        a = FD.sid_arrays(store.read_fundamentals(panel.sids[c]), panel.dates, rows)
        for k in keys:
            out[k][:, j] = a[k]
    sic = store.read_sic()
    sic_map = dict(zip(sic["sid"], sic["sic"]))
    fin = np.array([str(sic_map.get(s, "")).startswith("6") and len(str(sic_map.get(s, ""))) == 4
                    for s in panel.sids], dtype=bool)
    return cols, row0, out, fin


def search_dir() -> Path:
    return labcfg.data_dir() / "search"


def selection_path(market: str, snapshot_id: str) -> Path:
    return search_dir() / f"sel_{market}_{snapshot_id[:12]}.npz"


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(market: str = "us") -> Path:
    """Build and write the selection file for ``market`` (US only for now). Returns the ``.npz`` path."""
    if market != "us":
        raise NotImplementedError("track B prepare: only market 'us' is wired")
    from lab import store, universe
    from lab.panel import build_panel
    changed = store.verify_manifest()
    if changed:
        raise SelectionFileError(f"store differs from MANIFEST ({len(changed)} files), e.g. {changed[:3]}")
    snap = store.read_manifest()["snapshot_id"]
    full = build_panel()
    if full.snapshot_id != snap:
        raise SelectionFileError("panel snapshot differs from the manifest")
    # 2026-11-28: the delisted merge brought bars back to 1980; the search files keep the 2000-01-03 start (the
    # track C anchor row, and the memory budget). Returns on the first kept row come from the full-history panel.
    from lab.panel import slice_panel
    full = slice_panel(full, np.datetime64(PANEL_START, "D"), None)
    led = L.Ledger()
    sel = led.selection_panel(full, market)
    del full
    uni = universe.build_universe(sel, exclude_sids=(universe.HEDGE_SID,), **UNIVERSE)
    hedge = universe.hedge_returns(sel)
    fcols, frow0, farr, fin = fund_arrays(sel, uni)
    out = selection_path(market, snap)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_panel = out.with_suffix(".panel.npz")
    save_panel(sel, tmp_panel)
    tmp = out.with_suffix(".tmp.npz")
    with np.load(tmp_panel, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    np.savez(tmp, universe=uni, hedge=hedge, fund_cols=fcols, fund_row0=np.array(frow0), financial=fin,
             **{f"fund__{k}": v for k, v in farr.items()}, **arrays)
    tmp_panel.unlink()
    tmp.replace(out)
    meta = {"market": market, "snapshot_id": snap, "data_grade": labcfg.read_data_grade(),
            "eval_start": str(sel.eval_start), "eval_end": str(sel.eval_end),
            "first_date": str(sel.dates[0]), "last_date": str(sel.dates[-1]), "T": sel.T, "N": sel.N,
            "universe": UNIVERSE, "hedge_sid": universe.HEDGE_SID,
            "member_rows": int(uni.sum()), "fund_row0": frow0, "fund_first_date": str(sel.dates[frow0]),
            "fund_n_cols": int(fcols.size), "n_financial_sids": int(fin.sum()),
            "fund_rule": "lab.search.fund: filings with asof <= dates[t-1], USD, FY a0/a1 + latest instant q",
            "file_sha256": _file_sha256(out)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
    log.info("selection file %s: T=%d N=%d last=%s", out, sel.T, sel.N, sel.dates[-1])
    return out


def load_selection(path: str | Path, market: str = "us") -> Selection:
    """Load a selection file and re-check it against the ledger's windows (fail closed)."""
    path = Path(path)
    meta_p = path.with_suffix(".json")
    if not path.exists() or not meta_p.exists():
        raise SelectionFileError(f"missing selection file {path} (run: python -m lab.search.prepare)")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    wd = L.load_windows(labcfg.WINDOWS_PATH)
    s0, s1 = L.window_bounds(wd, market, "selection")
    fund = fcols = fin = None
    with np.load(path, allow_pickle=False) as z:
        uni = z["universe"].astype(bool)
        hedge = z["hedge"].astype(float)
        if "fund_cols" in z.files:
            fcols = z["fund_cols"].astype(np.int64)
            frow0 = int(z["fund_row0"][()])
            fin = z["financial"].astype(bool)
            fund = {}
            for k in z.files:
                if k.startswith("fund__"):
                    a = np.full((uni.shape[0], fcols.size), np.nan)
                    a[frow0:] = z[k]
                    fund[k[6:]] = a
    panel = load_panel(path)
    if panel.dates[-1] > s1 or panel.eval_end is None or panel.eval_end > s1:
        raise SelectionFileError(f"{path} extends past the {market} selection end {s1}: refused")
    if panel.eval_start != s0 or panel.eval_end != s1:
        raise SelectionFileError("selection file eval range differs from windows.json")
    if uni.shape != (panel.T, panel.N) or hedge.shape != (panel.T,):
        raise SelectionFileError("universe/hedge shapes do not match the panel")
    return Selection(panel=panel, universe=uni, hedge=hedge, meta=meta, fund=fund, fund_cols=fcols, financial=fin)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--market", default="us")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = prepare(a.market)
    print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
