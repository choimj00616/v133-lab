"""Point-in-time intraday panel for crypto perpetual futures (4h or 1d bars).

Calendar
--------
``dates`` is a **regular** UTC grid of bar open times (``datetime64[m]``), one row every bar length from the earliest
to the latest bar of the selected sids (crypto trades 24/7; a row where nobody has a bar is an exchange/data outage and
stays all-NaN). So ``bars_per_day`` rows always mean one day. Row ``t`` holds the bar ``[dates[t], dates[t] + H)``;
its data is known at its close ``dates[t] + H``. "Rows ``<= t``" therefore means "data known by the close of ``t``",
exactly the daily panel's convention, and ``lab.backtest`` timing applies unchanged.

Fields (T, N) and their timing
------------------------------
* ``open/high/low/close/volume/turnover[t]``: the bar of row ``t`` (volume in base units, turnover in quote units).
  NaN when the sid has no *usable* bar on ``t``: no bar, an incomplete resampled bar (default; see
  ``store_crypto.resample_hourly``), or a bar outside the sid's funding coverage (below).
* ``price_ret[t] = close[t] / close[p] - 1`` with ``p`` the previous usable bar (gaps carry the move to the next bar).
* ``funding[t]`` = sum of funding rates booked on row ``t`` (``costs_crypto.attribute_funding``; 0.0 on a usable bar
  without a settlement, NaN without a usable bar). Positive = longs pay.
* ``funding_ret[t] = -funding[t] * close[t] / close[p]``: the funding paid by a long held from ``close[p]``, as a
  return on its entry notional (mark approximated by ``close[t]``).
* ``ret[t] = price_ret[t] + funding_ret[t] = close[t] * (1 - funding[t]) / close[p] - 1``: the perp **long** holder's
  total return. A short (weight < 0) earns ``-ret``, i.e. receives positive funding. No separate funding cost exists.
* ``tradable[t]``: usable bar with ``volume > 0`` and ``turnover > 0`` (Bybit prints flat zero-volume bars).

Static (N,): ``first_ts`` = open time of the sid's first usable bar in the full stored history (before any slice);
used only as "listed at least X days before ``dates[r-1]``", which is causal.

Funding coverage
----------------
Funding files can end before the klines (stale downloads) or start late. A bar is usable only if its close lies in
``[first_settlement - G, last_settlement]`` with ``G = labcfg.CRYPTO_FUNDING_MAX_GAP_HOURS``: beyond the last
settlement the funding is unknown, so those bars are dropped (counted: ``n_bars_outside_funding``) instead of being
priced with zero funding. Interior spacings longer than ``G`` are counted (``n_funding_gaps``) and logged.
A sid without any funding raises ``PanelError`` unless it is passed as ``None`` with ``require_funding=False``
(spot-like research only; counted).

Delisted / ended symbols
------------------------
After a sid's last usable bar every field is NaN. If the identity row says ``delisted``, the first grid row after the
last bar gets ``ret = price_ret = labcfg.CRYPTO_DELIST_RET`` (default 0.0: settled at the last close) with ``close``
NaN -- the panel's delisting row, which ``lab.backtest`` uses to cash holders out. No other delisting return is ever
invented. A sid whose data merely stops (not marked delisted) has no such row; a backtest holding it reports it in
``meta['n_stale_positions_end']``. Counts: ``n_delist_rows``, ``n_delist_unplaced``.

Windows
-------
``slice_panel(panel, start, end)`` keeps rows whose UTC **day** is in ``[start, end]`` (inclusive, so the 20:00 bar of
the end day is kept). It is the slicer to give ``lab.ledger.Ledger(slicer=slice_panel)``: the ledger compares
day-cast dates and needs whole days.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Iterable, Mapping

import numpy as np
import pandas as pd

from lab import costs_crypto, labcfg

log = logging.getLogger(__name__)

FLOAT_FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "turnover", "price_ret", "funding",
                                 "funding_ret", "ret")
ARRAY_FIELDS: tuple[str, ...] = FLOAT_FIELDS + ("tradable",)
DATE_UNIT = "datetime64[m]"


class PanelError(ValueError):
    """Invalid input for crypto panel construction (raised, never silently skipped)."""


def _to_day(x: Any) -> np.datetime64:
    if x is None:
        raise PanelError("date is None")
    ts = pd.Timestamp(x)
    if ts is pd.NaT:
        raise PanelError("date is NaT")
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return np.datetime64(ts.normalize().date(), "D")


@dataclass(frozen=True)
class CryptoPanel:
    """(T, N) crypto panel on a regular UTC grid; see the module docstring for every field's timing."""

    ARRAY_FIELDS: ClassVar[tuple[str, ...]] = ARRAY_FIELDS

    dates: np.ndarray
    sids: list[str]
    interval: str
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    turnover: np.ndarray
    price_ret: np.ndarray
    funding: np.ndarray
    funding_ret: np.ndarray
    ret: np.ndarray
    tradable: np.ndarray
    first_ts: np.ndarray
    snapshot_id: str
    meta: dict = field(default_factory=dict)
    eval_start: np.datetime64 | None = None
    eval_end: np.datetime64 | None = None

    def __post_init__(self) -> None:
        if self.interval not in labcfg.CRYPTO_INTERVAL_HOURS or self.interval == "1h":
            raise PanelError(f"interval must be '4h' or '1d', got {self.interval!r}")
        d = np.asarray(self.dates)
        if d.ndim != 1 or d.dtype != np.dtype(DATE_UNIT):
            raise PanelError(f"dates must be 1-D {DATE_UNIT}, got {d.dtype} ndim={d.ndim}")
        if d.size > 1 and not np.all(np.diff(d) == self.step):
            raise PanelError(f"dates must be a regular grid with step {self.interval}")
        if len(set(self.sids)) != len(self.sids):
            raise PanelError("sids must be unique")
        shape = (d.size, len(self.sids))
        for name in ARRAY_FIELDS:
            a = getattr(self, name)
            if not isinstance(a, np.ndarray) or a.shape != shape:
                raise PanelError(f"{name} must be an ndarray of shape {shape}, got {getattr(a, 'shape', None)}")
        if self.tradable.dtype != np.bool_:
            raise PanelError("tradable must be bool")
        if self.first_ts.shape != (len(self.sids),):
            raise PanelError("first_ts must have shape (N,)")

    @property
    def T(self) -> int:
        return int(self.dates.size)

    @property
    def N(self) -> int:
        return len(self.sids)

    @property
    def hours(self) -> int:
        return int(labcfg.CRYPTO_INTERVAL_HOURS[self.interval])

    @property
    def step(self) -> np.timedelta64:
        return np.timedelta64(self.hours * 60, "m")

    @property
    def bars_per_day(self) -> int:
        return 24 // self.hours

    @property
    def days(self) -> np.ndarray:
        """(T,) UTC day of each row (``datetime64[D]``)."""
        return self.dates.astype("datetime64[D]")


def panel_meta(panel: CryptoPanel) -> dict:
    return dict(panel.meta)


# ----------------------------------------------------------------------------------------------------------------
# construction
# ----------------------------------------------------------------------------------------------------------------
def _utc_minutes(s: Any, what: str) -> np.ndarray:
    ser = pd.Series(s)
    if not isinstance(ser.dtype, pd.DatetimeTZDtype):
        raise PanelError(f"{what}: timestamps must be tz-aware UTC, got {ser.dtype}")
    out = ser.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype(DATE_UNIT)
    if np.isnat(out).any():
        raise PanelError(f"{what}: missing timestamps")
    return out


def _check_bars(sid: str, bars: pd.DataFrame, step: np.timedelta64, allow_incomplete: bool) -> tuple[pd.DataFrame, int]:
    if bars is None or len(bars) == 0:
        raise PanelError(f"{sid}: no bars")
    need = ["ts", "open", "high", "low", "close", "volume", "turnover", "complete"]
    missing = [c for c in need if c not in bars.columns]
    if missing:
        raise PanelError(f"{sid}: bars missing columns {missing}")
    ts = _utc_minutes(bars["ts"], f"{sid} bars")
    if ts.size > 1 and not np.all(ts[1:] > ts[:-1]):
        raise PanelError(f"{sid}: bar ts must be strictly ascending")
    if np.any((ts - np.datetime64(0, "m")) % step != np.timedelta64(0, "m")):
        raise PanelError(f"{sid}: bar ts not aligned to the interval")
    out = pd.DataFrame({"ts": ts})
    for c in need[1:-1]:
        out[c] = pd.to_numeric(bars[c], errors="raise").astype(float).to_numpy()
    comp = bars["complete"].to_numpy(dtype=bool)
    c = out["close"].to_numpy()
    if not np.all(np.isfinite(c) & (c > 0)):
        raise PanelError(f"{sid}: closes must be finite and > 0")
    n_incomplete = int((~comp).sum())
    if not allow_incomplete:
        out = out.loc[comp].reset_index(drop=True)
    return out, n_incomplete


def panel_from_frames(identity_df: pd.DataFrame, bars_by_sid: Mapping[str, pd.DataFrame],
                      funding_by_sid: Mapping[str, pd.DataFrame | None], interval: str, snapshot_id: str, *,
                      allow_incomplete: bool = False, require_funding: bool = True,
                      delist_ret: float | None = None) -> CryptoPanel:
    """Build a full-history crypto panel from in-memory frames (pure; ``build_panel`` wraps it).

    ``bars_by_sid``: store-schema bars at ``interval`` (``ts`` tz-aware UTC open times, ``complete``) per sid; it
    decides the sid set (column order = sorted). ``funding_by_sid``: store-schema funding (``ts``, ``rate``) per sid.
    ``identity_df`` needs ``sid`` and ``delisted`` for every sid.
    """
    if interval not in ("4h", "1d"):
        raise PanelError(f"interval must be '4h' or '1d', got {interval!r}")
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise PanelError("snapshot_id must be a non-empty string")
    delist_ret = float(labcfg.CRYPTO_DELIST_RET if delist_ret is None else delist_ret)
    step = np.timedelta64(labcfg.CRYPTO_INTERVAL_HOURS[interval] * 60, "m")
    gap = np.timedelta64(int(labcfg.CRYPTO_FUNDING_MAX_GAP_HOURS) * 60, "m")
    sids = sorted(bars_by_sid)
    if not sids:
        raise PanelError("no securities")
    if "sid" not in identity_df.columns or "delisted" not in identity_df.columns:
        raise PanelError("identity must have columns 'sid' and 'delisted'")
    ident = identity_df.set_index("sid", drop=False)
    if ident.index.has_duplicates:
        raise PanelError("identity has duplicate sids")
    missing = [s for s in sids if s not in ident.index]
    if missing:
        raise PanelError(f"no identity row for {missing[:5]}{'...' if len(missing) > 5 else ''}")

    meta = {"interval": interval, "n_incomplete_bars": 0, "n_incomplete_dropped": 0, "n_bars_outside_funding": 0,
            "n_funding_unused": 0, "n_funding_gaps": 0, "n_sids_without_funding": 0, "n_delist_rows": 0,
            "n_delist_unplaced": 0, "n_sids_no_usable_bar": 0, "delist_ret": delist_ret,
            "allow_incomplete": bool(allow_incomplete),
            "funding_sign": "positive rate = longs pay; ret = price_ret + funding_ret (long holder)"}
    usable: dict[str, pd.DataFrame] = {}
    fund: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    no_funding: list[str] = []
    for s in sids:
        b, n_inc = _check_bars(s, bars_by_sid[s], step, allow_incomplete)
        meta["n_incomplete_bars"] += n_inc
        if not allow_incomplete:
            meta["n_incomplete_dropped"] += n_inc
        f = funding_by_sid.get(s)
        if f is None or len(f) == 0:
            if require_funding:
                no_funding.append(s)
                continue
            meta["n_sids_without_funding"] += 1
            fund[s] = (np.array([], dtype=DATE_UNIT), np.array([], dtype=float))
        else:
            fts = _utc_minutes(f["ts"], f"{s} funding")
            if fts.size > 1 and not np.all(fts[1:] > fts[:-1]):
                raise PanelError(f"{s}: funding ts must be strictly ascending")
            rate = pd.to_numeric(f["rate"], errors="raise").astype(float).to_numpy()
            if not np.all(np.isfinite(rate)):
                raise PanelError(f"{s}: funding rate must be finite")
            meta["n_funding_gaps"] += int(np.sum(np.diff(fts) > gap)) if fts.size > 1 else 0
            close_t = b["ts"].to_numpy() + step
            inside = (close_t >= fts[0] - gap) & (close_t <= fts[-1])
            meta["n_bars_outside_funding"] += int((~inside).sum())
            b = b.loc[inside].reset_index(drop=True)
            fund[s] = (fts, rate)
        if len(b) == 0:
            meta["n_sids_no_usable_bar"] += 1
        usable[s] = b
    if no_funding:
        raise PanelError(f"no funding history for {len(no_funding)} sid(s), e.g. {no_funding[:5]} "
                         "(pass require_funding=False only for research that does not hold perps)")
    nonempty = [b["ts"].to_numpy() for b in usable.values() if len(b)]
    if not nonempty:
        raise PanelError("no usable bars in any sid")
    lo = min(a[0] for a in nonempty)
    hi = max(a[-1] for a in nonempty)
    grid = np.arange(lo, hi + step, step).astype(DATE_UNIT)
    T, N = grid.size, len(sids)
    arrs = {f_: np.full((T, N), np.nan) for f_ in FLOAT_FIELDS}
    first_ts = np.full(N, np.datetime64("NaT"), dtype=DATE_UNIT)

    for j, s in enumerate(sids):
        b = usable[s]
        if len(b) == 0:
            continue
        ts = b["ts"].to_numpy()
        rows = ((ts - grid[0]) // step).astype(np.int64)
        first_ts[j] = ts[0]
        for c in ("open", "high", "low", "close", "volume", "turnover"):
            arrs[c][rows, j] = b[c].to_numpy()
        close = b["close"].to_numpy()
        F, unused = costs_crypto.attribute_funding(grid, step, rows, *fund[s])
        meta["n_funding_unused"] += unused
        pr = np.full(rows.size, np.nan)
        fr = np.full(rows.size, np.nan)
        if rows.size > 1:
            pr[1:] = close[1:] / close[:-1] - 1.0
            fr[1:] = -F[1:] * close[1:] / close[:-1]
        arrs["price_ret"][rows, j] = pr
        arrs["funding"][rows, j] = F
        arrs["funding_ret"][rows, j] = fr
        arrs["ret"][rows, j] = pr + fr

        if bool(ident.loc[s, "delisted"]):
            r_del = rows[-1] + 1
            if r_del < T:
                arrs["ret"][r_del, j] = delist_ret
                arrs["price_ret"][r_del, j] = delist_ret
                arrs["funding_ret"][r_del, j] = 0.0
                meta["n_delist_rows"] += 1
            else:
                meta["n_delist_unplaced"] += 1

    tradable = (np.isfinite(arrs["close"]) & np.isfinite(arrs["volume"]) & (arrs["volume"] > 0)
                & np.isfinite(arrs["turnover"]) & (arrs["turnover"] > 0))
    for k in ("n_incomplete_dropped", "n_bars_outside_funding", "n_funding_gaps", "n_delist_unplaced",
              "n_sids_no_usable_bar", "n_sids_without_funding"):
        if meta[k]:
            log.warning("crypto panel: %s = %d", k, meta[k])
    return CryptoPanel(dates=grid, sids=list(sids), interval=interval, tradable=tradable, first_ts=first_ts,
                       snapshot_id=snapshot_id, meta=meta, **arrs)


def build_panel(interval: str, sids: Iterable[str] | None = None, start: Any = None, end: Any = None,
                **kw: Any) -> CryptoPanel:
    """Build from the crypto store (``lab.store_crypto``) on full history, then slice to UTC days ``[start, end]``."""
    from lab import store_crypto
    ident = store_crypto.read_identity()
    kind = store_crypto.bar_kind(interval)
    sid_list = sorted(store_crypto.list_sids(kind)) if sids is None else sorted(set(sids))
    if not sid_list:
        raise PanelError("no securities selected")
    bars = {s: store_crypto.read_bars(s, interval) for s in sid_list}
    fund = {s: store_crypto.read_funding(s) for s in sid_list}
    p = panel_from_frames(ident, bars, fund, interval, store_crypto.read_manifest()["snapshot_id"], **kw)
    if start is not None or end is not None:
        p = slice_panel(p, start, end)
    return p


def slice_panel(panel: CryptoPanel, start: Any = None, end: Any = None) -> CryptoPanel:
    """Rows whose UTC day is in ``[start, end]`` (inclusive whole days; either bound optional). Not recomputed."""
    days = panel.days
    m = np.ones(panel.T, dtype=bool)
    if start is not None:
        m &= days >= _to_day(start)
    if end is not None:
        m &= days <= _to_day(end)
    if not m.any():
        raise PanelError(f"slice [{start}, {end}] selects no rows")
    kw = {f_: getattr(panel, f_)[m].copy() for f_ in ARRAY_FIELDS}
    return dataclasses.replace(panel, dates=panel.dates[m].copy(), meta=dict(panel.meta), **kw)


def save_panel(panel: CryptoPanel, path: str | Path) -> None:
    """Save to ``.npz`` (no pickle)."""
    def _d(x):
        return np.array(x if x is not None else np.datetime64("NaT"), dtype="datetime64[D]")
    np.savez_compressed(path, dates=panel.dates, sids=np.array(panel.sids, dtype=str), interval=np.array(panel.interval),
                        first_ts=panel.first_ts, snapshot_id=np.array(panel.snapshot_id),
                        meta_json=np.array(json.dumps(panel.meta, sort_keys=True)),
                        eval_start=_d(panel.eval_start), eval_end=_d(panel.eval_end),
                        **{f_: getattr(panel, f_) for f_ in ARRAY_FIELDS})


def load_panel(path: str | Path) -> CryptoPanel:
    """Load a panel written by ``save_panel``."""
    with np.load(path, allow_pickle=False) as z:
        def _d(x):
            v = x[()]
            return None if np.isnat(v) else np.datetime64(v, "D")
        return CryptoPanel(dates=z["dates"].astype(DATE_UNIT), sids=[str(s) for s in z["sids"]],
                           interval=str(z["interval"][()]), first_ts=z["first_ts"].astype(DATE_UNIT),
                           snapshot_id=str(z["snapshot_id"][()]), meta=json.loads(str(z["meta_json"][()])),
                           eval_start=_d(z["eval_start"]), eval_end=_d(z["eval_end"]),
                           **{f_: z[f_].astype(bool if f_ == "tradable" else float) for f_ in ARRAY_FIELDS})
