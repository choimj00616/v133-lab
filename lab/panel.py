"""Point-in-time daily panel for US equities (SPEC section 4).

Everything is aligned on one union trading calendar ``dates`` (all dates on which at least one selected security has
a bar). Row ``t`` of every array refers to calendar day ``dates[t]``.

Field timing (what calendar day's information each field carries)
-----------------------------------------------------------------
* ``close/open/high/low/volume[t]``: the as-traded (unadjusted) bar of day ``t``; NaN when the security has no bar.
* ``ret[t]``: total return from the security's previous bar's close to the close of ``t`` (data of day ``t`` and
  earlier). NaN on days without a bar, on the first bar, and after delisting.
* ``mcap[t]``: market cap usable for a decision *on* day ``t``: ``close[t-1] * shares known by dates[t-1]`` --
  built from data dated ``<= dates[t-1]`` only. NaN if unknown (no bar on ``t-1`` or no usable shares observation).
* ``tradable[t]``: True iff there is a bar on ``t`` with finite close and volume > 0.

Total return
------------
For consecutive bars of one security at calendar dates ``p < c`` (``p`` = previous bar; ``c`` = current bar,
possibly with missing days in between)::

    ret[c] = (close[c] * S + D) / close[p] - 1
    S = product of split ratios with ex-date in (p, c]
    D = sum over dividends with ex-date d in (p, c] of  div[d] * product of split ratios with ex-date in (p, d)

When ``c`` is the next day after ``p`` this is exactly SPEC's ``(close[t]*split[t] + div[t]) / close[t-1] - 1``:
a dividend with the same ex-date as a split is per *pre-split* share (it is not multiplied by that day's split).
Across a gap the rule is "hold one share bought at ``close[p]``, apply every split in the gap to the share count,
receive each dividend on the shares held just before its ex-date, keep the cash uninvested until ``c``".
Events are attached to the first bar on or after their ex-date, so events on a no-bar day (or on a date that is not
in the calendar at all) are carried forward, never dropped. Events on or before a security's first bar, or after
its last bar, have no return to act on; they are counted in ``meta``.

Delisting return
----------------
On the first calendar row after a security's *true* last bar (the last bar in the store, not in a slice), if the
identity row says ``delisted``: reason ``'acquired'`` -> ``ret = 0.0``; ``'bankrupt'``, ``'other'``, ``'unknown'``
-> ``ret = labcfg.DELIST_RET_PERF``. A blank reason on a delisted security is treated as ``'unknown'`` (the
conservative choice) and counted separately. That row has ``ret`` finite and ``close`` NaN -- this combination
occurs only on delisting rows, and the backtest uses it to cash out holders. If no calendar row follows the last bar
the return cannot be placed; that case is counted (``n_delist_unplaced``).

Market cap
----------
``mcap[t] = close[t-1] * shares_adj``: the shares observation is the latest one with ``asof <= dates[t-1]``
(ties on ``asof``: latest ``period_end``), adjusted by the product of split ratios with ex-date in
``(asof, dates[t-1]]``. Amended 2026-11-28 (was ``(period_end, ...]``): an SEC filing made after a split already
reports post-split counts -- the cover count is dated near the filing date and statement counts are restated
retroactively (ASC 260) -- so adjusting from ``period_end`` double-counted every split that fell between a period end
and its filing (NFLX 2015-07: 7x, CME 2012-07: 5x for one quarter). Some filers still report the pre-split count
after a split (FFIN 2014/2019, OTEX 2014, PRAA/PRGS on the split day itself): an observation whose step from the
previous filing is closer to 1 than to the splits in between is treated as pre-split and adjusted from the previous
filing date (causal: only that filing, the previous one and the events between them). The close used is the bar of ``dates[t-1]`` itself (no forward fill), so price and
share count are always on the same side of every split. Observations with ``asof < period_end`` (impossible in
reality, a data error) or non-positive/NaN shares are excluded and counted.

Only *share splits* adjust share counts (amended 2026-11-28): a ``split`` event whose ratio ``r`` (or ``1/r``) is within
``SHARE_SPLIT_TOL`` of ``p/q`` with ``q <= SHARE_SPLIT_MAX_DEN`` (2, 3/2, 5/4, 1/10, 1/15, ...). Yahoo also records
spin-off price adjustments as ``split`` events with irregular ratios (EBAY 2015 2.376, PENN 2013 4.423, SLM 2014
2.798); the share count does not change there, so multiplying it would inflate ``mcap`` until the next filing and
show up in H18 as a fake buyback for a year. Such events still enter ``ret`` (they offset the spin-off price drop).
The classification uses only the event's own ratio, so it is causal. Count of non-share-split events: ``panel_meta``
``n_split_events_not_share_split``.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FLOAT_FIELDS: tuple[str, ...] = ("close", "open", "high", "low", "volume", "ret", "mcap")
ARRAY_FIELDS: tuple[str, ...] = FLOAT_FIELDS + ("tradable",)
DELIST_REASONS_PERF: tuple[str, ...] = ("bankrupt", "other", "unknown")
DELIST_REASON_ACQUIRED: str = "acquired"


class PanelError(ValueError):
    """Invalid input data for panel construction (raised, never silently skipped)."""


@dataclass(frozen=True)
class Panel:
    """Daily (T, N) panel on a union trading calendar. See the module docstring for the timing of each field.

    ``meta`` holds construction counts (delisting returns applied, events ignored, ...); ``eval_start``/``eval_end``
    (optional ``datetime64[D]``) mark the reportable evaluation range of a window slice (set by ``lab.ledger``);
    ``run_backtest`` trims its output to them.
    """

    dates: np.ndarray
    sids: list[str]
    close: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    volume: np.ndarray
    ret: np.ndarray
    mcap: np.ndarray
    tradable: np.ndarray
    snapshot_id: str
    meta: dict = field(default_factory=dict)
    eval_start: np.datetime64 | None = None
    eval_end: np.datetime64 | None = None

    def __post_init__(self) -> None:
        dates = np.asarray(self.dates)
        if dates.ndim != 1 or dates.dtype != np.dtype("datetime64[D]"):
            raise PanelError(f"dates must be 1-D datetime64[D], got {dates.dtype} ndim={dates.ndim}")
        if dates.size > 1 and not np.all(dates[1:] > dates[:-1]):
            raise PanelError("dates must be strictly ascending")
        shape = (dates.size, len(self.sids))
        if len(set(self.sids)) != len(self.sids):
            raise PanelError("sids must be unique")
        for name in ARRAY_FIELDS:
            arr = getattr(self, name)
            if not isinstance(arr, np.ndarray) or arr.shape != shape:
                raise PanelError(f"{name} must be an ndarray of shape {shape}, got {getattr(arr, 'shape', None)}")
        if self.tradable.dtype != np.bool_:
            raise PanelError("tradable must be bool")

    @property
    def T(self) -> int:
        return int(self.dates.size)

    @property
    def N(self) -> int:
        return len(self.sids)


def panel_meta(panel: Panel) -> dict:
    """Construction counts of a panel (e.g. ``n_delist_returns``)."""
    return dict(panel.meta)


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------

def _to_day(x: Any) -> np.datetime64:
    """Convert a date-like scalar to ``datetime64[D]``."""
    if x is None:
        raise PanelError("date is None")
    ts = pd.Timestamp(x)
    if ts is pd.NaT:
        raise PanelError("date is NaT")
    return np.datetime64(ts.normalize().date(), "D")


def _day_array(s: Any) -> np.ndarray:
    """Convert a column of date-likes to a ``datetime64[D]`` array (NaT stays NaT)."""
    return pd.to_datetime(pd.Series(s)).dt.normalize().to_numpy().astype("datetime64[D]")


def _split_cum(split_dates: np.ndarray, split_ratios: np.ndarray, at: np.ndarray, *, strict: bool = False
               ) -> np.ndarray:
    """Product of split ratios with ex-date ``<= at`` (``< at`` if ``strict``), evaluated for each element of ``at``.

    ``split_dates`` must be sorted ascending. Returns 1.0 where no split qualifies.
    """
    if split_dates.size == 0:
        return np.ones(at.shape)
    cp = np.concatenate(([1.0], np.cumprod(split_ratios)))
    k = np.searchsorted(split_dates, at, side="left" if strict else "right")
    return cp[k]


def _check_events(sid: str, ev: pd.DataFrame | None) -> pd.DataFrame:
    cols = ["date", "kind", "value"]
    if ev is None or len(ev) == 0:
        return pd.DataFrame({"date": np.array([], dtype="datetime64[D]"), "kind": [], "value": []})
    missing = [c for c in cols if c not in ev.columns]
    if missing:
        raise PanelError(f"{sid}: events missing columns {missing}")
    out = pd.DataFrame({"date": _day_array(ev["date"]), "kind": ev["kind"].astype(str).to_numpy(),
                        "value": pd.to_numeric(ev["value"], errors="raise").astype(float).to_numpy()})
    if np.isnat(out["date"].to_numpy()).any():
        raise PanelError(f"{sid}: event with missing date")
    bad_kind = ~out["kind"].isin(["split", "dividend"])
    if bad_kind.any():
        raise PanelError(f"{sid}: unknown event kind(s) {sorted(set(out.loc[bad_kind, 'kind']))}")
    v = out["value"].to_numpy()
    is_split = (out["kind"] == "split").to_numpy()
    if (~np.isfinite(v)).any():
        raise PanelError(f"{sid}: non-finite event value")
    if (v[is_split] <= 0).any():
        raise PanelError(f"{sid}: split ratio must be > 0")
    if (v[~is_split] < 0).any():
        raise PanelError(f"{sid}: dividend must be >= 0")
    return out.sort_values("date", kind="stable").reset_index(drop=True)


def _check_bars(sid: str, bars: pd.DataFrame) -> pd.DataFrame:
    if bars is None or len(bars) == 0:
        raise PanelError(f"{sid}: no bars")
    need = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in need if c not in bars.columns]
    if missing:
        raise PanelError(f"{sid}: bars missing columns {missing}")
    d = _day_array(bars["date"])
    if np.isnat(d).any():
        raise PanelError(f"{sid}: bar with missing date")
    if d.size > 1 and not np.all(d[1:] > d[:-1]):
        raise PanelError(f"{sid}: bar dates must be strictly ascending (sorted, no duplicates)")
    out = pd.DataFrame({"date": d})
    for c in ["open", "high", "low", "close", "volume"]:
        out[c] = pd.to_numeric(bars[c], errors="raise").astype(float).to_numpy()
    c = out["close"].to_numpy()
    if not np.all(np.isfinite(c) & (c > 0)):
        raise PanelError(f"{sid}: closes must be finite and > 0")
    return out


def _sid_returns(bar_dates: np.ndarray, close: np.ndarray, events: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Total return per bar (see module docstring). Returns ``(ret per bar, n_events_unused)``.

    ``bar_dates``: (k,) datetime64[D] ascending; ``close``: (k,) as-traded closes; ``ret[0]`` is NaN.
    """
    k = bar_dates.size
    S = np.ones(k)
    D = np.zeros(k)
    unused = 0
    ev_dates = events["date"].to_numpy().astype("datetime64[D]")
    kinds = events["kind"].to_numpy()
    vals = events["value"].to_numpy()
    # bar index j that an event with ex-date d belongs to: first bar with date >= d, i.e. interval (b[j-1], b[j]]
    j_of = np.searchsorted(bar_dates, ev_dates, side="left")
    split_mask = kinds == "split"
    sp_dates, sp_vals, sp_j = ev_dates[split_mask], vals[split_mask], j_of[split_mask]
    for d, v, j in zip(sp_dates, sp_vals, sp_j):
        if 1 <= j < k:
            S[j] *= v
        else:
            unused += 1
    for d, v, j in zip(ev_dates[~split_mask], vals[~split_mask], j_of[~split_mask]):
        if not (1 <= j < k):
            unused += 1
            continue
        # splits in (b[j-1], d) -- strictly before the dividend's ex-date -- scale the share count it is paid on
        in_gap = (sp_j == j) & (sp_dates < d)
        D[j] += v * float(np.prod(sp_vals[in_gap]))     # empty product = 1.0
    ret = np.full(k, np.nan)
    if k > 1:
        ret[1:] = (close[1:] * S[1:] + D[1:]) / close[:-1] - 1.0
    return ret, unused


SHARE_SPLIT_MAX_DEN = 5
SHARE_SPLIT_TOL = 0.0005
PRE_SPLIT_MIN_LOG = float(np.log(1.2))    # splits smaller than 20% are not tested for pre-split reporting


def is_share_split(ratio: float) -> bool:
    """True if ``ratio`` (or its inverse, for reverse splits) is within ``SHARE_SPLIT_TOL`` (relative) of ``p/q`` for
    an integer ``p >= 1`` and ``q in 1..SHARE_SPLIT_MAX_DEN`` (see module docstring: spin-off factors are not)."""
    if not np.isfinite(ratio) or ratio <= 0:
        return False
    x = ratio if ratio >= 1.0 else 1.0 / ratio
    for q in range(1, SHARE_SPLIT_MAX_DEN + 1):
        p = round(x * q)
        if p >= 1 and abs(x - p / q) <= SHARE_SPLIT_TOL * x:
            return True
    return False


def _sid_mcap(cal: np.ndarray, close_col: np.ndarray, shares: pd.DataFrame | None, events: pd.DataFrame
              ) -> tuple[np.ndarray, int]:
    """PIT market cap column on the calendar ``cal``. Returns ``(mcap (T,), n_bad_observations)``.

    ``mcap[t] = close_col[t-1] * shares_adj(t-1)``; see module docstring.
    """
    T = cal.size
    out = np.full(T, np.nan)
    if shares is None or len(shares) == 0 or T < 2:
        return out, 0
    for c in ("asof", "period_end", "shares"):
        if c not in shares.columns:
            raise PanelError(f"shares missing column {c!r}")
    asof = _day_array(shares["asof"])
    pend = _day_array(shares["period_end"])
    sh = pd.to_numeric(shares["shares"], errors="raise").astype(float).to_numpy()
    good = (~np.isnat(asof)) & (~np.isnat(pend)) & np.isfinite(sh) & (sh > 0) & (asof >= pend)
    n_bad = int((~good).sum())
    asof, pend, sh = asof[good], pend[good], sh[good]
    if sh.size == 0:
        return out, n_bad
    order = np.lexsort((pend, asof))          # by asof, then period_end
    asof, pend, sh = asof[order], pend[order], sh[order]
    is_split = (events["kind"] == "split").to_numpy()
    sp_dates = events["date"].to_numpy().astype("datetime64[D]")[is_split]
    sp_vals = events["value"].to_numpy()[is_split].astype(float)
    share_split = np.array([is_share_split(x) for x in sp_vals], dtype=bool)
    sp_dates, sp_vals = sp_dates[share_split], sp_vals[share_split]
    prev_day = cal[:-1]                                         # dates[t-1] for t = 1..T-1
    idx = np.searchsorted(asof, prev_day, side="right") - 1     # latest observation with asof <= dates[t-1]
    have = idx >= 0
    idx_c = np.where(have, idx, 0)
    # reference date = asof (filing date), not period_end: a filing made after a split normally reports post-split
    # counts (cover counts are as of the cover date; statement counts are restated retroactively, ASC 260) ...
    ref = _split_cum(sp_dates, sp_vals, asof)
    # ... unless the filing itself shows it is on the pre-split basis: for an observation whose previous distinct
    # filing lies before share splits S (product, ex-date in (asof_prev, asof]), if its step v/v_prev is closer to
    # 1 than to S in log terms, it reports pre-split counts and is adjusted from asof_prev. Uses only that filing,
    # the previous one and the events between them (all <= asof): causal.
    first_of = np.searchsorted(asof, asof, side="left")         # index of the first observation with that asof
    for k in np.flatnonzero(first_of > 0):
        kp = first_of[k] - 1                                     # latest observation with an earlier asof
        S = ref[k] / ref[kp]
        if abs(np.log(S)) > PRE_SPLIT_MIN_LOG:
            step = sh[k] / sh[kp]
            if abs(np.log(step)) < abs(np.log(step) - np.log(S)):
                ref[k] = ref[kp]
    adj = _split_cum(sp_dates, sp_vals, prev_day) / ref[idx_c]
    val = close_col[:-1] * sh[idx_c] * adj
    out[1:] = np.where(have, val, np.nan)
    return out, n_bad


# ----------------------------------------------------------------------------------------------------------------
# construction
# ----------------------------------------------------------------------------------------------------------------

def panel_from_frames(identity_df: pd.DataFrame,
                      bars_by_sid: Mapping[str, pd.DataFrame],
                      events_by_sid: Mapping[str, pd.DataFrame | None],
                      shares_by_sid: Mapping[str, pd.DataFrame | None],
                      snapshot_id: str,
                      *, delist_ret_perf: float | None = None) -> Panel:
    """Build a full-history panel from in-memory frames (pure; ``build_panel`` wraps it).

    ``bars_by_sid`` decides the security set (column order = sorted sids). Every sid must have an identity row.
    Missing events/shares entries mean "none". ``delist_ret_perf`` defaults to ``labcfg.DELIST_RET_PERF``.
    """
    if delist_ret_perf is None:
        from lab import labcfg
        delist_ret_perf = float(labcfg.DELIST_RET_PERF)
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise PanelError("snapshot_id must be a non-empty string")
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

    bars = {s: _check_bars(s, bars_by_sid[s]) for s in sids}
    events = {s: _check_events(s, events_by_sid.get(s)) for s in sids}
    cal = np.unique(np.concatenate([b["date"].to_numpy().astype("datetime64[D]") for b in bars.values()]))
    T, N = cal.size, len(sids)
    arrs = {f: np.full((T, N), np.nan) for f in FLOAT_FIELDS}
    meta = {"n_delist_returns": 0, "n_delist_perf": 0, "n_delist_acquired": 0, "n_delist_blank_reason": 0,
            "n_delist_unplaced": 0, "n_events_unused": 0, "n_shares_obs_excluded": 0,
            "n_split_events_not_share_split": 0, "delist_ret_perf": float(delist_ret_perf)}

    for j, s in enumerate(sids):
        b = bars[s]
        bd = b["date"].to_numpy().astype("datetime64[D]")
        rows = np.searchsorted(cal, bd)
        for f in ("open", "high", "low", "close", "volume"):
            arrs[f][rows, j] = b[f].to_numpy()
        r, unused = _sid_returns(bd, b["close"].to_numpy(), events[s])
        arrs["ret"][rows, j] = r
        meta["n_events_unused"] += unused

        row = ident.loc[s]
        if bool(row["delisted"]):
            raw = row.get("delist_reason", "")
            reason = "" if raw is None or (not isinstance(raw, str) and pd.isna(raw)) else str(raw).strip().lower()
            if reason == "":
                meta["n_delist_blank_reason"] += 1
                reason = "unknown"
            if reason == DELIST_REASON_ACQUIRED:
                dr = 0.0
            elif reason in DELIST_REASONS_PERF:
                dr = float(delist_ret_perf)
            else:
                raise PanelError(f"{s}: unknown delist_reason {row.get('delist_reason')!r}")
            r_del = rows[-1] + 1          # first calendar row after the true last bar
            if r_del < T:
                arrs["ret"][r_del, j] = dr
                meta["n_delist_returns"] += 1
                meta["n_delist_acquired" if reason == DELIST_REASON_ACQUIRED else "n_delist_perf"] += 1
            else:
                meta["n_delist_unplaced"] += 1

        m, n_bad = _sid_mcap(cal, arrs["close"][:, j], shares_by_sid.get(s), events[s])
        arrs["mcap"][:, j] = m
        meta["n_shares_obs_excluded"] += n_bad
        ev_s = events[s]
        if len(ev_s):
            sv = ev_s.loc[ev_s["kind"] == "split", "value"].to_numpy(dtype=float)
            meta["n_split_events_not_share_split"] += int(sum(not is_share_split(x) for x in sv))

    tradable = np.isfinite(arrs["close"]) & np.isfinite(arrs["volume"]) & (arrs["volume"] > 0)
    for k in ("n_delist_unplaced", "n_events_unused", "n_shares_obs_excluded", "n_delist_blank_reason"):
        if meta[k]:
            log.warning("panel: %s = %d", k, meta[k])
    return Panel(dates=cal, sids=list(sids), tradable=tradable, snapshot_id=snapshot_id, meta=meta, **arrs)


def build_panel(sids: Iterable[str] | None = None, start: Any = None, end: Any = None) -> Panel:
    """Build a panel from the on-disk store (``lab.store``), then slice rows to ``[start, end]`` (inclusive).

    The panel is always constructed on full history first, so returns, delisting returns and ``mcap`` on the first
    rows of the slice use earlier data exactly as they would in an unsliced panel.
    """
    from lab import store
    ident = store.read_identity()
    sid_list = sorted(store.list_sids(kind="bars")) if sids is None else sorted(set(sids))
    if not sid_list:
        raise PanelError("no securities selected")
    bars = {s: store.read_bars(s) for s in sid_list}
    ev = {s: store.read_events(s) for s in sid_list}
    sh = {s: store.read_shares(s) for s in sid_list}
    snap = store.read_manifest()["snapshot_id"]
    p = panel_from_frames(ident, bars, ev, sh, snap)
    if start is not None or end is not None:
        p = slice_panel(p, start, end)
    return p


def slice_panel(panel: Panel, start: Any = None, end: Any = None) -> Panel:
    """Rows with ``start <= date <= end`` (either bound optional). Values are not recomputed."""
    lo = _to_day(start) if start is not None else None
    hi = _to_day(end) if end is not None else None
    m = np.ones(panel.T, dtype=bool)
    if lo is not None:
        m &= panel.dates >= lo
    if hi is not None:
        m &= panel.dates <= hi
    if not m.any():
        raise PanelError(f"slice [{start}, {end}] selects no rows")
    kw = {f: getattr(panel, f)[m].copy() for f in ARRAY_FIELDS}
    return dataclasses.replace(panel, dates=panel.dates[m].copy(), meta=dict(panel.meta), **kw)


def save_panel(panel: Panel, path: str | Path) -> None:
    """Save to ``.npz`` (no pickle)."""
    def _d(x):
        return np.array(x if x is not None else np.datetime64("NaT"), dtype="datetime64[D]")
    np.savez_compressed(
        path, dates=panel.dates, sids=np.array(panel.sids, dtype=str),
        snapshot_id=np.array(panel.snapshot_id), meta_json=np.array(json.dumps(panel.meta, sort_keys=True)),
        eval_start=_d(panel.eval_start), eval_end=_d(panel.eval_end),
        **{f: getattr(panel, f) for f in ARRAY_FIELDS})


def load_panel(path: str | Path) -> Panel:
    """Load a panel written by ``save_panel``."""
    with np.load(path, allow_pickle=False) as z:
        def _d(x):
            v = x[()]
            return None if np.isnat(v) else np.datetime64(v, "D")
        return Panel(dates=z["dates"].astype("datetime64[D]"), sids=[str(s) for s in z["sids"]],
                     snapshot_id=str(z["snapshot_id"][()]), meta=json.loads(str(z["meta_json"][()])),
                     eval_start=_d(z["eval_start"]), eval_end=_d(z["eval_end"]),
                     **{f: z[f].astype(bool if f == "tradable" else float) for f in ARRAY_FIELDS})
