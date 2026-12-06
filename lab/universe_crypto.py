"""Point-in-time top-N crypto universe by trailing quote volume (data <= t-1).

Timing
------
``universe[t]`` is the membership usable for a decision after the close of row ``t``. Membership is recomputed on
refresh rows ``r`` (``r % refresh == 0``, anchored to row 0 of the panel passed -- pass the same panel to
``run_backtest_crypto``) and held on rows ``r .. r+refresh-1``. A refresh at ``r`` uses only rows ``<= r-1`` and the
static ``first_ts`` compared with past times, so ``universe[t]`` depends on data known by the close of ``t-1``.
Row 0 is always empty.

Liquidity measure
-----------------
Daily quote volume = sum of ``turnover`` over the rows of one UTC day (NaN, i.e. no usable bar, counts as 0: a name
with missing data looks less liquid, never more). At refresh ``r`` the measure is the **median of the daily sums over
the ``lookback_days`` complete UTC days before the day of ``dates[r]``** (days ``D-lookback .. D-1``; with refreshes
at 00:00 UTC these are exactly the rows ``< r``). Day sums make the 4h and 1d universes rank identically. A refresh
row that is not the first row of its day still uses only completed days (never the partial current day).

Eligibility at refresh ``r`` (all must hold)
--------------------------------------------
1. Listing age: ``first_ts <= day_start(r) - min_listing_age_days`` (first usable stored bar; the exchange's
   ``launch_ms`` is not used because it is today's snapshot of a field that could be revised).
2. History: at least ``min_history_days`` of the lookback days have a positive daily quote volume.
3. A usable bar on row ``r-1`` (finite close): still trading.
4. Not in ``exclude_sids`` (e.g. the hedge instrument).
Selection: eligible sids by median daily quote volume, descending; ties -> lexicographically smaller sid; top ``n``.
Instrument metadata that is only known today (``turnover24h``, ``status``) is never used.
"""
from __future__ import annotations

import warnings

import numpy as np

from lab.panel_crypto import CryptoPanel


class UniverseError(ValueError):
    """Invalid universe input."""


def daily_quote_volume(panel: CryptoPanel) -> tuple[np.ndarray, np.ndarray]:
    """``(days (D,) datetime64[D], dqv (D, N))``: per UTC day sum of ``turnover`` (NaN -> 0) for every day of the grid."""
    days = panel.days
    uniq, inv = np.unique(days, return_inverse=True)
    tv = np.where(np.isfinite(panel.turnover), panel.turnover, 0.0)
    out = np.zeros((uniq.size, panel.N))
    np.add.at(out, inv, tv)
    return uniq, out


def build_universe(panel: CryptoPanel, *, n: int = 50, refresh: int | None = None, lookback_days: int = 30,
                   min_listing_age_days: int = 30, min_history_days: int = 20,
                   exclude_sids: tuple[str, ...] | list[str] = ()) -> np.ndarray:
    """(T, N) bool point-in-time top-``n`` universe; see the module docstring. ``refresh`` defaults to one day of
    rows (``panel.bars_per_day``)."""
    refresh = panel.bars_per_day if refresh is None else refresh
    for name, v, lo in (("n", n, 1), ("refresh", refresh, 1), ("lookback_days", lookback_days, 1),
                        ("min_listing_age_days", min_listing_age_days, 0), ("min_history_days", min_history_days, 0)):
        if int(v) != v or v < lo:
            raise UniverseError(f"{name} must be an integer >= {lo}, got {v}")
    if min_history_days > lookback_days:
        raise UniverseError("min_history_days cannot exceed lookback_days")
    T, N = panel.T, panel.N
    excl = set(exclude_sids)
    excluded = np.array([s in excl for s in panel.sids], dtype=bool)
    srank = np.empty(N, dtype=np.int64)
    srank[np.argsort(np.array(panel.sids, dtype=object), kind="stable")] = np.arange(N)
    udays, dqv = daily_quote_volume(panel)
    first_ts = panel.first_ts
    uni = np.zeros((T, N), dtype=bool)
    for r in range(0, T, int(refresh)):
        if r < 1:
            continue
        day_r = panel.days[r]
        hi = int(np.searchsorted(udays, day_r, side="left"))            # days strictly before day_r
        lo = hi - int(lookback_days)
        if lo < 0:
            continue                                                     # not enough completed days yet
        # the first lookback day must be fully inside the panel: its first row is a 00:00 bar of the grid
        if lo == 0 and panel.dates[0] != panel.dates[0].astype("datetime64[D]").astype(panel.dates.dtype):
            continue
        win = dqv[lo:hi]                                                 # days D-lookback .. D-1: rows < r
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.median(win, axis=0)
        age_ok = ~np.isnat(first_ts) & (
            first_ts <= (day_r - np.timedelta64(int(min_listing_age_days), "D")).astype(first_ts.dtype))
        hist_ok = (win > 0).sum(axis=0) >= int(min_history_days)
        live = np.isfinite(panel.close[r - 1])                           # row r-1
        elig = age_ok & hist_ok & live & ~excluded & (med > 0)
        idx = np.flatnonzero(elig)
        if idx.size == 0:
            continue
        order = np.lexsort((srank[idx], -med[idx]))[: int(n)]
        uni[r:r + int(refresh), idx[order]] = True
    return uni


def universe_meta(panel: CryptoPanel, universe: np.ndarray) -> dict:
    """Descriptive counts: rows, non-empty rows, first non-empty row date, member count mean/min/max, membership
    changes. No returns are touched."""
    u = np.asarray(universe, dtype=bool)
    if u.shape != (panel.T, panel.N):
        raise UniverseError(f"universe must have shape {(panel.T, panel.N)}, got {u.shape}")
    cnt = u.sum(axis=1)
    ne = cnt > 0
    changes = int(np.sum(np.any(u[1:] != u[:-1], axis=1))) if panel.T > 1 else 0
    return {"n_rows": int(panel.T), "n_rows_nonempty": int(ne.sum()),
            "first_nonempty": str(panel.dates[np.argmax(ne)]) if ne.any() else None,
            "members_mean": float(cnt[ne].mean()) if ne.any() else 0.0,
            "members_min": int(cnt[ne].min()) if ne.any() else 0, "members_max": int(cnt.max()) if panel.T else 0,
            "n_changes": changes}
