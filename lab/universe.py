"""Point-in-time top-N universe and the hedge instrument's return series (SPEC sections 0.2 and 5).

Timing
------
Row ``t`` is calendar day ``panel.dates[t]``. ``universe[t]`` is the membership usable for a decision made after the
close of ``t``. It is built from ``panel.mcap[r]`` (data dated ``<= dates[r-1]`` by the Panel contract) and from
``close``/``volume`` of rows ``<= r-1``, where ``r <= t`` is the latest refresh row. Nothing of row ``t`` itself
(``close[t]``, ``volume[t]``, ``ret[t]``, ``tradable[t]``) is used unless ``t`` is a refresh row, and even then only
``mcap[t]`` -- which the Panel builds from day ``t-1``. So ``universe[t]`` depends on data dated ``<= t-1``,
stricter than the "decision after the close of t" contract requires (SPEC invariant 2).

Refresh schedule
----------------
Membership is recomputed on refresh rows ``r`` with ``r % refresh == 0``, **anchored to row 0 of the panel that is
passed** (a sliced panel has a different anchor; the runner must pass the same panel to ``build_universe`` and
``run_backtest``, whose rebalance rows are anchored the same way), and held constant on rows ``r .. r+refresh-1``.
Row 0 is a refresh row but nothing before it exists, so it is always empty.

Eligibility at a refresh row ``r`` (all must hold)
--------------------------------------------------
1. ``mcap[r]`` finite and ``> 0`` (shares known by ``dates[r-1]`` times the close of ``r-1``).
2. At least ``min_history`` rows with a finite ``close`` among rows ``0 .. r-1`` of the passed panel (counted from
   the panel's first row; a window slice must therefore include warm-up history -- ``lab.ledger.window_slice``
   does). These rows are all dated ``<= dates[r-1]``: causal.
3. A bar on row ``r-1`` (finite ``close[r-1]``): the name was trading the day before.
4. The sid is not in ``exclude_sids`` (the hedge instrument by default).
5. Liquidity / plausibility screen (``liquidity_screen``; off unless ``min_dollar_volume``/``min_turnover`` > 0):
   median dollar volume over rows ``r-63 .. r-1`` >= ``min_dollar_volume`` and >= ``min_turnover * mcap[r]``.
   Added 2026-11-28: on the free Yahoo/SEC store some bars carry a later reverse-split basis without the matching
   event, and some first share observations have unit errors, which put micro-caps into the top 300 with 10-1000x
   inflated caps; dollar volume is basis-free and exposes them.

Coverage guard: if fewer than ``n // 2`` non-excluded sids have a finite ``mcap[r]`` (and pass the screen), refresh ``r`` yields an empty
universe. Evaluated at every refresh row; in practice this means "empty before the first refresh at which coverage
reaches ``n // 2``" (and it also empties a later refresh whose coverage collapses -- a data problem, counted in
``universe_meta`` as empty non-warm-up refreshes).

One share class per company
---------------------------
Sids with the same ``cik_of(sid)`` form one company. Among the company's **eligible** classes the kept class is the
one with the highest mean as-traded dollar volume ``close*volume`` over rows ``max(0, r-63) .. r-1`` (finite values
only; a class with no finite value ranks lowest); ties -> lexicographically smaller sid. The company is ranked by
the **max** of its eligible classes' ``mcap[r]``. Approximation: the importer writes *company-level* share counts to
every class sid, so each class's ``mcap`` is "that class's price x all of the company's shares"; for classes that
trade near the same price (GOOG/GOOGL, FOX/FOXA, NWS/NWSA) this is close to the company's market cap, for classes
with very different prices (e.g. a 1:1500 A/B structure) it is badly wrong. Non-digit middle fields (``US:TEST:X``,
``US:HEDGE:QQQ``) are their own company.

Selection: companies sorted by ranking mcap descending, ties -> lexicographically smaller kept sid; the top ``n``
kept sids are members.

Delisting: a member whose bars stop keeps its flag until the next refresh (no peeking ahead to drop it); the backtest
books the delisting return (``ret`` finite with ``close`` NaN) and cashes it out.
"""
from __future__ import annotations

import logging
import warnings
from collections import Counter

import numpy as np

from lab.panel import Panel

log = logging.getLogger(__name__)

HEDGE_SID = "US:HEDGE:QQQ"
DV_WINDOW = 63          # rows of dollar volume used to pick the most liquid share class
SCREEN_WINDOW = 63      # rows of dollar volume for the liquidity screen (median)
SCREEN_MIN_OBS = 20     # finite dollar-volume rows needed in that window


class UniverseError(ValueError):
    """Invalid universe input (e.g. the hedge instrument is not in the panel)."""


def cik_of(sid: str) -> str:
    """Company key of a sid: ``"US:0000320193:AAPL" -> "0000320193"``.

    Only sids of the form ``<market>:<digits>:<class>`` (exactly three ``:``-separated fields, the middle one all
    ASCII digits) share a key; anything else (``US:HEDGE:QQQ``, ``US:TEST:AAPL``, malformed) is its own company and
    the sid itself is returned.
    """
    parts = str(sid).split(":")
    if len(parts) == 3 and parts[1] and parts[1].isascii() and parts[1].isdigit():
        return parts[1]
    return str(sid)


def _company_ids(sids: list[str]) -> np.ndarray:
    """Integer company id per column (same id <=> same ``cik_of``)."""
    keys: dict[str, int] = {}
    return np.array([keys.setdefault(cik_of(s), len(keys)) for s in sids], dtype=np.int64)


def _sid_rank(sids: list[str]) -> np.ndarray:
    """Rank of each column's sid in lexicographic order (0 = smallest); the deterministic tie-breaker."""
    order = np.argsort(np.array(sids, dtype=object), kind="stable")
    rank = np.empty(len(sids), dtype=np.int64)
    rank[order] = np.arange(len(sids))
    return rank


def liquidity_screen(panel: Panel, r: int, mcap_r: np.ndarray, *, min_dollar_volume: float,
                     min_turnover: float, window: int = SCREEN_WINDOW, min_obs: int = SCREEN_MIN_OBS) -> np.ndarray:
    """(N,) bool: passes the liquidity / plausibility screen at refresh row ``r`` (rows ``<= r-1`` only).

    ``dv_med`` = median of as-traded dollar volume ``close*volume`` over rows ``max(0, r-window) .. r-1``
    (finite values; zero-volume days count as 0); fewer than ``min_obs`` finite values -> fails.
    Pass: ``dv_med >= min_dollar_volume`` and ``dv_med >= min_turnover * mcap_r``. Both bounds 0 -> everything passes.
    Why: ``close*volume`` does not depend on the split basis of the bars, while ``mcap`` does (a later reverse split
    already applied to old bars, or a share count with a unit error, inflates ``mcap`` 10-1000x but not dollar
    volume). Data-cleaning guard, chosen once from the 2010-2020 membership table before any backtest; never tuned.
    """
    N = panel.N
    if min_dollar_volume <= 0 and min_turnover <= 0:
        return np.ones(N, dtype=bool)
    lo = max(0, r - int(window))
    dv = panel.close[lo:r] * panel.volume[lo:r]
    fin = np.isfinite(dv)
    ok_obs = fin.sum(axis=0) >= int(min_obs)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)       # all-NaN columns -> NaN median
        med = np.nanmedian(np.where(fin, dv, np.nan), axis=0) if dv.shape[0] else np.full(N, np.nan)
    with np.errstate(invalid="ignore"):
        ok = ok_obs & np.isfinite(med) & (med >= min_dollar_volume)
        if min_turnover > 0:
            ok &= np.isfinite(mcap_r) & (med >= min_turnover * mcap_r)
    return ok


def _select_at(panel: Panel, r: int, *, n: int, min_history: int, hist: np.ndarray, excluded: np.ndarray,
               comp: np.ndarray, srank: np.ndarray, min_dollar_volume: float = 0.0,
               min_turnover: float = 0.0, screen_window: int = SCREEN_WINDOW,
               screen_min_obs: int = SCREEN_MIN_OBS) -> np.ndarray | None:
    """Member column indices chosen at refresh row ``r`` (uses ``mcap[r]`` and rows ``<= r-1``), or ``None`` when the
    coverage guard empties the refresh. ``hist[r]`` = number of finite closes on rows ``0..r-1``.
    The coverage guard counts names that have a finite ``mcap`` AND pass the liquidity screen."""
    if r < 1:
        return np.empty(0, dtype=np.int64)
    m = panel.mcap[r]                                             # mcap[r]: built from data <= dates[r-1]
    has_m = np.isfinite(m) & (m > 0) & ~excluded
    has_m &= liquidity_screen(panel, r, m, min_dollar_volume=min_dollar_volume, min_turnover=min_turnover,
                              window=screen_window, min_obs=screen_min_obs)
    if int(has_m.sum()) < n // 2:
        return None
    elig = has_m & (hist[r] >= min_history) & np.isfinite(panel.close[r - 1])   # rows <= r-1 only
    idx = np.flatnonzero(elig)
    if idx.size == 0:
        return idx
    lo = max(0, r - DV_WINDOW)
    dv = panel.close[lo:r, idx] * panel.volume[lo:r, idx]        # rows lo..r-1
    fin = np.isfinite(dv)
    cnt = fin.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dvm = np.where(cnt > 0, np.where(fin, dv, 0.0).sum(axis=0) / np.maximum(cnt, 1), -np.inf)
    g = comp[idx]
    # kept class per company: sort by (company, -dollar volume, sid rank) and take the first row of each company
    order = np.lexsort((srank[idx], -dvm, g))
    g_sorted = g[order]
    first = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
    kept = idx[order[first]]
    comp_mcap = np.maximum.reduceat(m[idx[order]], first)          # max over the company's eligible classes
    sel = np.lexsort((srank[kept], -comp_mcap))[:n]
    return kept[sel]


def build_universe(panel: Panel, *, n: int = 300, refresh: int = 21, min_history: int = 252,
                   exclude_sids: tuple[str, ...] | list[str] = (HEDGE_SID,), min_dollar_volume: float = 0.0,
                   min_turnover: float = 0.0, screen_window: int = SCREEN_WINDOW,
                   screen_min_obs: int = SCREEN_MIN_OBS) -> np.ndarray:
    """(T, N) bool point-in-time top-``n`` universe; see the module docstring for timing and every rule.
    ``min_dollar_volume`` / ``min_turnover``: see ``liquidity_screen`` (0 = off)."""
    if not (np.isfinite(min_dollar_volume) and min_dollar_volume >= 0 and np.isfinite(min_turnover)
            and min_turnover >= 0):
        raise UniverseError("min_dollar_volume and min_turnover must be finite and >= 0")
    if (int(screen_window) != screen_window or screen_window < 1 or int(screen_min_obs) != screen_min_obs
            or not 1 <= screen_min_obs <= screen_window):
        raise UniverseError("screen_window must be an integer >= 1 and screen_min_obs an integer in 1..screen_window")
    if int(n) != n or n < 1:
        raise UniverseError("n must be an integer >= 1")
    if int(refresh) != refresh or refresh < 1:
        raise UniverseError("refresh must be an integer >= 1")
    if int(min_history) != min_history or min_history < 0:
        raise UniverseError("min_history must be an integer >= 0")
    T, N = panel.T, panel.N
    excl = set(exclude_sids)
    excluded = np.array([s in excl for s in panel.sids], dtype=bool)
    comp = _company_ids(panel.sids)
    srank = _sid_rank(panel.sids)
    # hist[r] = number of finite closes on rows 0..r-1 (exclusive prefix count: row r itself is not counted)
    hist = np.zeros((T + 1, N), dtype=np.int64)
    np.cumsum(np.isfinite(panel.close), axis=0, out=hist[1:])
    uni = np.zeros((T, N), dtype=bool)
    for r in range(0, T, refresh):
        members = _select_at(panel, r, n=int(n), min_history=int(min_history), hist=hist, excluded=excluded,
                             comp=comp, srank=srank, min_dollar_volume=float(min_dollar_volume),
                             min_turnover=float(min_turnover), screen_window=int(screen_window),
                             screen_min_obs=int(screen_min_obs))
        if members is not None and members.size:
            uni[r:r + refresh, members] = True                       # held until the next refresh row
    return uni


def hedge_returns(panel: Panel, sid: str = HEDGE_SID) -> np.ndarray:
    """(T,) total returns of the hedge instrument, ``panel.ret`` convention (close of the previous row -> close of row
    ``d``).

    NaN strictly before the instrument's first bar. From the first bar on every row is finite: rows without a bar
    (and the first bar itself, whose return is undefined) are 0.0 -- the panel's next bar carries the return over
    a gap, so 0.0 on the gap rows is the correct accounting. This fill is row-local and therefore causal. Rows after
    the instrument's *last* bar are also 0.0 (deciding "gap" vs "end" would need the future); a warning is logged when
    the last panel row has no hedge bar, because a hedge that stopped trading would silently earn 0.

    Raises ``UniverseError`` if ``sid`` is not in the panel. A present sid with no bar yet (a panel cut before the
    instrument started) gives all-NaN plus a warning -- consistent with "NaN before the first bar" and identical to
    the prefix of a longer panel.
    """
    try:
        j = panel.sids.index(sid)
    except ValueError:
        raise UniverseError(f"hedge sid {sid!r} is not in the panel") from None
    has_bar = np.isfinite(panel.close[:, j])
    if not has_bar.any():
        log.warning("hedge %s: present but no bar in the panel (not started yet); all rows NaN", sid)
        return np.full(panel.T, np.nan)
    first = int(np.argmax(has_bar))
    r = panel.ret[:, j].astype(float, copy=True)
    out = np.full(panel.T, np.nan)
    tail = r[first:]
    out[first:] = np.where(np.isnan(tail), 0.0, tail)
    if not has_bar[-1]:
        last = int(panel.T - 1 - np.argmax(has_bar[::-1]))
        log.warning("hedge %s: no bar on the last %d panel row(s) (last bar %s); those rows are 0.0",
                    sid, panel.T - 1 - last, panel.dates[last])
    return out


def universe_meta(panel: Panel, universe: np.ndarray) -> dict:
    """Descriptive counts of a universe matrix (for reports).

    Keys: ``n_rows``, ``n_rows_nonempty``, ``first_nonempty_date``; ``members_mean/min/max`` over non-empty rows;
    ``members_by_year`` {year: mean member count over that year's rows}; ``mcap_mean``/``mcap_median``: time-mean of
    the cross-sectional mean/median member ``mcap``; ``n_changes`` (rows where membership changed),
    ``turnover_mean`` (mean over change rows between non-empty sets of entered / members) and
    ``turnover_per_year`` (sum of those fractions / years covered by non-empty rows); ``n_multiclass_companies``
    (companies with >= 2 sids in the panel), ``n_multiclass_companies_member`` (of those, ever a member),
    ``n_class_switches`` (times a company's member class changed), ``n_multiclass_violations`` (rows with two classes
    of one company both members; must be 0); ``n_hedge_member_rows`` (rows where ``HEDGE_SID`` is a member; must be 0).
    """
    u = np.asarray(universe, dtype=bool)
    if u.shape != (panel.T, panel.N):
        raise UniverseError(f"universe must have shape {(panel.T, panel.N)}, got {u.shape}")
    cnt = u.sum(axis=1)
    ne = cnt > 0
    years = panel.dates.astype("datetime64[Y]").astype(int) + 1970
    by_year = {int(y): float(cnt[years == y].mean()) for y in np.unique(years)}
    with np.errstate(invalid="ignore"):
        mc = np.where(u & np.isfinite(panel.mcap), panel.mcap, np.nan)
        rows = np.flatnonzero(ne & np.isfinite(mc).any(axis=1))
        mcap_mean = float(np.nanmean(np.nanmean(mc[rows], axis=1))) if rows.size else float("nan")
        mcap_median = float(np.nanmean(np.nanmedian(mc[rows], axis=1))) if rows.size else float("nan")
    changes = np.flatnonzero(np.any(u[1:] != u[:-1], axis=1)) + 1 if panel.T > 1 else np.empty(0, dtype=int)
    fr = []
    for d in changes:
        if cnt[d - 1] > 0 and cnt[d] > 0:
            fr.append(float(np.sum(u[d] & ~u[d - 1])) / float(cnt[d]))
    n_years = ne.sum() / 252.0
    comp = _company_ids(panel.sids)
    sizes = Counter(comp.tolist())
    multi = [c for c, k in sizes.items() if k >= 2]
    n_multi_member = 0
    n_switch = 0
    n_viol = 0
    for c in multi:
        cols = np.flatnonzero(comp == c)
        sub = u[:, cols]
        if sub.any():
            n_multi_member += 1
        n_viol += int(np.sum(sub.sum(axis=1) > 1))
        held = np.where(sub.any(axis=1), np.argmax(sub, axis=1), -1)
        hv = held[held >= 0]
        n_switch += int(np.sum(hv[1:] != hv[:-1]))
    hedge_rows = int(u[:, panel.sids.index(HEDGE_SID)].sum()) if HEDGE_SID in panel.sids else 0
    return {
        "n_rows": int(panel.T), "n_rows_nonempty": int(ne.sum()),
        "first_nonempty_date": str(panel.dates[np.argmax(ne)]) if ne.any() else None,
        "members_mean": float(cnt[ne].mean()) if ne.any() else 0.0,
        "members_min": int(cnt[ne].min()) if ne.any() else 0,
        "members_max": int(cnt.max()) if panel.T else 0,
        "members_by_year": by_year, "mcap_mean": mcap_mean, "mcap_median": mcap_median,
        "n_changes": int(changes.size), "turnover_mean": float(np.mean(fr)) if fr else float("nan"),
        "turnover_per_year": float(np.sum(fr) / n_years) if n_years > 0 and fr else float("nan"),
        "n_multiclass_companies": len(multi), "n_multiclass_companies_member": n_multi_member,
        "n_class_switches": n_switch, "n_multiclass_violations": n_viol, "n_hedge_member_rows": hedge_rows,
    }
