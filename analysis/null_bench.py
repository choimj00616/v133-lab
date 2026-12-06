#!/usr/bin/env python3
"""Random-entry null benchmark for the paper arena (READ-ONLY).

"Is any of this real?"  For every strategy with enough closed trades we ask
whether its trades beat the same trades placed at random times:

  * iid null   - every trade is moved to a uniformly random open time on the
                 same symbol (same side, same hold_sec, same per-trade cost),
                 excluding +-hold around the real open.  K replicas.
  * shift null - conservative variant: all trades of a strategy are moved by
                 ONE common random offset per replica (circular shift), which
                 keeps the strategy's own time clustering / overlap.  The iid
                 null ignores that clustering and is therefore anti-conservative
                 for strategies that fire in bursts.

Pricing basis: actual and null trades are both re-priced on the 2-second
mid (data/ticks) and charged the SAME cost c = fee_bps + slip_bps of the real
trade, so the comparison is a pure timing test.  The ledger net_bps (which
also pays the real spread) is reported alongside.

Also computed: side-matched beta decomposition (same-window equal-weight market
move, static market drift), Benjamini-Hochberg FDR, Deflated Sharpe Ratio
(Bailey & Lopez de Prado 2014) for the top strategies, and the pool-level null.

The ledger is opened with SQLite URI mode=ro; tick parquet is read only.
Nothing under src/ is imported or modified.

usage: null_bench.py [--k 200] [--min-trades 10] [--hours H] [--workers 4]
                     [--q 0.10] [--max-cells N] [--seed S] [--out DIR] [--quiet]
"""
import argparse
import glob
import json
import math
import os
import shutil
import sqlite3
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.environ.get("V133_EVO", "/opt/v133_evo")
DB_URI = "file:%s/db/arena.sqlite?mode=ro" % BASE
TICK_ROOT = os.path.join(BASE, "data", "ticks")
STALE_MS = 15_000          # a lookup older than this (tick gap / symbol absent) is invalid
REDRAWS = 6                # iid null: re-draw attempts for excluded / stale draws
EULER_GAMMA = 0.5772156649015329
KST = timezone(timedelta(hours=9))


# =============================================================== pure statistics

def empirical_pvalue(actual, null):
    """One-sided upper-tail empirical p-value.

    p = (1 + #{null >= actual}) / (1 + K_valid), NaN replicas ignored.
    ``actual`` shape (S,) or scalar, ``null`` shape (S, K) or (K,).
    The +1 correction keeps p > 0, so the floor is 1/(K+1).
    """
    null = np.atleast_2d(np.asarray(null, dtype=float))
    actual = np.atleast_1d(np.asarray(actual, dtype=float))
    valid = ~np.isnan(null)
    ge = (null >= actual[:, None]) & valid
    k = valid.sum(axis=1)
    p = (1.0 + ge.sum(axis=1)) / (1.0 + k)
    p = np.where((k == 0) | np.isnan(actual), np.nan, p)
    return p if p.size > 1 else float(p[0])


def gaussian_pvalue(actual, null_mean, null_std):
    """Upper-tail p from the null moments (replica means are CLT-normal).

    Not resolution-limited like the empirical p, so it is the one BH can use
    when m * (1/(K+1)) is far above q.
    """
    actual = np.asarray(actual, dtype=float)
    sd = np.asarray(null_std, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (actual - np.asarray(null_mean, dtype=float)) / sd
    p = stats.norm.sf(z)
    return np.where(np.isfinite(z), p, np.nan), z


def bh_fdr(pvals, q=0.10):
    """Benjamini-Hochberg step-up.  Returns (reject mask, q-values); NaN -> not tested."""
    p = np.asarray(pvals, dtype=float)
    reject = np.zeros(p.shape, dtype=bool)
    qv = np.full(p.shape, np.nan)
    ok = np.nonzero(~np.isnan(p))[0]
    m = len(ok)
    if m == 0:
        return reject, qv
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    ranks = np.arange(1, m + 1)
    below = ranked <= q * ranks / m
    if below.any():
        kmax = np.nonzero(below)[0].max()
        reject[ok[order[:kmax + 1]]] = True
    adj = np.minimum.accumulate((ranked * m / ranks)[::-1])[::-1]
    qq = np.empty(m)
    qq[order] = np.minimum(adj, 1.0)
    qv[ok] = qq
    return reject, qv


def expected_max_sharpe(n_trials, sr_var):
    """E[max SR] of n_trials independent zero-skill strategies (BLdP 2014, eq. for SR0)."""
    n = max(int(n_trials), 2)
    return math.sqrt(max(sr_var, 0.0)) * (
        (1.0 - EULER_GAMMA) * stats.norm.ppf(1.0 - 1.0 / n)
        + EULER_GAMMA * stats.norm.ppf(1.0 - 1.0 / (n * math.e)))


def probabilistic_sharpe(sr, n_obs, skew, kurt, sr0=0.0):
    """PSR: P(true SR > sr0) given a per-observation SR, skew and (non-excess) kurtosis."""
    if n_obs < 2 or not np.isfinite(sr):
        return float("nan")
    var = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    var = max(var, 1e-12)
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(var)))


def deflated_sharpe(sr, n_obs, skew, kurt, n_trials, sr_var):
    """DSR = PSR evaluated against the expected maximum SR of n_trials noise strategies."""
    sr0 = expected_max_sharpe(n_trials, sr_var)
    return probabilistic_sharpe(sr, n_obs, skew, kurt, sr0), sr0


def sharpe_moments(x):
    """Per-observation Sharpe, skew, non-excess kurtosis of a 1-D sample."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan"), float("nan"), float("nan")
    sd = x.std(ddof=1)
    if sd <= 0:
        return float("nan"), 0.0, 3.0
    return (float(x.mean() / sd), float(stats.skew(x, bias=False)),
            float(stats.kurtosis(x, fisher=False, bias=False)))


# =============================================================== data loading

def load_ledger(hours):
    con = sqlite3.connect(DB_URI, uri=True, timeout=30)
    try:
        q = ("SELECT id, ts_open, ts_close, strategy, symbol, side, gross_bps, fee_bps, "
             "slip_bps, net_bps, hold_sec FROM trades WHERE ts_close IS NOT NULL")
        args = ()
        if hours and hours > 0:
            q += " AND ts_close >= ?"
            args = (int((time.time() - hours * 3600) * 1000),)
        tr = pd.read_sql_query(q, con, params=args)
        st = pd.read_sql_query("SELECT name, family, status, generation FROM strategies", con)
        try:
            ev = con.execute("SELECT json_extract(payload, '$.strategies_scored') "
                             "FROM evolution_runs").fetchall()
            scored = [int(r[0]) for r in ev if r[0] is not None]
        except sqlite3.Error:
            scored = []
    finally:
        con.close()
    return tr, st, scored


def load_ticks(symbols, t_lo, t_hi):
    files = sorted(glob.glob(os.path.join(TICK_ROOT, "*", "*.parquet")))
    frames = []
    syms = set(symbols)
    for f in files:
        try:
            d = pd.read_parquet(f, columns=["symbol", "ts", "mid"])
        except Exception:
            continue
        d = d[(d.ts >= t_lo) & (d.ts <= t_hi)]
        if len(d):
            frames.append(d)
    if not frames:
        raise SystemExit("no tick data in window")
    df = pd.concat(frames, ignore_index=True)
    df = df[np.isfinite(df.mid) & (df.mid > 0)].sort_values(["symbol", "ts"])
    df = df.drop_duplicates(["symbol", "ts"], keep="last")
    # equal-weight market index (log), built from every symbol in the snapshot
    lm = np.log(df.mid.values)
    dl = np.diff(lm, prepend=np.nan)
    same = np.r_[False, df.symbol.values[1:] == df.symbol.values[:-1]]
    dt = np.diff(df.ts.values, prepend=np.nan)
    dl = np.where(same & (dt <= STALE_MS), dl, 0.0)
    mkt = pd.Series(dl, index=df.ts.values).groupby(level=0).mean().sort_index()
    mkt_ts = mkt.index.values.astype(np.float64)
    mkt_lv = np.cumsum(mkt.values)
    px = {}
    for sym, g in df[df.symbol.isin(syms)].groupby("symbol", sort=False):
        px[sym] = (g.ts.values.astype(np.float64), g.mid.values.astype(np.float64))
    return px, (mkt_ts, mkt_lv), len(df), len(files)


# =============================================================== price lookup

def lookup(ts_arr, val_arr, t):
    """Last value at or before t, with a staleness mask."""
    i = np.searchsorted(ts_arr, t, side="right") - 1
    ok = i >= 0
    i = np.clip(i, 0, len(ts_arr) - 1)
    ok &= (t - ts_arr[i]) <= STALE_MS
    return val_arr[i], ok


def leg_gross(legs, t_open, t_close, side):
    """Mid-basis gross bps for single (1 leg) or pair (2 legs: a minus b) trades."""
    rets = []
    ok = np.ones(np.shape(t_open), dtype=bool)
    for ts_arr, mid_arr in legs:
        po, oko = lookup(ts_arr, mid_arr, t_open)
        pc, okc = lookup(ts_arr, mid_arr, t_close)
        rets.append(pc / po - 1.0)
        ok &= oko & okc
    r = rets[0] if len(rets) == 1 else rets[0] - rets[1]
    g = side * r * 1e4
    return np.where(ok, g, np.nan)


# =============================================================== null engine

def run_group(job):
    """Compute actual mid gross + iid and shift null gross for one symbol (or pair)."""
    (legs, t_open, hold_ms, side, shift_off, win_lo, win_span, k, seed) = job
    rng = np.random.default_rng(seed)
    n = len(t_open)
    t_close = t_open + hold_ms
    actual = leg_gross(legs, t_open, t_close, side)

    cov_lo = max(max(l[0][0] for l in legs), win_lo)
    cov_hi = min(min(l[0][-1] for l in legs), win_lo + win_span)
    lo = np.full(n, cov_lo)
    hi = cov_hi - hold_ms
    feasible = (hi - lo) > 2.0 * hold_ms + 60_000
    sd = side[:, None].astype(np.float64)

    # ---- iid null: uniform open time, exclude +-hold of the real open, redraw stale
    null_iid = np.full((n, k), np.nan, dtype=np.float32)
    todo = np.broadcast_to(feasible[:, None], (n, k)).copy()
    width = np.where(feasible, hi - lo, 0.0)
    for _ in range(REDRAWS):
        r, c = np.nonzero(todo)
        if len(r) == 0:
            break
        t = lo[r] + rng.random(len(r)) * width[r]
        excl = np.abs(t - t_open[r]) <= hold_ms[r]
        g = leg_gross(legs, t, t + hold_ms[r], side[r])
        good = ~excl & np.isfinite(g)
        null_iid[r[good], c[good]] = g[good]
        todo[r[good], c[good]] = False

    # ---- shift null: one offset per (strategy, replica) shared by its trades
    mod = win_span - hold_ms
    base = t_open - win_lo
    with np.errstate(invalid="ignore"):
        t = win_lo + np.mod(base[:, None] + shift_off, np.maximum(mod, 1.0)[:, None])
    g = leg_gross(legs, t, t + hold_ms[:, None], sd)
    null_shift = np.where(np.isfinite(g) & (mod > 0)[:, None], g, np.nan).astype(np.float32)

    # ---- same-window market move is computed by the caller (needs the index)
    return actual, null_iid, null_shift


def group_reduce(values, starts, counts_out=False):
    """Row sums / counts per contiguous group (rows already sorted by group)."""
    v = np.nan_to_num(values, nan=0.0).astype(np.float64)
    s = np.add.reduceat(v, starts, axis=0)
    c = np.add.reduceat(np.isfinite(values).astype(np.int64), starts, axis=0)
    return s, c


# =============================================================== main

def ols(y, x):
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    if len(y) < 10 or np.var(x) <= 0:
        return dict(n=int(len(y)), beta=float("nan"), alpha=float("nan"), r2=float("nan"))
    b = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    a = y.mean() - b * x.mean()
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    return dict(n=int(len(y)), beta=float(b), alpha=float(a), r2=float(r2))


def fnum(x, nd=2):
    try:
        if x is None or not np.isfinite(x):
            return "n/a"
    except TypeError:
        return str(x)
    return f"{x:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k", type=int, default=200, help="null replicas per strategy")
    ap.add_argument("--min-trades", type=int, default=10)
    ap.add_argument("--hours", type=float, default=0.0, help="lookback on ts_close; 0 = all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--q", type=float, default=0.10, help="BH FDR level")
    ap.add_argument("--max-cells", type=float, default=60e6,
                    help="trades x K budget per null; K then strategies are reduced above it")
    ap.add_argument("--dsr-top", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--out", default=os.path.join(BASE, "reports"))
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore", RuntimeWarning)    # all-NaN slices are expected and handled
    t0 = time.time()
    log = (lambda *x: None) if a.quiet else (lambda *x: print(*x, file=sys.stderr, flush=True))

    # ------------------------------------------------------------- ledger
    tr, st, scored = load_ledger(a.hours)
    log(f"ledger: {len(tr)} closed trades, {len(st)} strategy rows ({time.time()-t0:.1f}s)")
    if tr.empty:
        raise SystemExit("no closed trades")
    stmap = st.set_index("name")
    tr["family"] = tr.strategy.map(stmap.family).fillna("?")
    tr["status"] = tr.strategy.map(stmap.status).fillna("unknown")
    tr["cost"] = tr.fee_bps.fillna(0) + tr.slip_bps.fillna(0)
    tr["hold_ms"] = (tr.ts_close - tr.ts_open).astype(np.float64)
    tr["is_pair"] = tr.symbol.str.contains("|", regex=False)

    win_lo = float(tr.ts_open.min())
    win_hi = float(tr.ts_close.max())
    legs_needed = set()
    for s in tr.symbol.unique():
        legs_needed.update(s.split("|"))
    px, (mkt_ts, mkt_lv), n_tick_rows, n_files = load_ticks(legs_needed, win_lo - STALE_MS,
                                                              win_hi + STALE_MS)
    log(f"ticks: {n_tick_rows} rows from {n_files} files, {len(px)} symbols ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------- eligibility / sampling
    counts = tr.groupby("strategy").size()
    elig = counts[counts >= a.min_trades].index
    n_elig_strats = len(elig)
    k = a.k
    sampling = {"requested_k": a.k, "eligible_strategies": int(n_elig_strats),
                "strategy_sample": None}
    n_all = len(tr)                       # pool null covers every trade
    if n_all * k > a.max_cells:
        k = max(50, int(a.max_cells // n_all))
        sampling["k_reduced_to"] = k
    if n_all * k > a.max_cells:           # still too big -> sample strategies for the test
        rng0 = np.random.default_rng(a.seed + 1)
        frac = a.max_cells / (n_all * k)
        n_keep = max(50, int(n_elig_strats * frac))
        elig = pd.Index(rng0.choice(np.asarray(elig), size=min(n_keep, n_elig_strats),
                                    replace=False))
        tr = tr[tr.strategy.isin(elig) | (tr.status == "active")]
        sampling["strategy_sample"] = int(len(elig))
    sampling["k_used"] = k

    # sort trades by strategy so per-strategy reductions are contiguous
    tr = tr.sort_values(["strategy", "ts_open"]).reset_index(drop=True)
    strat_codes, strat_names = pd.factorize(tr.strategy, sort=False)
    n_str = len(strat_names)
    n = len(tr)

    # shift offsets: one per (strategy, replica)
    win_span = win_hi - win_lo
    rng_shift = np.random.default_rng(a.seed + 2)
    maxhold = tr.groupby(strat_codes).hold_ms.max().reindex(range(n_str)).values
    lo_off = np.where(win_span > 2 * maxhold, maxhold, 0.0)
    hi_off = np.where(win_span > 2 * maxhold, win_span - maxhold, win_span)
    offs = lo_off[:, None] + rng_shift.random((n_str, k)) * (hi_off - lo_off)[:, None]

    # ------------------------------------------------------------- null runs per symbol
    actual_g = np.full(n, np.nan)
    null_iid = np.full((n, k), np.nan, dtype=np.float32)
    null_shift = np.full((n, k), np.nan, dtype=np.float32)
    jobs, rows = [], []
    t_open_all = tr.ts_open.values.astype(np.float64)
    hold_all = tr.hold_ms.values
    side_all = tr.side.values.astype(np.float64)
    skipped_symbols = []
    for gi, (sym, idx) in enumerate(sorted(tr.groupby("symbol").indices.items())):
        legs = [px.get(s) for s in sym.split("|")]
        if any(l is None or len(l[0]) < 10 for l in legs):
            skipped_symbols.append(sym)
            continue
        jobs.append((legs, t_open_all[idx], hold_all[idx], side_all[idx],
                     offs[strat_codes[idx]], win_lo, win_span, k,
                     [a.seed, gi]))
        rows.append(idx)
    log(f"null: {n} trades x K={k} x 2 nulls over {len(jobs)} symbol groups, "
        f"{a.workers} workers")
    t_null = time.time()
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for idx, (ag, ni, ns) in zip(rows, ex.map(run_group, jobs)):
            actual_g[idx] = ag
            null_iid[idx] = ni
            null_shift[idx] = ns
    t_null = time.time() - t_null
    log(f"null done in {t_null:.1f}s")

    # a trade whose real window cannot be mid-priced is dropped from both sides
    bad = ~np.isfinite(actual_g)
    null_iid[bad] = np.nan
    null_shift[bad] = np.nan
    cost = tr.cost.values
    act_net = actual_g - cost
    iid_net = null_iid - cost[:, None].astype(np.float32)
    shf_net = null_shift - cost[:, None].astype(np.float32)

    # same-window equal-weight market move (side-matched) and static drift
    mo, oko = lookup(mkt_ts, mkt_lv, t_open_all)
    mc, okc = lookup(mkt_ts, mkt_lv, t_open_all + hold_all)
    mkt_move = np.where(oko & okc, side_all * (mc - mo) * 1e4, np.nan)
    mkt_move[tr.is_pair.values] = np.nan          # pairs are market-neutral by design
    span_drift_bps_per_ms = (mkt_lv[-1] - mkt_lv[0]) * 1e4 / max(mkt_ts[-1] - mkt_ts[0], 1.0)
    static_drift = side_all * hold_all * span_drift_bps_per_ms

    # ------------------------------------------------------------- per-strategy reduction
    starts = np.r_[0, np.nonzero(np.diff(strat_codes))[0] + 1]
    s_act, c_act = group_reduce(act_net[:, None], starts)
    s_act, c_act = s_act[:, 0], c_act[:, 0]
    s_iid, c_iid = group_reduce(iid_net, starts)
    s_shf, c_shf = group_reduce(shf_net, starts)
    with np.errstate(invalid="ignore", divide="ignore"):
        act_mean = s_act / c_act
        rep_iid = s_iid / c_iid                    # (S, K) replica means
        rep_shf = s_shf / c_shf
    grp_strat = strat_names[strat_codes[starts]]
    ledger = tr.groupby("strategy").net_bps
    led_n = ledger.size().reindex(grp_strat).values
    led_mean = ledger.mean().reindex(grp_strat).values
    mkt_mean = pd.Series(mkt_move).groupby(strat_codes).mean().reindex(
        strat_codes[starts]).values
    gross_mean = pd.Series(actual_g).groupby(strat_codes).mean().reindex(
        strat_codes[starts]).values

    tested = np.isin(np.asarray(grp_strat), np.asarray(elig)) & (c_act >= a.min_trades)
    res = pd.DataFrame({
        "strategy": np.asarray(grp_strat),
        "family": pd.Series(np.asarray(grp_strat)).map(stmap.family).fillna("?").values,
        "status": pd.Series(np.asarray(grp_strat)).map(stmap.status).fillna("unknown").values,
        "n_ledger": led_n, "n_valid": c_act.astype(int),
        "ledger_net_bps": led_mean, "mid_net_bps": act_mean, "mid_gross_bps": gross_mean,
        "mkt_same_window_bps": mkt_mean,
        "iid_null_mean": np.nanmean(rep_iid, axis=1),
        "iid_null_std": np.nanstd(rep_iid, axis=1, ddof=1),
        "shift_null_mean": np.nanmean(rep_shf, axis=1),
        "shift_null_std": np.nanstd(rep_shf, axis=1, ddof=1),
    })
    res["p_iid_emp"] = empirical_pvalue(act_mean, rep_iid)
    res["p_iid_gauss"], res["z_iid"] = gaussian_pvalue(act_mean, res.iid_null_mean,
                                                       res.iid_null_std)
    res["p_shift_emp"] = empirical_pvalue(act_mean, rep_shf)
    res["p_shift_gauss"], res["z_shift"] = gaussian_pvalue(act_mean, res.shift_null_mean,
                                                           res.shift_null_std)
    res["tested"] = tested
    T = res[res.tested].copy()

    fdr = {}
    for col in ["p_iid_emp", "p_iid_gauss", "p_shift_emp", "p_shift_gauss"]:
        rej, qv = bh_fdr(T[col].values, a.q)
        T["bh_" + col] = rej
        T["q_" + col] = qv
        fdr[col] = {"m": int(np.isfinite(T[col]).sum()), "discoveries": int(rej.sum()),
                    "raw_p_lt_0.05": int((T[col] < 0.05).sum()),
                    "expected_under_null_p_lt_0.05": round(0.05 * len(T), 1)}
    disc_any = T[T.bh_p_iid_gauss | T.bh_p_iid_emp]
    disc_both = T[(T.bh_p_iid_gauss | T.bh_p_iid_emp) & (T.bh_p_shift_gauss | T.bh_p_shift_emp)]

    # ------------------------------------------------------------- DSR
    srm = []
    for name, g in tr.groupby("strategy").net_bps:
        if len(g) >= a.min_trades:
            sr, sk, ku = sharpe_moments(g.values)
            srm.append((name, len(g), float(g.mean()), sr, sk, ku))
    srdf = pd.DataFrame(srm, columns=["strategy", "n", "mean_net", "sr", "skew", "kurt"])
    srdf = srdf[np.isfinite(srdf.sr)]
    sr_var = float(srdf.sr.var(ddof=1)) if len(srdf) > 2 else float("nan")
    n_trials = int(len(st))
    n_trials_alt = int(len(st) + sum(scored))
    top = srdf.sort_values("sr", ascending=False).head(a.dsr_top).copy()
    dsr, dsr_alt, dsr_nv, psr0 = [], [], [], []
    for r in top.itertuples():
        d, sr0 = deflated_sharpe(r.sr, r.n, r.skew, r.kurt, n_trials, sr_var)
        d2, sr0_alt = deflated_sharpe(r.sr, r.n, r.skew, r.kurt, n_trials_alt, sr_var)
        # generous variant: trial SR variance = pure sampling noise at this strategy's n
        d3, _ = deflated_sharpe(r.sr, r.n, r.skew, r.kurt, n_trials, 1.0 / max(r.n - 1, 1))
        dsr.append(d); dsr_alt.append(d2); dsr_nv.append(d3)
        psr0.append(probabilistic_sharpe(r.sr, r.n, r.skew, r.kurt, 0.0))
    top["dsr"] = dsr
    top["dsr_alt_trials"] = dsr_alt
    top["dsr_noise_var"] = dsr_nv
    top["psr_vs_0"] = psr0
    top["family"] = top.strategy.map(stmap.family)
    top["status"] = top.strategy.map(stmap.status)
    top = top.merge(res[["strategy", "p_iid_gauss", "p_shift_gauss"]], on="strategy", how="left")
    sr0_main = expected_max_sharpe(n_trials, sr_var) if np.isfinite(sr_var) else float("nan")
    sr0_alt = expected_max_sharpe(n_trials_alt, sr_var) if np.isfinite(sr_var) else float("nan")

    # ------------------------------------------------------------- pool level
    def pool_stats(mask, label):
        m = mask & np.isfinite(act_net)
        if m.sum() == 0:
            return {"label": label, "trades": 0}
        act = float(np.mean(act_net[m]))
        ni = np.nanmean(iid_net[m], axis=0)
        ns = np.nanmean(shf_net[m], axis=0)
        out = {"label": label, "trades": int(m.sum()),
               "strategies": int(tr.strategy[m].nunique()),
               "ledger_net_bps": float(tr.net_bps.values[m].mean()),
               "ledger_gross_bps": float(tr.gross_bps.values[m].mean()),
               "mid_gross_bps": float(np.mean(actual_g[m])),
               "mid_net_bps": act}
        for nm, arr in (("iid", ni), ("shift", ns)):
            mu, sd = float(np.nanmean(arr)), float(np.nanstd(arr, ddof=1))
            out[nm] = {"null_mean": mu, "null_std": sd,
                       "null_p05": float(np.nanpercentile(arr, 5)),
                       "null_p95": float(np.nanpercentile(arr, 95)),
                       "z": (act - mu) / sd if sd > 0 else float("nan"),
                       "p_emp": empirical_pvalue(act, arr)}
        return out

    status = tr.status.values
    pools = [pool_stats(status == "active", "active pool"),
             pool_stats(np.ones(n, bool), "all trades"),
             pool_stats(status == "candidate", "candidate pool"),
             pool_stats(tr.hold_sec.values > 7200, "hold > 2h trades")]

    # ------------------------------------------------------------- beta decomposition
    single = ~tr.is_pair.values & np.isfinite(actual_g)
    hold_s = tr.hold_sec.values
    win_set = set(T[T.ledger_net_bps > 0].strategy)
    subsets = {
        "all single-symbol": single,
        "shorts": single & (side_all < 0),
        "longs": single & (side_all > 0),
        "hold > 2h": single & (hold_s > 7200),
        "hold <= 2h": single & (hold_s <= 7200),
        "strategies with ledger net > 0": single & tr.strategy.isin(win_set).values,
    }
    beta = {}
    iid_gross_mean = np.nanmean(null_iid, axis=1)          # per-trade symbol drift, same side/hold
    for lab, m in subsets.items():
        if m.sum() < 10:
            beta[lab] = {"trades": int(m.sum())}
            continue
        g = actual_g[m]
        reg = ols(g, mkt_move[m])
        mg = float(np.mean(g))
        mm = float(np.nanmean(mkt_move[m]))
        beta_part = reg["beta"] * mm if np.isfinite(reg["beta"]) else float("nan")
        beta[lab] = {
            "trades": int(m.sum()),
            "short_share": float(np.mean(side_all[m] < 0)),
            "mid_gross_bps": mg,
            "mkt_same_window_bps": mm,
            "static_mkt_drift_bps": float(np.mean(static_drift[m])),
            "same_side_random_time_bps": float(np.nanmean(iid_gross_mean[m])),
            "ols_beta": reg["beta"], "ols_r2": reg["r2"],
            "beta_component_bps": beta_part,
            "alpha_vs_market_bps": mg - beta_part if np.isfinite(beta_part) else float("nan"),
            "timing_vs_random_bps": mg - float(np.nanmean(iid_gross_mean[m])),
            "beta_share_of_gross": (beta_part / mg) if mg != 0 and np.isfinite(beta_part)
                                   else float("nan"),
        }

    # ------------------------------------------------------------- outputs
    elapsed = time.time() - t0
    now = datetime.now(KST)
    exec_cost = float(np.nanmean(tr.gross_bps.values[single] - actual_g[single]))
    summary = {
        "generated_at": now.isoformat(timespec="seconds"),
        "elapsed_sec": round(elapsed, 1), "null_sec": round(t_null, 1),
        "args": vars(a), "sampling": sampling,
        "window": {"from": datetime.fromtimestamp(win_lo / 1000, KST).isoformat(timespec="minutes"),
                   "to": datetime.fromtimestamp(win_hi / 1000, KST).isoformat(timespec="minutes"),
                   "hours": round(win_span / 3.6e6, 2)},
        "ticks": {"rows": int(n_tick_rows), "files": int(n_files), "symbols": len(px),
                  "stale_ms": STALE_MS},
        "trades": {"closed": int(n), "mid_priced": int(np.isfinite(actual_g).sum()),
                   "dropped_unpriced": int((~np.isfinite(actual_g)).sum()),
                   "pairs": int(tr.is_pair.sum()), "skipped_symbols": skipped_symbols,
                   "iid_null_cells_nan_share": float(np.isnan(null_iid[~bad]).mean()) if (~bad).any() else None,
                   "shift_null_cells_nan_share": float(np.isnan(null_shift[~bad]).mean()) if (~bad).any() else None,
                   "ledger_minus_mid_gross_bps_single": exec_cost},
        "strategies": {"rows_in_table": int(len(st)), "with_trades": int(n_str),
                       "tested": int(len(T)), "status_tested": T.status.value_counts().to_dict()},
        "fdr_q": a.q, "fdr": fdr,
        "discoveries_iid": int(len(disc_any)),
        "discoveries_iid_and_shift": int(len(disc_both)),
        "discovery_list": disc_any.sort_values("p_iid_gauss")[[
            "strategy", "family", "status", "n_valid", "ledger_net_bps", "mid_net_bps",
            "iid_null_mean", "shift_null_mean", "p_iid_emp", "p_iid_gauss", "p_shift_emp",
            "p_shift_gauss", "bh_p_shift_gauss", "bh_p_shift_emp"]].head(50).to_dict("records"),
        "dsr": {"n_trials": n_trials, "n_trials_alt_incl_scored": n_trials_alt,
                "evolution_runs": len(scored), "sr_var_cross_section": sr_var,
                "sr0_expected_max": sr0_main, "sr0_expected_max_alt": sr0_alt,
                "strategies_with_sr": int(len(srdf)),
                "top": top.to_dict("records")},
        "pool": pools, "beta": beta,
    }
    os.makedirs(a.out, exist_ok=True)
    jpath = os.path.join(a.out, "null_bench_latest.json")
    with open(jpath + ".tmp", "w") as f:
        json.dump(_clean(summary), f, ensure_ascii=False, indent=1)
    os.replace(jpath + ".tmp", jpath)
    T.sort_values("p_iid_gauss").to_csv(os.path.join(a.out, "null_bench_latest_strategies.csv"),
                                         index=False)
    md = render_md(summary, T)
    mpath = os.path.join(a.out, "null_bench_latest.md")
    with open(mpath + ".tmp", "w") as f:
        f.write(md)
    os.replace(mpath + ".tmp", mpath)
    stamp = os.path.join(a.out, "null_bench_%s.md" % now.strftime("%Y%m%d_%H%M%S"))
    shutil.copyfile(mpath, stamp)
    log(f"wrote {jpath}, {mpath}, {stamp} in {elapsed:.1f}s")
    if not a.quiet:
        print(md)
    return summary


def _clean(o):
    """JSON-safe copy: numpy scalars -> python, NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def render_md(s, T):
    L = []
    w, sm, tr = s["window"], s["sampling"], s["trades"]
    L.append(f"# 랜덤 진입 귀무 벤치마크 (null_bench) — {s['generated_at']}")
    L.append("")
    L.append(f"- 구간: {w['from']} → {w['to']} ({w['hours']}h), 청산 거래 {tr['closed']:,}건 "
             f"(mid 재가격 성공 {tr['mid_priced']:,}, 페어 {tr['pairs']:,})")
    L.append(f"- 틱: {s['ticks']['rows']:,}행 / {s['ticks']['files']}파일 / {s['ticks']['symbols']}종목")
    L.append(f"- 검정 대상 전략(≥{s['args']['min_trades']}거래): {s['strategies']['tested']:,} "
             f"/ 거래가 있는 전략 {s['strategies']['with_trades']:,} / strategies 행 {s['strategies']['rows_in_table']:,}")
    L.append(f"- K = {sm['k_used']} (요청 {sm['requested_k']})"
             + (f", 전략 표본 {sm['strategy_sample']}" if sm.get("strategy_sample") else ", 표본추출 없음(전수)")
             + f", 실행 {s['elapsed_sec']}s (귀무 계산 {s['null_sec']}s, workers {s['args']['workers']})")
    L.append("")
    L.append("## 방법")
    L.append("- 실제 거래와 귀무 거래를 **모두 2초 틱 mid로 재가격**하고, 거래마다 원장의 "
             "`fee_bps + slip_bps`를 동일하게 차감한다(순수 타이밍 검정). 원장 순익(`net_bps`, 실제 스프레드 포함)은 별도 열로 둔다.")
    L.append(f"- 원장 gross − mid gross (단일종목 평균, 실측 체결비용 스프레드+슬립): "
             f"{fnum(tr['ledger_minus_mid_gross_bps_single'])} bps")
    L.append("- **iid 귀무**: 거래마다 같은 종목·방향·보유시간, 무작위 진입시각(실제 진입 ±hold 제외). "
             "**shift 귀무**: 전략의 모든 거래를 하나의 공통 무작위 오프셋으로 순환 이동(군집·중첩 보존, 보수적).")
    L.append(f"- p값: 경험적 p=(1+#{{null≥actual}})/(1+K) (하한 {1/(sm['k_used']+1):.4f}) 와 "
             "귀무 복제평균의 정규근사 p. 경험적 p는 하한 때문에 전략 수가 많으면 BH를 통과하기 거의 불가능하므로 정규근사 p를 함께 쓴다.")
    L.append("")
    L.append(f"## 다중검정 (BH FDR q={s['fdr_q']})")
    L.append("| p값 종류 | 검정 수 | BH 발견 | raw p<0.05 | 귀무 기대치(5%) |")
    L.append("|---|---:|---:|---:|---:|")
    for k, v in s["fdr"].items():
        L.append(f"| {k} | {v['m']} | **{v['discoveries']}** | {v['raw_p_lt_0.05']} | {v['expected_under_null_p_lt_0.05']} |")
    L.append("")
    L.append(f"- iid 귀무에서 BH 발견(경험적 또는 정규 p): **{s['discoveries_iid']}개**, "
             f"그중 shift 귀무에서도 발견: **{s['discoveries_iid_and_shift']}개**")
    if s["discovery_list"]:
        L.append("")
        L.append("| 전략 | 계열 | 상태 | n | 원장 net | mid net | iid 귀무 | shift 귀무 | p_iid(g) | p_shift(g) | shift BH |")
        L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|:-:|")
        for r in s["discovery_list"][:25]:
            L.append(f"| {r['strategy']} | {r['family']} | {r['status']} | {r['n_valid']} | "
                     f"{fnum(r['ledger_net_bps'])} | {fnum(r['mid_net_bps'])} | {fnum(r['iid_null_mean'])} | "
                     f"{fnum(r['shift_null_mean'])} | {r['p_iid_gauss']:.2e} | {r['p_shift_gauss']:.2e} | "
                     f"{'O' if (r['bh_p_shift_gauss'] or r['bh_p_shift_emp']) else '-'} |")
    L.append("")
    L.append("## 풀 수준 (풀 평균 vs 귀무 풀 평균 분포)")
    L.append("| 풀 | 거래 | 전략 | 원장 net | mid net | iid 귀무 평균 [5%,95%] | z | p | shift 귀무 평균 [5%,95%] | z | p |")
    L.append("|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|")
    for p in s["pool"]:
        if not p.get("trades"):
            continue
        i, h = p["iid"], p["shift"]
        L.append(f"| {p['label']} | {p['trades']:,} | {p['strategies']} | {fnum(p['ledger_net_bps'])} | "
                 f"{fnum(p['mid_net_bps'])} | {fnum(i['null_mean'])} [{fnum(i['null_p05'])}, {fnum(i['null_p95'])}] | "
                 f"{fnum(i['z'])} | {fnum(i['p_emp'],3)} | {fnum(h['null_mean'])} [{fnum(h['null_p05'])}, {fnum(h['null_p95'])}] | "
                 f"{fnum(h['z'])} | {fnum(h['p_emp'],3)} |")
    L.append("")
    L.append("## 방향 베타 분해 (단일종목, mid gross, bps)")
    L.append("- `시장 동일구간` = 방향 × 동일 [진입,청산] 구간의 동일가중 시장지수 수익, "
             "`정적 드리프트` = 표본 전체 시장 드리프트 × 보유시간(항상 같은 방향으로 시장 보유), "
             "`동방향 랜덤시각` = 같은 종목·방향·보유의 무작위 시각 평균(iid 귀무 gross).")
    L.append("| 부분집합 | 거래 | 숏 비중 | mid gross | 시장 동일구간 | 정적 드리프트 | 동방향 랜덤시각 | OLS β | R² | β성분 | 시장대비 알파 | 랜덤대비 타이밍 | 베타 비중 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lab, b in s["beta"].items():
        if "mid_gross_bps" not in b:
            continue
        L.append(f"| {lab} | {b['trades']:,} | {b['short_share']:.0%} | {fnum(b['mid_gross_bps'])} | "
                 f"{fnum(b['mkt_same_window_bps'])} | {fnum(b['static_mkt_drift_bps'])} | "
                 f"{fnum(b['same_side_random_time_bps'])} | {fnum(b['ols_beta'])} | {fnum(b['ols_r2'],3)} | "
                 f"{fnum(b['beta_component_bps'])} | {fnum(b['alpha_vs_market_bps'])} | "
                 f"{fnum(b['timing_vs_random_bps'])} | {fnum(b['beta_share_of_gross'])} |")
    L.append("")
    d = s["dsr"]
    L.append(f"## Deflated Sharpe Ratio (상위 {len(d['top'])}, 거래당 SR, 원장 net_bps)")
    L.append(f"- 시행 수 N = strategies 행 {d['n_trials']:,} (대안: + 진화 {d['evolution_runs']}회 채점 누계 = {d['n_trials_alt_incl_scored']:,}), "
             f"SR 횡단면 분산 {fnum(d['sr_var_cross_section'],4)} → 기대 최대 SR₀ {fnum(d['sr0_expected_max'],3)} "
             f"(대안 {fnum(d['sr0_expected_max_alt'],3)})")
    L.append("- `DSR(잡음V)`: 시행 SR 분산을 그 전략 표본 크기의 순수 표집잡음 1/(n−1)로 둔 관대한 변형(소표본 전략들이 횡단면 분산을 부풀리는 효과 제거).")
    L.append("| 전략 | 계열 | 상태 | n | 평균 net | SR | 왜도 | 첨도 | PSR(0) | DSR | DSR(대안N) | DSR(잡음V) | p_iid(g) |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in d["top"]:
        L.append(f"| {r['strategy']} | {r['family']} | {r['status']} | {r['n']} | {fnum(r['mean_net'])} | "
                 f"{fnum(r['sr'],3)} | {fnum(r['skew'])} | {fnum(r['kurt'])} | {fnum(r['psr_vs_0'],3)} | "
                 f"**{fnum(r['dsr'],3)}** | {fnum(r['dsr_alt_trials'],3)} | {fnum(r['dsr_noise_var'],3)} | "
                 f"{('%.2e' % r['p_iid_gauss']) if r.get('p_iid_gauss') is not None and np.isfinite(r['p_iid_gauss']) else 'n/a'} |")
    L.append("")
    L.append("## 주의")
    L.append("- 같은 전략의 거래는 시간상 겹치고(MAX_OPEN 2, 클론 동시 진입) 독립이 아니다. iid 귀무와 PSR/DSR의 T는 이를 무시하므로 낙관적이다; shift 귀무가 보수적 대조군이다.")
    L.append("- 귀무 거래는 실제 거래의 보유시간을 고정 사용한다(TP/SL/트레일 경로 의존 청산은 재현하지 않음).")
    L.append("- 표본 구간이 짧아(수십 시간) 시장 국면 하나에 대한 결과다. 숏 우위는 하락장 베타일 수 있다.")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
