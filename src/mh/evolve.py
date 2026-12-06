"""Mid-horizon evolution cycle (paper only).

  islands x (random | mutation | crossover | migration)  ->  dedup
  -> LightGBM surrogate pre-screen (keeps the most promising + exploration)
  -> stage-1 cheap fitness (recent 3 folds)  -> stage-2 full walk-forward (6 folds)
  -> novelty filter (return-stream correlation vs better elites)
  -> elites per island  -> promotion gate (DSR, time-shift null, locked holdout,
     BTC correlation)  -> forward paper tracking (mh.paper)

  python -m mh.evolve                 # one cycle (timer)
  python -m mh.evolve --budget 200 --time 300 --dry-run
"""
import argparse
import json
import logging
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import db as D  # noqa: E402
from mh import genome as G  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as PN  # noqa: E402
from mh import validate as V  # noqa: E402

log = logging.getLogger("mh.evolve")
STATUS = os.path.join(C.STATE_DIR, "mh_status.json")
# Gate-entry copy cut (2026-11-19 Opus agreement, prereg appendix).  Deliberately a local
# constant: ``mhconfig.py`` is inside the TERMS_V2 9-file hash set and must not change.
# A candidate whose selection-region return stream is a copy (|rho| > cut) of a book this lane
# has already gated is recorded as ``skipped_dup`` and its **holdout is never read**.
DEDUP_MAX_CORR = 0.85

_P = None          # full panel (forked, copy-on-write)
_P1 = None         # recent slice for stage 1
_FL = None         # full folds
_FL1 = None        # stage-1 folds (relative to _P1)
_SEL = None
_SEL1 = None
_CACHE_LIMIT = C.CACHE_BYTES   # per worker; the unit's MemoryHigh throttles before OOM


def _subset_cols(p):
    keep = (p.liq_rank < C.UNIVERSE_TOP).any(0)
    keep[p.btc] = True
    if bool(keep.all()):                     # panel.build already dropped unused columns
        return p
    idx = np.nonzero(keep)[0]
    arr = {k: np.ascontiguousarray(v[:, idx]) for k, v in p.a.items()}

    def _col(name):
        v = getattr(p, name, None)
        if v is None:
            return None
        v = np.asarray(v).reshape(-1)
        return v[idx] if v.shape[0] == p.N else None
    kw = {"spot_first_ms": _col("spot_first_ms")}
    # PANEL_VERSION 2 fields (F3 delisting / survivorship): a column subset must keep them, or the
    # backtest silently falls back to "judged from data" for every name
    for name in ("last_src_ms", "delisted", "gone_ms"):
        kw[name] = _col(name)
    if getattr(p, "version", None) is not None:
        kw["version"] = int(p.version)
    if getattr(p, "info", None) is not None:
        kw["info"] = dict(p.info, subset_cols=int(len(idx)))
    try:
        return PN.Panel(p.ts, [p.symbols[i] for i in idx], arr,
                        np.ascontiguousarray(p.liq_rank[:, idx]), np.ascontiguousarray(p.age_bars[:, idx]), **kw)
    except TypeError:                          # an older Panel without the new fields
        return PN.Panel(p.ts, [p.symbols[i] for i in idx], arr,
                        np.ascontiguousarray(p.liq_rank[:, idx]), np.ascontiguousarray(p.age_bars[:, idx]),
                        spot_first_ms=kw["spot_first_ms"])


def _daily_series(lo, hi, x, ts):
    """Per-UTC-day sums of an elite's net stream (lanes below 4 h; keeps the archive small).

    The returned index is the **absolute UTC day number** (``ts // 86.4e6``), not a panel row:
    a windowed 15 m / 5 m panel starts on a different row next month, so panel-relative
    indices would silently compare shifted streams (and let clones through).
    """
    x = np.asarray(x, np.float32)
    days = (np.asarray(ts[lo:hi], np.int64) // 86_400_000)
    if len(days) < 50:
        return lo, hi, x, "row"            # short stream stays on panel rows (marked, G10)
    uniq = np.unique(days)
    inv = np.searchsorted(uniq, days)
    out = np.zeros(len(uniq), np.float64)
    np.add.at(out, inv, x.astype(np.float64))
    return int(uniq[0]), int(uniq[-1]) + 1, out.astype(np.float32)


def _row_offset(p=None):
    """Absolute bar number of panel row 0 (G10), or None without a panel (tests)."""
    p = _P if p is None else p
    if p is None or not len(p.ts):
        return None
    return int(int(p.ts[0]) // C.BAR_MS)


def _is_day_stream(s):
    return bool(C.SERIES_DAILY) and not (len(s) > 3 and s[3] == "row")


def _abs_stream(s, p=None):
    """(lo, hi, x[, 'row']) from ``work`` -> (abs_lo, abs_hi, x) on the lane's absolute grid:
    UTC day numbers for daily-stream lanes, ``ts // BAR_MS`` bar numbers otherwise (G10).
    Comparisons (novelty, gate-entry copy check, dup_of) use only these coordinates."""
    p = _P if p is None else p
    lo, x = int(s[0]), s[2]
    if _is_day_stream(s) or p is None:
        a = lo
    else:
        a = int(int(p.ts[lo]) // C.BAR_MS)
    return a, a + len(x), x


def _anchor(s, p=None):
    """``put_series`` anchor (t0_ms, step_ms) of a ``work`` stream."""
    p = _P if p is None else p
    if _is_day_stream(s):
        return {"t0_ms": int(s[0]) * 86_400_000, "step_ms": 86_400_000}
    if p is None:
        return {}
    return {"t0_ms": int(p.ts[int(s[0])]), "step_ms": int(C.BAR_MS)}


def _series_abs(con, keys):
    return D.get_series_abs(con, keys, row_offset=_row_offset(), daily=C.SERIES_DAILY)


def resolve_lane_start(con, p):
    """D12 follow-up: the v3ind lane's GP-selection start for the active epoch — read the stored
    instant, or resolve it on this panel and store it (first writer wins, then frozen)."""
    if not getattr(C, "LANE_TAG", ""):
        return None
    ep = V.current_epoch()
    st = D.lane_selection_start(con, ep["epoch_id"], C.LANE_TAG)
    if st is None:
        plan = V.lane_selection_plan(p)
        st = D.set_lane_selection_start(con, ep["epoch_id"], C.LANE_TAG, plan["start_ms"], plan["frac"],
                                        plan["first_ms"], plan["sel_end_ms"])
        log.info("lane %s: GP selection start resolved and stored at %s", C.LANE_TAG,
                 time.strftime("%Y-%m-%d %H:%M", time.gmtime(st / 1000)))
    V.set_lane_selection_start(st)
    return st


def prepare(max_age_h=6, con=None):
    global _P, _P1, _FL, _FL1, _SEL, _SEL1
    p = PN.get(max_age_h=max_age_h, verbose=True)
    if con is not None:
        resolve_lane_start(con, p)
    _P = _subset_cols(p)
    s0, sel, _ = V.regions(_P)
    _FL = V.folds(s0, sel)
    _SEL = sel
    t1 = max(0, _FL[-3][0] - V.WARM - 200)
    _P1 = _P.slice(t1, _P.T)
    _FL1 = [(a - t1, b - t1) for a, b in _FL[-3:]]
    _SEL1 = sel - t1
    return _P


def _trim_cache(p):
    tot = sum(getattr(v, "nbytes", 0) for v in p._cache.values())
    if tot > _CACHE_LIMIT:
        p._cache.clear()


def _nodes(g):
    """Complexity for the fitness penalty, on the genome's normal form (WP-E review): twins with
    the same ``G.key`` get the same penalty and therefore the same fitness."""
    cn = getattr(G, "canonical_nodes", None)
    if cn is not None:
        return cn(g)
    return G.nodes(g["expr"]) if g["kind"] in ("gp", "carry") else len(g.get("ml", {}).get("feats", [])) // 2


def work(job):
    """job = (key, genome, fidelity[, deadline]) -> (key, result | None, series | None, error)

    A job whose deadline has passed returns immediately as ``expired``: a fork-pool worker
    cannot be cancelled, so without this check a time cut leaves queue-blocking work running
    (defect 4)."""
    key, g, fid = job[0], job[1], job[2]
    dl = job[-1] if len(job) > 3 else None
    if dl is not None and time.time() > dl:
        return key, None, None, "expired"
    try:
        if fid == 1:
            res, s, _, _ = V.evaluate(g, _P1, _FL1, _SEL1, nodes_=_nodes(g))
            _trim_cache(_P1)
            return key, res, None, None
        res, s, _, (lo, hi) = V.evaluate(g, _P, _FL, _SEL, nodes_=_nodes(g))
        _trim_cache(_P)
        x = s["net"][lo:hi].astype(np.float32)
        if C.SERIES_DAILY:
            return key, res, _daily_series(lo, hi, x, _P.ts), None
        return key, res, (lo, hi, x), None
    except Exception as e:  # noqa: BLE001
        return key, None, None, f"{type(e).__name__}: {e}"[:300]


def _marker_path(ticket, key):
    return os.path.join(ticket["marker_dir"], "%s_%s.touch" % (int(ticket["epoch"]["epoch_id"]), key))


def _write_marker(ticket, key, read):
    """Durable touch marker, written by the worker **before** the first holdout row is used
    (review MAJOR 1): a job killed after this point is known to have read the holdout."""
    path = _marker_path(ticket, key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"key": key, "epoch_id": int(ticket["epoch"]["epoch_id"]),
                   "reads_before": read.get("reads_before"), "ts": int(time.time())}, f)
    os.replace(tmp, path)


def _worker_claim(ticket, key):
    """The read is claimed by the worker at the moment it is about to touch the holdout
    (atomic in the shared store, mirrored in the lane DB): a job cut before that never holds one."""
    granted, before = D.claim_reads_path(ticket["db_file"], ticket["epoch"], 1, key=key,
                                         lane=ticket.get("lane") or C.LANE)      # WP-J J4 allocation
    return {"granted": granted == 1, "reads_before": before}


def gate_work(job):
    """job = (key, genome, n_trials, var_sr, n_eff, ticket, deadline).

    ``ticket`` from :func:`claim_gate_reads`: a deferred ticket makes the worker claim the read
    itself at touch time and write the touch marker; a pre-granted dict (tests, tools) is passed
    through as ``read``.  A job that may not start any more (``start_by``) returns ``expired``."""
    key, g, n_trials, var_sr = job[0], job[1], job[2], job[3]
    n_eff = job[4] if len(job) > 4 else None
    ticket = job[5] if len(job) > 6 else None
    dl = job[-1] if len(job) > 5 else None
    start_by = (ticket or {}).get("start_by") if isinstance(ticket, dict) else None
    if (dl is not None and time.time() > dl) or (start_by is not None and time.time() > start_by):
        return key, None, "expired"
    try:
        if isinstance(ticket, dict) and ticket.get("deferred"):
            r = V.gate(g, _P, n_trials, var_sr, nodes_=_nodes(g), n_eff=n_eff,
                       claim=lambda: _worker_claim(ticket, key),
                       on_touch=lambda rd: _write_marker(ticket, key, rd))
        else:
            r = V.gate(g, _P, n_trials, var_sr, nodes_=_nodes(g), n_eff=n_eff, read=ticket)
        _trim_cache(_P)
        return key, r, None
    except Exception as e:  # noqa: BLE001
        return key, None, f"{type(e).__name__}: {e}"[:300]


# ------------------------------------------------------------------ generation
def tournament(rng, pool, k=3):
    cand = rng.sample(pool, min(k, len(pool)))
    return max(cand, key=lambda r: r["fitness"] if r["fitness"] is not None else -9)


def operator_shares(con, gen, window=6):
    """Adaptive operator selection: share of random / mutate / crossover is moved
    toward each operator's recent elite yield (Laplace-smoothed, floor 5 %)."""
    base = {"rand": C.SHARE_RANDOM, "mut": C.SHARE_MUTATE, "cx": C.SHARE_CROSS + C.SHARE_ML}
    rows = con.execute("SELECT CASE WHEN op='mig' THEN 'cx' ELSE op END o, COUNT(*), "
                       "SUM(status IN ('elite','promoted')) FROM genomes WHERE gen>=? AND op IN "
                       "('rand','mut','cx','mig') GROUP BY o", (gen - window,)).fetchall()
    if sum(r[1] for r in rows) < 200:
        return base, None
    y = {o: (e + 1) / (n + 20) for o, n, e in rows if n >= 100}
    if len(y) < len(base):           # an operator without enough samples keeps its base share
        return base, y
    tot = sum(y.values()) or 1
    sh = {o: max(0.05, 0.5 * base[o] + 0.5 * y[o] / tot) for o in base}
    z = sum(sh.values())
    return {o: v / z for o, v in sh.items()}, y


def is_known(g, k, known, seen=()):
    """True when ``g`` (key ``k``) was already evaluated.  Keys are a functional normal form
    since 2026-11-21 (F7, ``G.key``); the archive was written with the raw-genome key
    (``G.legacy_key``), so an old row must also block its normal-form twin."""
    if k in known or k in seen:
        return True
    # raw-genome key (archive before 11-21) and, WP-J J5, the 11-21 normal-form key (rows archived
    # between 11-21 and the WP-J sign-algebra rules) must both block their twins
    for name in ("legacy_key", "key_v1"):
        fn = getattr(G, name, None)
        if fn is None:
            continue
        try:
            k0 = fn(g)
        except Exception:  # noqa: BLE001
            continue
        if k0 != k and (k0 in known or k0 in seen):
            return True
    return False


def generate(rng, con, n_total, gen):
    shares, _ = operator_shares(con, gen)
    known = D.known_keys(con)
    elites = D.elites(con, lane=C.LANE)          # parents only from this lane's grid
    by_isl = {i: [e for e in elites if e["island"] == i] for i in C.ISLANDS}
    out, seen = [], set()

    def add(g, island, pa=None, pb=None, op="rand"):
        k = G.key(g)
        if is_known(g, k, known, seen):
            return
        seen.add(k)
        out.append({"key": k, "genome": g, "island": island, "parent_a": pa, "parent_b": pb,
                    "op": g.pop("op", op) if isinstance(g, dict) else op})

    # seeds on an empty pool
    if not elites:
        for isl, g in G.seeds():
            add(g, isl, op="seed")
    per = max(1, n_total // len(C.ISLANDS))
    for isl in C.ISLANDS:
        pool = by_isl[isl]
        tries = 0
        target = len(out) + per
        while len(out) < target and tries < per * 6:
            tries += 1
            r = rng.random()
            if len(pool) < 2 or r < shares["rand"]:
                add(G.rand_genome(rng, isl), isl, op="rand")
                continue
            if r < shares["rand"] + shares["mut"]:
                pa = tournament(rng, pool)
                add(G.mutate(json.loads(pa["genome"]), rng, isl), isl, pa["key"], None, "mut")
                continue
            pa = tournament(rng, pool)
            # migration: every MIGRATE_EVERY gens 30 % of partners come from another island
            other = [e for e in elites if e["island"] != isl]
            mig = other and gen % C.MIGRATE_EVERY == 0 and rng.random() < 0.3
            pb = tournament(rng, other if mig else pool)
            if pb["key"] == pa["key"]:
                continue
            ch = G.crossover(json.loads(pa["genome"]), json.loads(pb["genome"]), rng, isl)
            add(ch, isl, pa["key"], pb["key"], "mig" if mig else "cx")
    return out


# ------------------------------------------------------------------ surrogate
def _stratified(cands, budget, score, rng, eps):
    """Per-island quota so every island keeps evolving; within an island keep the
    best by ``score`` (or random when score is None) plus eps exploration."""
    by = {}
    for c in cands:
        by.setdefault(c["island"], []).append(c)
    quota = max(1, budget // max(1, len(by)))
    keep = []
    for isl, lst in by.items():
        if score is None:
            rng.shuffle(lst)
            keep += lst[:quota]
            continue
        lst.sort(key=lambda c: -score(c))
        n_top = int(quota * (1 - eps))
        keep += lst[:n_top]
        rest = lst[n_top:]
        keep += rng.sample(rest, min(len(rest), quota - n_top))
    return keep


def split_indices(gens, groups, frac=0.2):
    """G8 honest validation splits for the surrogate (index arrays, test = ``frac`` of rows).

    * ``time``: train on older generations, test on the newest ~``frac`` (time-forward: what the
      screen faces when it ranks a new generation);
    * ``lineage``: whole lineages (``parent_a`` or the key itself) go to one side, by a stable
      hash, so siblings of a test genome are never in the training set.
    Either is None when it cannot be formed (single generation / single lineage)."""
    import zlib as _z
    gens = np.asarray(gens, np.int64)
    n = len(gens)
    out = {"time": None, "lineage": None}
    if n >= 20:
        cut_gen = np.quantile(gens, 1.0 - frac)
        te = np.nonzero(gens >= cut_gen)[0]
        tr = np.nonzero(gens < cut_gen)[0]
        if len(te) >= 10 and len(tr) >= 10:
            out["time"] = (tr, te)
        h = np.array([_z.crc32(str(gk).encode()) % 1000 for gk in groups])
        te = np.nonzero(h < int(1000 * frac))[0]
        tr = np.nonzero(h >= int(1000 * frac))[0]
        if len(te) >= 10 and len(tr) >= 10:
            out["lineage"] = (tr, te)
    return out


def surrogate_filter(con, cands, budget, rng, gen=None, diag=None):
    """Train a LightGBM regressor genome-vector -> fitness on the archive and keep,
    per island, the predicted-best (1-eps) share plus eps random exploration.

    Defect 5 (surrogate leakage): labels come from full-fidelity evaluations only (a cheap
    stage-1 fitness is scored on a different fold set), and the newest
    ``SURROGATE_LAG_GENS`` generations are held out, so highly correlated siblings of the
    current generation cannot leak their own fitness into the screen.  ``eps`` scales with
    the out-of-sample rank correlation instead of a fixed 0.1/0.2 step.

    G8 (2026-11-21): the returned ``rho`` (and ``runs.surrogate_rho``, ``eps``) is still the
    legacy random-split value; ``diag`` (a dict, optional) receives the honest time-forward and
    lineage-split rank correlations ``rho_time`` / ``rho_lineage`` (recorded only)."""
    if gen is None:
        gen = (con.execute("SELECT COALESCE(MAX(gen),0) FROM genomes").fetchone()[0] or 0) + 1
    # carry fitness measured before the spot-hedgeable accounting (gen < CARRY_ACCOUNTING_GEN)
    # is an illusion label: never train the surrogate on it.
    rows = con.execute("SELECT genome, fitness, gen, key, parent_a FROM genomes WHERE fitness IS NOT NULL "
                       "AND fidelity=2 "
                       "AND lane=? AND gen<=? AND (kind IS NULL OR kind<>'carry' OR gen>=?) "
                       "ORDER BY id DESC LIMIT 60000",
                       (C.LANE, gen - C.SURROGATE_LAG_GENS, C.CARRY_ACCOUNTING_GEN)).fetchall()
    if len(rows) < 300 or len(cands) <= budget:
        for c in cands:
            c["pred"] = None
        return _stratified(cands, budget, None, rng, 0), None
    import lightgbm as lgb
    X = np.stack([G.surrogate_vector(json.loads(r[0])) for r in rows])
    y = np.clip(np.array([r[1] for r in rows], np.float32), -5, 5)
    idx = np.arange(len(y))
    np.random.default_rng(0).shuffle(idx)
    cut = int(len(idx) * 0.8)

    def _model():
        return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4)
    m = _model()
    m.fit(X[idx[:cut]], y[idx[:cut]])
    pv = m.predict(X[idx[cut:]])
    from scipy.stats import spearmanr
    rho = float(spearmanr(pv, y[idx[cut:]]).correlation) if len(pv) > 10 else None
    if diag is not None:
        diag["rho_random"] = rho
        sp = split_indices([r[2] or 0 for r in rows], [r[4] or r[3] for r in rows])
        for name, tt in sp.items():
            val = None
            if tt is not None:
                try:
                    mm = _model()
                    mm.fit(X[tt[0]], y[tt[0]])
                    val = float(spearmanr(mm.predict(X[tt[1]]), y[tt[1]]).correlation)
                except Exception as e:  # noqa: BLE001
                    diag["err_" + name] = f"{type(e).__name__}: {e}"[:200]
            diag["rho_" + name] = val
            diag["n_test_" + name] = None if tt is None else int(len(tt[1]))
    m.fit(X, y)
    Xc = np.stack([G.surrogate_vector(c["genome"]) for c in cands])
    pr = m.predict(Xc)
    for c, v in zip(cands, pr):
        c["pred"] = float(v)
    eps = float(np.clip(0.5 - 0.4 * (rho if rho is not None else 0.0), 0.1, 0.5))
    return _stratified(cands, budget, lambda c: c["pred"], rng, eps), rho


# ------------------------------------------------------------------ cycle
def _pmap(pool, fn, jobs, deadline):
    """Collect until ``deadline``.  Every job carries the deadline so queued work returns
    ``expired`` instead of running on after the cut.  Returns (results, n_cut)."""
    out = []
    jobs = [tuple(j) + (deadline,) for j in jobs]
    it = pool.imap_unordered(fn, jobs, chunksize=1)
    while True:
        if time.time() > deadline:
            log.warning("time budget reached: %d/%d done", len(out), len(jobs))
            break
        try:
            out.append(it.next(timeout=max(1.0, deadline - time.time())))
        except StopIteration:
            break
        except mp.TimeoutError:
            break
    return out, len(jobs) - len(out)


def _overlap_corr(a_lo, a, b_lo, b, min_overlap):
    """|corr| of two net streams on their common absolute-bar window; None if too short."""
    lo = max(a_lo, b_lo)
    hi = min(a_lo + len(a), b_lo + len(b))
    if hi - lo < min_overlap:
        return None
    u = np.asarray(a[lo - a_lo:hi - a_lo], float)
    v = np.asarray(b[lo - b_lo:hi - b_lo], float)
    m = np.isfinite(u) & np.isfinite(v)          # NaN streams used to pass the duplicate test
    if m.sum() < min(min_overlap, 30):
        return None
    u, v = u[m], v[m]
    if np.std(u) <= 0 or np.std(v) <= 0:
        return 0.0
    return abs(float(np.corrcoef(u, v)[0, 1]))


def _novel_select(pool_rows, res2, series):
    """-> (chosen key set, stats).  Rows must arrive promoted-first, then by fitness."""
    chosen, st = [], {"cmp": 0, "skip": 0}
    for r in pool_rows:
        if len(chosen) >= C.ELITES_PER_ISLAND:
            break
        k = r["key"]
        if k in res2:
            lo_x, _, sx = res2[k][1]
        elif k in series:
            lo_x, _, sx = series[k]
        else:
            lo_x, sx = None, None
            if r.get("status") in ("elite", "promoted"):
                # an existing elite with no cached stream cannot be compared at all: count it
                # as a skipped pair so the freeze rule sees the blind spot, but keep its slot
                # (dropping it would shrink the elite set without evidence)
                st["skip"] += 1
                st["cmp"] += 1
                chosen.append((k, None, None))
                continue
        dup = False
        if sx is not None:
            for _ck, c_lo, cs in chosen:
                if cs is None:
                    continue
                st["cmp"] += 1
                m = max(C.NOVELTY_MIN_OVERLAP, min(len(sx), len(cs)) // 2)
                c = _overlap_corr(lo_x, sx, c_lo, cs, m)
                if c is None:
                    st["skip"] += 1
                    continue
                if c > C.NOVELTY_MAX_CORR:
                    dup = True
                    break
        if not dup:
            chosen.append((k, lo_x, sx))
    return {k for k, _, _ in chosen}, st


def _interleave(cands):
    """Round-robin the submission order by island.  ``generate`` emits island by island, so a
    time cut used to fall entirely on the last island (``flow``) and its jobs kept the pool
    busy for the next stage (P1)."""
    buckets = {}
    for c in cands:
        buckets.setdefault(c["island"], []).append(c)
    order = [i for i in C.ISLANDS if i in buckets] + [i for i in buckets if i not in C.ISLANDS]
    out = []
    while any(buckets[i] for i in order):
        for i in order:
            if buckets[i]:
                out.append(buckets[i].pop(0))
    return out


def _dup_against(key, streams, max_corr=DEDUP_MAX_CORR, skip=None):
    """Key of a book in ``streams`` whose selection-region stream is a near-copy of ``key``.

    Selection window only: this is the pre-gate copy check, so the holdout is never touched.
    ``None`` means "no copy found **or** not comparable" — a candidate whose stream is missing
    is counted separately and kept, never silently treated as a duplicate.
    """
    if key not in streams:
        return None
    klo, _khi, kx = streams[key]
    for k2, (lo2, hi2, y) in streams.items():
        if k2 == key:
            continue
        m = max(C.NOVELTY_MIN_OVERLAP, min(len(kx), len(y)) // 2)
        c = _overlap_corr(klo, kx, lo2, y, m)
        if c is None:
            if skip is not None:
                skip[0] += 1
            continue
        if c > max_corr:
            return k2
    return None


def gate_todo(con, limit=None, dedup_stat=None):
    """Promotion-gate queue of this lane with a fair per-kind quota and a copy check.

    ``ORDER BY fitness DESC LIMIT 12`` let ``carry`` (structurally higher fitness) take every
    seat, so 67 gp elites were never examined (P1).  Seats are split evenly between the kinds
    present and empty seats carry over to the others — the DSR / holdout / cost thresholds
    themselves are untouched.  The cap is 3 per cycle (144/day at 30 min) because the null
    p-value is not corrected for the number of gate attempts.

    Copy check (2026-11-19, prereg appendix): before a seat is spent, the candidate's
    selection-region return stream is compared with every stream this lane has **already
    gated** (plus the candidates accepted earlier in the same call).  ``|rho| > DEDUP_MAX_CORR``
    is recorded as ``skipped_dup`` with ``gated_ts`` set (so it is never retried) and the seat
    carries over; the locked holdout is never read for a copy.  N is counted from
    evaluations, so dropping attempts cannot loosen the hurdle."""
    limit = int(limit or C.GATE_LIMIT)
    rows = [dict(r) for r in con.execute(
        "SELECT key, genome, kind, fitness FROM genomes WHERE status='elite' AND gated_ts IS NULL "
        "AND pos_folds>=? AND lane=? ORDER BY fitness DESC", (C.MIN_POS_FOLDS, C.LANE))]
    # G11: a key whose gate attempt raised GATE_MAX_ERRORS times is parked (never stamped,
    # visible in gate_attempts) so it cannot hold a seat of its kind every cycle
    parked = D.parked_keys(con, C.LANE)
    if dedup_stat is not None:
        dedup_stat["parked"] = sum(1 for r in rows if r["key"] in parked)
    rows = [r for r in rows if r["key"] not in parked]
    by = {}
    for r in rows:
        by.setdefault(r["kind"] or "gp", []).append(r)
    kinds = [k for k in C.GATE_KINDS if k in by] + [k for k in by if k not in C.GATE_KINDS]
    if not kinds:
        return []
    st = dedup_stat if dedup_stat is not None else {}
    for k_ in ("cmp", "dup", "uncomparable", "ref_no_stream"):
        st.setdefault(k_, 0)
    # Reference set = books whose **gate statistics exist** (``dsr`` not NULL ⇔ the holdout was
    # read), not every row carrying gated_ts: a `skipped_dup` copy has no dsr, and the 11-20 V2
    # seed stamps gated_ts on 709 ungated elites that V2 never tested — using those would chain
    # copies (C~B~A with rho(C,A) < cut) and demote children of books nobody tested.
    gated = {r[0] for r in con.execute(
        "SELECT key FROM genomes WHERE lane=? AND gated_ts IS NOT NULL AND dsr IS NOT NULL", (C.LANE,))}
    ref = _series_abs(con, gated)                      # selection-region streams of gated books
    st["ref_no_stream"] = len(gated - set(ref))
    cand = _series_abs(con, [r["key"] for r in rows])  # absolute grid (G10)

    def _copy(r):
        """True when ``r`` is a copy of an already-gated book (recorded, never re-queued)."""
        key = r["key"]
        if key not in cand:
            st["uncomparable"] += 1
            return False
        probe = dict(ref)                             # gated books (+ copies accepted earlier)
        probe[key] = cand[key]                        # the candidate's own stream is what
        d = _dup_against(key, probe)                  # makes the comparison possible at all
        st["cmp"] += 1
        if d is None:
            return False
        st["dup"] += 1
        D.update(con, key, gated_ts=D.now())
        D.log_gate(con, key=key, ts=D.now(), stage="cycle", verdict="skipped_dup",
                   v1_pass=None, v2_pass=None, n_trials_v1=None, n_trials_v2=None, var_sr=None,
                   dsr_v1=None, dsr_v2=None, null_p=None, ho_sr=None, ho_ret=None, ho_mdd=None,
                   pos_folds=None, btc_corr=None, dup_of=d, prev_status="elite", new_status="elite",
                   **_gate_log_epoch(holdout_read=0),
                   detail=D.dumps({"lane": C.LANE, "rule": "dedup_gate_entry",
                                   "cut": DEDUP_MAX_CORR, "terms": C.TERMS_TAG,
                                   "panel_version": _panel_version()}))
        con.commit()
        return True

    quota = max(1, limit // len(kinds))
    pick, taken = [], {k: 0 for k in kinds}
    while len(pick) < limit:
        prog = False
        for k in kinds:
            if len(pick) >= limit:
                break
            while taken[k] < quota and by[k]:
                r = by[k].pop(0)
                prog = True                         # a copy is an examined seat, not a spent one
                if _copy(r):
                    continue
                pick.append(r)
                taken[k] += 1
                if r["key"] in cand:
                    ref[r["key"]] = cand[r["key"]]  # gated next: a copy of it in the same batch
                break                               # must be caught
        if len(pick) >= limit:
            break
        if not prog:                                   # empty seats carry over
            rest = [k for k in kinds if by[k]]
            if not rest:
                break
            r = by[rest[0]].pop(0)
            if _copy(r):
                continue
            pick.append(r)
            if r["key"] in cand:
                ref[r["key"]] = cand[r["key"]]
    return pick


def _v3_lane(n_union=None):
    """V3 ``N_eff`` of this lane from the frozen snapshot, or ``None`` (keep V2).

    The flag is ``MH_GATE_V3``; the numbers come only from ``MH_V3_SNAPSHOT`` whose sha256 must
    equal ``MH_V3_SNAPSHOT_SHA256`` (never a live recomputation, never a per-lane N).  Any
    failure returns None so the gate stays on the stricter V2 statistic (fail closed).
    """
    from mh import gate_v3 as G3
    if not G3.enabled():
        return None
    if not V.v3_epoch_ok(V.current_epoch()):
        # an epoch holdout shorter than HO_DAYS (121) fails closed -> V2 (WP-J J3: ho_t itself is
        # scaled by the epoch's actual holdout length, validate.holdout_days)
        return {"status": "fail_closed", "gate": "v3",
                "reason": "epoch holdout shorter than the V3 HO_DAYS"}
    try:
        doc, sha = G3.load_snapshot()
        info = G3.lane_n_eff(doc, C.LANE, sha)
        # D3a: N from the shared union, now — the snapshot's K/S_used ratio applied to the live
        # union N, never below the snapshot's own N_eff
        if n_union:
            info["n_eff_snapshot"] = info["n_eff"]
            info["n_union"] = int(n_union)
            info["n_eff"] = G3.n_eff_at(info, n_union)
        log.info("gate V3: lane %s N_eff=%.1f S=%d S_used=%d K=%d snapshot %s",
                 C.LANE, info["n_eff"], info["S"], info["S_used"], info["K"], sha[:12])
        return {"status": "ok", **info}
    except Exception as e:  # noqa: BLE001
        log.error("gate V3 unavailable for lane %s (V2 kept): %s", C.LANE, e)
        return {"status": "fail_closed", "gate": "v3", "reason": f"{type(e).__name__}: {e}"[:300]}


def _panel_version():
    """PANEL_VERSION of the code and of the panel in use (WP-E: bump = panel contents changed)."""
    return {"code": int(getattr(PN, "PANEL_VERSION", 1)),
            "panel": int(getattr(_P, "version", getattr(PN, "PANEL_VERSION", 1))) if _P is not None else None}


def _gate_log_epoch(holdout_read=None):
    """gate_log stamp of the effective holdout epoch (A3/A4: every gate_log row names it)."""
    ep = V.current_epoch()
    return {"holdout_start_ms": int(ep["ho_start_ms"]), "epoch_id": int(ep["epoch_id"]),
            "holdout_read": None if holdout_read is None else int(bool(holdout_read))}


def _record_screen_trials(con, path=None):
    """H7 (WP-G): the v3ind lane screens indicator candidates on the GP selection folds and writes
    the number of screening tests to ``<STATE_DIR>/registered.json`` (``screen_trials``).  They are
    trials on the same data, so they go into this DB's N once per distinct selection result
    (``db.screen_trials_add`` is idempotent on the registry fingerprint)."""
    import hashlib
    path = path or os.path.join(C.STATE_DIR, "registered.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            reg = json.load(f)
        n = int(reg.get("screen_trials") or 0)
        if n <= 0:
            return {"n": 0}
        fp = hashlib.sha256(json.dumps({"names": sorted(reg.get("names") or []), "n": n,
                                        "symbols": reg.get("symbols_sha1")}, sort_keys=True).encode()).hexdigest()[:24]
        added = D.screen_trials_add(con, C.LANE, fp, n, src=os.path.basename(path))
        return {"n": n, "fp": fp, "added_now": bool(added)}
    except Exception as e:  # noqa: BLE001  - a broken registry must not stop the cycle
        log.error("screen_trials not recorded: %s", e)
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def install_fill_state(p):
    """WP-E D11: build the fill-model cost floor ONCE in the parent and install it with
    ``B.set_fill_state`` before the fork pools exist, so every worker scores (and gates) with the
    same floor.  Any failure installs the "unusable" state = rank cost only, never cheaper; a
    ``None`` state is never installed (it would make each worker rebuild its own)."""
    from mh import backtest as B
    build = getattr(B, "build_fill_state", None)
    setter = getattr(B, "set_fill_state", None)
    if build is None or setter is None:
        return {"usable": None, "note": "backtest has no fill floor API"}
    try:
        st = build(p)
        if not isinstance(st, dict):
            raise TypeError("fill state is %r" % type(st))
    except Exception as e:  # noqa: BLE001
        st = {"usable": False, "own": {}, "table": None, "edges": [], "error": f"{type(e).__name__}: {e}"[:200],
              "stamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    setter(st)
    return {k: st.get(k) for k in ("usable", "stamp", "notional", "error")}


def cycle_epoch(con):
    """Active holdout epoch of the shared store, installed in ``validate`` (forked workers inherit
    it).  Returns ``(epoch dict, block reason or None)``.  When the store cannot be used the
    legacy bounds stay in force for *selection* and the gate is blocked (fail closed): the union
    trial count and the read counter it needs are unavailable."""
    try:
        ep = D.active_epoch(con)
        D.mirror_epoch(con, ep)
        V.set_epoch(ep)
        return ep, None
    except D.SharedStoreError as e:
        V.set_epoch(None)
        return None, f"shared_store: {e}"[:300]


def _marker_dir():
    return os.path.join(C.STATE_DIR, "gate_touch")


def claim_gate_reads(con, todo, start_by=None):
    """Read tickets for the queued candidates (A4/G1, review MAJOR 1).

    Nothing is claimed here any more: every ticket is **deferred** — the worker claims its read
    atomically at the moment it touches the holdout (``_worker_claim``) and writes a durable touch
    marker first.  A job cut by the deadline, killed or raising before that point therefore never
    holds a read; one killed after it is reconciled by :func:`apply_gate_results` from the marker
    (``read_no_verdict``).  Returns ``(todo_run, tickets, n_refused)`` (``n_refused`` = candidates a
    spent budget leaves out; they are not dispatched)."""
    ep = V.current_epoch()
    if not todo:
        return [], {}, 0
    run = list(todo)
    n_refused = 0
    bud = ep.get("read_budget")
    if (not ep["legacy"]) and bud is not None:
        # WP-J J4: what is left for THIS lane (epoch total and the lane's EPOCH_READ_ALLOC share)
        left = D.reads_left(con, ep, C.LANE)
        # selection-only failures never use a read, so up to GATE_LIMIT candidates may still be
        # examined; but with no read left nothing is dispatched at all
        if left <= 0:
            run, n_refused = [], len(todo)
    tickets = {}
    for r in run:
        tickets[r["key"]] = {"granted": False, "deferred": True, "epoch": dict(ep), "epoch_id": ep["epoch_id"],
                             "db_file": D.db_file(con), "marker_dir": _marker_dir(), "start_by": start_by,
                             "read_budget": ep.get("read_budget"), "legacy": bool(ep["legacy"]),
                             "lane": C.LANE,
                             "rereview": bool(r.get("rereview")), "prev_status": r.get("prev_status", "elite")}
    return run, tickets, n_refused


def rereview_todo(con, limit):
    """D3e: demoted books may be re-reviewed **only under a newer epoch** than the one that
    demoted them, and at most once per epoch (a holdout-read gate_log row of this epoch for the
    key closes it).  Never under the legacy epoch.  Rows carry ``rereview`` / ``prev_status``."""
    ep = V.current_epoch()
    if ep["legacy"] or limit <= 0:
        return []
    parked = D.parked_keys(con, C.LANE)
    out = []
    for r in con.execute("SELECT key, genome, kind, fitness, status FROM genomes WHERE lane=? AND "
                         "status LIKE 'demoted%' AND genome IS NOT NULL ORDER BY fitness DESC", (C.LANE,)):
        r = dict(r)
        if r["key"] in parked or D.demotion_epoch(con, r["key"]) >= int(ep["epoch_id"]):
            continue
        done = con.execute("SELECT 1 FROM gate_log WHERE key=? AND epoch_id=? AND holdout_read=1 LIMIT 1",
                           (r["key"], int(ep["epoch_id"]))).fetchone()
        if done:
            continue
        r["rereview"] = True
        r["prev_status"] = r["status"]
        out.append(r)
        if len(out) >= limit:
            break
    return out


def _spearman(x, y):
    """Spearman rank correlation (average ranks for ties); None below 5 pairs or without spread."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return None

    def rk(a):
        o = np.argsort(a, kind="stable")
        r = np.empty(len(a), float)
        r[o] = np.arange(1, len(a) + 1)
        for v in np.unique(a):                       # average ranks of ties
            m = a == v
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    rx, ry = rk(x), rk(y)
    if rx.std() <= 0 or ry.std() <= 0:
        return None
    c = float(np.corrcoef(rx, ry)[0, 1])
    return c if np.isfinite(c) else None


def inner_validation(res2, islands):
    """WP-J J6 (audit G17, diagnostic only; no behaviour change): over this generation's stage-2
    evaluated genomes, the Spearman correlation between the selection fitness computed on folds
    1..k-1 (``fit_inner``, same formula as ``fitness``) and the SR on the last selection fold
    (``sr_last_fold``), per island and overall.  A value near or below 0 means that ranking by
    in-sample fitness does not carry over to the most recent fold, i.e. the search overfits.  The
    fitness used for selection is unchanged (it still uses all folds)."""
    def one(keys):
        xs = [res2[k].get("fit_inner") for k in keys]
        ys = [res2[k].get("sr_last_fold") for k in keys]
        pairs = [(a, b) for a, b in zip(xs, ys) if a is not None and b is not None]
        rho = _spearman([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
        return {"n": len(pairs), "rho": None if rho is None else round(rho, 4)}
    out = {"what": "spearman(fitness on folds 1..k-1, SR on fold k) over stage-2 genomes",
           "all": one(list(res2)), "by_island": {}}
    for isl in sorted(set(islands.values())):
        out["by_island"][isl] = one([k for k in res2 if islands.get(k) == isl])
    return out


def gate_mode(n_eff=None, v3info=None):
    """The gate statistic actually in force: ``v2`` or ``v3:<snapshot sha256 prefix>``."""
    if n_eff is not None and v3info and v3info.get("status") == "ok":
        return "v3:%s" % str(v3info.get("snapshot_sha256") or "")[:16]
    return "v2"


def calibration_key(p=None, n_eff=None, v3info=None, con=None):
    """The ONE calibration key (review MAJOR 2), used by the live gate and by
    ``analysis/gate_null_calibration.py``: epoch, lane, lane tag (v3ind shares "1h"), panel
    version, gate code hash, gate mode (V2 / V3 + snapshot sha), ``MH_TERMS`` and the DB identity."""
    p = _P if p is None else p
    pv = (int(getattr(p, "version", getattr(PN, "PANEL_VERSION", 1))) if p is not None
          else int(getattr(PN, "PANEL_VERSION", 1)))
    dbid = D.db_id(con) if con is not None else os.path.normcase(os.path.abspath(C.DB_PATH))
    return {"epoch_id": int(V.current_epoch()["epoch_id"]), "lane": C.LANE,
            "lane_tag": str(getattr(C, "LANE_TAG", "") or ""), "panel_version": pv,
            "gate_hash": V.gate_code_hash(), "gate_mode": gate_mode(n_eff, v3info),
            "terms": str(C.TERMS_TAG), "db_id": dbid}


def log_not_calibrated(con, todo, key, rec):
    """D3d: queued candidates of a cycle without a valid calibration are recorded as
    ``not_calibrated``: no read claimed, holdout not read, nothing stamped."""
    for r in todo:
        D.log_gate(con, key=r["key"], ts=D.now(), stage="cycle", verdict="not_calibrated",
                   v1_pass=None, v2_pass=0, n_trials_v1=None, n_trials_v2=None, var_sr=None,
                   dsr_v1=None, dsr_v2=None, null_p=None, ho_sr=None, ho_ret=None, ho_mdd=None,
                   pos_folds=None, btc_corr=None, dup_of=None, prev_status=r.get("prev_status", "elite"),
                   new_status=r.get("prev_status", "elite"), **_gate_log_epoch(holdout_read=0),
                   detail=D.dumps({"lane": C.LANE, "calibration_key": key,
                                   "best_record": rec and {k: rec.get(k) for k in ("id", "fp_ub95",
                                                                                   "n_null_books", "n_false_pass")},
                                   "max_ub": C.CALIBRATION_MAX_FP_UB, "panel_version": _panel_version()}))
    con.commit()


def apply_gate_results(con, rg, claims, n_trials, var_sr, n_eff=None, v3info=None, series_now=None,
                       n_trials_local=None):
    """Book the gate results of one cycle (pure DB bookkeeping, no fork: unit-testable).

    * a result with ``holdout_read`` False (var_sr missing, unbounded H2, immature/unclaimed
      epoch holdout) is logged as ``not_read``; ``gated_ts`` and ``dsr`` stay NULL so the book is
      re-queued and is never a dedup reference (G5); its read claim is refunded;
    * an exception is counted per key and the key is parked after ``GATE_MAX_ERRORS`` (G11);
      its claim stays counted (the holdout may have been read before the exception);
    * ``expired`` (time cut before the job started) is neither an error nor a read: refunded;
    * a read result is stamped exactly as before, plus ``epoch_id``/``holdout_read`` and the
      read accounting in ``detail``.
    Returns ``(n_promoted, stats, errors)``."""
    st = {"read": 0, "promoted": 0, "not_read": 0, "errors": 0, "expired": 0, "parked_now": 0,
          "refunded": 0, "not_read_reasons": {}, "read_no_verdict": 0, "gated_out_selection": 0,
          "cut_before_touch": 0}
    errs = []
    refund = 0
    series_now = series_now or {}
    # review MAJOR 1: reconcile over every ticket, not only over the results that came back.  A
    # claimed key without a result (cut, killed) or with an exception is checked for its touch
    # marker: marker -> the holdout was read without a verdict (counted, logged read_no_verdict,
    # not stamped); no marker -> nothing was read (a deferred ticket holds no read; a pre-granted
    # one is refunded).
    returned = {k: (r, e) for k, r, e in rg}
    for k, cl in (claims or {}).items():
        r, e = returned.get(k, (None, "not_returned"))
        if r is not None:
            continue
        mk = _marker_path(cl, k) if cl.get("deferred") else None
        touched = bool(mk and os.path.exists(mk))
        if e not in ("expired", "not_returned"):
            st["errors"] += 1
            errs.append(e)
            if D.note_gate_error(con, k, C.LANE, e):
                st["parked_now"] += 1
        elif e == "expired":
            st["expired"] += 1
        if touched:
            st["read_no_verdict"] += 1
            try:
                with open(mk) as f:
                    mrec = json.load(f)
            except Exception:  # noqa: BLE001
                mrec = {}
            D.log_gate(con, key=k, ts=D.now(), stage="cycle", verdict="read_no_verdict",
                       v1_pass=None, v2_pass=None, n_trials_v1=None, n_trials_v2=n_trials, var_sr=None,
                       dsr_v1=None, dsr_v2=None, null_p=None, ho_sr=None, ho_ret=None, ho_mdd=None,
                       pos_folds=None, btc_corr=None, dup_of=None, prev_status=cl.get("prev_status", "elite"),
                       new_status=cl.get("prev_status", "elite"), **_gate_log_epoch(holdout_read=1),
                       detail=D.dumps({"lane": C.LANE, "reason": e, "marker": mrec,
                                       "note": "the holdout was touched; the read stays counted"}))
        else:
            st["cut_before_touch"] += int(e in ("expired", "not_returned"))
            refund += 1 if cl.get("granted") else 0
    for k, r, e in rg:
        cl = claims.get(k) or {}
        if r is None:
            if k not in (claims or {}):              # an unticketed job (tools/tests): count it here
                if e == "expired":
                    st["expired"] += 1
                else:
                    st["errors"] += 1
                    errs.append(e)
                    if D.note_gate_error(con, k, C.LANE, e):
                        st["parked_now"] += 1
            continue
        if r.get("selection_verdict"):
            # budgeted epoch: failed a selection-only condition, the holdout was never touched.
            # A real verdict (stamped so it does not hold a seat forever) but never a dedup
            # reference (dsr stays NULL: the reference rule is "the holdout was read").
            st["gated_out_selection"] += 1
            refund += 1 if cl.get("granted") else 0
            D.update(con, k, gated_ts=D.now(), null_p=r.get("null_p"))
            D.log_gate(con, key=k, ts=D.now(), stage="cycle", verdict="gated_out_selection",
                       v1_pass=None, v2_pass=0, n_trials_v1=None, n_trials_v2=n_trials,
                       var_sr=(None if n_eff is not None else var_sr), dsr_v1=None, dsr_v2=r.get("dsr"),
                       null_p=r.get("null_p"), ho_sr=None, ho_ret=None, ho_mdd=None,
                       pos_folds=r.get("pos_folds"), btc_corr=r.get("btc_corr"), dup_of=None,
                       prev_status=cl.get("prev_status", "elite"), new_status=cl.get("prev_status", "elite"),
                       **_gate_log_epoch(holdout_read=0),
                       detail=D.dumps({"lane": C.LANE, "selection_failed": r.get("selection_failed"),
                                       "null_p_raw": r.get("null_p_raw"), "null_mult": r.get("null_mult"),
                                       "null_reps": r.get("null_reps"), "panel_version": _panel_version()}))
            continue
        if not r.get("holdout_read", True):
            st["not_read"] += 1
            why = r.get("not_read_reason") or "?"
            st["not_read_reasons"][why] = st["not_read_reasons"].get(why, 0) + 1
            refund += 1 if cl.get("granted") else 0
            det = {"lane": C.LANE, "not_read_reason": why, "terms": C.TERMS_TAG,
                   "epoch_id": r.get("epoch_id"), "panel_version": _panel_version()}
            if r.get("v3"):
                det["v3"] = r["v3"]
            D.log_gate(con, key=k, ts=D.now(), stage="cycle", verdict="not_read",
                       v1_pass=None, v2_pass=0, n_trials_v1=None, n_trials_v2=n_trials,
                       var_sr=(None if n_eff is not None else var_sr),
                       dsr_v1=None, dsr_v2=None, null_p=None, ho_sr=None, ho_ret=None, ho_mdd=None,
                       pos_folds=None, btc_corr=None, dup_of=None, prev_status=cl.get("prev_status", "elite"),
                       new_status=cl.get("prev_status", "elite"), **_gate_log_epoch(holdout_read=0),
                       detail=D.dumps(det))
            continue
        st["read"] += 1
        kv = {"dsr": r["dsr"], "null_p": r["null_p"], "ho_sr": r["ho_sr"], "ho_ret": r["ho_ret"],
              "ho_mdd": r["ho_mdd"], "gated_ts": D.now()}
        prev = cl.get("prev_status", "elite")
        rerev = bool(cl.get("rereview"))
        verdict = "rereview_failed" if rerev else "gated_out"
        new_status = prev
        dup = None
        if r["passed"]:
            dup = D.dup_of(con, k, series_now, DEDUP_MAX_CORR)        # never promote a copy
            if dup is None:
                kv["status"] = "promoted"
                new_status = "promoted"
                st["promoted"] += 1
                verdict = "rereview_promoted" if rerev else "promoted"
            else:
                verdict = "demoted_dup"
        D.update(con, k, **kv)
        det = {"fitness": r.get("fitness"), "rule": r.get("rule"),
               "spot_share": r.get("spot_share"), "hedge_ok": r.get("hedge_ok"),
               "null_method": "carry_random_membership_v1" if r.get("rule") else "shift_v1+same_window_v2",
               "sr_lag2": r.get("sr_lag2"), "lag2_ok": r.get("lag2_ok"),
               "lane": C.LANE, "h2_bars": r.get("h2_bars"),
               "terms": C.TERMS_TAG,
               # 2026-11-21 (WP-F) additions: every one of them is an extra condition or a record
               "epoch_id": r.get("epoch_id"), "one_shot": r.get("one_shot"),
               "reads_before": cl.get("reads_before"), "read_budget": cl.get("read_budget"),
               "null_p_legacy": r.get("null_p_legacy"), "null_p_same_window": r.get("null_p_same_window"),
               "ho_btc_corr": r.get("ho_btc_corr"), "btc_ho_ok": r.get("btc_ho_ok"),
               "carry_stress": r.get("carry_stress"), "ho_bounds_ms": r.get("ho_bounds_ms"),
               "proxy_share": r.get("proxy_share"), "panel_version": _panel_version(),
               "null_p_raw": r.get("null_p_raw"), "null_mult": r.get("null_mult"),
               "null_p_basis": r.get("null_p_basis"), "rereview": rerev,
               "calibration_key": calibration_key(None, n_eff, v3info, con),
               "n_trials_basis": "max(local,union)", "n_trials_local": n_trials_local}
        if r.get("v3"):
            det["v3"] = r["v3"]
            if v3info:
                det["v3"].update({k2: v3info[k2] for k2 in
                                   ("S", "S_used", "K", "n_global_trials", "snapshot_sha256",
                                    "snapshot_created_kst") if k2 in v3info})
            det["dsr_column"] = "v3_dsr"          # dsr_v2 holds the V3 statistic in V3 mode
            det["n_trials_note"] = "dsr_v2=v3 dsr; n_trials_v2=global N (informational); var_sr unused"
        if v3info:
            det["gate_v3_state"] = {k2: v3info[k2] for k2 in
                                    ("status", "gate", "reason", "n_eff", "snapshot_sha256",
                                     "snapshot_created_kst") if k2 in v3info}
        D.log_gate(con, key=k, ts=D.now(), stage="cycle", verdict=verdict,
                   v1_pass=None, v2_pass=int(bool(r["passed"])),
                   n_trials_v1=None, n_trials_v2=n_trials,
                   var_sr=(None if n_eff is not None else var_sr),
                   dsr_v1=None, dsr_v2=r["dsr"], null_p=r["null_p"], ho_sr=r["ho_sr"],
                   ho_ret=r["ho_ret"], ho_mdd=r["ho_mdd"], pos_folds=r.get("pos_folds"),
                   btc_corr=r.get("btc_corr"), dup_of=dup, prev_status=prev,
                   new_status=new_status,
                   **_gate_log_epoch(holdout_read=1), detail=D.dumps(det))
    con.commit()
    if refund:
        try:
            D.refund_reads(con, V.current_epoch(), refund)
            st["refunded"] = refund
        except D.SharedStoreError as ex:              # an un-refunded read over-counts (safe side)
            st["refund_error"] = str(ex)[:200]
    for k, cl in (claims or {}).items():              # markers are reconciled: remove them
        if cl.get("deferred"):
            try:
                os.remove(_marker_path(cl, k))
            except OSError:
                pass
    return st["promoted"], st, errs


def estimate_gate_seconds(p, reps=None):
    """Wall-clock estimate of ONE gate job on panel ``p``: one measured ``B.pnl`` x (two shift
    nulls x ``reps`` + 60 for the evaluations / placebo bookkeeping).  Used to size the gate's
    time reserve; a cycle without room for a whole gate does not start one (no read is touched)."""
    from mh import backtest as B
    reps = V.null_reps() if reps is None else int(reps)
    try:
        w = np.zeros((p.T, p.N), np.float32)
        t = time.time()
        B.pnl(w, p)
        unit = max(1e-4, time.time() - t)
    except Exception:  # noqa: BLE001
        unit = 0.05
    return float(unit * (2 * reps + 60))


def gate_block_reason(con, n_eff, var_sr, p=None, dry_run=False, v3info=None):
    """Why the gate must not run this cycle (None = it may).  Each reason is lane/epoch level, so
    no candidate is touched, stamped or parked for it.

    A dry run works on copies of the DB and the shared store, so its reads would not be counted:
    on a budgeted (non-legacy) epoch that would be a free, repeatable peek at the fresh holdout,
    so a dry run never gates there.  (A legacy-epoch dry run still gates; its reads are not
    counted in the real store — the legacy holdout is a re-read anyway.)"""
    ep = V.current_epoch()
    p = _P if p is None else p
    if dry_run and not ep["legacy"]:
        return "dry_run_on_budgeted_epoch"
    if n_eff is None and (not var_sr or var_sr <= 0):
        return "var_sr_missing"
    if not ep["legacy"]:
        if p is not None and V.h2_index(p) >= p.T:
            return "holdout_immature"
        bud = ep.get("read_budget")
        if bud is not None and D.epoch_reads(con, ep["epoch_id"]) >= int(bud):
            return "holdout_read_budget_exhausted"
        if bud is not None and D.reads_left(con, ep, C.LANE) <= 0:
            # WP-J J4: this lane's share (EPOCH_READ_ALLOC) is spent or it has none: no gate, so
            # no 999-replicate selection stage is run only to be refused at the read
            return "holdout_read_alloc_exhausted"
    # D3d: no gate without a null calibration of this exact (epoch, lane, panel, gate code)
    ok, _rec = D.calibration_ok(con, calibration_key(p, n_eff, v3info, con))
    if not ok:
        return "not_calibrated"
    return None


def run_cycle(budget, time_budget, workers, dry_run=False, seed=None):
    t0 = time.time()
    deadline = t0 + time_budget
    tmpdir = None
    if dry_run:
        # the cycle commits as it goes; a dry run therefore works on a throw-away copy
        import shutil
        import tempfile
        src = D.connect()
        src.execute("PRAGMA wal_checkpoint(FULL)")
        src.close()
        tmpdir = tempfile.mkdtemp(prefix="mh_dry_")
        tmp = os.path.join(tmpdir, "mh.sqlite")
        if os.path.exists(C.DB_PATH):
            shutil.copy2(C.DB_PATH, tmp)
        # the shared store follows the DB file: copy it too, so a dry run never writes the
        # real epochs / read counters / trial union
        sp = D.shared_path(path=C.DB_PATH)
        tsp = os.path.join(tmpdir, C.SHARED_DB_NAME)
        if os.path.exists(sp):
            shutil.copy2(sp, tsp)
        if os.environ.get("MH_SHARED_DB"):
            os.environ["MH_SHARED_DB"] = tsp       # never the real store (process-local)
        con = D.connect(tmp)
        log.info("dry run on a copy: %s", tmp)
    else:
        con = D.connect()
    gen = (con.execute("SELECT COALESCE(MAX(gen), 0) FROM runs").fetchone()[0] or 0) + 1
    rng = random.Random(seed if seed is not None else int(t0))
    epoch, gate_block = cycle_epoch(con)          # before prepare(): regions() follow the epoch
    prepare(con=con)
    fill_note = install_fill_state(_P)           # D11: one fill floor for every worker of the cycle
    # review MAJOR 1: the gate stage gets its own time reserve, sized from a measured B.pnl on this
    # panel x the null replicates of the epoch (999 on a budgeted epoch); stage 2 ends earlier
    gate_est_s = estimate_gate_seconds(_P)
    s2_frac = max(0.6, min(0.88, 0.99 - 1.5 * gate_est_s / max(1.0, float(time_budget))))
    ep_eff = V.current_epoch()
    log.info("lane %s gen %d: panel T=%d N=%d folds=%s holdout from %s (spot-hedgeable %d, H2 bars %d) "
             "epoch %s%s", C.LANE, gen, _P.T, _P.N, _FL,
             time.strftime("%Y-%m-%d", time.gmtime(_P.ts[_SEL] / 1000)),
             int(_P.has_spot[-1].sum()), int(_P.T - V.h2_index(_P)), ep_eff["epoch_id"],
             " (legacy)" if ep_eff["legacy"] else "")
    cands = generate(rng, con, budget * C.CANDIDATE_MULT, gen)
    n_gen = len(cands)
    seeds = [c for c in cands if c["op"] == "seed"]
    surr = {}
    cands, rho = surrogate_filter(con, [c for c in cands if c["op"] != "seed"], budget, rng, gen, diag=surr)
    cands = seeds + cands
    # cap expensive ML genomes
    ml = [c for c in cands if c["genome"]["kind"] == "ml"]
    if len(ml) > 30:
        drop = {c["key"] for c in ml[30:]}
        cands = [c for c in cands if c["key"] not in drop]
    n_screened = max(0, n_gen - len(cands))        # G7: rejected before stage 1 (record only)
    cands = _interleave(cands)                 # fair submission order across islands
    shares, yields = operator_shares(con, gen)
    log.info("generated %d, evaluating %d (surrogate rho=%s time=%s lineage=%s, op shares=%s, elite yield=%s)",
             n_gen, len(cands), rho, surr.get("rho_time"), surr.get("rho_lineage"),
             {k: round(v, 3) for k, v in shares.items()},
             {k: round(v, 4) for k, v in (yields or {}).items()})
    ctx = mp.get_context("fork")

    def _newpool():
        return ctx.Pool(workers, maxtasksperchild=400)

    # One pool per stage: leaving the ``with`` block terminates the pool, so work that a time
    # cut left behind cannot block the next stage or the gate (P1).
    with _newpool() as pool:
        # stage 1 (50 % of the cycle: the gate needs a real slice on big panels)
        r1, cut1 = _pmap(pool, work, [(c["key"], c["genome"], 1) for c in cands], t0 + time_budget * 0.50)
    res1 = {k: r for k, r, _, e in r1 if r is not None}
    errs = [e for _, r, _, e in r1 if e]
    D.seen(con, list(res1))          # permanent key ledger: evaluated keys only (pruning-proof)
    con.commit()
    byk = {c["key"]: c for c in cands}
    ranked = sorted(res1, key=lambda k: -res1[k]["fitness"])
    n2 = max(10, int(len(ranked) * 0.35))
    stage2 = set(ranked[:n2]) | {c["key"] for c in seeds if c["key"] in res1}
    s2list = _interleave([byk[k] for k in stage2 if k in byk])
    with _newpool() as pool:
        r2, cut2 = _pmap(pool, work, [(c["key"], c["genome"], 2) for c in s2list], t0 + time_budget * s2_frac)
    # comparisons use the absolute grid; storage keeps the historical lo/hi + an anchor (G10)
    res2 = {k: (r, _abs_stream(s)) for k, r, s, e in r2 if r is not None}
    raw2 = {k: s for k, r, s, e in r2 if r is not None}
    errs += [e for _, r, _, e in r2 if e]
    try:                                         # WP-J J6 diagnostic: never allowed to stop a cycle
        inner_val = inner_validation({k: v[0] for k, v in res2.items()},
                                     {k: byk[k]["island"] for k in res2 if k in byk})
    except Exception as e:  # noqa: BLE001
        inner_val = {"error": f"{type(e).__name__}: {e}"[:200]}
    cut3 = 0

    def _put(k):
        s = raw2[k]
        D.put_series(con, k, int(s[0]), int(s[1]), s[2], **_anchor(s))

    rg, todo, claims = [], [], {}
    gate_stats = {}
    n_refused = 0
    with _newpool() as pool:
        # write archive (fidelity-2 rows carry the full record; fidelity-1 rows are slim:
        # they are a 7-day scratch pad, N lives in trial_ledger and keys in keys_seen)
        ts = D.now()
        for k, r in res1.items():
            c = byk[k]
            full = res2.get(k)
            rr = full[0] if full else r
            row = {"key": k, "island": c["island"], "kind": c["genome"]["kind"], "gen": gen,
                   "created_ts": ts, "fidelity": 2 if full else 1, "lane": C.LANE,
                   "fitness": rr["fitness"], "sr_bar": rr["sr_bar"], "folds": D.dumps(rr["folds"]),
                   "pos_folds": rr["pos_folds"], "pred": c.get("pred"), "op": c["op"]}
            if full:
                row.update({"genome": D.dumps(c["genome"]), "descr": G.describe(c["genome"])[:400],
                            "parent_a": c["parent_a"], "parent_b": c["parent_b"],
                            "sr": rr["sr"], "turn": rr["turn"], "ret": rr["ret"], "mdd": rr["mdd"],
                            "expo": rr["expo"], "gross": rr["gross"], "fund": rr["fund"],
                            "cost": rr["cost"], "btc_corr": rr["btc_corr"]})
            D.insert(con, row)
        con.commit()
        # novelty + elite update (streams loaded only for this lane's elite pool)
        need = {r[0] for r in con.execute(
            "SELECT key FROM genomes WHERE status IN ('elite','promoted') AND lane=?", (C.LANE,))}
        series = _series_abs(con, need)
        n_new = 0
        nov = {"cmp": 0, "skip": 0}
        plan = []
        for isl in C.ISLANDS:
            pool_rows = [dict(r) for r in con.execute(
                "SELECT * FROM genomes WHERE island=? AND lane=? AND fidelity=2 AND "
                "(status IN ('elite','promoted') OR gen=?) "
                "ORDER BY (status='promoted') DESC, fitness DESC", (isl, C.LANE, gen))]
            ck, st = _novel_select(pool_rows, res2, series)
            nov["cmp"] += st["cmp"]
            nov["skip"] += st["skip"]
            plan.append((pool_rows, ck))
        skip_ratio = nov["skip"] / max(1, nov["cmp"])
        nov["frozen"] = skip_ratio > C.NOVELTY_MAX_SKIP
        if nov["frozen"]:
            log.error("novelty: %d/%d pairs uncomparable (%.1f%%) - elite set left unchanged",
                      nov["skip"], nov["cmp"], 100 * skip_ratio)
        if nov["frozen"]:
            # a frozen elite set stays frozen as a set, but the return streams of this
            # generation must still be cached — otherwise the cache never grows, every pair
            # stays uncomparable and the freeze can never lift (P2)
            for pool_rows, ck in plan:
                for r in pool_rows:
                    k = r["key"]
                    if k in ck and k in res2:
                        _put(k)
            con.commit()
        for pool_rows, ck in ([] if nov["frozen"] else plan):
            for r in pool_rows:
                k = r["key"]
                if k in ck and r["status"] == "evaluated":
                    D.update(con, k, status="elite")
                    n_new += 1
                    if k in res2:
                        _put(k)
                elif k not in ck and r["status"] == "elite":
                    D.update(con, k, status="evaluated")
        con.commit()
        # promotion gate: DSR trial count = every evaluation ever made (all lanes, all
        # fidelities, read from trial_ledger so pruning never lowers the hurdle);
        # dispersion from this lane's full-fidelity rows (defect 2).  G6: N is the union over
        # every mh DB sharing this holdout; the gate does not run without it.
        screen_note = _record_screen_trials(con)       # v3ind indicator screening (H7)
        D.ledger_add(con, C.LANE, gen, len(res1), len(res2),
                     [r["sr_bar"] for r in res1.values()],
                     sr_bars2=[v[0]["sr_bar"] for v in res2.values()],
                     n_screened=n_screened, epoch_id=ep_eff["epoch_id"])
        n_trials_local = D.local_trials(con)
        try:
            n_trials, var_sr = D.trial_stats(con, lane=C.LANE, union="required")
        except D.SharedStoreError as e:
            n_trials, var_sr = D.trial_stats(con, lane=C.LANE, union="off")
            gate_block = gate_block or f"shared_store: {e}"[:300]
        dedup = {}
        n_eff = None
        v3info = _v3_lane(n_union=n_trials)
        if v3info is not None and v3info.get("status") == "ok":
            n_eff = v3info["n_eff"]
        if gate_block is None:
            gate_block = gate_block_reason(con, n_eff, var_sr, dry_run=dry_run, v3info=v3info)
        if gate_block == "not_calibrated":
            todo = gate_todo(con, dedup_stat=dedup)
            todo += rereview_todo(con, int(C.GATE_LIMIT) - len(todo))
            ck_key = calibration_key(None, n_eff, v3info, con)
            log_not_calibrated(con, todo, ck_key, D.calibration_ok(con, ck_key)[1])
            log.warning("gate not run this cycle: not_calibrated %s", ck_key)
        elif gate_block is None:
            todo = gate_todo(con, dedup_stat=dedup)
            todo += rereview_todo(con, int(C.GATE_LIMIT) - len(todo))
            gate_deadline = t0 + time_budget * 0.99
            remaining = gate_deadline - time.time()
            n_fit = int(max(0.0, remaining) // max(1e-6, 1.3 * gate_est_s)) * max(1, int(workers))
            if n_fit <= 0:
                gate_block = "gate_time_reserve: %.0fs left < one gate (%.0fs est)" % (remaining, gate_est_s)
                log.warning("gate not run this cycle: %s", gate_block)
                run, claims, n_refused = [], {}, 0
            else:
                try:
                    run, claims, n_refused = claim_gate_reads(con, todo[:n_fit],
                                                              start_by=gate_deadline - 1.1 * gate_est_s)
                    n_refused += max(0, len(todo) - n_fit)
                except D.SharedStoreError as e:
                    run, claims, n_refused = [], {}, len(todo)
                    gate_block = f"shared_store: {e}"[:300]
            rg, cut3 = _pmap(pool, gate_work,
                             [(r["key"], json.loads(r["genome"]), n_trials, var_sr, n_eff, claims[r["key"]])
                              for r in run],
                             gate_deadline)
        else:
            log.warning("gate not run this cycle: %s", gate_block)
    # streams for the duplicate net: promoted + the books just gated + the candidates
    # themselves, against the same "holdout was read" set the pre-gate check uses (a skipped
    # copy or a seed stamp must not demote a distinct book).  Passing only the promoted keys is
    # why ``dup_of`` returned None on every live cycle (gate_log cycle ``demoted_dup`` 0/468).
    promoted_keys = {r[0] for r in con.execute("SELECT key FROM genomes WHERE status='promoted' AND lane=?",
                                               (C.LANE,))}
    series_now = _series_abs(con, promoted_keys | {k for k, _r, _e in rg}
                             | {r[0] for r in con.execute(
                                 "SELECT key FROM genomes WHERE lane=? AND gated_ts IS NOT NULL "
                                 "AND dsr IS NOT NULL", (C.LANE,))})
    n_prom, gate_stats, gerrs = apply_gate_results(con, rg, claims, n_trials, var_sr, n_eff, v3info,
                                                   series_now, n_trials_local=n_trials_local)
    errs += gerrs
    # forward paper: all promoted + the best elites (shadow)
    # shadow-track a diverse set: every promoted genome + the best few per island.
    # ``demoted_dsr_bug`` books stay in the shadow set: they were promoted on a broken trial
    # count (2026-11-17 round), so their forward record is still the evidence that decides
    # them - demoting the status must not stop the paper tracking that can re-judge it.
    top = [r[0] for r in con.execute("SELECT key FROM genomes WHERE status IN "
                                     "('promoted','demoted_dsr_bug') AND lane=?", (C.LANE,))]
    per_isl = max(1, C.PAPER_TOP_ELITES // len(C.ISLANDS))
    for isl in C.ISLANDS:
        top += [r[0] for r in con.execute(
            "SELECT key FROM genomes WHERE status='elite' AND island=? AND lane=? ORDER BY fitness DESC LIMIT ?",
            (isl, C.LANE, per_isl))]
    for k in top:
        con.execute("UPDATE genomes SET paper=1, paper_since=COALESCE(paper_since, ?) WHERE key=?",
                    (int(_P.ts[-1]), k))
    keep = set(top)
    for (k,) in con.execute("SELECT key FROM genomes WHERE paper=1 AND lane=?", (C.LANE,)).fetchall():
        if k not in keep:
            con.execute("UPDATE genomes SET paper=0 WHERE key=?", (k,))
    # "best fitness" must not quote demoted books (the old illusion carry rows stay archived)
    best = con.execute("SELECT MAX(fitness) FROM genomes WHERE fidelity=2 AND lane=? AND status IN "
                       "('elite','promoted')", (C.LANE,)).fetchone()[0]
    dur = time.time() - t0
    pruned = (0, 0)
    if not dry_run:
        pruned = D.prune(con)
    epoch_note = {"epoch_id": ep_eff["epoch_id"], "legacy": ep_eff["legacy"], "label": ep_eff.get("label"),
                  "sel_end_ms": ep_eff["sel_end_ms"], "ho_start_ms": ep_eff["ho_start_ms"],
                  "ho_end_ms": ep_eff["ho_end_ms"], "read_budget": ep_eff.get("read_budget"),
                  "reads": (epoch or {}).get("reads")}
    gate_note = {"block": gate_block, "queued": len(todo), "dispatched": len(rg) + cut3,
                 "gate_est_s": round(gate_est_s, 1), "stage2_frac": round(s2_frac, 3),
                 "refused_by_budget": n_refused, **gate_stats}
    notes = {"lane": C.LANE, "errors": errs[:20], "n_errors": len(errs),
             "novelty": nov, "pruned": list(pruned),
             "dedup": dedup, "gate_v3": v3info,
             "n_cut": {"stage1": cut1, "stage2": cut2, "gate": cut3},
             "gate_queue": [r["key"] for r in todo],
             # 2026-11-21 (WP-F): records only
             "epoch": epoch_note, "gate": gate_note, "panel_version": _panel_version(),
             "fill_floor": fill_note,
             "screen_trials": screen_note,
             "n_trials_basis": "max(local,union)", "n_trials_local": n_trials_local,
             "surrogate": surr, "n_screened": n_screened,
             "inner_validation": inner_val,
             "trial_measurements": D.trial_measurements(con, C.LANE)}
    con.execute("INSERT OR REPLACE INTO runs (gen, ts, duration_s, n_generated, n_eval1, n_eval2, "
                "n_new_elite, n_gated, n_promoted, best_fitness, surrogate_rho, n_trials, notes, epoch_id) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (gen, D.now(), dur, n_gen, len(res1), len(res2), n_new, len(rg), n_prom,
                 best, rho, n_trials, D.dumps(notes), ep_eff["epoch_id"]))
    ck = {}
    if dry_run:
        con.rollback()
        con.close()
        if tmpdir:                                  # do not leave mh_dry_* dirs behind (P2)
            import shutil as _sh
            _sh.rmtree(tmpdir, ignore_errors=True)
    else:
        con.commit()
        ck = D.checkpoint(con)                      # I16: periodic WAL checkpoint (once per cycle)
    st = {"ts": D.now(), "lane": C.LANE, "gen": gen, "duration_s": round(dur, 1), "generated": n_gen,
          "eval1": len(res1), "n_cut": {"stage1": cut1, "stage2": cut2, "gate": cut3},
          "eval2": len(res2), "new_elites": n_new, "gated": len(rg), "promoted_now": n_prom,
          "best_fitness": best, "surrogate_rho": rho, "n_trials": n_trials, "errors": len(errs),
          "op_shares": shares, "novelty": nov, "pruned": list(pruned),
          "dedup": dedup, "gate_v3": v3info, "epoch": epoch_note, "gate": gate_note,
          "surrogate": surr, "wal": ck, "inner_validation": inner_val,
          "panel": {"T": _P.T, "N": _P.N, "bars_per_day": C.BARS_PER_DAY,
                    "last_bar": time.strftime("%Y-%m-%d %H:%M", time.gmtime(_P.ts[-1] / 1000)),
                    "spot_hedgeable": int(_P.has_spot[-1].sum()),
                    "spot_hedgeable_univ": int((_P.has_spot[-1] & _P.universe(C.UNIVERSE_TOP)[-1]).sum()),
                    "h2_bars": int(_P.T - V.h2_index(_P))}}
    if not dry_run:
        _write_json(STATUS, st)
        _write_json(os.path.join(C.STATE_DIR, f"mh_status_{C.LANE}.json"), st)
    log.info("cycle done%s: %s", " (dry run, nothing kept)" if dry_run else "", st)
    if errs:
        log.warning("errors (%d), first: %s", len(errs), errs[:3])
    return st


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=C.EVAL_BUDGET)
    ap.add_argument("--time", type=int, default=C.TIME_BUDGET_S)
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(C.LOG_DIR, "mh_evolve.log")),
                                  logging.StreamHandler()])
    run_cycle(a.budget, a.time, a.workers, a.dry_run, a.seed)
    if not a.no_report and not a.dry_run:
        from mh import report
        report.write()


if __name__ == "__main__":
    main()
