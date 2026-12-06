#!/usr/bin/env python3
"""Null calibration of the WHOLE mh search + gate path (decision D3d, 2026-11-21; review round).

    MH_TF=4h [MH_GATE_V3=1 MH_V3_SNAPSHOT=... MH_V3_SNAPSHOT_SHA256=...] [MH_TERMS=...] \
        venv/bin/python analysis/gate_null_calibration.py --lane 4h \
        --replicates 6 --cycles 2 --budget 600 --time 900 --workers 8 --write

Run it with **exactly the environment of the live unit it calibrates** (same ``MH_TF``,
``MH_DB``, ``MH_TERMS``, ``MH_GATE_V3`` + snapshot, ``MH_LANE_TAG``): the record's key is built by
``evolve.calibration_key`` (epoch, lane, lane tag, PANEL_VERSION, gate code hash, gate mode V2 /
V3+snapshot sha, terms, DB identity) — the same function the live gate uses to look it up.

Binding null: ``circ_shift_v1`` (persistence-preserving)
  * the OUTCOME arrays (``xret``, ``fund``, ``prem``, ``spx`` when present) are shifted
    circularly in time by K rows **as one block**, relative to the information the genomes see.
    Each name keeps its own return / funding / premium series with its full autocorrelation and
    funding persistence, the cross-section keeps its correlations, and the BTC column stays the
    BTC column; only the alignment between what a genome can see at t and what it is paid at
    t+1 is destroyed.  ``fund_sig`` (the signal-side funding) is materialised from the original
    before ``fund`` moves, so features keep reading the real history.  Level arrays (``prem``,
    ``spx``) are NaN at the wrap seam (no artificial jump).
  * K is drawn outside the gate's own time-shift range: a circular shift with K in
    [SHIFT_LO, SHIFT_HI) would be undone by the gate's shifted replica at k = K (that replica
    would recover the real alignment and inflate the null book's null_p, under-measuring false
    passes).  K in [SHIFT_HI + 30 d, T - SHIFT_HI - 30 d]; a panel too short for that fails.
  * ``replicates`` independent replicates use distinct K spread over that range (>=
    ``CALIBRATION_MIN_REPLICATES`` = 5 must contribute: one shift is one market-regime
    alignment, and books of one replicate are strongly correlated with each other).
  * the counting unit is a **dedup cluster** (selection-window streams with |rho| > 0.85 are one
    unit) per replicate, not a correlated elite; a cluster is a false pass when any book in it
    passes.  Bound: one-sided 95 % Clopper-Pearson on (false units, units).
Secondary, reported only: ``xsec_perm_v1`` (iid per-bar cross-sectional permutation; destroys
persistence too, i.e. it is the null on which V3 looks best) — written in ``detail``.

Every null book is gated with the live N / var_sr / N_eff, the live epoch's read budget (B=10 ->
Bonferroni factor 10 and 999 null replicates on a budgeted epoch; alpha spending at m = 1 on the
legacy epoch, the most lenient attempt) and the same ``validate.gate`` code path.
"""
import argparse
import copy
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

METHOD = "circ_shift_v1"
METHOD_IID = "xsec_perm_v1"


def shift_range(p):
    """Admissible circular shifts (rows) for ``p``: outside the gate's own shift range."""
    from mh import mhconfig as C
    margin = C.bars_days(30)
    lo = int(C.SHIFT_HI + margin)
    hi = int(p.T - C.SHIFT_HI - margin)
    return lo, hi


def shifts_for(p, n):
    lo, hi = shift_range(p)
    if hi <= lo or n < 1:
        raise SystemExit("panel too short for a persistence-preserving null: admissible shifts [%d, %d) "
                         "(T=%d)" % (lo, hi, p.T))
    if n == 1:
        return [int((lo + hi) // 2)]
    return [int(lo + i * (hi - lo) / (n - 1)) for i in range(n)]


def null_circ_shift(p, k):
    """Persistence-preserving null (``circ_shift_v1``, see module docstring)."""
    import numpy as np
    from mh import feats as F
    q = copy.copy(p)
    q.a = dict(p.a)
    q._cache = {}
    k = int(k) % p.T
    if "fund_sig" not in p.a:
        q.a["fund_sig"] = np.asarray(F.fund_signal(p), np.float32).copy()
    for name in ("xret", "fund"):
        q.a[name] = np.roll(np.asarray(p.a[name]), k, axis=0)
    for name in ("prem", "spx"):
        if name in p.a:
            a = np.roll(np.asarray(p.a[name], np.float32), k, axis=0).copy()
            a[k] = np.nan                     # wrap seam: no artificial level jump
            q.a[name] = a
    q.info = dict(getattr(p, "info", {}) or {}, null_method=METHOD, null_shift=int(k))
    return q


def null_xsec_perm(p, seed):
    """iid null (``xsec_perm_v1``, reported only): per-bar cross-sectional permutation."""
    import numpy as np
    rng = np.random.default_rng(seed)
    q = copy.copy(p)
    q.a = dict(p.a)
    q._cache = {}
    xr = np.array(p.a["xret"], np.float32, copy=True)
    fd = np.array(p.a["fund"], np.float32, copy=True)
    prem = np.asarray(p.a["prem"], np.float64)
    dpr = np.full(prem.shape, np.nan)
    dpr[1:] = prem[1:] - prem[:-1]
    for t in range(xr.shape[0]):
        for arr in (xr, fd, dpr):
            idx = np.nonzero(np.isfinite(arr[t]))[0]
            if len(idx) > 1:
                arr[t, idx] = arr[t, rng.permutation(idx)]
    newp = np.nan_to_num(prem[0])[None, :] + np.cumsum(np.nan_to_num(dpr), axis=0)
    newp[~np.isfinite(prem)] = np.nan
    q.a["xret"], q.a["fund"], q.a["prem"] = xr, fd, newp.astype(np.float32)
    q.a.pop("spx", None)
    q.info = dict(getattr(p, "info", {}) or {}, null_method=METHOD_IID, null_seed=int(seed))
    return q


null_panel = null_xsec_perm          # backward-compatible name (wave 2)


def calibration_epoch(p, ep):
    """Epoch geometry for a null panel.  The legacy epoch keeps its own dates (the null panel keeps
    the real timestamps).  A budgeted epoch keeps its length and its read budget, placed at the
    end of the null panel (null data carry no signal, so the last bars are a legitimate holdout and
    a forward epoch can be calibrated before its real holdout exists)."""
    from mh import mhconfig as C
    if ep.get("legacy"):
        return dict(ep)
    L = int(ep["ho_end_ms"]) - int(ep["ho_start_ms"])
    ho_end = int(p.ts[p.T - 2]) + int(C.EXEC_MS)          # h2_index = T-1 < T: matured
    return {"epoch_id": int(ep["epoch_id"]), "legacy": False, "label": "calibration_geometry",
            "sel_end_ms": ho_end - L, "ho_start_ms": ho_end - L, "ho_end_ms": ho_end,
            "read_budget": ep.get("read_budget"), "reconstruction": False}


class _It(object):
    def __init__(self, fn, jobs):
        self._g = (fn(j) for j in jobs)

    def next(self, timeout=None):
        return next(self._g)


class _SerialPool(object):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def imap_unordered(self, fn, jobs, chunksize=1):
        return _It(fn, list(jobs))


def _clusters(streams, cut):
    """Greedy |rho| > cut clustering of selection-window streams (abs coordinates)."""
    from mh import evolve as E
    from mh import mhconfig as C
    reps, out = [], {}
    for k, (lo, _hi, x) in streams.items():
        hit = None
        for ci, (rlo, rx) in enumerate(reps):
            c = E._overlap_corr(lo, x, rlo, rx, max(30, min(len(x), len(rx)) // 2))
            if c is not None and c > cut:
                hit = ci
                break
        if hit is None:
            reps.append((lo, x))
            hit = len(reps) - 1
        out[k] = hit
    return out


# ------------------------------------------------------------------ book gating (WP-J J2)
# The per-book gate of a replicate used to run serially in the main process (25-95 h per lane
# key on 4h/1h with R=999 null replicates per book).  Books are independent: ``validate.gate``
# depends only on the genome, the panel, the installed epoch / lane start / fill floor and the
# live (N, var_sr, N_eff); its random draws are seeded per genome (``genome_seed``) or fixed
# (``shift_null_p`` seed 0), and the feature cache only memoises deterministic values.  So the
# books can be gated in worker processes with results identical to the serial loop, provided
# (a) every worker gets the SAME explicit state (installed by ``_gate_init``, also under fork,
# so nothing depends on what a fork happened to inherit) and (b) the results are reassembled in
# the original row order (the greedy dedup clustering ``_clusters`` is order dependent).
_GSTATE = {"panel": None, "live": None}


def _gate_state():
    """Explicit state the gate depends on, taken from this (parent) process after the search."""
    from mh import backtest as B
    from mh import validate as V
    return {"epoch": V._EPOCH, "lane_start": V._LANE_START_MS,
            "fill": (getattr(B, "_FILL", {}) or {}).get("state")}


def _gate_init(state, panel, live, trim=True):
    """Pool initializer (fork and spawn): install exactly the parent's gate state.  ``panel`` is
    None under fork (the parent's null panel is inherited copy-on-write)."""
    from mh import backtest as B
    from mh import evolve as E
    from mh import validate as V
    V.set_epoch(state["epoch"])
    V.set_lane_selection_start(state["lane_start"])
    if state.get("fill") is not None and hasattr(B, "set_fill_state"):
        B.set_fill_state(state["fill"])
    _GSTATE["panel"] = E._P if panel is None else panel
    _GSTATE["live"] = live
    _GSTATE["trim"] = trim


def _gate_one(job):
    """(key, genome json) -> (key, result | None, error | None); the serial loop's call exactly."""
    from mh import evolve as E
    from mh import validate as V
    key, gj = job
    g = json.loads(gj)
    live = _GSTATE["live"]
    try:
        res = V.gate(g, _GSTATE["panel"], live["n_trials"], live["var_sr"], nodes_=E._nodes(g),
                     n_eff=live["n_eff"], read={"granted": True, "reads_before": 0})
        if _GSTATE.get("trim"):
            E._trim_cache(_GSTATE["panel"])            # pool workers only (memoisation, value-neutral)
        return key, res, None
    except Exception as e:  # noqa: BLE001 - an error is not a pass, and not a null book
        return key, None, "%s: %s" % (type(e).__name__, e)


def _pool_context():
    """fork on Linux (the server: the panel is shared copy-on-write), spawn elsewhere."""
    try:
        return multiprocessing.get_context("fork"), True
    except ValueError:
        return multiprocessing.get_context("spawn"), False


def gate_books(rows, live, workers, serial, log, results=None):
    """Gate every row; returns ``{key: passed}`` in ``rows`` order for the books whose verdict
    counts (holdout read, or a selection-only verdict on a budgeted epoch).  ``serial`` = the
    historical in-process loop (bit-for-bit the pre-WP-J code path).  ``results`` (a dict, tests)
    receives every gate result by key."""
    from mh import evolve as E
    passed = {}
    if serial or int(workers) <= 1 or len(rows) <= 1:
        _gate_init(_gate_state(), E._P, live, trim=False)
        out = (_gate_one((r["key"], r["genome"])) for r in rows)
    else:
        ctx, forked = _pool_context()
        got = {}
        jobs = [(row["key"], row["genome"]) for row in rows]
        with ctx.Pool(int(min(int(workers), len(rows))), initializer=_gate_init,
                      initargs=(_gate_state(), None if forked else E._P, live)) as pool:
            for k, gr, err in pool.imap_unordered(_gate_one, jobs):
                got[k] = (k, gr, err)
        out = [got[row["key"]] for row in rows]          # original order (clustering is greedy)
    for k, gr, err in out:
        if results is not None:
            results[k] = gr
        if err is not None:
            log("  gate error %s: %s" % (k, err))
            continue
        if not (gr.get("holdout_read") or gr.get("selection_verdict")):
            continue
        passed[k] = bool(gr["passed"])
    return passed


def _run_replicate(q, ep, cfg, live, log):
    """Search on null panel ``q`` in a throw-away DB, then gate every queue-eligible book.
    Returns (units, false_units, books, false_books, timing)."""
    from mh import db as D
    from mh import evolve as E
    from mh import mhconfig as C
    from mh import validate as V
    tmp = tempfile.mkdtemp(prefix="mh_nullcal_")
    cep = calibration_epoch(q, ep)
    saved = {"connect": D.connect.__defaults__, "db": C.DB_PATH, "state": C.STATE_DIR,
             "status": E.STATUS, "get": E.PN.get, "cycle_epoch": E.cycle_epoch, "mp": E.mp,
             "shared": os.environ.get("MH_SHARED_DB")}
    try:
        if saved["shared"]:
            os.environ["MH_SHARED_DB"] = os.path.join(tmp, C.SHARED_DB_NAME)
        D.connect.__defaults__ = (os.path.join(tmp, "mh.sqlite"), False)
        C.DB_PATH = os.path.join(tmp, "mh.sqlite")
        C.STATE_DIR = os.path.join(tmp, "state")
        os.makedirs(C.STATE_DIR, exist_ok=True)
        E.STATUS = os.path.join(C.STATE_DIR, "mh_status.json")
        E.PN.get = lambda max_age_h=None, verbose=False, _q=q: _q

        def _ce(con, _cep=cep):
            V.set_epoch(_cep)
            return _cep, None
        E.cycle_epoch = _ce
        if cfg["serial"]:
            E.mp = types.SimpleNamespace(
                get_context=lambda m: types.SimpleNamespace(Pool=lambda *a, **k: _SerialPool()),
                TimeoutError=multiprocessing.TimeoutError)
        t_s = time.time()
        for c in range(int(cfg["cycles"])):
            E.run_cycle(cfg["budget"], cfg["time_s"], cfg["workers"], seed=cfg["seed"] + c)
        t_g = time.time()
        tcon = D.connect(os.path.join(tmp, "mh.sqlite"))
        rows = [dict(x) for x in tcon.execute(
            "SELECT key, genome FROM genomes WHERE status='elite' AND lane=? AND pos_folds>=? "
            "AND genome IS NOT NULL ORDER BY fitness DESC", (C.LANE, C.MIN_POS_FOLDS))]
        if cfg.get("max_books"):
            rows = rows[:int(cfg["max_books"])]
        streams = E._series_abs(tcon, [r["key"] for r in rows])
        tcon.close()
        V.set_epoch(cep)
        gate_serial = cfg["serial"] if cfg.get("gate_serial") is None else cfg["gate_serial"]
        passed = gate_books(rows, live, cfg["workers"], gate_serial, log)
        t_e = time.time()
        timing = {"search_s": round(t_g - t_s, 1), "gate_s": round(t_e - t_g, 1), "n_rows": len(rows),
                  "gate_workers": 1 if (gate_serial or int(cfg["workers"]) <= 1) else int(cfg["workers"]),
                  "gate_serial": bool(gate_serial)}
        log("  replicate timing: search %.0f s, gate %.0f s for %d books (%s, %d workers)"
            % (timing["search_s"], timing["gate_s"], len(rows), "serial" if gate_serial else "pool",
               timing["gate_workers"]))
        cl = _clusters({k: streams[k] for k in passed if k in streams}, cfg["cut"])
        units = {}
        nxt = max(cl.values(), default=-1) + 1
        for k, ok in passed.items():
            u = cl.get(k)
            if u is None:                     # no stream: its own unit (conservative)
                u, nxt = nxt, nxt + 1
            units[u] = units.get(u, False) or ok
        timing["verdicts"] = dict(passed)
        return len(units), sum(units.values()), len(passed), sum(passed.values()), timing
    finally:
        D.connect.__defaults__ = saved["connect"]
        C.DB_PATH, C.STATE_DIR, E.STATUS = saved["db"], saved["state"], saved["status"]
        E.PN.get, E.cycle_epoch, E.mp = saved["get"], saved["cycle_epoch"], saved["mp"]
        if saved["shared"] is None:
            os.environ.pop("MH_SHARED_DB", None)
        else:
            os.environ["MH_SHARED_DB"] = saved["shared"]
        shutil.rmtree(tmp, ignore_errors=True)


def calibrate(lane, replicates=6, cycles=2, budget=600, time_s=900, workers=8, seed=1,
              write=False, serial=False, panel=None, real_db=None, max_books=None, iid_replicates=1,
              log=print, gate_serial=None, key_only=False):
    """Run the calibration in this process (``MH_TF`` must already be ``lane``).  Returns the
    record dict (and writes it to the shared store with ``write``).

    ``serial`` = in-process search pools AND in-process book gating (the historical path).
    ``gate_serial`` overrides the gating part only (None = follow ``serial``); the book verdicts
    are identical either way (test_upg_j).  ``key_only`` returns the calibration key that a
    record written with this environment would carry, without searching (cheap check that the
    environment matches the live unit's gate key)."""
    from mh import db as D
    from mh import evolve as E
    from mh import mhconfig as C
    from mh import panel as PN
    from mh import validate as V
    if C.LANE != lane:
        raise SystemExit("MH_TF=%s but --lane %s: set MH_TF before starting" % (C.LANE, lane))
    con_real = D.connect(real_db or C.DB_PATH)
    ep = D.active_epoch(con_real)
    V.set_epoch(ep)
    n_trials, var_sr = D.trial_stats(con_real, lane=lane, union="required")
    v3info = E._v3_lane(n_union=n_trials)
    n_eff = v3info["n_eff"] if v3info and v3info.get("status") == "ok" else None
    p_real = panel if panel is not None else PN.get(max_age_h=12, verbose=True)
    key = E.calibration_key(p_real, n_eff, v3info, con_real)       # the live gate's key function
    live = {"n_trials": n_trials, "var_sr": var_sr, "n_eff": n_eff}
    cfg = {"cycles": cycles, "budget": budget, "time_s": time_s, "workers": workers, "seed": int(seed) * 100,
           "serial": serial, "gate_serial": gate_serial, "max_books": max_books,
           "cut": float(E.DEDUP_MAX_CORR)}
    log("calibration key %s live N=%d var_sr=%s n_eff=%s" % (key, n_trials, var_sr, n_eff))
    if key_only:
        con_real.close()
        return {**key, "key_only": True, "n_trials": int(n_trials), "n_eff": n_eff}
    lane_start = V._LANE_START_MS
    per_rep, units, fu, books, fb = [], 0, 0, 0, 0
    try:
        for r, k in enumerate(shifts_for(p_real, int(replicates))):
            q = null_circ_shift(p_real, k)
            u, f, b, fbk, tm = _run_replicate(q, ep, dict(cfg, seed=cfg["seed"] + 10 * r), live, log)
            per_rep.append({"replicate": r, "shift_rows": int(k), "units": u, "false_units": f,
                            "books": b, "false_books": fbk, "timing": tm})
            units, fu, books, fb = units + u, fu + f, books + b, fb + fbk
            log("  circ-shift replicate %d (K=%d): %d units / %d books, %d / %d false; search %.0f s, "
                "gate %.0f s" % (r, k, u, b, f, fbk, tm["search_s"], tm["gate_s"]))
        iid = []
        for r in range(int(iid_replicates)):
            q = null_xsec_perm(p_real, seed=int(seed) * 1000 + r)
            u, f, b, fbk, tm = _run_replicate(q, ep, dict(cfg, seed=cfg["seed"] + 5000 + r), live, log)
            iid.append({"replicate": r, "units": u, "false_units": f, "books": b, "false_books": fbk,
                        "timing": tm})
    finally:
        V.set_lane_selection_start(lane_start)
        V.set_epoch(ep)
    n_rep = sum(1 for x in per_rep if x["units"] > 0)
    ub = V.cp_upper(fu, units)
    iid_u = sum(x["units"] for x in iid)
    iid_f = sum(x["false_units"] for x in iid)
    rec = {**key, "n_null_books": int(books), "n_false_pass": int(fb), "n_units": int(units),
           "n_false_units": int(fu), "n_replicates": int(n_rep), "fp_ub95": float(ub), "method": METHOD,
           "budget": {"replicates": int(replicates), "cycles": int(cycles), "budget": int(budget),
                      "time_s": int(time_s), "workers": int(workers), "seed": int(seed),
                      "iid_replicates": int(iid_replicates)},
           "detail": {"per_replicate": per_rep, "n_trials": int(n_trials), "var_sr": var_sr, "n_eff": n_eff,
                      "bound": "one-sided 95%% Clopper-Pearson on dedup clusters (|rho|>%.2f) per replicate"
                               % cfg["cut"],
                      "max_ub": float(C.CALIBRATION_MAX_FP_UB), "min_replicates": int(C.CALIBRATION_MIN_REPLICATES),
                      "iid_null_reported_only": {"method": METHOD_IID, "per_replicate": iid,
                                                 "units": iid_u, "false_units": iid_f,
                                                 "fp_ub95": float(V.cp_upper(iid_f, iid_u))},
                      "multiplicity": "live epoch read budget (factor B) / alpha spending at m=1 on epoch 0"}}
    rec["passes_threshold"] = bool(ub <= float(C.CALIBRATION_MAX_FP_UB)
                                   and n_rep >= int(C.CALIBRATION_MIN_REPLICATES))
    if write:
        D.calibration_record(con_real, key, books, fb, n_units=units, n_false_units=fu, n_replicates=n_rep,
                             method=METHOD, budget=rec["budget"], detail=rec["detail"])
    con_real.close()
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--replicates", type=int, default=6)
    ap.add_argument("--iid-replicates", type=int, default=1)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--time", type=int, default=900)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--serial", action="store_true", help="in-process pool (no fork: tests / Windows)")
    ap.add_argument("--write", action="store_true", help="store the record in the shared store")
    ap.add_argument("--key-only", action="store_true",
                    help="print the calibration key of this environment and exit (no search, nothing written)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    os.environ.setdefault("MH_TF", a.lane)
    if os.environ["MH_TF"] != a.lane:
        raise SystemExit("MH_TF=%s but --lane %s" % (os.environ["MH_TF"], a.lane))
    from mh import mhconfig as C
    if a.write and not a.key_only and a.replicates < int(C.CALIBRATION_MIN_REPLICATES):
        # WP-J J1: calibrate() counts only replicates with units > 0 toward n_replicates and the
        # gate needs >= CALIBRATION_MIN_REPLICATES of them, so such a record can never open it
        print("refused: --write with --replicates %d < CALIBRATION_MIN_REPLICATES=%d (use the default 6)"
              % (a.replicates, int(C.CALIBRATION_MIN_REPLICATES)), file=sys.stderr)
        return 2
    rec = calibrate(a.lane, a.replicates, a.cycles, a.budget, a.time, a.workers, a.seed,
                    write=a.write and not a.key_only, serial=a.serial, iid_replicates=a.iid_replicates,
                    key_only=a.key_only)
    txt = json.dumps(rec, indent=1, default=str)
    print(txt)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
