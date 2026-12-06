"""Track C list ``US_P1`` extraction: simple factors on 2002-2011 only (``lab/CANDIDATES.md`` section 11).

Rules (written and committed 2026-11-29 before this module was run; owner approval the same day):

* Data: the current US selection file (``lab.search.prepare``), **cut at 2011-12-31 before anything is computed**
  (no row after ``TRAIN_END`` is loaded into the context), the ``us_wide`` constants (dollar-volume top 1000,
  costs_us, QQQ hedge, rebalances 5 / 21, beta window 60), evaluation days 2002-01-01 .. 2011-12-31.
* Library (fixed, enumerated before evaluation): for every base feature ``a`` of the us_wide F1 set: ``f:a``; for
  every unordered pair ``a < b``: ``add(f:a,f:b)`` and ``sub(f:a,f:b)`` (cross-sectional rank combinations; at
  most one operator, depth <= 2). Each at rb 5 and 21, q 0.1, mode ls. An expression whose train t is below
  ``-FLIP_T`` is also evaluated mirrored (``neg(...)``; a mirror can pass the gate only when the original's t is
  below -3, so nothing that could pass is skipped). Every evaluation is recorded in the ledger
  (``record_trials``, market us, track C, family ``P1``).
* Gate (train days): NW t >= ``GATE_T`` (per list, ``RULESETS``) at cost x1 and Sharpe at cost x2 > 0, under the panel's delisting returns
  (-30% for unknown reasons) **and** with every delisting return set to 0 (second context, gate survivors only).
* Selection: survivors ordered by train t (panel variant) descending, ties by key; a survivor is taken when its
  daily net return (train days, panel variant) has |rho| <= ``RHO_MAX`` with every taken one; stop at ``N_MAX``.
  Fewer than ``N_MIN`` taken: no list is written (the run reports that and stops).
* Weights: inverse volatility, ``w_i ∝ 1 / sd_i`` of the train daily net (panel variant), normalised to sum 1,
  stored as constants in the list.
* Output: ``lab/CANDIDATES_US_P1.json`` (one combined entry, evaluator ``lab.candidates3``) and a train-only report.

    python -m lab.search.simple run --list US_P1|US_P2 [--workers 2]   # writes the list (refuses if it exists)
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import logging
import multiprocessing as mp
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
# Per-list rule sets. US_P1 (2026-11-29, section 11): gate t >= 3 -> one uncorrelated survivor, no list.
# US_P2 (owner decision 2026-11-29 04:10 KST, section 11b, written before US_P2 ran): gate t >= 2, all else equal.
RULESETS = {"US_P1": {"gate_t": 3.0}, "US_P2": {"gate_t": 2.0}}
LIST_ID = "US_P1"
MARKET_SPEC = "us_wide"                  # lab.search.market.SPECS entry whose constants are used
TRAIN_START, TRAIN_END = "2002-01-01", "2011-12-31"
RBS = (5, 21)
Q, MODE = 0.1, "ls"
GATE_T = 3.0
FLIP_T = 2.5                              # always GATE_T - 0.5 (a mirror can pass only if the original t < -GATE_T)
RHO_MAX = 0.4
N_MAX, N_MIN = 5, 3
FAMILY = "P1"
ANCHOR = "2000-01-03"
PANEL_FIELDS = ("close", "open", "high", "low", "volume", "ret", "mcap", "tradable")


def library(names: list[str]) -> list[str]:
    """The fixed expression library (without rb/q/mode)."""
    names = sorted(names)
    out = [f"f:{a}" for a in names]
    for a, b in combinations(names, 2):
        out += [f"add(f:{a},f:{b})", f"sub(f:{a},f:{b})"]
    return out


def keys_for(exprs: list[str]) -> list[str]:
    return [f"{e}|rb{rb}|q{Q:g}|{MODE}" for e in exprs for rb in RBS]


def mirror(key: str) -> str:
    expr, rest = key.split("|", 1)
    return f"neg({expr})|{rest}"


def greedy(order: list[str], net: dict[str, np.ndarray], rho_max: float = RHO_MAX, n_max: int = N_MAX) -> list[str]:
    """Take keys in ``order`` while |corr| with every taken key <= rho_max (daily net, same days)."""
    taken: list[str] = []
    for k in order:
        x = net[k]
        ok = True
        for j in taken:
            r = float(np.corrcoef(x, net[j])[0, 1])
            if not np.isfinite(r) or abs(r) > rho_max:
                ok = False
                break
        if ok:
            taken.append(k)
            if len(taken) >= n_max:
                break
    return taken


def inverse_vol_weights(nets: list[np.ndarray]) -> list[float]:
    inv = np.array([1.0 / float(np.std(x, ddof=1)) for x in nets])
    w = inv / inv.sum()
    return [float(v) for v in w]


def _cut(panel, hedge, end: str):
    n = int(np.searchsorted(panel.dates, np.datetime64(end, "D"), side="right"))
    p = dataclasses.replace(panel, dates=panel.dates[:n], meta=dict(panel.meta), eval_start=None, eval_end=None,
                            **{f: getattr(panel, f)[:n] for f in PANEL_FIELDS})
    return p, np.asarray(hedge)[:n]


def train_context(delist_zero: bool = False):
    """us_wide context on the selection file cut at TRAIN_END (rows after it are never loaded)."""
    from lab.candidates2 import delist_zero as dz
    from lab.costs_us import DEFAULT_COSTS
    from lab.search import fasteval as FE
    from lab.search import features as F1
    from lab.search import market as MK
    from lab.search.prepare import load_selection, search_dir
    from lab.search.run import current_selection_file
    from lab.universe import HEDGE_SID
    sp = MK.SPECS[MARKET_SPEC]
    assert sp["train_end"] == TRAIN_END and sp["eval_start"] == TRAIN_START and tuple(sp["rebalances"]) == RBS
    path = current_selection_file()
    sel = load_selection(path, "us")
    p, hedge = _cut(sel.panel, sel.hedge, TRAIN_END)
    assert str(p.dates[0]) == ANCHOR, p.dates[0]
    del sel
    if delist_zero:
        p = dz(p)
    dvu = {**MK.DV_UNIVERSE, "n": int(sp["universe_n"])}
    uni = MK.dv_universe(p, exclude_sids=(HEDGE_SID,), **dvu)
    r0 = int(np.searchsorted(p.dates, np.datetime64(TRAIN_START, "D")))
    d0 = min(FE.first_decision(r0, rb, sp["beta_window"]) for rb in RBS)
    cols = np.flatnonzero(uni[d0:].any(axis=0))
    t0 = time.time()
    feats = F1.compute_all(F1.ctx_from_panel(p, cols, hedge))
    log.info("train features: %d in %.0fs (U=%d, last day %s, delist_zero=%s)", len(feats), time.time() - t0,
             cols.size, p.dates[-1], delist_zero)
    ctx = MK.MarketCtx(market=MARKET_SPEC, snapshot_id=p.snapshot_id, panel=p, universe=uni, hedge=hedge,
                       costs=DEFAULT_COSTS, cols=cols, r0=r0, rebalances=RBS, beta_window=sp["beta_window"],
                       search_dir=search_dir(), meta={"universe": f"dollar-volume top {dvu['n']}", **dvu,
                                                      "selection_file": str(path), "cut": TRAIN_END})
    ctx = MK._finish(ctx, feats, p.dates[r0:])
    assert ctx.eval_days[-1] <= np.datetime64(TRAIN_END, "D") and ctx.train_days == ctx.eval_days.size
    return ctx


def evaluate(ctx, keys: list[str], workers: int) -> dict[str, tuple]:
    from lab.search import gp as GP
    from lab.search import mstats as MS
    GP._CTX = ctx
    chunks = [c for c in (keys[i::max(1, workers)] for i in range(max(1, workers))) if c]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(GP._eval_chunk, chunks)
    else:
        res = [GP._eval_chunk(c) for c in chunks]
    order = [k for c in chunks for k in c]
    net = np.concatenate([r[0] for r in res])
    net2 = np.concatenate([r[1] for r in res])
    turn = np.concatenate([r[2] for r in res])
    with np.errstate(invalid="ignore", divide="ignore"):
        t = net.mean(axis=1) / MS.nw_se(net)
    sr2 = MS.sharpe(net2)
    sr = MS.sharpe(net)
    return {k: (net[i], float(t[i]), float(sr[i]), float(sr2[i]), float(turn[i])) for i, k in enumerate(order)}


def module_sha() -> str:
    return hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()


def _passes(r) -> bool:
    return np.isfinite(r[1]) and r[1] >= GATE_T and np.isfinite(r[3]) and r[3] > 0


def use_rules(list_id: str) -> None:
    global LIST_ID, GATE_T, FLIP_T
    LIST_ID = list_id
    GATE_T = float(RULESETS[list_id]["gate_t"])
    FLIP_T = GATE_T - 0.5


def cmd_run(workers: int) -> int:
    from lab import ledger as L
    out_list = REPO_ROOT / "lab" / f"CANDIDATES_{LIST_ID}.json"
    if out_list.exists():
        print(f"REFUSED: {out_list} exists (the extraction runs once)", file=sys.stderr)
        return 2
    dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "lab"], capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        print("REFUSED: lab/ has uncommitted changes (the rules must be committed before the run)", file=sys.stderr)
        return 2
    commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    led = L.Ledger()
    t_start = time.time()
    ctx = train_context(False)
    names = sorted(ctx.feats[RBS[0]])
    exprs = library(names)
    keys = keys_for(exprs)
    log.info("library: %d expressions, %d keys", len(exprs), len(keys))
    res = evaluate(ctx, keys, workers)
    led.record_trials("us", "C", FAMILY, hashlib.sha256("\n".join(keys).encode()).hexdigest(), len(keys),
                      note=json.dumps({"list": LIST_ID, "step": "library", "code": module_sha()[:16],
                                       "commit": commit[:12]}))
    flips = [mirror(k) for k, r in res.items() if np.isfinite(r[1]) and r[1] < -FLIP_T]
    if flips:
        res.update(evaluate(ctx, flips, workers))
        led.record_trials("us", "C", FAMILY, hashlib.sha256("\n".join(flips).encode()).hexdigest(), len(flips),
                          note=json.dumps({"list": LIST_ID, "step": "mirror", "code": module_sha()[:16]}))
    gate1 = sorted((k for k, r in res.items() if _passes(r)), key=lambda k: (-res[k][1], k))
    log.info("evaluated %d (+%d mirrors); gate (panel delisting) %d", len(keys), len(flips), len(gate1))
    del ctx
    zres = {}
    if gate1:
        zctx = train_context(True)
        zres = evaluate(zctx, gate1, workers)
        led.record_trials("us", "C", FAMILY, hashlib.sha256(("zero\n" + "\n".join(gate1)).encode()).hexdigest(),
                          len(gate1), note=json.dumps({"list": LIST_ID, "step": "delist_zero_gate",
                                                       "code": module_sha()[:16]}))
        del zctx
    gate = [k for k in gate1 if _passes(zres[k])]
    taken = greedy(gate, {k: res[k][0] for k in gate})
    rep = {"list": LIST_ID, "code_commit": commit, "module_sha256": module_sha(), "train": [TRAIN_START, TRAIN_END],
           "n_features": len(names), "n_expressions": len(exprs), "n_keys": len(keys), "n_mirrors": len(flips),
           "n_gate_panel": len(gate1), "n_gate_both": len(gate), "taken": taken, "seconds": round(time.time() - t_start),
           "rules": {"GATE_T": GATE_T, "FLIP_T": FLIP_T, "RHO_MAX": RHO_MAX, "N_MAX": N_MAX, "N_MIN": N_MIN, "Q": Q, "MODE": MODE,
                     "RBS": list(RBS), "weights": "inverse volatility of train daily net"},
           "top_gate": [{"key": k, "t": res[k][1], "sharpe": res[k][2], "sharpe_x2": res[k][3],
                         "t_delist_zero": zres[k][1]} for k in gate[:50]]}
    from lab import labcfg
    rep_dir = labcfg.data_dir() / "reports"
    if len(taken) < N_MIN:
        rep["result"] = f"only {len(taken)} uncorrelated survivors (< {N_MIN}): no list written"
        (rep_dir / f"track_c_{LIST_ID}_extraction.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(rep["result"])
        return 0
    from lab.search import mstats as MS
    nets = [res[k][0] for k in taken]
    w = inverse_vol_weights(nets)
    rho = np.corrcoef(np.vstack(nets))
    comb = sum(wi * x for wi, x in zip(w, nets))
    rep["correlation_train"] = rho.round(4).tolist()
    rep["weights"] = w
    rep["combined_train"] = {"t": float(comb.mean() / MS.nw_se(comb[None])[0]),
                             "sharpe": float(MS.sharpe(comb[None])[0])}
    sleeves = [{"key": k, "kind": "gp", "weight": wi, "train_t": res[k][1], "train_t_delist_zero": zres[k][1],
                "train_sharpe": res[k][2], "train_sharpe_x2": res[k][3], "train_turnover_row": res[k][4]}
               for k, wi in zip(taken, w)]
    doc = {"list": LIST_ID, "market": "us", "evaluator": "lab.candidates3", "anchor": ANCHOR,
           "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "rule": f"lab/CANDIDATES.md section 11 (lab.search.simple, train 2002-2011 only, gate t >= {GATE_T:g})",
           "extraction": {"code_commit": commit, "module_sha256": module_sha(), "n_keys": len(keys),
                          "n_mirrors": len(flips), "n_gate_both": len(gate),
                          "snapshot_id": str(train_snapshot_id())},
           "K_prior_lists": {"K": 4, "lists": ["US_C1 (4)"]},
           "entries": [{"id": f"{LIST_ID}-01", "kind": "combo", "universe": "us_dv_top1000",
                        "name": f"{len(taken)} uncorrelated simple factors, inverse-vol (train) weights",
                        "weights": "inverse_vol_train", "sleeves": sleeves}]}
    out_list.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    (rep_dir / f"track_c_{LIST_ID}_extraction.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({"taken": taken, "weights": w, "combined_train": rep["combined_train"]}, indent=1))
    return 0


def train_snapshot_id() -> str:
    from lab import store
    return store.read_manifest()["snapshot_id"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.search.simple")
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--list", default="US_P1", choices=sorted(RULESETS))
    a = ap.parse_args(argv)
    use_rules(a.list)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return cmd_run(a.workers)


if __name__ == "__main__":
    raise SystemExit(main())
