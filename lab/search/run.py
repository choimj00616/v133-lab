"""Track-B search runner: enumerate a grammar, count every candidate in the ledger, evaluate on the selection
window only, keep per-candidate statistics and the bootstrap maxima.

    python -m lab.search.run --grammar G1 --workers 8 [--run-id ID] [--limit-signals N]

Order of operations (a crash costs trials, never hides them):
1. load the selection file (``lab.search.prepare``; refuses rows after the selection end) and check its snapshot
   against the store manifest;
2. copy the ledger to the backup directory, then ``record_trials`` every pending batch
   (``track='B'``, ``family='<grammar>'``, ``n_evals = signals x configurations``) before any is evaluated;
3. evaluate batches in worker processes (fork); each batch writes ``batch_XXXXX.npz``;
4. merge into ``results.feather`` + ``boot_max.npy`` + ``daily_top.npz`` (daily nets of candidates with
   ``t >= KEEP_T``).
A rerun with the same ``--run-id`` resumes: batches already recorded are not recorded again, batches already
written are not evaluated again.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lab import labcfg
from lab import ledger as L
from lab.search import fasteval as FE
from lab.search import features as F
from lab.search import features_fund as F2
from lab.search import grammar as GR
from lab.search import grammar as _g1
from lab.search import grammar_g2 as _g2
from lab.search import mstats as MS
from lab.search.prepare import load_selection, search_dir, selection_path

log = logging.getLogger(__name__)

MARKET = "us"
TRACK = "B"
RESULTS_NAME = "results.feather"   # not .parquet: the store manifest hashes every *.parquet under lab_data
KEEP_T = 2.0            # daily nets kept for clustering/confirmation when t >= KEEP_T
DEFAULT_CHUNK = 500     # signals per batch

_G: dict = {}           # per-process context (filled before fork)
#: grammar version -> (module, feature sets it needs)
GRAMMARS = {"G1": (_g1, ("F1",)), "G2": (_g2, ("F1", "F2"))}


def set_grammar(name: str) -> None:
    """Select the grammar module used by every function of this module (before fork)."""
    global GR
    if name not in GRAMMARS:
        raise ValueError(f"unknown grammar {name!r}")
    GR = GRAMMARS[name][0]


def backup_dir() -> Path:
    return Path(os.environ.get("LAB_BACKUP_DIR", str(labcfg.data_dir().parent / "backups")))


def code_commit() -> str:
    try:
        r = subprocess.run(["git", "-C", str(labcfg.REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                           text=True, check=True)
        dirty = subprocess.run(["git", "-C", str(labcfg.REPO_ROOT), "status", "--porcelain", "--", "lab"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return r.stdout.strip() + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def current_selection_file(market: str = MARKET) -> Path:
    from lab import store
    snap = store.read_manifest()["snapshot_id"]
    p = selection_path(market, snap)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run python -m lab.search.prepare (snapshot {snap[:12]})")
    return p


def build_context(sel_path: Path) -> dict:
    """Everything a worker needs (computed once in the parent, shared by fork)."""
    sel = load_selection(sel_path, MARKET)
    p = sel.panel
    r0 = int(np.searchsorted(p.dates, p.eval_start))
    d0 = min(FE.first_decision(r0, rb) for rb in GR.REBALANCES)
    cols = np.flatnonzero(sel.universe[d0:].any(axis=0))
    t0 = time.time()
    feats = F.compute_all(F.ctx_from_panel(p, cols, sel.hedge))
    if "F2" in GRAMMARS[GR.GRAMMAR_VERSION][1]:
        if sel.fund is None:
            raise RuntimeError(f"{sel_path} has no fundamental arrays (rebuild with lab.search.prepare)")
        f2 = F2.compute_all(sel.fund, sel.fund_cols, sel.financial, p.mcap, cols)
        if set(f2) & set(feats):
            raise RuntimeError("F1/F2 feature name clash")
        feats.update(f2)
    log.info("features: %d in %.1fs (U=%d)", len(feats), time.time() - t0, cols.size)
    blocks, raw, rank = {}, {}, {}
    for rb in GR.REBALANCES:
        bl = FE.build_blocks(p, sel.universe, sel.hedge, cols, rb, r0)
        blocks[rb] = bl
        raw[rb] = {n: FE.gather(bl, a) for n, a in feats.items()}
        rank[rb] = {n: GR.pct_rank(v) for n, v in raw[rb].items()}
    eval_dates = p.dates[r0:]
    T_e = eval_dates.size
    return {"blocks": blocks, "raw": raw, "rank": rank, "r0": r0, "eval_dates": eval_dates,
            "starts": MS.year_starts(eval_dates), "W": MS.stationary_counts(T_e), "sel_meta": sel.meta,
            "snapshot_id": p.snapshot_id, "T_e": T_e}


def eval_signals(sigs: list[str], ctx: dict) -> dict:
    """Evaluate signals x configurations; returns stats arrays, the bootstrap max and kept daily nets."""
    cfgs = GR.configs()
    nC = len(cfgs)
    T_e = ctx["T_e"]
    net = np.empty((len(sigs) * nC, T_e))
    net2 = np.empty_like(net)
    turn = np.empty_like(net)
    for i, s in enumerate(sigs):
        j = i * nC
        for rb in GR.REBALANCES:
            bl = ctx["blocks"][rb]
            V = GR.signal_values(s, ctx["raw"][rb], ctx["rank"][rb])
            out = FE.simulate(bl, V, GR.QS, GR.MODES)
            off = ctx["r0"] - bl.row0
            n = out.gross.shape[0]
            g, c = out.gross[:, off:], out.cost[:, off:]
            net[j:j + n] = g - c
            net2[j:j + n] = g - 2.0 * c
            turn[j:j + n] = out.turnover[:, off:]
            j += n
    if not np.all(np.isfinite(net)):
        raise ArithmeticError("non-finite daily net in a batch")
    st = MS.summarize(net, net2, turn, ctx["starts"])
    bm = MS.boot_max(net, st["se"], ctx["W"])
    keep = np.flatnonzero(st["t"] >= KEEP_T)
    return {"stats": st, "boot_max": bm, "keep_idx": keep, "keep_net": net[keep].astype(np.float32)}


def _worker(job: tuple[int, list[str], str]) -> int:
    bi, sigs, out_dir = job
    res = eval_signals(sigs, _G)
    tmp = Path(out_dir) / f"batch_{bi:05d}.tmp.npz"
    np.savez(tmp, boot_max=res["boot_max"], keep_idx=res["keep_idx"], keep_net=res["keep_net"],
             **{f"st_{k}": v for k, v in res["stats"].items()})
    tmp.replace(Path(out_dir) / f"batch_{bi:05d}.npz")
    return bi


def batch_hash(grammar_hash: str, bi: int, sigs: list[str]) -> str:
    h = hashlib.sha256()
    h.update(f"{TRACK}|{grammar_hash}|{bi}|".encode())
    h.update("\n".join(sigs).encode())
    h.update(json.dumps(GR.configs()).encode())
    return h.hexdigest()


def run(run_id: str, workers: int, chunk: int = DEFAULT_CHUNK, limit_signals: int | None = None,
        ledger: L.Ledger | None = None, sel_path: Path | None = None, grammar: str = "G1") -> Path:
    set_grammar(grammar)
    led = ledger or L.Ledger()
    sel_path = Path(sel_path) if sel_path else current_selection_file()
    run_dir = search_dir() / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    state_p = run_dir / "state.json"
    ghash = GR.grammar_hash()
    sigs = list(GR.signals())
    if limit_signals:
        sigs = sigs[:limit_signals]
    batches = [sigs[i:i + chunk] for i in range(0, len(sigs), chunk)]
    state = json.loads(state_p.read_text()) if state_p.exists() else {
        "run_id": run_id, "grammar": GR.GRAMMAR_VERSION, "grammar_hash": ghash, "n_signals": len(sigs),
        "chunk": chunk, "configs": [GR.config_key(*c) for c in GR.configs()], "recorded": [],
        "selection_file": str(sel_path), "created": _dt.datetime.now(_dt.timezone.utc).isoformat()}
    if state["grammar_hash"] != ghash or state["n_signals"] != len(sigs) or state["chunk"] != chunk:
        raise RuntimeError("run state was created with another grammar/limit/chunk; use a new --run-id")
    global _G
    _G = build_context(sel_path)
    state.update({"snapshot_id": _G["snapshot_id"], "n_eval_days": _G["T_e"],
                  "eval_first": str(_G["eval_dates"][0]), "eval_last": str(_G["eval_dates"][-1]),
                  "boot": {"n": MS.BOOT_N, "block": MS.BOOT_BLOCK, "seed": MS.BOOT_SEED}})
    # ---- count every pending batch in the ledger before evaluating any --------------------------------------
    pending_rec = [bi for bi in range(len(batches)) if bi not in set(state["recorded"])]
    if pending_rec:
        bdir = backup_dir()
        bdir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if labcfg.ledger_path().exists() and ledger is None:
            shutil.copy2(labcfg.ledger_path(), bdir / f"lab_ledger.pre_search_{run_id}_{stamp}.sqlite")
        commit = code_commit()
        for bi in pending_rec:
            n_evals = len(batches[bi]) * len(GR.configs())
            note = json.dumps({"run_id": run_id, "batch": bi, "grammar": GR.GRAMMAR_VERSION,
                               "grammar_hash": ghash, "code": commit, "snapshot": _G["snapshot_id"]},
                              sort_keys=True)
            led.record_trials(MARKET, TRACK, GR.GRAMMAR_VERSION, batch_hash(ghash, bi, batches[bi]), n_evals,
                              note=note)
            state["recorded"].append(bi)
            if bi % 20 == 0 or bi == pending_rec[-1]:
                state_p.write_text(json.dumps(state, indent=1))
        state_p.write_text(json.dumps(state, indent=1))
        log.info("ledger: recorded %d batches (%d candidates)", len(pending_rec),
                 sum(len(batches[b]) for b in pending_rec) * len(GR.configs()))
    todo = [bi for bi in range(len(batches)) if not (run_dir / f"batch_{bi:05d}.npz").exists()]
    log.info("evaluating %d/%d batches with %d workers", len(todo), len(batches), workers)
    t0 = time.time()
    jobs = [(bi, batches[bi], str(run_dir)) for bi in todo]
    if workers <= 1:
        for j in jobs:
            _worker(j)
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            for n_done, bi in enumerate(pool.imap_unordered(_worker, jobs), 1):
                if n_done % 10 == 0 or n_done == len(jobs):
                    el = time.time() - t0
                    log.info("batch %d done (%d/%d, %.0fs, eta %.0fs)", bi, n_done, len(jobs), el,
                             el / n_done * (len(jobs) - n_done))
    merge(run_dir, batches)
    state["finished"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    state_p.write_text(json.dumps(state, indent=1))
    return run_dir


def merge(run_dir: Path, batches: list[list[str]]) -> None:
    cfgs = [GR.config_key(*c) for c in GR.configs()]
    frames, maxes, keep_ids, keep_net = [], [], [], []
    base = 0
    for bi, sigs in enumerate(batches):
        with np.load(run_dir / f"batch_{bi:05d}.npz") as z:
            n = len(sigs) * len(cfgs)
            df = pd.DataFrame({k[3:]: z[k] for k in z.files if k.startswith("st_")})
            if len(df) != n:
                raise RuntimeError(f"batch {bi}: {len(df)} rows, expected {n}")
            df.insert(0, "signal", np.repeat(sigs, len(cfgs)))
            df.insert(1, "config", np.tile(cfgs, len(sigs)))
            df.insert(0, "cand", np.arange(base, base + n))
            frames.append(df)
            maxes.append(z["boot_max"])
            keep_ids.append(z["keep_idx"] + base)
            keep_net.append(z["keep_net"])
            base += n
    res = pd.concat(frames, ignore_index=True)
    res.to_feather(run_dir / RESULTS_NAME)
    bm = np.max(np.stack(maxes), axis=0)
    np.save(run_dir / "boot_max.npy", bm)
    np.savez(run_dir / "daily_top.npz", cand=np.concatenate(keep_ids), net=np.concatenate(keep_net))
    log.info("merged %d candidates; bootstrap 5%% critical t = %.3f", len(res), MS.critical_value(bm))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="track-B search runner (selection window only)")
    ap.add_argument("--grammar", default="G1", choices=sorted(GRAMMARS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--limit-signals", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rid = a.run_id or f"{a.grammar}_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    print(run(rid, a.workers, a.chunk, a.limit_signals, grammar=a.grammar))
    return 0


if __name__ == "__main__":
    sys.exit(main())
