"""G4: walk-forward ridge combination of all base features (track B), one fixed grid per market, selection data only.

    python -m lab.search.combo --market us_long|us|crypto [--workers 3]

Model. On each rebalance grid, for decision block ``b``: ``X_b`` = member percentile ranks of every base feature
minus 1/2 (NaN -> 0, i.e. neutral), ``y_b`` = member percentile rank of the block's holding-period total return minus
1/2 (growth from the execution close ``e_b`` to ``e_b + rb``, from ``fasteval.Blocks.G``). Block ``b``'s target is
known at the close of row ``e_b + rb = t_{b+1} + 1``, so a model used at decision ``c`` may only use blocks
``b <= c - 2`` (tested). Pooled ridge ``beta = (A + lam * tr(A)/K * I)^-1 X'y`` over the blocks of the window
(expanding, or the last ``W`` blocks = 3 years), refitted every ``REFIT_DAYS`` days and held in between.
No prediction before ``MIN_TRAIN_DAYS`` of training blocks exist. The prediction ``X_c beta`` is the signal of
block ``c`` (portfolio accounting = ``fasteval.simulate``, identical to ``run_backtest``).

Grid (fixed, enumerated, counted before evaluation): lam in {1e-3, 1e-2, 1e-1, 1, 10} x window {expanding, 3y} x
rebalance x q {0.1, 0.2, 0.3} x mode {ls, lh}. Gate: NW t of daily net over the *gate days* (``GATE[market]``:
walk-forward predictions exist and the days lie in the selection window), max-t stationary bootstrap over the
grid (non-adaptive, so valid), family alpha ``ALPHA[market]`` (US G4 0.5% split 0.25% us_long + 0.25% us;
crypto 1.25%). Survivor rule otherwise as SEARCH_B section 5 on the gate days.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import inspect
import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lab import labcfg
from lab.search import fasteval as FE
from lab.search import market as MK
from lab.search import mstats as MS

log = logging.getLogger(__name__)

TRACK, FAMILY = "B", "G4"
LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
WINDOWS = ("exp", "3y")
QS = (0.1, 0.2, 0.3)
MODES = ("ls", "lh")
REFIT_DAYS = {"us": 63, "us_long": 63, "crypto": 91, "crypto_wide": 91}   # trading days (crypto: calendar)
MIN_TRAIN_DAYS = {"us": 504, "us_long": 504, "crypto": 365, "crypto_wide": 365}
YEAR_DAYS = {"us": 252, "us_long": 252, "crypto": 365, "crypto_wide": 365}
ROWS_PER_DAY = {"us": 1, "us_long": 1, "crypto": 6, "crypto_wide": 6}
GATE = {"us_long": "2012-01-01", "us": "2014-01-01", "crypto": "2023-01-01", "crypto_wide": "2023-01-01"}
ALPHA = {"us_long": 0.0025, "us": 0.0025, "crypto": 0.0125, "crypto_wide": 0.0125}

_CTX: MK.MarketCtx | None = None
_DESIGN: dict = {}


def design(ctx: MK.MarketCtx, rb: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X (B, M, K), y (B, M), valid (B, M)) on grid ``rb``; slots follow ``Blocks.members``."""
    bl = ctx.blocks[rb]
    names = sorted(ctx.ranks[rb])
    B, M = bl.members.shape
    pad = np.full((B, 1), np.nan)
    X = np.empty((B, M, len(names)))
    for k, n in enumerate(names):
        X[:, :, k] = np.concatenate([ctx.ranks[rb][n], pad], axis=1)[np.arange(B)[:, None], bl.members]
    X = np.where(np.isfinite(X), X - 0.5, 0.0)
    g = bl.G[np.arange(B), bl.lens]                                     # growth over the block, (B, M)
    slot_ok = bl.members < bl.U
    full = bl.lens == bl.rb
    raw = np.where(slot_ok & full[:, None], g - 1.0, np.nan)
    import lab.search.gp as GP
    y = GP._avg_rank_rows(raw) - 0.5
    valid = np.isfinite(y)
    return X, np.where(valid, y, 0.0), valid


def predictions(ctx: MK.MarketCtx, rb: int, lam: float, window: str) -> np.ndarray:
    """(B, M) walk-forward predictions (NaN where no model yet / not a member)."""
    key = (rb,)
    if key not in _DESIGN:
        X, y, v = design(ctx, rb)
        Xv = X * v[:, :, None]
        A = np.einsum("bmk,bmj->bkj", Xv, Xv)                          # per-block normal equations
        c = np.einsum("bmk,bm->bk", Xv, y)
        _DESIGN[key] = (X, np.cumsum(A, axis=0), np.cumsum(c, axis=0))
    X, CA, Cc = _DESIGN[key]
    B, M, K = X.shape
    bl = ctx.blocks[rb]
    m = ctx.market
    bdays = rb / ROWS_PER_DAY[m]                                         # days per block
    win = None if window == "exp" else int(round(3 * YEAR_DAYS[m] / bdays))
    every = max(1, int(round(REFIT_DAYS[m] / bdays)))
    min_blocks = int(round(MIN_TRAIN_DAYS[m] / bdays))
    out = np.full((B, M), np.nan)
    beta = None
    for cblk in range(B):
        last = cblk - 2                                                  # newest block whose target is known
        if last + 1 >= min_blocks and (beta is None or cblk % every == 0):
            lo = -1 if win is None else max(-1, last - win)
            A = CA[last] - (CA[lo] if lo >= 0 else 0.0)
            cc = Cc[last] - (Cc[lo] if lo >= 0 else 0.0)
            tr = np.trace(A) / K
            if tr > 0:
                beta = np.linalg.solve(A + lam * tr * np.eye(K), cc)
        if beta is not None:
            out[cblk] = X[cblk] @ beta
    out[bl.members >= bl.U] = np.nan
    return out


def grid() -> list[tuple[int, float, str, float, str]]:
    return [(rb, lam, w, q, m) for rb in _CTX.rebalances for lam in LAMS for w in WINDOWS for q in QS for m in MODES]


def cand_key(c) -> str:
    rb, lam, w, q, m = c
    return f"ridge|lam{lam:g}|{w}|rb{rb}|q{q:g}|{m}"


def _eval_model(job: tuple[int, float, str]) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    rb, lam, w = job
    ctx = _CTX
    V = predictions(ctx, rb, lam, w)
    bl = ctx.blocks[rb]
    out = FE.simulate(bl, V, QS, MODES, costs=ctx.costs)
    off = ctx.r0 - bl.row0
    res = []
    for iq, q in enumerate(QS):
        for im, m in enumerate(MODES):
            ci = iq * len(MODES) + im
            g, cst = out.gross[ci, off:], out.cost[ci, off:]
            net = MK.daily(ctx, (g - cst)[None, :])[0]
            net2 = MK.daily(ctx, (g - 2 * cst)[None, :])[0]
            res.append((cand_key((rb, lam, w, q, m)), net, net2, float(out.turnover[ci, off:].mean())))
    return res


def code_hash() -> str:
    from lab.search import features, features_crypto, features_fund, fund, gp
    h = hashlib.sha256()
    for mod in (sys.modules[__name__], FE, MK, MS, gp, features, features_fund, features_crypto, fund):
        h.update(inspect.getsource(mod).encode("utf-8"))
    return h.hexdigest()


def run(market: str, workers: int, ctx: MK.MarketCtx | None = None, ledger=None, run_id: str | None = None) -> Path:
    global _CTX
    _CTX = ctx or MK.context(market)
    _DESIGN.clear()
    run_id = run_id or f"G4_{market}_{_dt.datetime.now():%Y%m%d}"
    run_dir = _CTX.search_dir / "runs" / run_id
    if (run_dir / "results.feather").exists():
        raise RuntimeError(f"{run_dir} already finished: a fixed grid is run once")
    run_dir.mkdir(parents=True, exist_ok=True)
    cands = grid()
    keys = [cand_key(c) for c in cands]
    gate0 = np.datetime64(GATE[market], "D")
    gmask = _CTX.eval_days >= gate0
    state = {"run_id": run_id, "grammar": FAMILY, "market": market, "code_hash": code_hash(),
             "snapshot_id": _CTX.snapshot_id, "n_candidates": len(keys), "gate_first": str(_CTX.eval_days[gmask][0]),
             "gate_last": str(_CTX.eval_days[-1]), "n_gate_days": int(gmask.sum()), "alpha": ALPHA[market],
             "boot": {"n": MS.BOOT_N, "block": MS.BOOT_BLOCK, "seed": MS.BOOT_SEED}, "created": _dt.datetime.now(
                 _dt.timezone.utc).isoformat(timespec="seconds")}
    (run_dir / "state.json").write_text(json.dumps(state, indent=1))
    if ledger is None:
        from lab import ledger as L
        ledger = MK.crypto_ledger() if market.startswith("crypto") else L.Ledger()
        bdir = Path(os.environ.get("LAB_BACKUP_DIR", str(labcfg.data_dir().parent / "backups")))
        bdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(labcfg.ledger_path(), bdir / f"lab_ledger.pre_{run_id}_{_dt.datetime.now():%H%M%S}.sqlite")
    h = hashlib.sha256("\n".join(keys).encode()).hexdigest()
    ledger.record_trials(MK.ledger_market(market), TRACK, FAMILY, h, len(keys),
                         note=json.dumps({"run_id": run_id, "code": state["code_hash"][:16]}))   # before evaluation
    jobs = sorted({(rb, lam, w) for rb, lam, w, _, _ in cands})
    t0 = time.time()
    if workers > 1:
        for rb in _CTX.rebalances:                                       # build designs before fork (shared)
            predictions(_CTX, rb, LAMS[0], WINDOWS[0])
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(_eval_model, jobs)
    else:
        parts = [_eval_model(j) for j in jobs]
    rows = [r for p in parts for r in p]
    order = {k: i for i, k in enumerate(keys)}
    rows.sort(key=lambda r: order[r[0]])
    net = np.stack([r[1] for r in rows])[:, gmask]
    net2 = np.stack([r[2] for r in rows])[:, gmask]
    turn = np.array([r[3] for r in rows])
    starts = MS.year_starts(_CTX.eval_days[gmask])
    st = MS.summarize(net, net2, np.repeat(turn[:, None], 2, axis=1), starts)
    W = MS.stationary_counts(int(gmask.sum()))
    bm = MS.boot_max(net, st["se"], W)
    crit = MS.critical_value(bm, alpha=ALPHA[market])
    df = pd.DataFrame({"key": [r[0] for r in rows], **{k: st[k] for k in ("t", "sr", "sr_x2", "pos_years",
                                                                           "ann_ret", "turnover")}})
    df["passes_screen"] = (df["t"] >= crit) & (df["sr_x2"] > 0) & (df["pos_years"] >= 0.6)
    df.to_feather(run_dir / "results.feather")
    np.save(run_dir / "boot_max.npy", bm)
    np.savez(run_dir / "daily.npz", keys=np.array(df["key"]), net=net.astype(np.float32),
             days=_CTX.eval_days[gmask].astype(str))
    state.update({"finished": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "critical_t": crit,
                  "seconds": round(time.time() - t0), "n_pass": int(df["passes_screen"].sum()),
                  "best": df.sort_values("t", ascending=False).head(5).to_dict("records")})
    (run_dir / "state.json").write_text(json.dumps(state, indent=1, default=float))
    log.info("%s: %d candidates, critical t %.2f, best t %.2f, passes %d", run_id, len(keys), crit,
             float(df["t"].max()), state["n_pass"])
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="G4 walk-forward ridge combination (selection data only)")
    ap.add_argument("--market", required=True, choices=sorted(GATE))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(run(a.market, a.workers, run_id=a.run_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
