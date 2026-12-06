"""G3: genetic-programming search daemon for track B (one process per market), selection window only.

    python -m lab.search.gp --market us|crypto --run-id G3_us_20261128 --workers 3 [--pop 600 --offspring 400]

Genome = expression tree over the market's base features + portfolio genes (rebalance, q, mode).
Every node works on (B, U) arrays on one rebalance grid (B decision rows, U union columns; NaN = not a member):

* leaf ``f:<name>``  member percentile rank of the base feature at the decision row
* unary  ``neg`` (-x), ``ext`` (|rank(x) - 1/2|), ``d1/d2/d4`` (x - x k decision rows earlier),
         ``m2/m4`` (mean of x over the last k decision rows, current included)
* binary ``add/sub`` (rank(a) +- rank(b)), ``mul`` ((rank(a)-1/2)(rank(b)-1/2)), ``max/min`` of ranks,
         ``chi/clo`` (rank(b) among members with rank(a) > 1/2 / <= 1/2; others NaN)
Time-series operators look back on the same grid only (rows <= t): causal by construction (tested).

Fitness = Newey-West t of daily net returns on the *training* days (selection days <= ``SPECS[m]['train_end']``)
minus ``0.03`` per node. **Gate statistic = t on the test days** (the selection days after ``train_end``, never used
by fitness, diversity filter or survival): the bootstrap max over every G3 candidate of the market is computed on
the test days (``boot_max_test.npy``), at family alpha ``ALPHA[market]`` (US: 0.025, the other 0.025 belongs to the
G1/G2 family; crypto: 0.05). Amended 2026-11-28 15:30 KST: the first version gated on the full window, which
includes the training days the search optimises (train t ~7 vs test t ~1 measured) -- invalid for adaptive search.

Per generation: offspring are deduplicated against everything this run has seen, **recorded in the ledger before
they are evaluated** (track ``B``, family ``G3``), evaluated in worker processes, then (mu + lambda) survival with a
return-correlation filter (|rho| > 0.95 to a better survivor -> dropped) keeps the population diverse.
Checkpoint after every generation; SIGTERM finishes the current generation and exits 0; restart resumes.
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
import random
import resource
import shutil
import signal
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

TRACK, FAMILY = "B", "G3"
QS = (0.1, 0.2, 0.3)
MODES = ("ls", "lh")
UNARY = ("neg", "ext", "d1", "d2", "d4", "m2", "m4")
BINARY = ("add", "sub", "mul", "max", "min", "chi", "clo")
MAX_DEPTH, MAX_NODES = 5, 15
NODE_PENALTY = 0.03
KEEP_T = 3.0
KEEP_T_TEST = 2.0
TOP_KEEP = 500
# Family alpha, fixed 2026-11-28 before any result of the families it names. US 5% = G1/G2 2.5% (finished) +
# G3 0.5% + G3L 0.5% + G4 0.5% + wide-universe G3L 0.5% + wide G4 0.5%; crypto 5% = G3 / G4 / wide G3 / wide G4
# at 1.25% each. Keys are engine markets.
ALPHA = {"us": 0.005, "us_long": 0.005, "crypto": 0.0125, "crypto_wide": 0.0125,
         "us_wide": None, "crypto_xwide": None}          # None: propose-only, no track-B pass (critical t = inf)
FAMILY_BY_MARKET = {"us": "G3", "crypto": "G3", "us_long": "G3L", "crypto_wide": "G3W", "us_wide": "G3UW",
                    "crypto_xwide": "G3X"}
RHO_DUP = 0.95

_CTX: MK.MarketCtx | None = None


# ------------------------------------------------------------------------------------------------ trees
def to_str(n) -> str:
    if n[0] == "f":
        return f"f:{n[1]}"
    return f"{n[0]}(" + ",".join(to_str(c) for c in n[1:]) + ")"


def parse(s: str):
    s = s.strip()
    if s.startswith("f:"):
        return ("f", s[2:])
    op, rest = s.split("(", 1)
    rest = rest[:-1]
    args, depth, cur = [], 0, ""
    for ch in rest:
        if ch == "," and depth == 0:
            args.append(cur); cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    args.append(cur)
    return (op, *[parse(a) for a in args])


def size(n) -> int:
    return 1 if n[0] == "f" else 1 + sum(size(c) for c in n[1:])


def depth(n) -> int:
    return 1 if n[0] == "f" else 1 + max(depth(c) for c in n[1:])


def subtrees(n, path=()):
    yield path, n
    if n[0] != "f":
        for i, c in enumerate(n[1:], 1):
            yield from subtrees(c, path + (i,))


def replace_at(n, path, new):
    if not path:
        return new
    i = path[0]
    lst = list(n)
    lst[i] = replace_at(n[i], path[1:], new)
    return tuple(lst)


def random_tree(rng: random.Random, names: list[str], max_d: int):
    if max_d <= 1 or rng.random() < 0.3:
        return ("f", rng.choice(names))
    if rng.random() < 0.35:
        return (rng.choice(UNARY), random_tree(rng, names, max_d - 1))
    return (rng.choice(BINARY), random_tree(rng, names, max_d - 1), random_tree(rng, names, max_d - 1))


def valid(n) -> bool:
    return size(n) <= MAX_NODES and depth(n) <= MAX_DEPTH


# ------------------------------------------------------------------------------------------------ evaluation
def _avg_rank_rows(v: np.ndarray) -> np.ndarray:
    """Row-wise average percentile rank of finite values of ``v`` (B, M); NaN stays NaN."""
    B, M = v.shape
    fin = np.isfinite(v)
    n = fin.sum(axis=1)
    big = np.where(fin, v, np.inf)
    order = np.argsort(big, axis=1)                             # tie order is irrelevant for average ranks
    sv = np.take_along_axis(big, order, axis=1)
    pos = np.broadcast_to(np.arange(M), (B, M))
    new_grp = np.ones((B, M), dtype=bool)
    new_grp[:, 1:] = sv[:, 1:] != sv[:, :-1]
    first = np.maximum.accumulate(np.where(new_grp, pos, 0), axis=1)
    is_last = np.ones((B, M), dtype=bool)
    is_last[:, :-1] = new_grp[:, 1:]
    last = np.minimum.accumulate(np.where(is_last, pos, M)[:, ::-1], axis=1)[:, ::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = ((first + last) / 2.0 + 1.0) / np.maximum(n, 1)[:, None]
    out = np.empty((B, M))
    np.put_along_axis(out, order, np.where(pos < n[:, None], pct, np.nan), axis=1)
    return out


_SLOTS: dict = {}


def _slots(member: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(B, Mmax) column index of each row's members (padded) and its validity mask; cached per member array."""
    k = id(member)
    hit = _SLOTS.get(k)
    if hit is not None and hit[2] is member:
        return hit[0], hit[1]
    cnt = member.sum(axis=1)
    Mm = max(1, int(cnt.max()))
    idx = np.argsort(~member, axis=1, kind="stable")[:, :Mm]
    ok = np.arange(Mm)[None, :] < cnt[:, None]
    _SLOTS[k] = (idx, ok, member)
    return idx, ok


def _rank(x: np.ndarray, member: np.ndarray | None = None) -> np.ndarray:
    """Row-wise average percentile rank of finite values (NaN stays NaN); equals
    ``pd.DataFrame(x).rank(axis=1, method='average', pct=True)`` (tested). With ``member`` only member columns are
    ranked (others must be NaN), which is much cheaper when few columns are members."""
    x = np.asarray(x, dtype=float)
    if member is None:
        return _avg_rank_rows(x)
    idx, ok = _slots(member)
    v = np.where(ok, np.take_along_axis(x, idx, axis=1), np.nan)
    r = _avg_rank_rows(v)
    out = np.full(x.shape, np.nan)
    rows = np.broadcast_to(np.arange(x.shape[0])[:, None], idx.shape)
    out[rows[ok], idx[ok]] = r[ok]
    return out


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[k:] = x[:-k]
    return out


_MEMO: dict = {}
MEMO_MAX_BYTES = 400 * 2 ** 20


def _ranked(n, R, member) -> np.ndarray:
    """Member rank of a child's value; a leaf already is a member rank (no recomputation)."""
    if n[0] == "f":
        return R[n[1]]
    return _rank(np.where(member, eval_tree(n, R, member), np.nan), member)


def eval_tree(n, R: dict[str, np.ndarray], member: np.ndarray) -> np.ndarray:
    """(B, U) values of tree ``n`` on one grid (``R`` = member ranks of base features). Internal nodes are memoised
    per process (keyed by grid and subtree text; offspring share most subtrees)."""
    op = n[0]
    if op == "f":
        return R[n[1]]
    mk = (id(R), to_str(n))
    hit = _MEMO.get(mk)
    if hit is not None:
        return hit
    v = _eval_node(n, R, member)
    v.setflags(write=False)
    if sum(a.nbytes for a in _MEMO.values()) + v.nbytes > MEMO_MAX_BYTES:
        _MEMO.clear()
    _MEMO[mk] = v
    return v


def _eval_node(n, R: dict[str, np.ndarray], member: np.ndarray) -> np.ndarray:
    op = n[0]
    if op in UNARY:
        x = eval_tree(n[1], R, member)
        with np.errstate(invalid="ignore"):
            if op == "neg":
                return -x
            if op == "ext":
                return np.abs(_rank(np.where(member, x, np.nan), member) - 0.5)
            if op in ("d1", "d2", "d4"):
                return x - _shift(x, int(op[1]))
            k = int(op[1])
            acc = x.copy()
            for j in range(1, k):
                acc = acc + _shift(x, j)
            return acc / k
    a = _ranked(n[1], R, member)
    b = _ranked(n[2], R, member)
    with np.errstate(invalid="ignore"):
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return (a - 0.5) * (b - 0.5)
        if op == "max":
            return np.where(np.isfinite(a) & np.isfinite(b), np.maximum(a, b), np.nan)
        if op == "min":
            return np.where(np.isfinite(a) & np.isfinite(b), np.minimum(a, b), np.nan)
        if op == "chi":
            return np.where(a > 0.5, b, np.nan)
        if op == "clo":
            return np.where(a <= 0.5, b, np.nan)
    raise ValueError(f"unknown op {op!r}")


def key(g: dict) -> str:
    return f"{to_str(g['tree'])}|rb{g['rb']}|q{g['q']:g}|{g['mode']}"


def from_key(k: str) -> dict:
    expr, rb, q, mode = k.rsplit("|", 3)
    return {"tree": parse(expr), "rb": int(rb[2:]), "q": float(q[1:]), "mode": mode}


def simulate_key(ctx: MK.MarketCtx, k: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Daily (net, net at cost x2) over the evaluation days and mean row turnover for one candidate key."""
    g = from_key(k)
    bl = ctx.blocks[g["rb"]]
    Vd = eval_tree(g["tree"], ctx.ranks[g["rb"]], ctx.member[g["rb"]])
    Vd = np.where(ctx.member[g["rb"]], Vd, np.nan)
    V = np.concatenate([Vd, np.full((Vd.shape[0], 1), np.nan)], axis=1)[np.arange(bl.dec.size)[:, None], bl.members]
    try:
        out = FE.simulate(bl, V, (g["q"],), (g["mode"],), costs=ctx.costs)
    except ArithmeticError:                       # NAV <= 0 inside a block: run_backtest refuses it too
        nan = np.full(ctx.eval_days.size, np.nan)  # counted as evaluated, excluded from fitness and bootstrap
        return nan, nan.copy(), float("nan")
    off = ctx.r0 - bl.row0
    gr, c = out.gross[:, off:], out.cost[:, off:]
    net = MK.daily(ctx, gr - c)[0]
    net2 = MK.daily(ctx, gr - 2.0 * c)[0]
    return net, net2, float(out.turnover[0, off:].mean())


def _eval_chunk(keys: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(keys)
    T = _CTX.eval_days.size
    net = np.zeros((n, T))
    net2 = np.zeros((n, T))
    turn = np.zeros(n)
    for i, k in enumerate(keys):
        net[i], net2[i], turn[i] = simulate_key(_CTX, k)
    return net, net2, turn


# ------------------------------------------------------------------------------------------------ operators
def mutate(rng: random.Random, g: dict, names: list[str], rbs: tuple[int, ...]) -> dict:
    g = dict(g)
    r = rng.random()
    t = g["tree"]
    paths = list(subtrees(t))
    if r < 0.15:
        g["rb"], g["q"], g["mode"] = rng.choice(rbs), rng.choice(QS), rng.choice(MODES)
        return g
    path, sub = rng.choice(paths)
    if r < 0.45:
        new = random_tree(rng, names, max(1, MAX_DEPTH - len(path)))
    elif r < 0.75:                                                 # point mutation
        if sub[0] == "f":
            new = ("f", rng.choice(names))
        elif sub[0] in UNARY:
            new = (rng.choice(UNARY), sub[1])
        else:
            new = (rng.choice(BINARY), sub[1], sub[2])
    elif r < 0.85:                                                 # hoist
        g["tree"] = sub
        return g
    else:                                                          # wrap
        new = (rng.choice(UNARY), sub) if rng.random() < 0.5 else (rng.choice(BINARY), sub, ("f", rng.choice(names)))
    g["tree"] = replace_at(t, path, new)
    return g


def crossover(rng: random.Random, a: dict, b: dict) -> dict:
    pa, _ = rng.choice(list(subtrees(a["tree"])))
    _, sb = rng.choice(list(subtrees(b["tree"])))
    g = dict(a if rng.random() < 0.5 else b)
    g["tree"] = replace_at(a["tree"], pa, sb)
    return g


# ------------------------------------------------------------------------------------------------ engine
def code_hash() -> str:
    from lab.search import features, features_crypto, features_fund, fund
    h = hashlib.sha256()
    for m in (sys.modules[__name__], FE, MK, MS, features, features_fund, features_crypto, fund):
        h.update(inspect.getsource(m).encode("utf-8"))
    return h.hexdigest()


class Engine:
    def __init__(self, market: str, run_id: str, workers: int, pop: int, offspring: int, seed: int,
                 ledger=None, ctx: MK.MarketCtx | None = None):
        global _CTX
        self.market = market
        self.ctx = ctx or MK.context(market)
        _CTX = self.ctx
        _MEMO.clear()
        self.names = sorted(next(iter(self.ctx.ranks.values())).keys())
        self.run_dir = self.ctx.search_dir / "runs" / run_id
        (self.run_dir / "gens").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "keep").mkdir(parents=True, exist_ok=True)
        self.run_id, self.workers, self.pop_n, self.off_n = run_id, workers, pop, offspring
        self.family = FAMILY_BY_MARKET.get(market, FAMILY)
        self.ledger_market = MK.ledger_market(market) if market in MK.SPECS else market
        self.ledger = ledger if ledger is not None else (MK.crypto_ledger() if market.startswith("crypto") else None)
        if self.ledger is None:
            from lab import ledger as L
            self.ledger = L.Ledger()
        self.stop = False
        self.state_p = self.run_dir / "state.json"
        self.ck_p = self.run_dir / "checkpoint.json"
        T = self.ctx.eval_days.size
        self.state = json.loads(self.state_p.read_text()) if self.state_p.exists() else {
            "run_id": run_id, "grammar": self.family, "market": market, "code_hash": code_hash(), "seed": seed,
            "pop": pop, "offspring": offspring, "created": _now(), "gen": 0, "n_evaluated": 0,
            "snapshot_id": self.ctx.snapshot_id, "n_eval_days": int(T), "eval_first": str(self.ctx.eval_days[0]),
            "eval_last": str(self.ctx.eval_days[-1]), "train_days": self.ctx.train_days,
            "boot": {"n": int(self.ctx.W.shape[0]), "block": MS.BOOT_BLOCK, "seed": MS.BOOT_SEED}, "finished": None}
        self.code_now = code_hash()
        if self.code_now not in self.state.setdefault("code_hashes", [self.state["code_hash"]]):
            self.state["code_hashes"].append(self.code_now)       # code changed between restarts: recorded
        if self.state["snapshot_id"] != self.ctx.snapshot_id or self.state["n_eval_days"] != T:
            raise RuntimeError("run was started on another snapshot/eval range; use a new --run-id")
        bm_p = self.run_dir / "boot_max.npy"
        self.boot_max = np.load(bm_p) if bm_p.exists() else np.full(self.ctx.W.shape[0], -np.inf)
        self.T_test = int(T - self.ctx.train_days)
        self.W_test = MS.stationary_counts(self.T_test)
        self.state.setdefault("boot_test", {"n": int(self.W_test.shape[0]), "block": MS.BOOT_BLOCK,
                                            "seed": MS.BOOT_SEED, "T_test": self.T_test,
                                            "test_first": str(self.ctx.eval_days[self.ctx.train_days])})
        bt_p = self.run_dir / "boot_max_test.npy"
        self.boot_max_test = np.load(bt_p) if bt_p.exists() else np.full(self.W_test.shape[0], -np.inf)
        seen_p = self.run_dir / "seen.txt"
        self.seen = set(seen_p.read_text().splitlines()) if seen_p.exists() else set()
        self.rng = random.Random(seed + self.state["gen"])
        self.population: list[dict] = []      # {key, fit, net}

    # -- helpers ------------------------------------------------------------------------------------------
    def _eval(self, keys: list[str], pool) -> dict:
        if not keys:
            return {}
        chunks = [keys[i::max(1, self.workers)] for i in range(max(1, self.workers))]
        chunks = [c for c in chunks if c]
        res = pool.map(_eval_chunk, chunks) if pool is not None else [_eval_chunk(c) for c in chunks]
        order = [k for c in chunks for k in c]
        net = np.concatenate([r[0] for r in res])
        net2 = np.concatenate([r[1] for r in res])
        turn = np.concatenate([r[2] for r in res])
        st = MS.summarize(net, net2, np.repeat(turn[:, None], 2, axis=1), self.ctx.starts)
        tr = net[:, :self.ctx.train_days]
        with np.errstate(invalid="ignore", divide="ignore"):
            t_train = tr.mean(axis=1) / MS.nw_se(tr)
        sizes = np.array([size(from_key(k)["tree"]) for k in order])
        fit = np.where(np.isfinite(t_train), t_train - NODE_PENALTY * sizes, -1e9)
        te = net[:, self.ctx.train_days:]
        se_test = MS.nw_se(te)
        with np.errstate(invalid="ignore", divide="ignore"):
            t_test = te.mean(axis=1) / se_test
        sr_x2_test = MS.sharpe(net2[:, self.ctx.train_days:])
        return {"keys": order, "net": net, "st": st, "t_train": t_train, "fit": fit, "nodes": sizes,
                "turn": turn, "t_test": t_test, "se_test": se_test, "sr_x2_test": sr_x2_test}

    def _record(self, keys: list[str]) -> None:
        h = hashlib.sha256("\n".join(keys).encode()).hexdigest()
        note = json.dumps({"run_id": self.run_id, "gen": self.state["gen"], "code": self.code_now[:16]})
        self.ledger.record_trials(self.ledger_market, TRACK, self.family, h, len(keys), note=note)
        with open(self.run_dir / "seen.txt", "a") as f:
            f.write("\n".join(keys) + "\n")
        self.seen.update(keys)

    def _offspring(self) -> list[str]:
        out: list[str] = []
        tries = 0
        rbs = self.ctx.rebalances
        while len(out) < self.off_n and tries < self.off_n * 50:
            tries += 1
            r = self.rng.random()
            if not self.population or r < 0.10:
                g = {"tree": random_tree(self.rng, self.names, MAX_DEPTH), "rb": self.rng.choice(rbs),
                     "q": self.rng.choice(QS), "mode": self.rng.choice(MODES)}
            else:
                a = self._tournament()
                if r < 0.55:
                    g = crossover(self.rng, a, self._tournament())
                    if self.rng.random() < 0.3:
                        g = mutate(self.rng, g, self.names, rbs)
                else:
                    g = mutate(self.rng, a, self.names, rbs)
            if not valid(g["tree"]):
                continue
            k = key(g)
            if k in self.seen or k in out:
                continue
            out.append(k)
        return out

    def _tournament(self) -> dict:
        cand = [self.population[self.rng.randrange(len(self.population))] for _ in range(5)]
        return from_key(max(cand, key=lambda c: c["fit"])["key"])

    def _survive(self, items: list[dict]) -> None:
        items = sorted(items, key=lambda c: -c["fit"])
        kept: list[dict] = []
        mats = []
        for c in items:
            if len(kept) >= self.pop_n or c["fit"] <= -1e8:
                continue
            x = c["net"]
            sx = x.std()
            if sx == 0:
                continue
            z = (x - x.mean()) / sx
            if mats:
                M = np.stack(mats)
                if np.any(np.abs(M @ z / z.size) > RHO_DUP):
                    continue
            kept.append(c)
            mats.append(z)
        self.population = kept

    def _write_gen(self, ev: dict) -> None:
        g = self.state["gen"]
        st = ev["st"]
        df = pd.DataFrame({"key": ev["keys"], "nodes": ev["nodes"], "fit": ev["fit"], "t_train": ev["t_train"],
                           **{k: st[k] for k in ("t", "sr", "sr_x2", "pos_years", "ann_ret")},
                           "t_test": ev["t_test"], "sr_x2_test": ev["sr_x2_test"],
                           "turnover": ev["turn"], "gen": g})
        df.to_feather(self.run_dir / "gens" / f"gen_{g:06d}.feather")
        self._add_test_boot(ev)
        keep = np.flatnonzero((st["t"] >= KEEP_T) | (ev["t_test"] >= KEEP_T_TEST))
        if keep.size:
            np.savez(self.run_dir / "keep" / f"keep_{g:06d}.npz", keys=np.array(ev["keys"])[keep],
                     net=ev["net"][keep].astype(np.float32))
        bm = MS.boot_max(ev["net"], st["se"], self.ctx.W)
        self.boot_max = np.maximum(self.boot_max, bm)
        tmp = self.run_dir / "boot_max.tmp.npy"
        np.save(tmp, self.boot_max)
        tmp.replace(self.run_dir / "boot_max.npy")

    def _add_test_boot(self, ev: dict) -> None:
        te = ev["net"][:, self.ctx.train_days:]
        self.boot_max_test = np.maximum(self.boot_max_test, MS.boot_max(te, ev["se_test"], self.W_test))
        tmp = self.run_dir / "boot_max_test.tmp.npy"
        np.save(tmp, self.boot_max_test)
        tmp.replace(self.run_dir / "boot_max_test.npy")

    def backfill_test(self, pool) -> None:
        """Once per run: score every candidate counted before the test-day gate existed on the test days
        (already in the ledger, not recounted) so the test-day bootstrap max covers the whole G3 family."""
        if self.state.get("test_backfill_done"):
            return
        done = set()
        for p in (self.run_dir / "gens").glob("gen_*.feather"):
            f = pd.read_feather(p)
            if "t_test" in f.columns:
                done.update(f["key"])
        todo = [k for k in sorted(self.seen) if k not in done]
        log.info("test-day backfill: %d earlier candidates", len(todo))
        for i in range(0, len(todo), 4000):
            ev = self._eval(todo[i:i + 4000], pool)
            df = pd.DataFrame({"key": ev["keys"], "nodes": ev["nodes"], "fit": ev["fit"], "t_train": ev["t_train"],
                               **{k: ev["st"][k] for k in ("t", "sr", "sr_x2", "pos_years", "ann_ret")},
                               "t_test": ev["t_test"], "sr_x2_test": ev["sr_x2_test"], "turnover": ev["turn"],
                               "gen": -1})
            df.to_feather(self.run_dir / "gens" / f"gen_backfill_{i // 4000:05d}.feather")
            self._add_test_boot(ev)
            self._update_best(ev)
            st = self.status(0.0, 0.0)
            st["phase"] = f"test-day backfill {min(i + 4000, len(todo))}/{len(todo)}"
            st["evals_per_hour"] = 1.0                        # backfill is progress, not a stall
            _atomic_json(self.ctx.search_dir / f"status_{self.market}.json", st)
            if self.stop:
                return
        self.state["test_backfill_done"] = _now()
        self._checkpoint()

    def _checkpoint(self) -> None:
        ck = {"gen": self.state["gen"], "population": [c["key"] for c in self.population]}
        tmp = self.ck_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(ck))
        tmp.replace(self.ck_p)
        tmp = self.state_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_p)

    def status(self, last_gen_s: float, rate_h: float) -> dict:
        crit, runs = combined_critical_test(self.ctx.search_dir, self.state, self.market)
        best = max(self.population, key=lambda c: c["fit"]) if self.population else None
        return {"market": self.market, "run_id": self.run_id, "pid": os.getpid(), "updated": _now(),
                "gen": self.state["gen"], "n_evaluated": self.state["n_evaluated"], "evals_per_hour": rate_h,
                "last_gen_seconds": last_gen_s, "population": len(self.population),
                "best_fit": best["fit"] if best else None, "best_key": best["key"] if best else None,
                "best_t_full": self.state.get("best_t_full"), "best_t_full_key": self.state.get("best_t_full_key"),
                "best_t_test": self.state.get("best_t_test"), "best_t_test_key": self.state.get("best_t_test_key"),
                "gate": "t on test days (after train_end), family alpha " + str(ALPHA[self.market]),
                "critical_t": crit, "runs_in_correction": runs, "n_screen_pass": self.state.get("n_screen_pass", 0),
                "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                "data_grade": "survivors_only (preliminary)"}

    # -- main loop ----------------------------------------------------------------------------------------
    def run(self, max_gens: int | None = None, pool_ctx: str = "fork") -> None:
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        pool = mp.get_context(pool_ctx).Pool(self.workers) if self.workers > 1 else None
        try:
            if self.ck_p.exists():                         # resume: re-score the population (already counted)
                keys = json.loads(self.ck_p.read_text())["population"]
                ev = self._eval(keys, pool)
                self.population = [{"key": k, "fit": f, "net": n[:self.ctx.train_days]}
                                   for k, f, n in zip(ev["keys"], ev["fit"], ev["net"])]
                log.info("resumed %s at gen %d with %d individuals", self.run_id, self.state["gen"], len(keys))
            self.backfill_test(pool)
            t_start, n_start = time.time(), self.state["n_evaluated"]
            gens = 0
            while not self.stop and (max_gens is None or gens < max_gens):
                t0 = time.time()
                keys = self._offspring() if self.population else self._initial()
                if not keys:
                    log.warning("no new offspring could be generated; re-seeding")
                    self.population = []
                    continue
                self.state["gen"] += 1
                self._record(keys)                          # counted before evaluation
                ev = self._eval(keys, pool)
                self._write_gen(ev)
                self.state["n_evaluated"] += len(keys)
                self._update_best(ev)
                items = self.population + [{"key": k, "fit": f, "net": n[:self.ctx.train_days]}   # train days only
                                           for k, f, n in zip(ev["keys"], ev["fit"], ev["net"])]
                self._survive(items)
                self._maybe_restart()
                self._checkpoint()
                gens += 1
                el = time.time() - t0
                rate = (self.state["n_evaluated"] - n_start) / max(1e-9, time.time() - t_start) * 3600
                st = self.status(el, rate)
                _atomic_json(self.ctx.search_dir / f"status_{self.market}.json", st)
                if self.state["gen"] % 10 == 0:
                    log.info("gen %d: %d evaluated, best fit %.2f, best test t %.2f, critical (test) %.2f, %.0f/h",
                             self.state["gen"], self.state["n_evaluated"], st["best_fit"] or float("nan"),
                             st["best_t_test"] or float("nan"), st["critical_t"], rate)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        log.info("stopped cleanly at gen %d", self.state["gen"])

    def _initial(self) -> list[str]:
        out = []
        n = self.pop_n
        # singles of every base feature in every configuration first, then random trees
        for f in self.names:
            for sgn in (("f", f), ("neg", ("f", f))):
                g = {"tree": sgn, "rb": self.rng.choice(self.ctx.rebalances), "q": self.rng.choice(QS),
                     "mode": self.rng.choice(MODES)}
                k = key(g)
                if k not in self.seen and k not in out:
                    out.append(k)
        while len(out) < n:
            g = {"tree": random_tree(self.rng, self.names, MAX_DEPTH), "rb": self.rng.choice(self.ctx.rebalances),
                 "q": self.rng.choice(QS), "mode": self.rng.choice(MODES)}
            k = key(g)
            if valid(g["tree"]) and k not in self.seen and k not in out:
                out.append(k)
        return out

    def _update_best(self, ev: dict) -> None:
        t = ev["st"]["t"]
        i = int(np.nanargmax(np.where(np.isfinite(t), t, -np.inf)))
        if self.state.get("best_t_full") is None or t[i] > self.state["best_t_full"]:
            self.state["best_t_full"], self.state["best_t_full_key"] = float(t[i]), ev["keys"][i]
        tt = ev["t_test"]
        j = int(np.nanargmax(np.where(np.isfinite(tt), tt, -np.inf)))
        if self.state.get("best_t_test") is None or tt[j] > self.state["best_t_test"]:
            self.state["best_t_test"], self.state["best_t_test_key"] = float(tt[j]), ev["keys"][j]
        crit, _ = combined_critical_test(self.ctx.search_dir, self.state, self.market, extra=self.boot_max_test)
        st = ev["st"]
        top = [r for r in self.state.get("top_test", [])]       # best candidates by test-day t
        for i in np.flatnonzero(tt >= KEEP_T_TEST):
            top.append([ev["keys"][i], float(tt[i]), float(ev["sr_x2_test"][i]), float(st["pos_years"][i])])
        top.sort(key=lambda r: -r[1])
        self.state["top_test"] = top[:TOP_KEEP]
        self.state.pop("top", None)
        # passes are re-counted against the *current* critical t, which only rises as the search grows
        self.state["critical_t"] = crit
        self.state["n_screen_pass"] = int(sum(1 for _, t_, s2, py in self.state["top_test"]
                                              if t_ >= crit and s2 > 0 and py >= 0.6))

    def _maybe_restart(self) -> None:
        best = max((c["fit"] for c in self.population), default=-1e9)
        h = self.state.setdefault("best_fit_hist", [])
        h.append(float(best))
        del h[:-200]
        if len(h) > 60 and max(h[-30:]) <= max(h[:-30]) + 1e-9:
            # stagnation: keep the best quarter, the rest is refilled by random immigrants next generation
            self.population = self.population[: max(1, len(self.population) // 4)]
            self.state["restarts"] = self.state.get("restarts", 0) + 1
            h.clear()


def combined_critical(search_dir: Path, state: dict, extra: np.ndarray | None = None) -> tuple[float, list[str]]:
    """95% quantile of the bootstrap max over every run in ``search_dir/runs`` with the same eval spec."""
    maxes, used = [], []
    for st_p in sorted((search_dir / "runs").glob("*/state.json")):
        try:
            st = json.loads(st_p.read_text())
        except (OSError, ValueError):
            continue
        bm = st_p.parent / "boot_max.npy"
        if not bm.exists():
            continue
        if (st.get("boot") != state["boot"] or st.get("eval_first") != state["eval_first"]
                or st.get("eval_last") != state["eval_last"] or st.get("n_eval_days") != state["n_eval_days"]):
            continue
        maxes.append(np.load(bm))
        used.append(st_p.parent.name)
    if extra is not None:
        maxes.append(extra)
    if not maxes:
        return float("inf"), used
    return MS.critical_value(np.max(np.stack(maxes), axis=0)), used


def combined_critical_test(search_dir: Path, state: dict, market: str,
                           extra: np.ndarray | None = None) -> tuple[float, list[str]]:
    """Family-wise critical t on the test days over every G3 run of the market with the same test-day spec."""
    maxes, used = [], []
    for st_p in sorted((search_dir / "runs").glob("*/state.json")):
        try:
            st = json.loads(st_p.read_text())
        except (OSError, ValueError):
            continue
        bm = st_p.parent / "boot_max_test.npy"
        if (st.get("grammar") != state.get("grammar") or not bm.exists()
                or st.get("boot_test") != state.get("boot_test")):
            continue
        maxes.append(np.load(bm))
        used.append(st_p.parent.name)
    if extra is not None:
        maxes.append(extra)
    if not maxes or ALPHA[market] is None:
        return float("inf"), used
    return MS.critical_value(np.max(np.stack(maxes), axis=0), alpha=ALPHA[market]), used


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_json(p: Path, obj: dict) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="G3 genetic search daemon (selection window only)")
    ap.add_argument("--market", required=True, choices=sorted(MK.SPECS))
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pop", type=int, default=600)
    ap.add_argument("--offspring", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--max-gens", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    eng = Engine(a.market, a.run_id, a.workers, a.pop, a.offspring, a.seed)
    if eng.state["gen"] == 0 and labcfg.ledger_path().exists():
        bdir = Path(os.environ.get("LAB_BACKUP_DIR", str(labcfg.data_dir().parent / "backups")))
        bdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(labcfg.ledger_path(), bdir / f"lab_ledger.pre_{a.run_id}_{_dt.datetime.now():%Y%m%dT%H%M%S}.sqlite")
    eng.run(a.max_gens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
