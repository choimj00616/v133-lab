"""G3E: evolution engine v2 for crypto (``SEARCH_B.md`` section 12), propose-only, selection window only.

    python -m lab.search.gp2 --run-id G3E_crypto_e2_20261129 --workers 2

Same genome, operators, evaluation (``lab.search.fasteval``), counting (every offspring recorded in the ledger before
it is evaluated; track B, ledger market crypto, family ``G3E``), test-day gate statistic and checkpointing as G3
(``lab.search.gp``, unchanged and imported). Differences, all written before the first generation:

* Market ``crypto_e2``: Bybit perps, quote-volume top 100 (as crypto_wide), rebalances 6 / 42, beta window 360,
  train days 2022-01-01..2024-04-30, test days 2024-05-01..2025-06-30. Base features = F3 (56) + F3E (10: open
  interest and premium index, ``lab.search.features_crypto2``).
* **Fitness (consistency x cost):** the training days are split into two halves; ``fit = sqrt(2) * min(t_h1, t_h2)
  - 0.03 * nodes`` where ``t_h`` is the NW t of the daily net at **cost x2** on that half. A candidate must work in
  both halves after doubled costs; one lucky regime is not enough. (Test days are never used by fitness.)
* **Islands:** each individual belongs to island ``sha256(key) mod 4``; parents are drawn by tournament within one
  island; with probability 0.15 the second crossover parent comes from another island (migration). Survival keeps
  ``pop / 4`` per island.
* **Niching:** survival drops a candidate whose train-day daily net has |rho| > 0.70 with a better survivor of the
  whole population (G3: 0.95), so the population spreads over different return streams.
* Propose-only: ``ALPHA = None`` (critical t = inf, no track-B pass); candidates reach track C by rule (CANDIDATES.md).

Registration of the market, family and code hash is done at run time in this process only (``lab.search.gp`` and
``lab.search.market`` source files are not changed, so the running G3 runs keep their code hashes).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import logging
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from lab import labcfg
from lab.search import fasteval as FE
from lab.search import gp as GP
from lab.search import market as MK
from lab.search import mstats as MS

log = logging.getLogger(__name__)

MARKET = "crypto_e2"
FAMILY = "G3E"
SPEC = {"rebalances": (6, 42), "beta_window": 360, "train_end": "2024-04-30", "ledger_market": "crypto",
        "universe_n": 100}
N_ISLANDS = 4
MIGRATION_P = 0.15
RHO_NICHE = 0.70
COST_MULT_FIT = 2.0


def register() -> None:
    MK.SPECS.setdefault(MARKET, SPEC)
    GP.ALPHA.setdefault(MARKET, None)
    GP.FAMILY_BY_MARKET.setdefault(MARKET, FAMILY)


def code_hash2() -> str:
    from lab.search import features, features_crypto, features_crypto2, features_fund, fund
    h = hashlib.sha256()
    for m in (GP, sys.modules[__name__], FE, MK, MS, features, features_fund, features_crypto, features_crypto2,
              fund):
        h.update(inspect.getsource(m).encode("utf-8"))
    return h.hexdigest()


def context() -> MK.MarketCtx:
    """crypto_wide context with the F3E features added (same selection file, same cut)."""
    from types import SimpleNamespace
    from lab import universe_crypto
    from lab.costs_crypto import DEFAULT_CRYPTO_COSTS
    from lab.search import features_crypto as F3
    from lab.search import features_crypto2 as F3E
    register()
    p, _uni, hedge = MK.load_crypto_selection(MK.current_crypto_file())
    uni = universe_crypto.build_universe(p, exclude_sids=(MK.CRYPTO_HEDGE,),
                                         **{**MK.CRYPTO_UNIVERSE, "n": int(SPEC["universe_n"])})
    days = p.dates.astype("datetime64[D]")
    r0 = int(np.searchsorted(days, p.eval_start))
    d0 = min(FE.first_decision(r0, rb, SPEC["beta_window"]) for rb in SPEC["rebalances"])
    cols = np.flatnonzero(uni[d0:].any(axis=0))
    proxy = SimpleNamespace(T=p.T, N=p.N, dates=p.dates, ret=p.ret, close=p.close, tradable=p.tradable,
                            mcap=np.full((p.T, p.N), np.nan), snapshot_id=p.snapshot_id)
    t0 = time.time()
    feats = F3.compute_all(p, cols, hedge)
    ext = F3E.compute_all(p, cols)
    assert not set(ext) & set(feats)
    feats.update(ext)
    log.info("crypto_e2 features: %d (F3 %d + F3E %d) in %.0fs (U=%d, last bar %s)", len(feats),
             len(feats) - len(ext), len(ext), time.time() - t0, cols.size, p.dates[-1])
    ctx = MK.MarketCtx(market=MARKET, snapshot_id=p.snapshot_id, panel=proxy, universe=uni, hedge=hedge,
                       costs=DEFAULT_CRYPTO_COSTS.as_backtest_model(), cols=cols, r0=r0,
                       rebalances=SPEC["rebalances"], beta_window=SPEC["beta_window"],
                       search_dir=MK.crypto_search_dir(),
                       meta={"interval": p.interval, "crypto_costs": DEFAULT_CRYPTO_COSTS.describe(),
                             "features": "F3+F3E"})
    return MK._finish(ctx, feats, p.dates[r0:])


def island(k: str) -> int:
    return int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % N_ISLANDS


def consistency_fit(net2_train: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """sqrt(2) * min(t of first half, t of second half) - 0.03 * nodes; rows of (C, T_train)."""
    h = net2_train.shape[1] // 2
    with np.errstate(invalid="ignore", divide="ignore"):
        t1 = net2_train[:, :h].mean(axis=1) / MS.nw_se(net2_train[:, :h])
        t2 = net2_train[:, h:].mean(axis=1) / MS.nw_se(net2_train[:, h:])
    f = math.sqrt(2.0) * np.minimum(t1, t2) - GP.NODE_PENALTY * nodes
    return np.where(np.isfinite(f), f, -1e9)


def niche_survive(items: list[dict], pop_n: int, rho: float = RHO_NICHE) -> list[dict]:
    """Greedy by fit: keep at most pop_n // N_ISLANDS per island and drop |rho| > rho to any better survivor."""
    items = sorted(items, key=lambda c: -c["fit"])
    per = max(1, pop_n // N_ISLANDS)
    count = [0] * N_ISLANDS
    kept, mats = [], []
    for c in items:
        if c["fit"] <= -1e8:
            continue
        isl = island(c["key"])
        if count[isl] >= per:
            continue
        x = c["net"]
        sx = x.std()
        if not np.isfinite(sx) or sx == 0:
            continue
        z = (x - x.mean()) / sx
        if mats and np.any(np.abs(np.stack(mats) @ z / z.size) > rho):
            continue
        kept.append(c)
        mats.append(z)
        count[isl] += 1
    return kept


class Engine2(GP.Engine):
    def _eval(self, keys: list[str], pool) -> dict:
        if not keys:
            return {}
        chunks = [c for c in (keys[i::max(1, self.workers)] for i in range(max(1, self.workers))) if c]
        res = pool.map(GP._eval_chunk, chunks) if pool is not None else [GP._eval_chunk(c) for c in chunks]
        order = [k for c in chunks for k in c]
        net = np.concatenate([r[0] for r in res])
        net2 = np.concatenate([r[1] for r in res])
        turn = np.concatenate([r[2] for r in res])
        st = MS.summarize(net, net2, np.repeat(turn[:, None], 2, axis=1), self.ctx.starts)
        T = self.ctx.train_days
        tr = net[:, :T]
        with np.errstate(invalid="ignore", divide="ignore"):
            t_train = tr.mean(axis=1) / MS.nw_se(tr)
        sizes = np.array([GP.size(GP.from_key(k)["tree"]) for k in order])
        fit = consistency_fit(net2[:, :T], sizes)
        te = net[:, T:]
        se_test = MS.nw_se(te)
        with np.errstate(invalid="ignore", divide="ignore"):
            t_test = te.mean(axis=1) / se_test
        sr_x2_test = MS.sharpe(net2[:, T:])
        return {"keys": order, "net": net, "st": st, "t_train": t_train, "fit": fit, "nodes": sizes,
                "turn": turn, "t_test": t_test, "se_test": se_test, "sr_x2_test": sr_x2_test}

    def _tournament(self, isl: int | None = None) -> dict:
        pool_ = [c for c in self.population if isl is None or island(c["key"]) == isl] or self.population
        cand = [pool_[self.rng.randrange(len(pool_))] for _ in range(5)]
        return GP.from_key(max(cand, key=lambda c: c["fit"])["key"])

    def _offspring(self) -> list[str]:
        out: list[str] = []
        tries = 0
        rbs = self.ctx.rebalances
        while len(out) < self.off_n and tries < self.off_n * 50:
            tries += 1
            r = self.rng.random()
            if not self.population or r < 0.10:
                g = {"tree": GP.random_tree(self.rng, self.names, GP.MAX_DEPTH), "rb": self.rng.choice(rbs),
                     "q": self.rng.choice(GP.QS), "mode": self.rng.choice(GP.MODES)}
            else:
                isl = self.rng.randrange(N_ISLANDS)
                a = self._tournament(isl)
                if r < 0.55:
                    other = isl if self.rng.random() >= MIGRATION_P else self.rng.choice(
                        [i for i in range(N_ISLANDS) if i != isl])
                    g = GP.crossover(self.rng, a, self._tournament(other))
                    if self.rng.random() < 0.3:
                        g = GP.mutate(self.rng, g, self.names, rbs)
                else:
                    g = GP.mutate(self.rng, a, self.names, rbs)
            if not GP.valid(g["tree"]):
                continue
            k = GP.key(g)
            if k in self.seen or k in out:
                continue
            out.append(k)
        return out

    def _survive(self, items: list[dict]) -> None:
        self.population = niche_survive(items, self.pop_n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="G3E evolution engine v2 (crypto, propose-only, selection window)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pop", type=int, default=600)
    ap.add_argument("--offspring", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--max-gens", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    register()
    GP.code_hash = code_hash2            # this process only: the G3E code hash covers gp2 and F3E too
    ctx = context()
    eng = Engine2(MARKET, a.run_id, a.workers, a.pop, a.offspring, a.seed, ctx=ctx)
    if eng.state["gen"] == 0 and labcfg.ledger_path().exists():
        bdir = Path(os.environ.get("LAB_BACKUP_DIR", str(labcfg.data_dir().parent / "backups")))
        bdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(labcfg.ledger_path(), bdir / f"lab_ledger.pre_{a.run_id}_{time.strftime('%Y%m%dT%H%M%S')}.sqlite")
    eng.run(a.max_gens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
