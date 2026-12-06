"""Inner walk-forward on the crypto SELECTION window only (lab/CRYPTO1D.md section 3): choose the procedure's few
hyper-parameters without touching validation or forward data.

    python -m lab.c1d.tune            # prints/writes the grid result; every evaluation is recorded as a trial

The panel is cut by the ledger at the selection end (2025-06-30) before anything is computed. Folds (expanding):
fit on rows whose target is known by the fold's cut, score the next block:
  fold 1: fit <= 2023-06-30, test 2023-07-01..2023-12-31      fold 3: fit <= 2024-06-30, test 2024-07-01..2024-12-31
  fold 2: fit <= 2023-12-31, test 2024-01-01..2024-06-30      fold 4: fit <= 2024-12-31, test 2025-01-01..2025-06-30
Score of a configuration = t of the daily net (cost x1) over the four test blocks joined (2 years, out of fold).
Selection rule (fixed here, before the grid was run): the configuration with the highest joined t among those
whose cost-x2 Sharpe is positive in at least 3 of 4 folds; ties -> the earlier grid position.
"""
from __future__ import annotations

import itertools
import json
import logging
import sys
import time

import numpy as np

from lab.c1d import features as FE
from lab.c1d import model as M

log = logging.getLogger(__name__)
FOLDS = (("2023-06-30", "2023-07-01", "2023-12-31"), ("2023-12-31", "2024-01-01", "2024-06-30"),
         ("2024-06-30", "2024-07-01", "2024-12-31"), ("2024-12-31", "2025-01-01", "2025-06-30"))
BASE = {"universe_n": 100, "min_history": 30, "lag": 1, "cost_bps": 10.0, "target_annual_vol": 0.20, "max_gross": 3.0}
GRID = {"ingredients": ("all", "no_oi_premium", "price_liquidity"), "lam": (0.1, 1.0, 10.0), "horizon": (3, 7, 14),
        "frac": (0.1, 0.2, 0.3), "universe_n": (50, 100, 150)}
INGREDIENT_SETS = {"all": FE.NAMES, "no_oi_premium": tuple(n for n in FE.NAMES if n not in FE.GROUPS["oi_premium"]),
                   "price_liquidity": FE.GROUPS["price"] + FE.GROUPS["btc"] + FE.GROUPS["liquidity"]}


def configs() -> list[dict]:
    out = []
    for ing, lam, h, frac, n in itertools.product(*GRID.values()):
        out.append({**BASE, "ingredients_set": ing, "ingredients": list(INGREDIENT_SETS[ing]), "lam": lam,
                    "horizon": h, "rebalance": h, "frac": frac, "universe_n": n})
    return out


# Round 2 (lab/CRYPTO1D.md section 3b, written before it was run): portfolio construction and training target.
GRID2 = {"weighting": ("equal", "inv_vol"), "beta_hedge": (False, True), "target": ("raw", "resid", "volscaled"),
         "horizon": (7, 14), "frac": (0.2, 0.3), "ingredients": ("all", "no_oi_premium")}
BASE2 = {**BASE, "lam": 1.0, "universe_n": 100}


def configs2() -> list[dict]:
    out = []
    for w, bh, tg, h, frac, ing in itertools.product(*GRID2.values()):
        out.append({**BASE2, "ingredients_set": ing, "ingredients": list(INGREDIENT_SETS[ing]), "weighting": w,
                    "beta_hedge": bh, "target": tg, "horizon": h, "rebalance": h, "frac": frac})
    return out


def row_of(dates: np.ndarray, day: str, side: str = "right") -> int:
    return int(np.searchsorted(np.asarray(dates).astype("datetime64[D]"), np.datetime64(day, "D"), side=side))


def evaluate(panel, cfg: dict, cache: dict) -> dict:
    key = (cfg["universe_n"], cfg["ingredients_set"])
    if key not in cache:
        cache[key] = M.design(panel, cfg)
    X, mem, arr = cache[key]
    days = np.asarray(panel.dates).astype("datetime64[D]")
    nets, nets2, folds = [], [], []
    for cut, a, b in FOLDS:
        beta = M.fit(arr, X, mem, cfg, row_of(panel.dates, cut) - 1)
        r1 = M.run(arr, X, mem, cfg, beta)
        r2 = M.run(arr, X, mem, cfg, beta, cost_mult=2.0)
        m = (days >= np.datetime64(a)) & (days <= np.datetime64(b))
        nets.append(r1.net[m])
        nets2.append(r2.net[m])
        folds.append(M.stat(r1.net[m], r2.net[m]))
    j, j2 = np.concatenate(nets), np.concatenate(nets2)
    s = M.stat(j, j2)
    return {"cfg": {k: v for k, v in cfg.items() if k != "ingredients"}, "joined": s,
            "folds_sharpe_x2": [f["sharpe_x2"] for f in folds],
            "n_folds_pos_x2": int(sum(f["sharpe_x2"] > 0 for f in folds))}


def choose(results: list[dict]) -> dict | None:
    ok = [r for r in results if r["n_folds_pos_x2"] >= 3 and np.isfinite(r["joined"]["t"])]
    return max(ok, key=lambda r: r["joined"]["t"]) if ok else None


def main(argv=None) -> int:
    import hashlib
    from lab import labcfg, panel_crypto as PC
    from lab.search.market import crypto_ledger
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    led = crypto_ledger()
    full = PC.build_panel("1d")
    sel = led.selection_panel(full, "crypto")
    del full
    assert str(np.asarray(sel.dates).astype("datetime64[D]")[-1]) <= "2025-06-30"
    rnd = 2 if (argv or sys.argv[1:]) == ["--round", "2"] else 1
    cfgs = configs2() if rnd == 2 else configs()
    led.record_trials("crypto", "C1D", f"tune{rnd}", hashlib.sha256(json.dumps([c for c in cfgs], sort_keys=True).encode())
                      .hexdigest(), len(cfgs), note="lab.c1d.tune inner walk-forward grid on the selection window")
    cache: dict = {}
    res = []
    t0 = time.time()
    for i, c in enumerate(cfgs):
        res.append(evaluate(sel, c, cache))
        if (i + 1) % 24 == 0:
            log.info("%d/%d configurations, %.0fs", i + 1, len(cfgs), time.time() - t0)
    best = choose(res)
    out = labcfg.crypto_data_dir() / "c1d"
    out.mkdir(exist_ok=True)
    rep = {"n_configs": len(cfgs), "folds": FOLDS,
           "grid": {k: list(v) for k, v in (GRID2 if rnd == 2 else GRID).items()}, "base": BASE2 if rnd == 2 else BASE,
           "chosen": best, "results": res, "snapshot_id": str(sel.snapshot_id), "last_row": str(sel.dates[-1])}
    rep["round"] = rnd
    (out / ("tune_grid.json" if rnd == 1 else f"tune_grid_round{rnd}.json")).write_text(json.dumps(rep, indent=1, default=float))
    ts = sorted((r["joined"]["t"] for r in res), reverse=True)
    print(json.dumps({"n": len(res), "chosen": best, "t_quantiles": {"max": ts[0], "p90": ts[len(ts) // 10],
                                                                    "median": ts[len(ts) // 2], "min": ts[-1]},
                      "n_eligible": sum(r["n_folds_pos_x2"] >= 3 for r in res)}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
