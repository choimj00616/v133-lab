"""Digest for Claude's scheduled review of the lab (read-only; no ledger writes, no validation data).

    python -m lab.ops.review [--exact] [--out PATH]

Prints, per market: daemon status, candidates evaluated, critical t over every candidate of the market, the best
candidates by full-selection t (from the G3 run's ``top`` list) and which pass the screen at the current critical t.
Gate statistic (amended 2026-11-28): t on the *test days* (selection days after ``train_end``), see ``gp.py``.
``--exact`` re-runs screen passes with the official backtest (``run_backtest`` / ``run_backtest_crypto``) on the
selection panel and applies survivor rule 4 (exact t >= critical); then clusters survivors by daily-net correlation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lab import labcfg
from lab.search import gp as GP
from lab.search import market as MK
from lab.search import mstats as MS
from lab.stats import t_stat


def _run_state(market: str) -> tuple[Path, dict] | None:
    d = (labcfg.crypto_data_dir() if market.startswith("crypto") else labcfg.data_dir()) / "search" / "runs"
    prefix = {"us": "G3_us_", "us_long": "G3L_", "crypto": "G3_crypto_", "crypto_wide": "G3W_", "us_wide": "G3UW_",
              "crypto_xwide": "G3X_", "crypto_e2": "G3E_"}[market]
    runs = sorted(p for p in d.glob(prefix + "*") if (p / "state.json").exists())
    if not runs:
        return None
    return runs[-1], json.loads((runs[-1] / "state.json").read_text())


def exact_check(market: str, keys: list[str]) -> list[dict]:
    """Official backtest of each key on the selection panel; daily net, t, Sharpe at cost x2, positive years."""
    from lab.search.condense import gp_context
    ctx = gp_context(market)
    GP._MEMO.clear()
    out = []
    if market in ("us", "us_long", "us_wide"):
        from lab.backtest import run_backtest
        from lab.search.prepare import load_selection
        from lab.search.run import current_selection_file
        sel = load_selection(current_selection_file())
        panel, uni, hedge = sel.panel, ctx.universe, sel.hedge     # us_long: dollar-volume universe
    else:
        from lab.backtest_crypto import run_backtest_crypto
        panel, _, hedge = MK.load_crypto_selection(MK.current_crypto_file())
        uni = ctx.universe                                  # crypto_wide: top-100 universe
    for k in keys:
        g = GP.from_key(k)
        bl = ctx.blocks[g["rb"]]
        Vd = np.where(ctx.member[g["rb"]], GP.eval_tree(g["tree"], ctx.ranks[g["rb"]], ctx.member[g["rb"]]), np.nan)
        sig = np.full((panel.T, panel.N), np.nan)
        sig[bl.dec[:, None], ctx.cols[None, :]] = Vd
        nets = []
        for cm in (1.0, 2.0):
            if market in ("us", "us_long", "us_wide"):
                r = run_backtest(panel, sig, uni, mode=g["mode"], q=g["q"], rebalance=g["rb"], hedge_ret=hedge,
                                 cost_mult=cm, trim=False)
            else:
                r = run_backtest_crypto(panel, sig, uni, mode=g["mode"], q=g["q"], rebalance=g["rb"],
                                        hedge_ret=hedge if g["mode"] == "lh" else None, cost_mult=cm,
                                        trim=False).result
            nets.append(MK.daily(ctx, ((r.gross - r.cost)[ctx.r0:])[None, :])[0])
        net, net2 = nets                                   # gate on test days; _net kept on test days for clustering
        tr = ctx.train_days
        out.append({"key": k, "t_exact": float(t_stat(net[tr:], MS.NW_LAGS)), "t_exact_full": float(t_stat(net, MS.NW_LAGS)),
                    "sr_x2": float(MS.sharpe(net2[None, tr:])[0]),
                    "pos_years": float(MS.positive_year_share(net[None, :], ctx.starts)[0]),
                    "ann_ret": float(net[tr:].mean() * 252), "_net": net[tr:]})
    return out


def cluster(rows: list[dict], rho: float = 0.5) -> list[dict]:
    leaders: list[dict] = []
    for r in sorted(rows, key=lambda r: -r["t_exact"]):
        hit = next((l for l in leaders if abs(np.corrcoef(r["_net"], l["_net"])[0, 1]) >= rho), None)
        if hit is None:
            r["cluster_size"] = 1
            leaders.append(r)
        else:
            hit["cluster_size"] += 1
    return leaders


def digest(exact: bool) -> dict:
    rep: dict = {}
    wd = labcfg.data_dir().parent / "logs" / "watchdog_status.json"
    wd = Path("/opt/v133_lab/logs/watchdog_status.json") if not wd.exists() else wd
    if wd.exists():
        w = json.loads(wd.read_text())
        rep["watchdog"] = {"checked": w.get("checked"), "problems": w.get("problems"), "host": w.get("host"),
                           "ledger": w.get("ledger")}
    from lab.search import gp2
    gp2.register()                                   # crypto_e2 (G3E) is registered at run time
    for m in ("us", "us_long", "us_wide", "crypto", "crypto_wide", "crypto_xwide", "crypto_e2"):
        rs = _run_state(m)
        if rs is None:
            rep[m] = {"run": None}
            continue
        run_dir, st = rs
        crit, runs = GP.combined_critical_test(run_dir.parent.parent, st, m)
        import pandas as pd
        frames = []
        for p in sorted((run_dir / "gens").glob("gen_*.feather")):
            f = pd.read_feather(p)
            if "t_test" in f.columns:
                frames.append(f[f["t_test"] >= GP.KEEP_T_TEST])
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["key", "t_test", "sr_x2_test", "pos_years", "t", "t_train"])
        df = df.sort_values("t_test", ascending=False).drop_duplicates("key")
        top = df[["key", "t_test", "sr_x2_test", "pos_years"]].values.tolist()
        passing = [r for r in top if r[1] >= crit and r[2] > 0 and r[3] >= 0.6]
        rep[m] = {"run": run_dir.name, "gen": st["gen"], "n_evaluated": st["n_evaluated"],
                  "critical_t": crit, "runs_in_correction": runs, "restarts": st.get("restarts", 0),
                  "code_hashes": len(st.get("code_hashes", [])),
                  "gate": "t on test days (after train_end)", "backfill_done": st.get("test_backfill_done"),
                  "top10": [{"key": k, "t_test": t, "sr_x2_test": s2, "pos_years": py} for k, t, s2, py in top[:10]],
                  "n_pass": len(passing)}
        if exact and passing:
            ex = exact_check(m, [r[0] for r in passing[:50]])
            surv = [r for r in ex if r["t_exact"] >= crit and r["sr_x2"] > 0 and r["pos_years"] >= 0.6]
            leaders = cluster(surv)
            rep[m]["exact"] = [{k: v for k, v in r.items() if k != "_net"} for r in ex]
            rep[m]["survivors"] = len(surv)
            rep[m]["leaders"] = [{k: v for k, v in r.items() if k != "_net"} for r in leaders[:5]]
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rep = digest(a.exact)
    txt = json.dumps(rep, indent=1, default=float, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
