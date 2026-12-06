"""Market adapters for the track-B engines (G3 genetic search): one context object per market.

``us``:     the selection file of ``lab.search.prepare`` (daily, top 300, costs_us, QQQ hedge), features F1 + F2.
``crypto``: ``prepare_crypto()`` builds ``<LAB_CRYPTO_DATA_DIR>/search/sel_crypto_<snap>.npz`` from the 4h crypto store,
            cut with ``Ledger.selection_panel`` (crypto grade, crypto slicer): rows after 2025-06-30 never leave it.
            Top 50 by trailing quote volume (``universe_crypto``, daily refresh), BTC perp hedge (excluded from the
            universe), flat ``costs_crypto`` (6.5 bps per side, no borrow), beta window 60 days = 360 rows,
            features F3. Sids first listed after the selection end are dropped from the file.

Statistics are always on **daily** net returns: crypto 4h rows are compounded per UTC day (``day_index``).
``train_end``: the genetic search's fitness uses evaluation days ``<= train_end`` only (first two thirds); the
survivor gate uses the whole selection window (``SEARCH_B.md`` section 8).
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lab import labcfg
from lab import ledger as L
from lab.search import fasteval as FE
from lab.search import mstats as MS

log = logging.getLogger(__name__)

CRYPTO_HEDGE = "CRYPTO:BYBIT:BTCUSDT"
CRYPTO_UNIVERSE = {"n": 50, "lookback_days": 30, "min_listing_age_days": 30, "min_history_days": 20}
SPECS = {
    "us": {"rebalances": (5, 21), "beta_window": 60, "train_end": "2015-12-31"},
    "crypto": {"rebalances": (6, 42), "beta_window": 360, "train_end": "2024-04-30"},
    # 2026-11-28: US price-only search trained on 2002-2011 (history before the selection window, never a counted
    # window), gated on the whole selection window 2012-2017; dollar-volume top-300 universe (no share counts before
    # 2011). Trials are US trials (ledger market 'us').
    "us_long": {"rebalances": (5, 21), "beta_window": 60, "eval_start": "2002-01-01", "train_end": "2011-12-31",
                "ledger_market": "us"},
    # 2026-11-28: crypto with the top 100 by quote volume (wide universe); crypto trials
    "crypto_wide": {"rebalances": (6, 42), "beta_window": 360, "train_end": "2024-04-30", "ledger_market": "crypto",
                    "universe_n": 100},
    # 2026-11-28 20:30 KST (owner: "apply the crypto_wide method to US stocks, keep and widen crypto"): propose-only
    # markets (no track-B pass, lab/search/SEARCH_B.md section 11); candidates go through track C.
    "us_wide": {"rebalances": (5, 21), "beta_window": 60, "eval_start": "2002-01-01", "train_end": "2011-12-31",
                "ledger_market": "us", "universe_n": 1000},
    "crypto_xwide": {"rebalances": (6, 42), "beta_window": 360, "train_end": "2024-04-30", "ledger_market": "crypto",
                     "universe_n": 200},
}
DV_UNIVERSE = {"n": 300, "refresh": 21, "min_history": 252, "window": 63, "min_obs": 50, "min_dollar_volume": 1.0e6}


def crypto_search_dir() -> Path:
    return labcfg.crypto_data_dir() / "search"


def crypto_ledger() -> L.Ledger:
    from lab import panel_crypto
    return L.Ledger(data_grade=labcfg.read_crypto_data_grade(), slicer=panel_crypto.slice_panel)


def prepare_crypto() -> Path:
    from lab import panel_crypto as PC
    from lab import store_crypto as SC
    from lab import universe, universe_crypto
    changed = SC.verify_manifest()
    if changed:
        raise RuntimeError(f"crypto store differs from its MANIFEST ({len(changed)} files)")
    snap = SC.read_manifest()["snapshot_id"]
    full = PC.build_panel("4h")
    sel = crypto_ledger().selection_panel(full, "crypto")
    del full
    s1 = sel.eval_end
    keep = [j for j, s in enumerate(sel.sids) if sel.first_ts[j].astype("datetime64[D]") <= s1]
    import dataclasses
    sel = dataclasses.replace(sel, sids=[sel.sids[j] for j in keep], first_ts=sel.first_ts[keep],
                              **{f: getattr(sel, f)[:, keep] for f in PC.ARRAY_FIELDS})
    uni = universe_crypto.build_universe(sel, exclude_sids=(CRYPTO_HEDGE,), **CRYPTO_UNIVERSE)
    hedge = universe.hedge_returns(sel, CRYPTO_HEDGE)
    out = crypto_search_dir() / f"sel_crypto_{snap[:12]}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out.with_suffix(".panel.npz")
    PC.save_panel(sel, tmp_p)
    with np.load(tmp_p, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    tmp_p.unlink()
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, universe=uni, hedge=hedge, **arrays)
    tmp.replace(out)
    meta = {"market": "crypto", "snapshot_id": snap, "data_grade": labcfg.read_crypto_data_grade(),
            "interval": "4h", "eval_start": str(sel.eval_start), "eval_end": str(sel.eval_end),
            "first": str(sel.dates[0]), "last": str(sel.dates[-1]), "T": sel.T, "N": sel.N,
            "universe": CRYPTO_UNIVERSE, "hedge_sid": CRYPTO_HEDGE, "member_rows": int(uni.sum())}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def load_crypto_selection(path: Path):
    from lab import panel_crypto as PC
    wd = L.load_windows(labcfg.WINDOWS_PATH)
    s0, s1 = L.window_bounds(wd, "crypto", "selection")
    p = PC.load_panel(path)
    if p.dates[-1].astype("datetime64[D]") > s1 or p.eval_end is None or p.eval_end > s1 or p.eval_start != s0:
        raise RuntimeError(f"{path} extends past the crypto selection end {s1} or has another eval range: refused")
    with np.load(path, allow_pickle=False) as z:
        uni, hedge = z["universe"].astype(bool), z["hedge"].astype(float)
    if uni.shape != (p.T, p.N) or hedge.shape != (p.T,):
        raise RuntimeError("universe/hedge shapes do not match the crypto panel")
    return p, uni, hedge


@dataclass
class MarketCtx:
    market: str
    snapshot_id: str
    panel: object                 # Panel or CryptoPanel (search code reads only what fasteval/backtest need)
    universe: np.ndarray
    hedge: np.ndarray
    costs: object                 # lab.costs_us.CostModel used by fasteval / run_backtest
    cols: np.ndarray              # union of members of the simulated rows
    r0: int                       # first evaluation row
    rebalances: tuple[int, ...]
    beta_window: int
    blocks: dict = field(default_factory=dict)
    feats: dict = field(default_factory=dict)      # {rb: {name: (B, U) dense raw at decision rows}}
    ranks: dict = field(default_factory=dict)      # {rb: {name: (B, U) member pct ranks, NaN for non-members}}
    member: dict = field(default_factory=dict)     # {rb: (B, U) bool}
    day_index: np.ndarray | None = None            # (n_eval_rows,) day id per evaluation row (crypto), else None
    eval_days: np.ndarray | None = None            # (T_e,) datetime64[D]
    train_days: int = 0                            # number of evaluation days <= train_end
    starts: np.ndarray | None = None
    W: np.ndarray | None = None
    search_dir: Path | None = None
    meta: dict = field(default_factory=dict)


def _dense_ranks(raw: np.ndarray, member: np.ndarray) -> np.ndarray:
    import pandas as pd
    x = np.where(member, raw, np.nan)
    return pd.DataFrame(x).rank(axis=1, method="average", pct=True).to_numpy()


def _finish(ctx: MarketCtx, feats_full: dict[str, np.ndarray], eval_dates_rows: np.ndarray) -> MarketCtx:
    U = ctx.cols.size
    pos = np.full(ctx.panel.N, -1)
    pos[ctx.cols] = np.arange(U)
    for rb in ctx.rebalances:
        bl = FE.build_blocks(ctx.panel, ctx.universe, ctx.hedge, ctx.cols, rb, ctx.r0, ctx.costs, ctx.beta_window)
        ctx.blocks[rb] = bl
        mem = ctx.universe[bl.dec][:, ctx.cols]
        ctx.member[rb] = mem
        ctx.feats[rb] = {n: a[bl.dec] for n, a in feats_full.items()}
        ctx.ranks[rb] = {n: _dense_ranks(v, mem) for n, v in ctx.feats[rb].items()}
    days = eval_dates_rows.astype("datetime64[D]")
    uniq, inv = np.unique(days, return_inverse=True)
    ctx.day_index = inv if uniq.size != days.size else None
    ctx.eval_days = uniq
    ctx.train_days = int(np.sum(uniq <= np.datetime64(SPECS[ctx.market]["train_end"], "D")))
    ctx.starts = MS.year_starts(uniq)
    ctx.W = MS.stationary_counts(uniq.size)
    return ctx


def dv_universe(panel, *, n: int, refresh: int, min_history: int, window: int, min_obs: int,
                min_dollar_volume: float, exclude_sids: tuple[str, ...] = ()) -> np.ndarray:
    """(T, N) bool: top ``n`` by mean as-traded dollar volume over rows ``r-window .. r-1`` at refresh rows ``r``
    (``r % refresh == 0``), held until the next refresh. Eligible: >= ``min_history`` finite closes before ``r``,
    >= ``min_obs`` finite dollar-volume rows in the window, mean >= ``min_dollar_volume``, a close on ``r-1``.
    One share class per company (highest dollar volume; ``universe.cik_of``). Rows <= r-1 only."""
    from lab.universe import _company_ids
    T, N = panel.T, panel.N
    excl = np.array([s in set(exclude_sids) for s in panel.sids], dtype=bool)
    comp = _company_ids(panel.sids)
    hist = np.zeros((T + 1, N), dtype=np.int64)
    np.cumsum(np.isfinite(panel.close), axis=0, out=hist[1:])
    with np.errstate(invalid="ignore", over="ignore"):
        dv = panel.close * panel.volume
    uni = np.zeros((T, N), dtype=bool)
    for r in range(refresh, T, refresh):
        lo = max(0, r - window)
        w = dv[lo:r]
        fin = np.isfinite(w)
        cnt = fin.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(cnt > 0, np.where(fin, w, 0.0).sum(axis=0) / np.maximum(cnt, 1), np.nan)
        ok = (~excl & (hist[r] >= min_history) & (cnt >= min_obs) & np.isfinite(m) & (m >= min_dollar_volume)
              & np.isfinite(panel.close[r - 1]))
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            continue
        order = idx[np.lexsort((idx, -m[idx]))]
        _, first = np.unique(comp[order], return_index=True)
        kept = order[np.sort(first)]
        uni[r:r + refresh, kept[:n]] = True
    return uni


def us_long_context(sel_path: Path | None = None, market: str = "us_long") -> MarketCtx:
    from lab.costs_us import DEFAULT_COSTS
    from lab.search import features as F1
    from lab.search.prepare import load_selection, search_dir
    from lab.search.run import current_selection_file
    from lab.universe import HEDGE_SID
    sp = SPECS[market]
    sel = load_selection(sel_path or current_selection_file(), "us")
    p = sel.panel
    dvu = {**DV_UNIVERSE, "n": int(sp.get("universe_n", DV_UNIVERSE["n"]))}
    uni = dv_universe(p, exclude_sids=(HEDGE_SID,), **dvu)
    r0 = int(np.searchsorted(p.dates, np.datetime64(sp["eval_start"], "D")))
    d0 = min(FE.first_decision(r0, rb, sp["beta_window"]) for rb in sp["rebalances"])
    cols = np.flatnonzero(uni[d0:].any(axis=0))
    t0 = time.time()
    feats = F1.compute_all(F1.ctx_from_panel(p, cols, sel.hedge))
    log.info("%s features: %d in %.0fs (U=%d)", market, len(feats), time.time() - t0, cols.size)
    ctx = MarketCtx(market=market, snapshot_id=p.snapshot_id, panel=p, universe=uni, hedge=sel.hedge,
                    costs=DEFAULT_COSTS, cols=cols, r0=r0, rebalances=sp["rebalances"], beta_window=sp["beta_window"],
                    search_dir=search_dir(), meta={"universe": f"dollar-volume top {dvu['n']}", **dvu})
    return _finish(ctx, feats, p.dates[r0:])


def us_context(sel_path: Path | None = None) -> MarketCtx:
    from lab.costs_us import DEFAULT_COSTS
    from lab.search import features as F1
    from lab.search import features_fund as F2
    from lab.search.prepare import load_selection, search_dir
    from lab.search.run import current_selection_file
    sp = SPECS["us"]
    sel = load_selection(sel_path or current_selection_file(), "us")
    p = sel.panel
    r0 = int(np.searchsorted(p.dates, p.eval_start))
    d0 = min(FE.first_decision(r0, rb, sp["beta_window"]) for rb in sp["rebalances"])
    cols = np.flatnonzero(sel.universe[d0:].any(axis=0))
    t0 = time.time()
    feats = F1.compute_all(F1.ctx_from_panel(p, cols, sel.hedge))
    if sel.fund is not None:
        feats.update(F2.compute_all(sel.fund, sel.fund_cols, sel.financial, p.mcap, cols))
    log.info("us features: %d in %.0fs (U=%d)", len(feats), time.time() - t0, cols.size)
    ctx = MarketCtx(market="us", snapshot_id=p.snapshot_id, panel=p, universe=sel.universe, hedge=sel.hedge,
                    costs=DEFAULT_COSTS, cols=cols, r0=r0, rebalances=sp["rebalances"], beta_window=sp["beta_window"],
                    search_dir=search_dir(), meta=dict(sel.meta))
    return _finish(ctx, feats, p.dates[r0:])


def current_crypto_file() -> Path:
    from lab import store_crypto as SC
    snap = SC.read_manifest()["snapshot_id"]
    p = crypto_search_dir() / f"sel_crypto_{snap[:12]}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run python -m lab.search.market prepare-crypto")
    return p


def crypto_context(sel_path: Path | None = None, market: str = "crypto") -> MarketCtx:
    from lab.costs_crypto import DEFAULT_CRYPTO_COSTS
    from lab.search import features_crypto as F3
    sp = SPECS[market]
    p, uni, hedge = load_crypto_selection(sel_path or current_crypto_file())
    if sp.get("universe_n"):
        from lab import universe_crypto
        uni = universe_crypto.build_universe(p, exclude_sids=(CRYPTO_HEDGE,),
                                             **{**CRYPTO_UNIVERSE, "n": int(sp["universe_n"])})
    days = p.dates.astype("datetime64[D]")
    r0 = int(np.searchsorted(days, p.eval_start))
    d0 = min(FE.first_decision(r0, rb, sp["beta_window"]) for rb in sp["rebalances"])
    cols = np.flatnonzero(uni[d0:].any(axis=0))
    proxy = SimpleNamespace(T=p.T, N=p.N, dates=p.dates, ret=p.ret, close=p.close, tradable=p.tradable,
                            mcap=np.full((p.T, p.N), np.nan), snapshot_id=p.snapshot_id)
    t0 = time.time()
    feats = F3.compute_all(p, cols, hedge)
    log.info("crypto features: %d in %.0fs (U=%d)", len(feats), time.time() - t0, cols.size)
    ctx = MarketCtx(market=market, snapshot_id=p.snapshot_id, panel=proxy, universe=uni, hedge=hedge,
                    costs=DEFAULT_CRYPTO_COSTS.as_backtest_model(), cols=cols, r0=r0, rebalances=sp["rebalances"],
                    beta_window=sp["beta_window"], search_dir=crypto_search_dir(),
                    meta={"interval": p.interval, "crypto_costs": DEFAULT_CRYPTO_COSTS.describe()})
    return _finish(ctx, feats, p.dates[r0:])


def context(market: str) -> MarketCtx:
    if market in ("crypto_wide", "crypto_xwide"):
        return crypto_context(market=market)
    if market == "us_wide":
        return us_long_context(market="us_wide")
    return {"us": us_context, "crypto": crypto_context, "us_long": us_long_context}[market]()


def ledger_market(market: str) -> str:
    return SPECS[market].get("ledger_market", market)


def daily(ctx: MarketCtx, rows: np.ndarray) -> np.ndarray:
    """(C, n_eval_rows) row returns -> (C, T_e) daily compounded returns."""
    if ctx.day_index is None:
        return rows
    lg = np.log1p(np.maximum(rows, -0.999999))
    out = np.zeros((rows.shape[0], ctx.eval_days.size))
    np.add.at(out.T, ctx.day_index, lg.T)
    return np.expm1(out)


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if sys.argv[1:] == ["prepare-crypto"]:
        print(prepare_crypto())
    else:
        raise SystemExit("usage: python -m lab.search.market prepare-crypto")
