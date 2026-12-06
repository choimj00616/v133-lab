"""Vectorised screening backtest for track B: the accounting of ``lab.backtest.run_backtest`` (equal weight, top /
bottom ``q``, decision after the close of ``t``, execution at the close of ``t+1``, drift between rebalances,
``lab.costs_us`` costs, ``'lh'`` beta hedge) computed block by block with arrays instead of a daily loop.

Identical to ``run_backtest`` on every evaluation row except one documented simplification:
* **every name is assumed tradable on execution days** (``run_backtest`` keeps an untradable name's drifted weight).
  In the 2012-2017 US selection panel 19 of ~453k member rows are untradable; the parity test in
  ``lab/tests/test_search.py`` bounds the difference, and every survivor is re-run with ``run_backtest`` before it
  can be proposed (``lab.search.confirm``).
Delisting rows (finite ``ret``, NaN ``close``; added 2026-11-28 with the delisted-NASDAQ merge) are modelled as in
``run_backtest``: the holder earns the delisting return on that row, then the position is cash (its growth stays
frozen: no later return, no borrow carry from the next day on, and no trade or turnover at the next rebalance).
A name that delists on its own execution day ``e_b`` is entered at the target in fasteval but frozen at its
pre-trade weight in ``run_backtest`` (the documented "untradable" simplification above; its trading cost differs).

Block ``b``: decision row ``t_b`` (``t_b % rb == 0``, the same grid as ``run_backtest``), execution ``e_b = t_b+1``,
holding rows ``e_b+1 .. e_b+len_b``. At the execution close the book is exactly the target (NAV normalised to 1):
long names ``1/k``, short names ``-1/k``, hedge ``h = beta * 1``. With ``G_i(l)`` the growth of name ``i`` from the
execution close to day ``l`` (NaN returns -> 0, as in ``run_backtest``), ``L_l = mean_long G``, ``S_l = mean_short G``
and ``H_l`` the hedge growth: ``NAV_l = 1 + (L_l - 1) - (S_l - 1)`` (``ls``) or ``1 + (L_l - 1) - h (H_l - 1)``
(``lh``); ``gross_l = NAV_l / NAV_{l-1} - 1``; carry on day ``l`` uses the book at ``l-1``; the trade at
``e_{b+1}`` moves the drifted book ``w_i = G_i/k/NAV`` to block ``b+1``'s target.

Simulation starts at the last decision row ``<= r0 - rb - 2`` (``r0`` = first evaluation row), so every evaluation row
is produced by complete blocks, as in a full-history run.
"""
from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass

import numpy as np

from lab.costs_us import DEFAULT_COSTS, CostModel, trade_bps

BETA_WINDOW = 60


@dataclass(frozen=True)
class Blocks:
    rb: int
    dec: np.ndarray          # (B,) decision rows
    members: np.ndarray      # (B, M) union-column index, ascending, pad = U
    G: np.ndarray            # (B, rb+1, M) growth since execution close; row 0 = 1
    lens: np.ndarray         # (B,) holding days in the block (rb, last block may be shorter)
    Ld: np.ndarray           # (B, M) holding day of the slot's delisting row in the block (rb+1 = none; 0 = on e_b)
    H: np.ndarray            # (B, rb+1) hedge growth
    bps: np.ndarray          # (B, U+1) one-way bps of trades decided at t_b (union columns; pad col)
    Rp: np.ndarray           # (B, W, M) member returns rows t_b-W+1..t_b (NaN -> 0)
    X: np.ndarray            # (B, W) hedge returns same rows
    xok: np.ndarray          # (B,) all W hedge rows finite (beta estimable)
    row0: int                # first output row (= e_0 + 1)
    n_rows: int              # output rows row0 .. row0 + n_rows - 1 (= T-1)
    U: int


def first_decision(r0: int, rb: int, beta_window: int = BETA_WINDOW) -> int:
    d = ((r0 - rb - 2) // rb) * rb
    if d < beta_window:
        raise ValueError("not enough history before the evaluation start")
    return d


def build_blocks(panel, universe: np.ndarray, hedge: np.ndarray, cols: np.ndarray, rb: int, r0: int,
                 costs: CostModel = DEFAULT_COSTS, beta_window: int = BETA_WINDOW) -> Blocks:
    """Precompute block arrays for rebalance ``rb``. ``cols`` (U,) ascending panel columns (all universe members of
    the simulated rows must be inside ``cols``)."""
    T = panel.T
    cols = np.asarray(cols)
    if np.any(np.diff(cols) <= 0):
        raise ValueError("cols must be strictly ascending")
    U = cols.size
    pos = np.full(panel.N, -1)
    pos[cols] = np.arange(U)
    W = int(beta_window)
    d0 = first_decision(r0, rb, W)
    dec = np.arange(d0, T - 1, rb)                     # e_b = t_b + 1 <= T - 1
    B = dec.size
    mem_lists = []
    for t in dec:
        m = np.flatnonzero(universe[t])
        if np.any(pos[m] < 0):
            raise ValueError(f"universe member outside cols on row {t}")
        mem_lists.append(pos[m])
    M = max(1, max(len(m) for m in mem_lists))
    members = np.full((B, M), U, dtype=np.int64)
    for b, m in enumerate(mem_lists):
        members[b, :len(m)] = np.sort(m)
    ret = panel.ret[:, cols]
    close = panel.close[:, cols]
    with np.errstate(invalid="ignore"):
        dl = np.isfinite(ret) & np.isnan(close)
    dl = np.concatenate([dl, np.zeros((T, 1), dtype=bool)], axis=1)        # pad column: never delists
    Ld = np.full((B, M), rb + 1, dtype=np.int64)
    r0f = np.where(np.isfinite(ret), ret, 0.0)
    r0f = np.concatenate([r0f, np.zeros((T, 1))], axis=1)          # pad column U -> 0 return
    hz = np.asarray(hedge, dtype=float)
    G = np.ones((B, rb + 1, M))
    H = np.ones((B, rb + 1))
    lens = np.zeros(B, dtype=np.int64)
    Rp = np.zeros((B, W, M))
    X = np.zeros((B, W))
    xok = np.zeros(B, dtype=bool)
    bps = np.full((B, U + 1), costs.max_bps)
    for b, t in enumerate(dec):
        e = t + 1
        n = min(rb, T - 1 - e)
        lens[b] = n
        mb = members[b]
        blk = dl[e:e + 1 + n][:, mb]                                     # rows e .. e+n (holding day 0..n)
        if blk.any():
            hit = blk.any(axis=0)
            Ld[b, hit] = np.argmax(blk[:, hit], axis=0)
        if n > 0:
            G[b, 1:n + 1] = np.cumprod(1.0 + r0f[e + 1:e + 1 + n][:, mb], axis=0)
            G[b, n + 1:] = G[b, n]
            hb = hz[e + 1:e + 1 + n]
            if np.any(~np.isfinite(hb)):
                raise ValueError(f"hedge not finite in block starting row {e}")
            H[b, 1:n + 1] = np.cumprod(1.0 + hb)
            H[b, n + 1:] = H[b, n]
        Rp[b] = r0f[t - W + 1:t + 1][:, mb]
        X[b] = hz[t - W + 1:t + 1]
        xok[b] = bool(np.all(np.isfinite(X[b])))
        full_bps = trade_bps(panel.mcap[t], universe[t], costs)
        bps[b, :U] = full_bps[cols]
    X = np.where(np.isfinite(X), X, 0.0)
    row0 = int(dec[0] + 2)
    return Blocks(rb=rb, dec=dec, members=members, G=G, lens=lens, Ld=Ld, H=H, bps=bps, Rp=Rp, X=X, xok=xok,
                  row0=row0, n_rows=int(T - row0), U=U)


def gather(blocks: Blocks, feat: np.ndarray) -> np.ndarray:
    """(B, M) values of a (T, U) union-column array at each block's decision row and member slots (pad -> NaN)."""
    f = np.concatenate([feat, np.full((feat.shape[0], 1), np.nan)], axis=1)
    return f[blocks.dec[:, None], blocks.members]


def select(V: np.ndarray, valid_slot: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Long / short slot masks (B, M) and k (B,) following ``backtest.target_weights`` (ties: lower slot first =
    lower column index first, slots are ascending in column index)."""
    valid = valid_slot & np.isfinite(V)
    n = valid.sum(axis=1)
    big = np.where(valid, V, np.inf)
    order = np.argsort(big, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(V.shape[1])[None, :].repeat(V.shape[0], 0), axis=1)
    k = np.floor(q * n + 1e-9).astype(np.int64)
    with np.errstate(invalid="ignore"):
        vmax = np.where(valid, V, -np.inf).max(axis=1)
        vmin = big.min(axis=1)
    flat = (k == 0) | ~(vmax > vmin)
    k = np.where(flat, 0, k)
    long = valid & (rank >= (n - k)[:, None]) & (rank < n[:, None])
    short = valid & (rank < k[:, None])
    return long, short, k


@dataclass
class SimOut:
    gross: np.ndarray       # (C, n_rows)
    cost: np.ndarray        # (C, n_rows)
    turnover: np.ndarray    # (C, n_rows)


def simulate(blocks: Blocks, V: np.ndarray, qs: tuple[float, ...], modes: tuple[str, ...],
             costs: CostModel = DEFAULT_COSTS, beta_fallback: float = 1.0) -> SimOut:
    """Daily gross / cost / turnover for every (q, mode) combination, ordered q-major: index = iq*len(modes)+im."""
    bl = blocks
    B, M = bl.members.shape
    U = bl.U
    valid_slot = bl.members < U
    rows_b = np.repeat(np.arange(B), M)
    cols_flat = bl.members.ravel()
    Lmax = bl.rb
    day_ok = np.arange(1, Lmax + 1)[None, :] <= bl.lens[:, None]          # (B, Lmax)
    trade_row = np.zeros((B, Lmax), dtype=bool)                            # trade at the close of e_{b+1}
    has_next = np.arange(B) < B - 1
    trade_row[has_next, Lmax - 1] = True                                   # non-last blocks are full (len = rb)
    flat_mask = day_ok.ravel()
    C = len(qs) * len(modes)
    n_out = int(flat_mask.sum())
    if n_out != bl.n_rows:
        raise AssertionError("block days do not tile the output rows")
    G_out = SimOut(gross=np.zeros((C, n_out)), cost=np.zeros((C, n_out)), turnover=np.zeros((C, n_out)))
    borrow = costs.borrow_rate_annual / costs.trading_days_per_year
    hcarry = costs.hedge_carry_annual / costs.trading_days_per_year
    any_dl = bool((bl.Ld <= Lmax).any())
    alive = (np.arange(Lmax + 1)[None, :, None] < bl.Ld[:, None, :]) if any_dl else None   # (B, Lmax+1, M)
    alive_end = (bl.lens[:, None] < bl.Ld) if any_dl else None                              # (B, M)
    for iq, q in enumerate(qs):
        long, short, k = select(V, valid_slot, q)
        kk = np.maximum(k, 1).astype(float)
        wl = long / kk[:, None]
        ws = short / kk[:, None]
        Lp = np.einsum("blm,bm->bl", bl.G, wl)                              # (B, Lmax+1), row 0 = 1 or 0
        Sp = np.einsum("blm,bm->bl", bl.G, ws)
        active = k > 0
        Lp = np.where(active[:, None], Lp, 1.0)
        for im, mode in enumerate(modes):
            ci = iq * len(modes) + im
            if mode == "ls":
                Sx = np.where(active[:, None], Sp, 1.0)
                nav = 1.0 + (Lp - 1.0) - (Sx - 1.0)
                if any_dl:                                                  # cashed-out shorts pay no borrow
                    Sa = np.einsum("blm,bm->bl", bl.G * alive, ws)
                    short_not = np.where(active[:, None], Sa, 0.0)
                else:
                    short_not = np.where(active[:, None], Sx, 0.0)          # short notional (NAV units x nav)
                h = np.zeros(B)
                hed_not = np.zeros_like(nav)
            elif mode == "lh":
                bsk = np.einsum("bwm,bm->bw", bl.Rp, wl)                    # basket past returns (B, W)
                xc = bl.X - bl.X.mean(axis=1, keepdims=True)
                bc = bsk - bsk.mean(axis=1, keepdims=True)
                vx = (xc * xc).sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    beta = np.where(bl.xok & (vx > 0), (xc * bc).sum(axis=1) / np.where(vx > 0, vx, 1.0),
                                    beta_fallback)
                h = np.where(active, beta, 0.0)
                nav = 1.0 + (Lp - 1.0) - h[:, None] * (bl.H - 1.0)
                short_not = np.zeros_like(nav)
                hed_not = np.abs(h)[:, None] * bl.H
            else:
                raise ValueError(mode)
            if np.any(nav <= 0):
                raise ArithmeticError("portfolio wiped out")
            gross = nav[:, 1:] / nav[:, :-1] - 1.0                          # (B, Lmax)
            carry = borrow * short_not[:, :-1] / nav[:, :-1] + hcarry * hed_not[:, :-1] / nav[:, :-1]
            # trades at e_{b+1}: drifted book of block b -> target of block b+1
            end = bl.lens
            g_end = bl.G[np.arange(B), end]                                 # (B, M)
            nav_end = nav[np.arange(B), end]
            sgn = (long.astype(float) - (short.astype(float) if mode == "ls" else 0.0))
            w_end = sgn * g_end / kk[:, None] / nav_end[:, None]
            if any_dl:
                w_end = np.where(alive_end, w_end, 0.0)                     # cashed out: nothing to trade
            w_tgt = sgn / kk[:, None]
            Wend = np.zeros((B, U + 1))
            Wtgt = np.zeros((B, U + 1))
            Wend[rows_b, cols_flat] = w_end.ravel()
            Wtgt[rows_b, cols_flat] = w_tgt.ravel()
            dw = Wtgt[1:, :U] - Wend[:-1, :U]                               # (B-1, U)
            tc = (np.abs(dw) * bl.bps[1:, :U]).sum(axis=1) * 1e-4
            sec = np.maximum(-dw, 0.0).sum(axis=1) * costs.sec_fee_bps * 1e-4
            turn = np.abs(dw).sum(axis=1)
            h_pre = h[:-1] * bl.H[np.arange(B - 1), end[:-1]] / nav_end[:-1]
            htc = np.abs(h[1:] - h_pre) * costs.hedge_bps * 1e-4
            trade_cost = np.zeros((B, Lmax))
            trade_turn = np.zeros((B, Lmax))
            trade_cost[:-1, Lmax - 1] = tc + sec + htc
            trade_turn[:-1, Lmax - 1] = turn
            G_out.gross[ci] = gross.ravel()[flat_mask]
            G_out.cost[ci] = (carry + trade_cost).ravel()[flat_mask]
            G_out.turnover[ci] = trade_turn.ravel()[flat_mask]
    return G_out


def module_source() -> str:
    return inspect.getsource(sys.modules[__name__])
