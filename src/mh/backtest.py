"""Vectorised paper backtest for mid-horizon genomes on one lane (no look-ahead).

pnl attribution: weights w[t] are decided with data up to bar-end t, executed at
xpx[t] (one execution step later: 1 h for lanes with bars >= 1 h, one bar for 5 m / 15 m)
and earn xret[t+1]; funding fund[t+1] is charged to w[t] (long pays positive funding);
trading cost = per-side cost * traded notional at t, booked in bar t+1.

Exposure (audit F9 / D11, 2026-11-21): ``target_weights`` normalises each side to 0.5 (gross 1)
on a rebalance row; smoothing shrinks it, the beta hedge renormalises, ``vol_target`` scales by
0.25 .. 2 and ``cap_gross`` then clips every row to ``MH_MAX_GROSS`` (default 1x gross), so the
book is never levered above 1x by default.  The participation cap and the minimum-order filter
(``MH_MIN_ORDER_USD``) only lower or freeze exposure.  ``metrics()["expo"]`` is the mean gross
of the held weights (<= MH_MAX_GROSS).  There is no margin / liquidation model.  The per-side
cost is also floored by the L2 fill model when it has usable data (``liq_extra``).

Costs (audit F5, 2026-11-21 - only ever stricter than the flat 6.5 bps):
  * per-side cost = ``PERP_COST_BPS_SIDE`` + a liquidity add-on that grows with the
    point-in-time ``liq_rank`` (0 for the top ``LIQ_COST_FREE_RANK`` names);
  * between rebalances the weights are held *constant*, which is a continuous rebalance
    back to target.  That restoring trade (``|w_i (r_i - R)| / (1 + R)`` per bar) used to be
    free; it is now added to the traded notional (upper bound of the exact drift turnover);
  * positions are capped at ``MAX_PARTICIPATION`` of the trailing daily turnover for an
    assumed book of ``MH_BOOK_USD`` (no renormalisation: the excess stays in cash).

Missing prices (audit F3, review item 4), for EVERY run of bars without a real execution price
(interior gap or tail; ``panel.last_src_ms`` excludes the 3 h ffill at the tail): the weight is
frozen at its last priced value (no trade without a price).  If the run is still going after
``GONE_TOL_DAYS`` (or at the status history's ``gone_ms`` when that falls inside the run), the
frozen position loses ``DELIST_LOSS`` of its notional at that bar and the name is flat until it
trades again; a run that ends earlier is only frozen.  Each bar uses only "no price since L":
whether the name comes back is never used, so a longer or later panel never restates a bar.
``DELIST_LOSS`` is an assumption, not a measurement.  After freezing, the gross cap is re-applied
to the tradeable names only (``_cap_free``).

Statistics unit: lanes below 4 h compute Sharpe / DSR on **daily** net returns
(``ret_unit``); the 4 h lane keeps bar units so its archive stays comparable.
"""
import numpy as np

from mh import feats as F
from mh import genome as G
from mh import mhconfig as C

PERP = C.PERP_COST_BPS_SIDE / 1e4
SPOT = C.SPOT_COST_BPS_SIDE / 1e4
MIN_NAMES = 10
VT_TARGET_BAR = 0.20 / np.sqrt(C.BARS_PER_YEAR)
# ---- 2026-11-21 audit constants (read with getattr: mhconfig belongs to another work package)
LIQ_COST_FREE_RANK = int(getattr(C, "LIQ_COST_FREE_RANK", 10))       # ranks below pay the base cost
LIQ_COST_SLOPE_BPS = float(getattr(C, "LIQ_COST_SLOPE_BPS", 1.5))    # bps per doubling of rank
MH_BOOK_USD = float(getattr(C, "MH_BOOK_USD", 1_000_000.0))          # assumed book notional
MAX_PARTICIPATION = float(getattr(C, "MAX_PARTICIPATION", 0.01))     # of trailing daily turnover
DELIST_LOSS = float(getattr(C, "DELIST_LOSS", 0.5))                  # terminal loss share
GONE_TOL_DAYS = float(getattr(C, "GONE_TOL_DAYS", 7.0))              # tail lag that is not delisting
# ---- D11 execution realism (wave 2)
MH_MAX_GROSS = float(getattr(C, "MH_MAX_GROSS", 1.0))                # gross exposure cap (vol target)
MH_MIN_ORDER_USD = float(getattr(C, "MH_MIN_ORDER_USD", 100.0))      # smaller target changes skipped
MH_FILL_NOTIONAL_USD = float(getattr(C, "MH_FILL_NOTIONAL_USD", 0.02 * MH_BOOK_USD))  # per-order size
MH_FILL_TTL_H = float(getattr(C, "MH_FILL_TTL_H", 6.0))              # fill-floor cache lifetime
assert LIQ_COST_SLOPE_BPS >= 0 and DELIST_LOSS >= 0, "costs may only become stricter"
assert 0 < MH_MAX_GROSS <= 1.0 + 1e-9 or getattr(C, "MH_ALLOW_LEVERAGE", False), \
    "D11: no leverage above 1x gross by default"


# ------------------------------------------------------------------ helpers
def _normalize_ls(w):
    pos = np.where(w > 0, w, 0).sum(1, keepdims=True)
    neg = -np.where(w < 0, w, 0).sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        wl = np.where(w > 0, w / pos, 0) * 0.5
        ws = np.where(w < 0, w / neg, 0) * 0.5
    out = np.nan_to_num(wl + ws)
    bad = (pos[:, 0] <= 0) | (neg[:, 0] <= 0)
    out[bad] = 0
    return out.astype(np.float32)


def ret_unit(x, daily=None):
    """Return series in the lane's Sharpe unit: daily sums for lanes below 4 h.

    Accepts a 1-D series or a 2-D (replicas, bars) block and aggregates along the bar axis."""
    d = C.BARS_PER_DAY if (C.DAILY_SR if daily is None else daily) else 1
    x = np.asarray(x, float)
    if d <= 1:
        return x
    n = x.shape[0] if x.ndim == 1 else x.shape[1]
    k = n // d
    if k < 5:
        return x
    if x.ndim == 1:
        return x[n - k * d:].reshape(k, d).sum(1)
    return x[:, n - k * d:].reshape(x.shape[0], k, d).sum(2)


def market_gate(p, kind, q):
    """Regime gate from the cross-sectional median HAR vol vs its trailing quantile."""
    key = ("gate", kind, q)
    if key in p._cache:
        return p._cache[key]
    har = F.terminal(p, "har")
    U = p.universe(50)
    with np.errstate(all="ignore"):
        mv = np.nanmedian(np.where(U, har, np.nan), axis=1)
    import pandas as pd
    s = pd.Series(mv)
    thr = s.rolling(C.GATE_Q_WINDOW, min_periods=C.GATE_MIN_PERIODS).quantile(q).shift(1).values
    on = np.where(np.isfinite(thr), (mv <= thr) if kind == "calm" else (mv >= thr), False)
    p._cache[key] = on
    return on


def _universe(p, n):
    key = ("U", n)
    if key not in p._cache:
        p._cache[key] = p.universe(n)
    return p._cache[key]


def _clean(p, name):
    key = ("clean", name)
    if key not in p._cache:
        p._cache[key] = np.nan_to_num(p.a[name]).astype(np.float32)
    return p._cache[key]


# ------------------------------------------------------------------ fill-model floor (D11)
_FILL = {"state": None}


def set_fill_state(state):
    """Install a fill-model floor (tests, or a caller that built it once per scoring run).
    ``state``: {"usable": bool, "own": {sym: bps}, "table": {"bps": [...], "n_obs": [...]},
    "edges": [...], "stamp": str}.  ``None`` forces a rebuild on next use."""
    _FILL["state"] = state


def _fill_cache_path():
    import os
    return os.path.join(C.STATE_DIR, "mh_fill_floor.json")


def build_fill_state(p, notional=None, write=True):
    """Fill-model floor built ONCE per scoring run (D11): ``fillmodel.build_bucket_table`` over the
    symbols with L2 data, ranked by the panel's latest liq_rank, plus each symbol's own usable
    cost (``fillmodel.cost_for_symbol``).  ``usable`` is False when no symbol has usable L2 data:
    scoring then uses the rank cost alone.  Any failure is fail-soft to the rank cost (which is
    never cheaper than before)."""
    import json
    import os
    import time
    notional = float(MH_FILL_NOTIONAL_USD if notional is None else notional)
    st = {"usable": False, "own": {}, "table": None, "edges": [], "notional": notional,
          "stamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        from mh import fillmodel as FM
        rank_last = {s: float(p.liq_rank[-1, j]) for j, s in enumerate(p.symbols)} if p.T else {}
        syms = [s for s in FM.symbols() if s in rank_last]
        results = {s: FM.rebalance_cost_bps(s, notional) for s in syms}
        table = FM.build_bucket_table(notional, rank_last, results=results)
        own = {}
        for s in syms:
            if results[s].get("usable"):
                own[s] = float(FM.cost_for_symbol(s, notional, rank_last[s], table)["bps"])
        st.update({"own": own, "table": table, "edges": list(FM.BUCKET_EDGES),
                   "usable": bool(own) or bool(sum(table.get("n_obs", []) or [0]))})
    except Exception as e:  # noqa: BLE001
        st["error"] = str(e)[:200]
    if not write:
        return st
    try:
        os.makedirs(C.STATE_DIR, exist_ok=True)
        tmp = _fill_cache_path() + f".{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, _fill_cache_path())
    except OSError:
        pass
    return st


def fill_state(p):
    """Current fill floor: in memory, else the shared JSON cache (< MH_FILL_TTL_H old and same
    notional), else built once from the L2 data."""
    st = _FILL["state"]
    if st is not None:
        return st
    import json
    import os
    import time
    try:
        path = _fill_cache_path()
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < MH_FILL_TTL_H * 3600:
            with open(path) as f:
                c = json.load(f)
            if abs(float(c.get("notional", -1)) - MH_FILL_NOTIONAL_USD) < 1e-6:
                st = c
    except Exception:  # noqa: BLE001
        st = None
    if st is None:
        st = build_fill_state(p)
    _FILL["state"] = st
    return st


def fill_floor_bps(p):
    """(T x N) per-side fill-model floor in bps, or None when the model has no usable data.
    Own-L2 symbols use their own cost; the others the bucket of their point-in-time rank."""
    st = fill_state(p)
    if not st or not st.get("usable"):
        return None
    tab = (st.get("table") or {}).get("bps")
    edges = np.asarray(st.get("edges") or [], np.float64)
    out = np.zeros((p.T, p.N), np.float32)
    if tab and len(edges) and sum((st.get("table") or {}).get("n_obs", []) or [0]):
        b = np.searchsorted(edges, np.asarray(p.liq_rank, np.float64), side="right")
        out = np.asarray(tab, np.float32)[np.minimum(b, len(tab) - 1)]
    for s, v in (st.get("own") or {}).items():
        if s in p.symbols:
            out[:, p.symbols.index(s)] = np.maximum(out[:, p.symbols.index(s)], np.float32(v))
    return out


def liq_extra(p):
    """(T x N) float32 cost add-on above the 6.5 bps base (fraction of notional) for a trade
    decided at row t: ``LIQ_COST_SLOPE_BPS`` per doubling of the point-in-time rank beyond
    ``LIQ_COST_FREE_RANK``, raised to the fill-model floor where that floor is higher (D11):
    per-side cost = max(rank cost, fill-model bucket / own-L2 cost).  The only cached cost
    array (one T x N float32)."""
    st = fill_state(p)
    key = ("liq_extra", str(st.get("stamp")) if st else "")
    if key not in p._cache:
        for k in [k for k in p._cache if isinstance(k, tuple) and k and k[0] == "liq_extra"]:
            del p._cache[k]
        r = np.minimum(np.asarray(p.liq_rank, np.float32), np.float32(1000.0))
        free = np.float32(max(1, LIQ_COST_FREE_RANK))
        with np.errstate(invalid="ignore", divide="ignore"):
            extra = np.where(r >= free, np.float32(LIQ_COST_SLOPE_BPS) * np.log2((r + 1) / free), 0)
        extra = (np.maximum(np.nan_to_num(extra), 0) / np.float32(1e4)).astype(np.float32)
        fl = fill_floor_bps(p)
        if fl is not None:
            extra = np.maximum(extra, fl / np.float32(1e4) - np.float32(PERP)).astype(np.float32)
        p._cache[key] = extra
    return p._cache[key]


def cost_matrix(p, base=PERP):
    """(T x N) per-side cost of a trade decided at row t (F5): ``base`` (default the 6.5 bps
    guard) + the liquidity add-on.  Never below ``base``.  Not cached (transient)."""
    return liq_extra(p) + np.float32(base)


def position_cap(p):
    """(T x N) max |weight| = MAX_PARTICIPATION x trailing 30 d daily turnover / MH_BOOK_USD."""
    key = ("poscap",)
    if key not in p._cache:
        adv = F.roll_mean(np.asarray(p.turnover, np.float32), C.bars_days(30), minp=1) * C.BARS_PER_DAY
        cap = MAX_PARTICIPATION * np.nan_to_num(adv) / max(MH_BOOK_USD, 1.0)
        p._cache[key] = np.maximum(cap, 0.0).astype(np.float32)
    return p._cache[key]


def cap_weights(w, p):
    """Clip |w| to the participation cap; the excess is left in cash (never re-levered)."""
    cap = position_cap(p)
    return (np.sign(w) * np.minimum(np.abs(w), cap)).astype(np.float32)


def cap_gross(w, max_gross=None):
    """D11: scale any row whose gross exposure sum|w| exceeds ``MH_MAX_GROSS`` (default 1x)
    down to it.  Only ever reduces exposure."""
    mg = float(MH_MAX_GROSS if max_gross is None else max_gross)
    g = np.abs(w).sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = np.where(g > mg, mg / np.where(g > 0, g, 1.0), 1.0)
    return (w * sc).astype(np.float32)


def min_order_filter(w, p, min_usd=None, book_usd=None):
    """D11: a target change smaller than ``MH_MIN_ORDER_USD`` (of an ``MH_BOOK_USD`` book) is not
    traded - the held weight stays where it was.  Closing a position to exactly 0 is always
    allowed.  The held (not the target) weight is what earns and what pays the drift cost in
    ``pnl``, so skipping an order never makes a rebalance free."""
    thr = float(MH_MIN_ORDER_USD if min_usd is None else min_usd) / max(
        float(MH_BOOK_USD if book_usd is None else book_usd), 1.0)
    mg = float(MH_MAX_GROSS)
    if thr <= 0 or not len(w):
        return w
    w = np.asarray(w, np.float32)
    out = np.empty_like(w)
    held = np.zeros(w.shape[1], np.float32)
    change = np.ones(len(w), bool)
    change[1:] = np.any(w[1:] != w[:-1], axis=1)
    for t in range(len(w)):
        if change[t] or t == 0:
            tgt = w[t]
            do = (np.abs(tgt - held) >= thr) | ((tgt == 0) & (held != 0))
            nxt = np.where(do, tgt, held).astype(np.float32)
            if np.abs(nxt).sum() > mg + 1e-7:      # skipping would breach the gross cap:
                nxt = tgt.astype(np.float32)       # execute the whole (capped) target instead
            held = nxt
        out[t] = held
    return out


def _real_exec(p):
    """(T x N) bool: the execution price of row t is a real bar (point in time)."""
    T, N = p.T, p.N
    real = np.isfinite(np.asarray(p.a["xpx"]))
    ls = np.asarray(getattr(p, "last_src_ms", np.zeros(N)), np.int64).reshape(-1)
    if ls.shape[0] == N and np.any(ls > 0):
        xt = np.asarray(p.ts, np.int64) + int(C.EXEC_MS)
        real &= (ls <= 0)[None, :] | (xt[:, None] <= ls[None, :])
    return real


def gone_plan(p):
    """Point-in-time plan for bars without an execution price (F3, review item 4).

    For every run of bars without a real execution price (interior gap OR tail), with ``L`` the
    last priced bar before it and ``e`` the first priced bar after it (``T`` if none):
      * bars ``L+1 .. min(e, D) - 1``: the weight is **frozen** at ``w[L]`` (no trade without a
        price: no stale-price exit, no entry);
      * ``D`` = ``L + 1 + GONE_TOL_DAYS`` bars, or earlier the first bar at/after the status
        history's ``gone_ms`` when that falls inside the run.  If the run is still going at D
        (``D < e``), the disappearance is *known at D*: the frozen position loses
        ``DELIST_LOSS`` of its notional at bar D and the name is flat until it trades again.
      * a run that ends before D (the name came back) is only frozen - no loss.
    Every decision at bar t uses only "no price since L" (known at t): whether the name comes
    back later is never used, neither to book nor to skip the loss.  A run before a name's
    first price (``L = -1``) is simply flat.
    -> dict(runs=[(n, L, e, D)], frozen (T,N), removed (T,N), capture (T,N), loss_at {t: [n]})
    """
    key = ("gone_plan",)
    if key in p._cache:
        return p._cache[key]
    T, N = p.T, p.N
    real = _real_exec(p)
    ts = np.asarray(p.ts, np.int64)
    tol = max(3, int(round(GONE_TOL_DAYS * C.BARS_PER_DAY)))
    gm = np.asarray(getattr(p, "gone_ms", np.zeros(N)), np.int64).reshape(-1)
    if gm.shape[0] != N:
        gm = np.zeros(N, np.int64)
    frozen = np.zeros((T, N), bool)
    removed = np.zeros((T, N), bool)
    capture = np.zeros((T, N), bool)
    runs, loss_at = [], {}
    for n in np.nonzero(~real.all(0))[0] if T else []:
        miss = (~real[:, n]).astype(np.int8)
        d = np.diff(np.concatenate([[0], miss, [0]]))
        for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            s, e, L = int(s), int(e), int(s) - 1
            if L < 0:
                removed[:e, n] = True
                runs.append((int(n), -1, e, e))
                continue
            D = L + 1 + tol
            if gm[n] > 0:
                Dg = int(np.searchsorted(ts, gm[n], side="left"))
                if L + 1 <= Dg < e:
                    D = min(D, Dg)
            capture[L, n] = True
            frozen[L + 1:min(e, D), n] = True
            if D < e:
                removed[D:e, n] = True
                loss_at.setdefault(D, []).append(int(n))
            runs.append((int(n), L, e, int(D)))
    out = {"runs": runs, "frozen": frozen, "removed": removed, "capture": capture, "loss_at": loss_at}
    p._cache[key] = out
    p._cache[("gone_frozen",)] = frozen          # nbytes visible to evolve._trim_cache
    return out


def gone_rows(p):
    """Compatibility view of the LAST run per name -> (L, D): L = last priced bar (T-1 when the
    name is priced at the panel end), D = loss bar (2**40 when not reached in this panel)."""
    plan = gone_plan(p)
    T, N = p.T, p.N
    L = np.full(N, T - 1, np.int64)
    D = np.full(N, np.int64(1) << 40)
    for n, l, e, d in plan["runs"]:
        if e >= T:
            L[n] = l
            D[n] = d if (d < T and l >= 0) else (np.int64(1) << 40)
    return L, D


def _cap_free(w, locked, max_gross=None):
    """Gross cap that only scales the tradeable (not locked) part of each row (review item 5)."""
    mg = float(MH_MAX_GROSS if max_gross is None else max_gross)
    a = np.abs(w)
    g = a.sum(1)
    over = g > mg + 1e-7
    if not over.any():
        return w
    lk = (a * locked).sum(1)
    fr = g - lk
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = np.where(over & (fr > 0), np.maximum(mg - lk, 0.0) / np.where(fr > 0, fr, 1.0), 1.0)
    return np.where(locked, w, w * sc[:, None]).astype(np.float32)


def apply_gone(w, p):
    """-> (weights frozen / removed per ``gone_plan``, terminal-loss series).  The gross cap is
    re-applied to the tradeable names afterwards: a frozen position can push gross above
    ``MH_MAX_GROSS`` while the rest of the book rebalances."""
    plan = gone_plan(p)
    T = len(w)
    loss = np.zeros(T, np.float64)
    if not plan["runs"]:
        return w, loss
    w = np.array(w, copy=True)
    for n, L, e, D in plan["runs"]:
        if L < 0:
            w[:min(e, T), n] = 0
            continue
        held = w[L, n]
        w[L + 1:min(e, D, T), n] = held
        if D < e and D < T:
            loss[D] -= DELIST_LOSS * float(abs(held))
            w[D:min(e, T), n] = 0
    locked = (plan["frozen"] | plan["removed"])[:T]
    return _cap_free(w, locked), loss


def gone_state(plan, t):
    """(frozen mask, removed mask, capture mask) at bar t for the carry loops."""
    return plan["frozen"][t], plan["removed"][t], plan["capture"][t]


def rebal_rows(p, reb, ph):
    abs_t = (p.ts // C.BAR_MS).astype(np.int64)   # independent of panel start
    return np.nonzero(abs_t % reb == ph % reb)[0]


def target_weights(sig, p, b):
    """Signal -> held weights (T x N); targets are computed only on rebalance rows."""
    T, N = sig.shape
    reb = int(b["rebal"])
    R = rebal_rows(p, reb, int(b.get("phase", 0)))
    out = np.zeros((T, N), np.float32)
    if len(R) == 0:
        return out
    U = _universe(p, int(b["univ"]))[R]
    s = np.where(U, sig[R], np.nan)
    cnt = np.isfinite(s).sum(1)
    r = F.cs_rank(s)                                  # [-0.5, 0.5]
    q = float(b["q"])
    if b["wmode"] == "quant":
        w = np.where(r >= 0.5 - q, 1.0, 0.0) - np.where(r <= -0.5 + q, 1.0, 0.0)
    else:
        w = np.where(np.abs(r) >= 0.5 - q, r, 0.0)
    w = np.nan_to_num(w).astype(np.float32)
    if b.get("invvol"):
        v = F.terminal(p, "vol_42")[R]
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.nan_to_num(w / np.where(v > 1e-4, v, np.nan))
    w[cnt < MIN_NAMES] = 0
    w = _normalize_ls(w)
    if b.get("gate"):
        on = market_gate(p, b["gate"], float(b["gate_q"]))[R]
        w[~on] = 0
    if b.get("neutral") == "beta":
        beta = np.nan_to_num(F._beta(p)[R])
        hedge = (w * beta).sum(1)
        w[:, p.btc] -= hedge
        g = np.abs(w).sum(1, keepdims=True)
        w = np.where(g > 0, w / np.maximum(g, 1e-9), 0).astype(np.float32)
    lam = float(b.get("smooth", 0))
    if lam > 0:
        cur = np.zeros(N, np.float32)
        for i in range(len(R)):
            cur = lam * cur + (1 - lam) * w[i]
            cur = np.where(U[i] | (w[i] != 0), cur, 0)     # names that left the universe are closed
            w[i] = cur
    idx = np.searchsorted(R, np.arange(T), side="right") - 1
    ok = idx >= 0
    out[ok] = w[idx[ok]]
    return out


def pnl(w, p, perp_cost=PERP, lag=0):
    """Per-bar net/gross/funding/cost series (length T, index t = bar where pnl lands).

    ``lag`` delays execution by that many extra bars (robustness check, ``exec_lag=2``).
    ``perp_cost`` is the base per-side cost; the liquidity add-on and the drift turnover come
    on top (F5).  ``delist`` is the terminal loss of names that disappear (F3), ``drift`` the
    restoring turnover between rebalances.  ``turn`` stays the position change alone.
    """
    xr = _clean(p, "xret")
    fd = _clean(p, "fund")
    if lag:
        w = np.vstack([np.zeros((lag, w.shape[1]), w.dtype), w[:-lag]]) if lag < len(w) else np.zeros_like(w)
    w, dloss = apply_gone(w, p)
    T = len(w)
    gross = np.zeros(T, np.float64)
    fund = np.zeros(T, np.float64)
    cost = np.zeros(T, np.float64)
    gross[1:] = (w[:-1] * xr[1:]).sum(1)
    fund[1:] = -(w[:-1] * fd[1:]).sum(1)
    dwm = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1]), w.dtype))).astype(np.float32)
    dw = dwm.sum(1, dtype=np.float64)
    # drift: holding w[t-1] over (x_{t-1}, x_t] moves the weights to w(1+r)/(1+R); keeping
    # them constant means trading |w (r - R)| / (1 + R) back at x_t, together with dw[t]
    drift = np.zeros_like(dwm)
    with np.errstate(invalid="ignore", divide="ignore"):
        den = 1.0 + gross[1:, None]
        drift[1:] = np.abs(w[:-1] * (xr[1:] - gross[1:, None].astype(np.float32))) /             np.where(den > 1e-6, den, 1e-6).astype(np.float32)
    drift = np.nan_to_num(drift)
    cm = cost_matrix(p, perp_cost)
    cost[1:] = -(cm[:-1] * (dwm[:-1] + drift[:-1])).sum(1, dtype=np.float64)
    turn = np.zeros(T)
    turn[1:] = dw[:-1]
    dr = np.zeros(T)
    dr[1:] = drift.sum(1, dtype=np.float64)[:-1]
    expo = np.zeros(T)
    expo[1:] = np.abs(w[:-1]).sum(1)
    return {"net": gross + fund + cost + dloss, "gross": gross, "fund": fund, "cost": cost,
            "turn": turn, "expo": expo, "delist": dloss, "drift": dr}


def vol_target(w, p):
    base = pnl(w, p)["gross"]
    import pandas as pd
    d = C.VOL_TARGET_WINDOW
    rv = pd.Series(base).rolling(d, min_periods=max(5, d // 2)).std().shift(1).values
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = np.clip(VT_TARGET_BAR / rv, 0.25, 2.0)
    sc = np.nan_to_num(sc, nan=1.0)
    return (w * sc[:, None]).astype(np.float32)


# ------------------------------------------------------------------ carry (delta-neutral)
def _carry_setup(g, p):
    """Shared setup for the carry book and its placebo.

    ``has_spot`` (point-in-time Bybit USDT spot pair, >= SPOT_HEDGE_LAG_DAYS before the bar)
    is part of the universe, not only of the eligibility test: the *held* book must never
    contain a name whose hedge leg does not exist.  Raising instead of silently using
    "all names" keeps a stale panel from restoring the old accounting illusion.
    Funding eligibility uses the signal-side funding (settled at or before bar end, F4).
    """
    if "has_spot" not in p.a:
        raise RuntimeError("panel has no has_spot mask: rebuild the panel after spot_meta")
    c = g["carry"]
    sig = G.evaluate(g["expr"], p)
    U = p.universe(int(c["univ"])) & np.isfinite(p.prem) & p.a["has_spot"]
    apr = F.roll_mean(F.fund_signal(p), C.CARRY_APR_WINDOW) * C.BARS_PER_YEAR
    elig = U & (apr >= float(c["min_apr"])) & np.isfinite(sig)
    abs_t = (p.ts // C.BAR_MS).astype(np.int64)
    return c, sig, U, elig, abs_t


def carry_legs(p):
    """(basis, proxy) per bar and name for one unit of (long spot, short perp) (F6).

    ``basis[t] = spot_ret[t] - perp_ret[t]`` from real prices at the execution times when the
    panel has the spot close (``spx``) for both bars; otherwise the old premium-index proxy
    ``-d prem[t]`` and ``proxy[t] = True``.  The proxy cannot see a basis between the two real
    prices, so every carry result reports which share of its held weight was proxy-priced.
    """
    key = ("carry_basis",)
    if key in p._cache:
        return p._cache[key], p._cache[("carry_proxy",)]
    dpr = np.nan_to_num(np.diff(np.asarray(p.prem, np.float64), axis=0, prepend=np.nan))
    sp = p.a.get("spx")
    if sp is None:
        basis, proxy = -dpr, np.ones(dpr.shape, bool)
    else:
        sp = np.asarray(sp, np.float64)
        xr = np.asarray(p.a["xret"], np.float64)
        sret = np.full(sp.shape, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            sret[1:] = sp[1:] / sp[:-1] - 1.0
        two = np.isfinite(sret) & np.isfinite(xr)
        basis = np.where(two, np.nan_to_num(sret) - np.nan_to_num(xr), -dpr)
        proxy = ~two
    basis = basis.astype(np.float32)
    p._cache[key] = basis
    p._cache[("carry_proxy",)] = proxy
    return basis, proxy


def _carry_cost(p):
    """(T x N) cost per unit |dw| of the carry book: half on each leg, both legs pay the
    liquidity add-on (spot liquidity is not measured, so it is assumed no better)."""
    return liq_extra(p) + np.float32((PERP + SPOT) / 2.0)


def _carry_series(w, p):
    """Carry pnl attribution for a weight matrix (short perp + long spot, /2 each leg)."""
    w, dloss = apply_gone(w, p)
    fd = np.nan_to_num(p.fund)
    basis, proxy = carry_legs(p)
    T, N = w.shape
    gross = np.zeros(T)
    fund = np.zeros(T)
    cost = np.zeros(T)
    gross[1:] = (w[:-1] * basis[1:]).sum(1) / 2
    fund[1:] = (w[:-1] * fd[1:]).sum(1) / 2
    dwm = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, N), w.dtype)))
    dw = dwm.sum(1)
    cost[1:] = -(_carry_cost(p)[:-1] * dwm[:-1]).sum(1)
    turn = np.zeros(T)
    turn[1:] = dw[:-1]
    expo = np.zeros(T)
    expo[1:] = w[:-1].sum(1)
    px = np.zeros(T)
    with np.errstate(invalid="ignore", divide="ignore"):
        held = np.abs(w[:-1]).sum(1)
        px[1:] = np.where(held > 0, (np.abs(w[:-1]) * proxy[1:]).sum(1) / np.where(held > 0, held, 1), 0.0)
    return {"net": gross + fund + cost + dloss, "gross": gross, "fund": fund, "cost": cost,
            "turn": turn, "expo": expo, "delist": dloss, "proxy": px}


def proxy_share(s):
    """Share of held carry weight-bars priced by the premium-index proxy (1.0 = all proxy)."""
    px, ex = np.asarray(s.get("proxy", []), float), np.asarray(s.get("expo", []), float)
    if not len(px) or not np.any(ex > 0):
        return None
    return float((px * ex).sum() / ex.sum())


def _carry_order(sc, tb):
    """Row-wise order by score desc, ties by point-in-time liquidity rank (never by column
    position: F1).  ``sc`` (N,) or (R, N), ``tb`` (N,)."""
    if sc.ndim == 1:
        return np.lexsort((tb, -sc))
    return np.lexsort(np.stack([np.broadcast_to(tb, sc.shape), -sc]), axis=-1)


def carry_pnl(g, p):
    """Short perp + long spot on the highest predicted-funding names.

    Only names whose Bybit USDT spot pair already existed (``p.has_spot``, point in time)
    may be held: the hedge leg of a delta-neutral carry has to be tradable.  Before
    2026-11-16 this mask did not exist and the books collected funding on perps with no
    spot market at all ("spot" leg priced from the premium index = accounting illusion).
    Book size is ``1/max(n, k)``: when fewer than k names are eligible the rest stays in
    cash instead of putting 100 % on one name.  Each name is capped by the participation
    limit (F5) and a name that disappears is removed with a terminal loss (F3).
    """
    c, sig, U, elig, abs_t = _carry_setup(g, p)
    T, N = sig.shape
    w = np.zeros((T, N), np.float32)
    k, hold, reb = int(c["k"]), int(c["hold"]), int(c["rebal"])
    ph = int(c.get("phase", 0)) % max(1, reb)
    tb = np.asarray(p.liq_rank)
    cap = position_cap(p)
    plan = gone_plan(p)
    cur = np.zeros(N, np.float32)
    frozen = np.zeros(N, np.float32)
    entered = np.full(N, -10**9)
    for t in range(T):
        if abs_t[t] % reb == ph:
            s = np.where(elig[t], sig[t], -np.inf)
            top = _carry_order(s, tb[t])[:k]
            top = top[np.isfinite(s[top])]
            keep = (cur > 0) & ((t - entered) < hold) & U[t]
            new = np.zeros(N, bool)
            new[top] = True
            sel = keep | new
            entered[new & (cur <= 0)] = t
            n = sel.sum()
            cur = np.where(sel, 1.0 / max(int(n), k), 0.0).astype(np.float32)
            cur = np.minimum(cur, cap[t])
        fz, rm, capt = gone_state(plan, t)
        cur = np.where(fz, frozen, np.where(rm, 0.0, cur)).astype(np.float32)
        cur = _cap_free(cur[None, :], (fz | rm)[None, :])[0]
        frozen = np.where(capt, cur, frozen).astype(np.float32)
        w[t] = cur
    return _carry_series(w, p), w


def carry_placebo_srbar(g, p, lo, hi, R=100, seed=0, sig_override=None):
    """Per-period SR of R placebo carry books with random *name membership*.

    Same universe / eligibility / k / hold / rebalance / phase and the same accounting as
    ``carry_pnl`` (legs, liquidity cost, participation cap, terminal loss), but the names are
    drawn uniformly among the eligible ones, so the placebo asks "did the evolved expression
    choose better names than chance?" - not whether a structural funding premium exists.
    R replicas are advanced in one bar loop and only the net series is kept (no R x T x N
    weight tensor).  ``sig_override`` lets a test replay the real selection path with R=1
    and compare against ``carry_pnl``.
    """
    c, _sig, U, elig, abs_t = _carry_setup(g, p)
    k, hold, reb = int(c["k"]), int(c["hold"]), int(c["rebal"])
    ph = int(c.get("phase", 0)) % max(1, reb)
    T, N = elig.shape
    rng = np.random.default_rng(seed)
    fd = np.nan_to_num(p.fund)
    basis, _proxy = carry_legs(p)
    ccost = _carry_cost(p)
    tb = np.asarray(p.liq_rank)
    cap = position_cap(p)
    plan = gone_plan(p)
    gone_at = plan["loss_at"]            # bar D -> names whose terminal loss is booked there
    frozen = np.zeros((R, N), np.float32)
    cur = np.zeros((R, N), np.float32)
    prev = np.zeros((R, N), np.float32)
    prev2 = np.zeros((R, N), np.float32)
    ent = np.full((R, N), -10**9, np.int64)
    net = np.zeros((R, T))
    for t in range(T):
        if t >= 1:
            net[:, t] = (0.5 * (prev * fd[t]).sum(1) + 0.5 * (prev * basis[t]).sum(1)
                         - (ccost[t - 1] * np.abs(prev - prev2)).sum(1))
            for n in gone_at.get(t, ()):
                net[:, t] -= DELIST_LOSS * np.abs(frozen[:, n])
        if abs_t[t] % reb == ph:
            if sig_override is not None:
                sc = np.where(elig[t][None, :], sig_override[t][None, :], -np.inf)
            else:
                sc = np.where(elig[t][None, :], rng.random((R, N)), -np.inf)
            top = _carry_order(sc, tb[t])[:, :k]
            new = np.zeros((R, N), bool)
            np.put_along_axis(new, top, np.isfinite(np.take_along_axis(sc, top, 1)), axis=1)
            keep = (cur > 0) & ((t - ent) < hold) & U[t][None, :]
            sel = keep | new
            ent[new & (cur <= 0)] = t
            n = sel.sum(1, keepdims=True)
            cur = np.where(sel, 1.0 / np.maximum(n, k), 0.0).astype(np.float32)
            cur = np.minimum(cur, cap[t][None, :])
        fz, rm, capt = gone_state(plan, t)
        cur = np.where(fz[None, :], frozen, np.where(rm[None, :], 0.0, cur)).astype(np.float32)
        cur = _cap_free(cur, np.broadcast_to((fz | rm)[None, :], cur.shape))
        frozen = np.where(capt[None, :], cur, frozen).astype(np.float32)
        prev2, prev = prev, cur.copy()
    x = ret_unit(net[:, lo:hi])          # same unit as evaluate()'s sr_bar on this lane
    sd = x.std(1, ddof=1)
    return np.where(sd > 0, x.mean(1) / sd, 0.0)


# ------------------------------------------------------------------ LightGBM panel model
def fwd_label(xret, h):
    """Sum of the next h log returns; NaN when any bar of the horizon is missing (F8)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        lx = np.log1p(np.asarray(xret, np.float64))       # NaN stays NaN
    fwd = np.zeros(lx.shape, np.float64)
    for j in range(1, h + 1):
        fwd[:-j] += lx[j:]
    fwd[-h:] = np.nan
    return fwd


def retrain_rows(p, first, retrain):
    """Model refit rows (F8): one fit at ``first`` (so the first fold is covered), then every
    row whose absolute bar number is a multiple of ``retrain`` - the same instants whatever
    the panel start or window."""
    T = p.T
    if first >= T:
        return []
    abs_t = (np.asarray(p.ts, np.int64) // C.BAR_MS)
    anchors = [int(r) for r in np.nonzero((abs_t % retrain == 0) & (np.arange(T) > first))[0]]
    return [int(first)] + anchors


def ml_signal(g, p, start=0):
    """Walk-forward LightGBM: train on rows whose labels are known (embargo = h).

    F8 (2026-11-21): a label whose horizon contains a missing bar is NaN (it used to count the
    missing bar as a 0 return), and after one first fit the refits are anchored to absolute
    time (``ts // BAR_MS`` multiple of ``retrain``) instead of the panel start, so a rebuilt or
    re-windowed panel refits on the same bars (``retrain_rows``).
    """
    import lightgbm as lgb
    m = g["ml"]
    h = int(m["h"])
    with F.cs_scope(p):                              # D10: cross-section = PIT-known names
        feats = [F.cs_rank(F.terminal(p, n)) for n in m["feats"]]
    X = np.stack(feats, axis=2)                      # T x N x K
    fwd = fwd_label(p.xret, h)
    U = p.universe(C.UNIVERSE_TOP)
    y = F.cs_rank(np.where(U, fwd, np.nan))
    T, N, K = X.shape
    sig = np.full((T, N), np.nan, np.float32)
    retrain = max(int(m["retrain"]), C.ML_RETRAIN_FLOOR)
    first = max(start, int(m["train"]) // 2 + 2 * h)
    rows_r = retrain_rows(p, first, retrain)
    for i, R in enumerate(rows_r):
        lo, hi = max(0, R - int(m["train"]) - h), R - h
        rows = np.arange(lo, hi, 3)
        xs = X[rows].reshape(-1, K)
        ys = y[rows].reshape(-1)
        ok = np.isfinite(ys) & (np.isfinite(xs).sum(1) >= max(2, K // 2)) & U[rows].reshape(-1)
        if ok.sum() < 2000:
            continue
        mdl = lgb.LGBMRegressor(n_estimators=int(m["trees"]), learning_rate=float(m["lr"]),
                                num_leaves=int(m["leaves"]), min_child_samples=200, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1)
        mdl.fit(xs[ok], ys[ok])
        e = rows_r[i + 1] if i + 1 < len(rows_r) else min(T, R + retrain)
        xp = X[R:e].reshape(-1, K)
        pr = np.full(len(xp), np.nan, np.float32)
        okp = np.isfinite(xp).sum(1) >= max(2, K // 2)
        if okp.any():
            pr[okp] = mdl.predict(xp[okp])
        sig[R:e] = pr.reshape(e - R, N)
    return sig


# ------------------------------------------------------------------ entry point
def run(g, p, ml_start=0, exec_lag=None):
    """Returns (series dict, weights).  ``exec_lag`` > 1 delays execution (robustness)."""
    lag = 0 if exec_lag is None else max(0, int(exec_lag) - 1)
    if g["kind"] == "carry":
        return carry_pnl(g, p)
    if g["kind"] == "ml":
        sig = ml_signal(g, p, start=ml_start)
    else:
        sig = G.evaluate(g["expr"], p)
    w = target_weights(sig, p, g["book"])
    if g["book"].get("vt"):
        w = vol_target(w, p)
    w = cap_gross(w)                          # D11: never above MH_MAX_GROSS (1x) gross
    w = cap_weights(w, p)                     # F5 participation limit (after vol targeting)
    w = min_order_filter(w, p)                # D11: orders below MH_MIN_ORDER_USD are skipped
    return pnl(w, p, lag=lag), w


def metrics(s, lo, hi):
    """Annualised stats of the net series on rows [lo, hi) in the lane's return unit."""
    x = np.asarray(s["net"][lo:hi], float)
    n = len(x)
    need = 30 * (C.BARS_PER_DAY if C.DAILY_SR else 1)
    if n < need:
        return {"n": n, "sr": 0.0, "sr_bar": 0.0, "ret": 0.0, "mdd": 0.0, "turn": 0.0, "expo": 0.0}
    y = ret_unit(x)
    ann = 365.0 if len(y) < n else C.BARS_PER_YEAR
    mu, sd = float(np.mean(y)), float(np.std(y, ddof=1))
    sr_bar = mu / sd if sd > 1e-12 else 0.0
    cum = np.cumsum(y)
    mdd = float(np.max(np.maximum.accumulate(cum) - cum)) if len(y) else 0.0
    return {"n": n, "n_unit": len(y), "sr": sr_bar * np.sqrt(ann), "sr_bar": sr_bar,
            "ret": mu * ann, "mdd": mdd,
            "turn": float(np.mean(s["turn"][lo:hi])) * C.BARS_PER_YEAR,
            "expo": float(np.mean(s["expo"][lo:hi])),
            "gross": float(np.mean(s["gross"][lo:hi])) * C.BARS_PER_YEAR,
            "fund": float(np.mean(s["fund"][lo:hi])) * C.BARS_PER_YEAR,
            "cost": float(np.mean(s["cost"][lo:hi])) * C.BARS_PER_YEAR}
