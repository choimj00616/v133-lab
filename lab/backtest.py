"""Signal -> target weights -> held weights -> daily gross/cost/net returns (SPEC section 5).

Timing convention (the whole point of this module)
--------------------------------------------------
Row ``d`` of every array is calendar day ``panel.dates[d]``.

* A **decision** is made after the close of a decision row ``t`` (``t % rebalance == 0``). It may use
  ``signal[t]``, ``universe[t]`` (both "usable after the close of t" by contract), ``panel.mcap[t]`` (built from
  data ``<= t-1``), and for ``mode='lh'`` ``panel.ret[t-W+1..t]`` and ``hedge_ret[t-W+1..t]``. Nothing else.
* It is **executed at the close of** ``e = t + lag`` (``lag >= 1``). Which names actually trade depends on
  ``panel.tradable[e]`` (execution-day information, used only at execution).
* ``w_held[d]`` = weights held *after* any trade at the close of ``d``. They earn ``ret[d+1]``. So the first
  return earned by a decision at ``t`` is ``ret[t+lag+1]``.
* ``hedge_ret[d]`` must follow the ``panel.ret`` convention: the hedge instrument's total return from the
  close of ``d-1`` to the close of ``d``.
* Day ``d``'s gross return is ``sum_i w_held[d-1, i] * ret[d, i]`` (NaN ``ret`` contributes 0, the weight stays
  frozen and the gap return lands on the next bar) minus ``hedge_held[d-1] * hedge_ret[d]``. Day ``d``'s cost is
  the borrow/carry on the positions held during ``d`` plus the cost of the trades executed at the close of ``d``.
  Consequently every output at row ``d`` depends only on input rows ``<= d``.

Weights, drift and renormalisation
----------------------------------
* Targets: among names with ``universe[t]`` True and finite ``signal[t]`` (``n`` names;
  ``+-inf`` signals are invalid), each leg has ``k = floor(q * n + 1e-9)`` names;
  ``k == 0`` or zero cross-sectional dispersion (all signals equal) -> flat target (no positions).
  Top ``k`` by signal are long with weight ``1/k`` each, bottom ``k`` short ``-1/k`` each (``'ls'``);
  ``'lh'`` has only the long leg. Ties are broken by column index (stable sort
  ascending: among equal signals the lower column index ranks lower). Names that are outside the universe or have a
  NaN signal get target 0, i.e. they are closed at that rebalance. *Renormalisation among valid names happens only
  here*: each leg is equal-weighted over the valid names selected for it.
* Between rebalances weights drift with gross returns: ``w_i <- w_i (1 + r_i) / (1 + gross)``. Costs are an
  additive stream (``net = gross - cost``) and do not feed back into weights, so cost scales exactly with
  ``cost_mult``.
* At execution, names with ``tradable[e]`` False keep their drifted weight; all tradable names go exactly to the
  target. **There is no renormalisation after that**: a leg's exposure can differ from 1 until the next rebalance
  at which the frozen names are tradable. Untradable names are not retried between rebalances.
* A held name whose row has a finite ``ret`` but NaN ``close`` (the panel's delisting row) earns that delisting
  return and is then cashed out (weight 0) at no cost and without counting turnover.
* ``'lh'`` hedge: short notional ``h = beta_t * (long exposure after the trade)``, where ``beta_t`` is the OLS
  beta of the *target* long basket's past returns (``sum_i target_i * ret[s, i]``, NaN -> 0) on ``hedge_ret[s]``
  over ``s in [t-W+1, t]`` (rows with non-finite hedge_ret skipped). If fewer than ``beta_min_obs`` rows are usable
  or the hedge variance is 0, ``beta_fallback`` (1.0) is used and counted in ``meta``. The hedge drifts like a
  position and is re-set only at executions; it is assumed always tradable.

Turnover and costs
------------------
``turnover[d] = sum_i |dw_i|`` over stocks traded at the close of ``d`` (traded notional / NAV; each trade counted
once; a full rebuild of a gross-2 book from cash is 2.0, the conventional "half-sum" one-way number is half of
this). Costs (``lab.costs_us``): ``sum_i |dw_i| * bps_i`` with ``bps_i`` from the PIT market-cap rank on the
decision row (unranked -> most expensive), SEC fee on ``max(-dw_i, 0)``, borrow ``rate/252`` per trading day on
short stock notional held during ``d``, hedge ``|dh| * hedge_bps`` and ``|h| * carry/252``. ``cost_mult`` scales
every item.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from lab import costs_us
from lab.costs_us import CostModel, DEFAULT_COSTS
from lab.panel import ARRAY_FIELDS, Panel, _to_day

TIMING = ("decision after close of t (t % rebalance == 0) using rows <= t; executed at close of t+lag; "
          "w_held[d] earns ret[d+1]; first earned return ret[t+lag+1]; output row d depends on input rows <= d")


class BacktestError(ValueError):
    """Invalid input or an impossible portfolio state (e.g. NAV wiped out)."""


@functools.lru_cache(maxsize=1)
def code_version() -> dict:
    """``{'code_commit': HEAD sha or None, 'code_dirty_lab': bool or None, 'code_commit_error': str or None}``.

    Read-only ``git`` calls on the repository holding ``lab/``; cached per process. A failure is recorded in
    ``code_commit_error`` (never hidden) and leaves the other fields None.
    """
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "lab"],
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip() != ""
        return {"code_commit": head, "code_dirty_lab": dirty, "code_commit_error": None}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"code_commit": None, "code_dirty_lab": None, "code_commit_error": f"{type(exc).__name__}: {exc}"}


@dataclass(frozen=True)
class BacktestResult:
    """Daily results, all arrays (T,) aligned to ``dates``.

    ``gross = long_ret + short_ret`` (contributions; ``short_ret`` includes the hedge in ``'lh'``),
    ``net = gross - cost``. ``n_long``/``n_short``: positions held during the day (earning that day's return).
    ``decision_beta`` (T,): hedge beta decided on each decision row (``'lh'`` only; NaN elsewhere / in ``'ls'``).
    ``weights`` (T,N) = ``w_held`` (after the close's trade), ``targets`` (T,N) = decision targets and
    ``decision_bps`` (T,N) = one-way cost bps fixed at each decision row (NaN on non-decision rows); these three
    only if ``return_weights=True``. Everything indexed by a decision row ``t`` depends only on rows ``<= t``.
    """

    dates: np.ndarray
    net: np.ndarray
    gross: np.ndarray
    cost: np.ndarray
    turnover: np.ndarray
    long_ret: np.ndarray
    short_ret: np.ndarray
    n_long: np.ndarray
    n_short: np.ndarray
    hedge_notional: np.ndarray
    hedge_turnover: np.ndarray
    decision_beta: np.ndarray | None = None
    weights: np.ndarray | None = None
    targets: np.ndarray | None = None
    decision_bps: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def trimmed(self, start: Any = None, end: Any = None) -> "BacktestResult":
        """Rows with ``start <= date <= end`` (positions/history before ``start`` still shaped the state)."""
        m = np.ones(self.dates.size, dtype=bool)
        if start is not None:
            m &= self.dates >= _to_day(start)
        if end is not None:
            m &= self.dates <= _to_day(end)
        kw = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, np.ndarray) and v.shape[:1] == self.dates.shape:
                kw[f.name] = v[m]
        meta = dict(self.meta)
        meta["trimmed_to"] = [None if start is None else str(_to_day(start)),
                              None if end is None else str(_to_day(end))]
        return dataclasses.replace(self, meta=meta, **kw)


# ----------------------------------------------------------------------------------------------------------------
# decision-time functions (pure; use only rows <= t)
# ----------------------------------------------------------------------------------------------------------------

def target_weights(signal_row: np.ndarray, universe_row: np.ndarray, *, mode: str, q: float,
                   weighting: str = "equal") -> np.ndarray:
    """Target weights (N,) from one decision row (see module docstring for the rule)."""
    if weighting != "equal":
        raise BacktestError(f"weighting={weighting!r} not implemented (only 'equal')")
    sig = np.asarray(signal_row, dtype=float)
    valid = np.asarray(universe_row, dtype=bool) & np.isfinite(sig)
    w = np.zeros(sig.shape)
    idx = np.flatnonzero(valid)
    n = idx.size
    if n == 0:
        return w
    v = sig[idx]
    if v.max() == v.min():                       # no cross-sectional dispersion -> no information -> flat
        return w
    k = int(np.floor(q * n + 1e-9))
    if k == 0:
        return w
    order = idx[np.argsort(v, kind="stable")]   # ascending; ties: lower column index first
    w[order[-k:]] = 1.0 / k
    if mode == "ls":
        w[order[:k]] = -1.0 / k                  # q <= 0.5 guarantees 2k <= n, legs disjoint
    return w


def estimate_beta(ret: np.ndarray, hedge_ret: np.ndarray, basket: np.ndarray, t: int, *, window: int,
                  min_obs: int) -> tuple[float | None, int]:
    """OLS beta of the basket's returns on the hedge over rows ``[t-window+1, t]`` (data <= t only).

    ``basket`` (N,) are weights decided at ``t``; basket return ``b[s] = sum_i basket_i * ret[s, i]`` (NaN -> 0).
    Rows with non-finite ``hedge_ret`` are skipped. Returns ``(beta or None if not estimable, n_obs)``.
    """
    lo = max(0, t - window + 1)
    r = ret[lo:t + 1]                             # rows lo..t: returns realised by close of t
    x = hedge_ret[lo:t + 1]                       # rows lo..t
    b = np.where(np.isfinite(r), r, 0.0) @ basket
    ok = np.isfinite(x) & np.isfinite(b)
    n = int(ok.sum())
    if n < max(2, min_obs):
        return None, n
    xs, bs = x[ok] - x[ok].mean(), b[ok] - b[ok].mean()
    vx = float(xs @ xs)
    if vx <= 0:
        return None, n
    return float(xs @ bs) / vx, n


# ----------------------------------------------------------------------------------------------------------------
# backtest
# ----------------------------------------------------------------------------------------------------------------

def _validate(panel: Panel, signal: np.ndarray, universe: np.ndarray, mode: str, q: float, rebalance: int,
              lag: int, cost_mult: float, hedge_ret: np.ndarray | None) -> tuple[np.ndarray, np.ndarray,
                                                                               np.ndarray | None]:
    shape = (panel.T, panel.N)
    signal = np.asarray(signal, dtype=float)
    universe = np.asarray(universe)
    if signal.shape != shape or universe.shape != shape:
        raise BacktestError(f"signal/universe must have shape {shape}, got {signal.shape}/{universe.shape}")
    if universe.dtype != np.bool_:
        raise BacktestError("universe must be a bool array")
    if mode not in ("ls", "lh"):
        raise BacktestError(f"mode must be 'ls' or 'lh', got {mode!r}")
    qmax = 0.5 if mode == "ls" else 1.0
    if not (0 < q <= qmax):
        raise BacktestError(f"q must be in (0, {qmax}] for mode {mode!r}, got {q}")
    if int(rebalance) != rebalance or rebalance < 1:
        raise BacktestError("rebalance must be an integer >= 1")
    if int(lag) != lag or lag < 1:
        raise BacktestError("lag must be an integer >= 1 (same-close execution is look-ahead)")
    if not np.isfinite(cost_mult) or cost_mult < 0:
        raise BacktestError("cost_mult must be finite and >= 0")
    if mode == "lh":
        if hedge_ret is None:
            raise BacktestError("mode='lh' requires hedge_ret (T,)")
        hedge_ret = np.asarray(hedge_ret, dtype=float)
        if hedge_ret.shape != (panel.T,):
            raise BacktestError(f"hedge_ret must have shape ({panel.T},), got {hedge_ret.shape}")
    else:
        hedge_ret = None
    return signal, universe, hedge_ret


def run_backtest(panel: Panel, signal: np.ndarray, universe: np.ndarray, *, mode: str, q: float = 0.2,
                 rebalance: int = 5, lag: int = 1, cost_mult: float = 1.0, hedge_ret: np.ndarray | None = None,
                 weighting: str = "equal", costs: CostModel = DEFAULT_COSTS, beta_window: int = 60,
                 beta_min_obs: int | None = None, beta_fallback: float = 1.0, return_weights: bool = False,
                 trim: bool = True, spec_hash: str | None = None) -> BacktestResult:
    """Run the daily backtest (timing and accounting in the module docstring).

    Additions to the SPEC signature (keyword-only, defaults = SPEC behaviour): ``costs`` (assumptions),
    ``beta_window`` (60), ``beta_min_obs`` (default = ``beta_window``), ``beta_fallback`` (1.0),
    ``return_weights``, ``trim`` (trim the output to ``panel.eval_start/eval_end`` when they are set),
    ``spec_hash`` (the hypothesis spec hash, recorded in ``meta``; SPEC 0.6). ``meta['params_hash']`` is the
    sha256 of the canonical JSON of every parameter and cost assumption; ``meta['code_commit']`` the git HEAD.
    """
    signal, universe, hedge_ret = _validate(panel, signal, universe, mode, q, rebalance, lag, cost_mult,
                                            hedge_ret)
    T, N = panel.T, panel.N
    beta_min_obs = beta_window if beta_min_obs is None else int(beta_min_obs)
    ret, close, tradable, mcap = panel.ret, panel.close, panel.tradable, panel.mcap

    # ---- decisions: pure functions of rows <= t -------------------------------------------------------------
    decisions: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}   # exec row e -> (target, bps, beta)
    targets_out = np.full((T, N), np.nan) if return_weights else None
    bps_out = np.full((T, N), np.nan) if return_weights else None
    beta_out = np.full(T, np.nan)
    n_beta_fallback = 0
    for t in range(0, T, rebalance):
        tgt = target_weights(signal[t], universe[t], mode=mode, q=q, weighting=weighting)  # signal[t], universe[t]
        bps = costs_us.trade_bps(mcap[t], universe[t], costs)       # mcap[t]: data <= t-1; universe[t]
        beta = 0.0
        if mode == "lh" and tgt.any():
            b, _ = estimate_beta(ret, hedge_ret, tgt, t, window=beta_window, min_obs=beta_min_obs)  # rows <= t
            if b is None:
                n_beta_fallback += 1
                b = float(beta_fallback)
            beta = b
        if mode == "lh":
            beta_out[t] = beta
        if targets_out is not None:
            targets_out[t] = tgt
            bps_out[t] = bps
        e = t + lag                                                   # execution row (close of t+lag)
        if e < T:
            decisions[e] = (tgt, bps, beta)

    # ---- daily loop -------------------------------------------------------------------------------------------
    out = {k: np.zeros(T) for k in ("net", "gross", "cost", "turnover", "long_ret", "short_ret",
                                    "hedge_notional", "hedge_turnover")}
    n_long = np.zeros(T, dtype=np.int64)
    n_short = np.zeros(T, dtype=np.int64)
    weights_out = np.zeros((T, N)) if return_weights else None
    w = np.zeros(N)        # w_held[d-1]: held after the close of d-1, earns ret[d]
    h = 0.0                # hedge_held[d-1]: short hedge notional held after the close of d-1
    n_delist_cash = n_frozen = n_exec = 0
    first_exec = None
    for d in range(T):
        r_d = ret[d]                                                  # ret[d]: close of prev bar -> close of d
        r0 = np.where(np.isfinite(r_d), r_d, 0.0)
        long_ret = float(np.sum(np.where(w > 0, w * r0, 0.0)))        # w_held[d-1] * ret[d]
        short_ret = float(np.sum(np.where(w < 0, w * r0, 0.0)))
        hr = 0.0
        if h != 0.0:
            hr = float(hedge_ret[d])                                  # hedge_ret[d]: close d-1 -> close d
            if not np.isfinite(hr):
                raise BacktestError(f"hedge_ret is not finite on row {d} while the hedge is held")
            short_ret -= h * hr
        gross = long_ret + short_ret
        if not np.isfinite(gross) or 1.0 + gross <= 0.0:
            raise BacktestError(f"portfolio wiped out or non-finite on row {d} (gross={gross})")
        carry = costs_us.borrow_cost_daily(w, costs) + costs_us.hedge_carry_daily(h, costs)  # held during d
        n_long[d] = int(np.sum(w > 0))
        n_short[d] = int(np.sum(w < 0))

        # drift to the close of d (before any trade at that close)
        w_pre = w * (1.0 + r0) / (1.0 + gross)                        # w_held[d-1] drifted by ret[d]
        h_pre = h * (1.0 + hr) / (1.0 + gross)                        # hedge_held[d-1] drifted by hedge_ret[d]
        # delisting row: ret[d] finite and close[d] NaN -> holders got the delisting return; cash them out.
        # close[d]: the bar of day d (row d information only)
        delist = np.isfinite(r_d) & np.isnan(close[d]) & (w_pre != 0.0)
        if delist.any():
            n_delist_cash += int(delist.sum())
            w_pre = np.where(delist, 0.0, w_pre)

        trade_cost = 0.0
        w_new, h_new, dw_abs, dh_abs = w_pre, h_pre, 0.0, 0.0
        if d in decisions:                                            # execution at close of d = t + lag
            tgt, bps, beta = decisions[d]                             # decided on row t = d - lag (rows <= t)
            can = tradable[d]                                         # tradable[d]: execution-day bar
            w_new = np.where(can, tgt, w_pre)
            n_frozen += int(np.sum(~can & (tgt != w_pre)))
            dw = w_new - w_pre
            tc, sec = costs_us.trading_cost(dw, bps, costs)
            dw_abs = float(np.sum(np.abs(dw)))
            if mode == "lh":
                h_new = beta * float(np.sum(np.maximum(w_new, 0.0)))
                dh_abs = abs(h_new - h_pre)
                trade_cost = tc + sec + costs_us.hedge_trade_cost(h_new - h_pre, costs)
            else:
                trade_cost = tc + sec
            n_exec += 1
            if first_exec is None:
                first_exec = d

        cost = cost_mult * (carry + trade_cost)
        out["gross"][d] = gross
        out["cost"][d] = cost
        out["net"][d] = gross - cost
        out["long_ret"][d] = long_ret
        out["short_ret"][d] = short_ret
        out["turnover"][d] = dw_abs
        out["hedge_turnover"][d] = dh_abs
        out["hedge_notional"][d] = h_new                              # held after the close of d
        if weights_out is not None:
            weights_out[d] = w_new                                    # w_held[d], earns ret[d+1]
        w, h = w_new, h_new

    # positions still open at the end in names without a bar on the last row (stale data, not delisted):
    # they were frozen (untradable) and earned 0 on every no-bar day; a data problem worth surfacing
    n_stale = int(np.sum((w != 0.0) & np.isnan(close[-1]))) if T else 0

    params = {"mode": mode, "q": float(q), "rebalance": int(rebalance), "lag": int(lag),
              "cost_mult": float(cost_mult), "weighting": weighting, "beta_window": int(beta_window),
              "beta_min_obs": int(beta_min_obs), "beta_fallback": float(beta_fallback), "costs": costs.describe()}
    params_hash = hashlib.sha256(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()
    meta = {
        "spec_hash": spec_hash, "params_hash": params_hash, **code_version(),
        "mode": mode, "q": q, "rebalance": int(rebalance), "lag": int(lag), "cost_mult": float(cost_mult),
        "weighting": weighting, "beta_window": int(beta_window), "beta_min_obs": int(beta_min_obs),
        "beta_fallback": float(beta_fallback), "snapshot_id": panel.snapshot_id, "costs": costs.describe(),
        "timing": TIMING, "n_decisions": len(range(0, T, rebalance)), "n_executions": n_exec,
        "first_exec_row": first_exec, "n_beta_fallback": n_beta_fallback, "n_delist_cashouts": n_delist_cash,
        "n_frozen_untradable": n_frozen, "n_stale_positions_end": n_stale,
        "turnover_definition": "sum |dw| of stock trades at the close (traded notional / NAV)",
    }
    res = BacktestResult(dates=panel.dates, n_long=n_long, n_short=n_short, weights=weights_out,
                         targets=targets_out, decision_bps=bps_out, decision_beta=beta_out, meta=meta, **out)
    if trim and (panel.eval_start is not None or panel.eval_end is not None):
        res = res.trimmed(panel.eval_start, panel.eval_end)
    return res


# ----------------------------------------------------------------------------------------------------------------
# look-ahead protection
# ----------------------------------------------------------------------------------------------------------------

def garbage_like(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random garbage with the shape/dtype of ``arr``: bools are random; floats mix normals, huge values,
    negatives, NaN and +-inf."""
    if arr.dtype == np.bool_:
        return rng.random(arr.shape) < 0.5
    g = rng.normal(0.0, 1.0, arr.shape) * rng.choice([1e-2, 1.0, 1e3, 1e12], size=arr.shape)
    u = rng.random(arr.shape)
    g[u < 0.08] = np.nan
    g[(u >= 0.08) & (u < 0.10)] = np.inf
    g[(u >= 0.10) & (u < 0.12)] = -np.inf
    return g.astype(arr.dtype, copy=False)


def perturb_after(panel: Panel, t: int, rng: np.random.Generator) -> Panel:
    """Copy of ``panel`` with every (T,N) field replaced by garbage at rows ``> t`` (dates/sids unchanged)."""
    kw = {}
    for f in ARRAY_FIELDS:
        a = getattr(panel, f).copy()
        a[t + 1:] = garbage_like(a[t + 1:], rng)
        kw[f] = a
    return dataclasses.replace(panel, meta=dict(panel.meta), **kw)


def _copy_panel(panel: Panel) -> Panel:
    return dataclasses.replace(panel, meta=dict(panel.meta), **{f: getattr(panel, f).copy() for f in ARRAY_FIELDS})


def _first_diff(a: np.ndarray, b: np.ndarray) -> tuple[int, ...] | None:
    na, nb = np.isnan(a), np.isnan(b)
    bad = (na != nb) | (~na & ~nb & (a != b))
    if not bad.any():
        return None
    return tuple(int(i) for i in np.argwhere(bad)[0])


def assert_no_lookahead(signal_fn: Callable[[Panel], np.ndarray], panel: Panel, n_trials: int = 20,
                        seed: int = 0) -> None:
    """Assert that ``signal_fn(panel)[:t+1]`` does not change when every panel field at rows ``> t`` is garbage.

    For ``n_trials`` random cut rows ``t in [0, T-2]``. A signal row ``t`` may use data of rows ``<= t`` (close of
    ``t``), so rows ``<= t`` must be exactly equal (NaN positions equal, finite values ``==``). Raises
    ``AssertionError`` naming the first differing (row, col); raises ``ValueError`` if the unperturbed signal is
    entirely non-finite (the test would pass vacuously) or has the wrong shape. ``signal_fn`` receives copies.
    """
    if panel.T < 2:
        raise ValueError("panel needs at least 2 rows")
    rng = np.random.default_rng(seed)
    with np.errstate(all="ignore"):
        base = np.asarray(signal_fn(_copy_panel(panel)), dtype=float)
    if base.shape != (panel.T, panel.N):
        raise ValueError(f"signal_fn must return shape {(panel.T, panel.N)}, got {base.shape}")
    if not np.isfinite(base).any():
        raise ValueError("signal is entirely non-finite; a look-ahead test on it would be vacuous")
    for _ in range(n_trials):
        t = int(rng.integers(0, panel.T - 1))
        pert = perturb_after(panel, t, rng)
        with np.errstate(all="ignore"):
            s = np.asarray(signal_fn(pert), dtype=float)
        loc = _first_diff(base[:t + 1], s[:t + 1])
        if loc is not None:
            raise AssertionError(f"look-ahead: signal at row {loc[0]} col {loc[1]} changed when rows > {t} "
                                 f"were perturbed ({base[loc]} -> {s[loc]})")
