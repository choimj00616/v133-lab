"""Thin adapter: run ``lab.backtest.run_backtest`` on a ``CryptoPanel`` (4h or 1d rows), plus crypto shift tests.

``lab.backtest`` is used unchanged. What the adapter fixes (each would otherwise go wrong silently):

* **Costs.** ``run_backtest`` charges ``lab.costs_us`` costs: on a crypto panel (no ``mcap``) that would be 10 bps,
  an SEC fee and 1 %/yr borrow per *row*. The adapter always passes ``CryptoCostModel.as_backtest_model()`` (flat
  ``side_bps`` per side, nothing else) and overwrites ``meta['costs']`` with the crypto description.
  ``cost_mult < 1`` is refused (costs only get stricter; ``result.gross`` is always there for cost-free diagnostics).
* **Rows, not days.** ``rebalance``, ``lag`` and ``beta_window`` are in rows (bars). ``rebalance=1`` on a 4h panel
  rebalances every 4 hours; the timing contract is ``lab.backtest.TIMING`` with "row" for "day".
* **Trimming.** ``BacktestResult.trimmed`` works on whole days at ``datetime64[D]`` precision and would drop the
  04:00-20:00 bars of the end day; the adapter runs with ``trim=False`` and trims by UTC day itself.
* **Funding** is inside ``panel.ret`` (``panel_crypto``); the result's ``funding`` series splits it out of ``gross``
  (positive = received). It is never charged a second time.
* **Shift test.** ``backtest.assert_no_lookahead`` perturbs only the US panel fields; ``assert_no_lookahead_crypto``
  perturbs every (T, N) field of the crypto panel (turnover, funding, ...).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from lab import backtest, costs_crypto
from lab.backtest import BacktestResult, _first_diff, garbage_like
from lab.costs_crypto import CryptoCostModel, DEFAULT_CRYPTO_COSTS
from lab.panel_crypto import ARRAY_FIELDS, CryptoPanel, _to_day


class CryptoBacktestError(ValueError):
    """Invalid input for the crypto backtest adapter."""


@dataclass(frozen=True)
class CryptoBacktestResult:
    """``result`` = the ``BacktestResult`` (rows aligned to ``result.dates``), ``funding`` (T,) = funding P&L per row
    already contained in ``result.gross`` (positive = received)."""

    result: BacktestResult
    funding: np.ndarray

    @property
    def dates(self) -> np.ndarray:
        return self.result.dates

    @property
    def meta(self) -> dict:
        return self.result.meta


def _trim_days(res: BacktestResult, funding: np.ndarray, start: Any, end: Any) -> tuple[BacktestResult, np.ndarray]:
    days = res.dates.astype("datetime64[D]")
    m = np.ones(days.size, dtype=bool)
    if start is not None:
        m &= days >= _to_day(start)
    if end is not None:
        m &= days <= _to_day(end)
    kw = {}
    for f in dataclasses.fields(res):
        v = getattr(res, f.name)
        if isinstance(v, np.ndarray) and v.shape[:1] == res.dates.shape:
            kw[f.name] = v[m]
    meta = dict(res.meta)
    meta["trimmed_to_days"] = [None if start is None else str(_to_day(start)),
                               None if end is None else str(_to_day(end))]
    return dataclasses.replace(res, meta=meta, **kw), funding[m]


def run_backtest_crypto(panel: CryptoPanel, signal: np.ndarray, universe: np.ndarray, *, mode: str = "ls",
                        q: float = 0.2, rebalance: int = 1, lag: int = 1, cost_mult: float = 1.0,
                        costs: CryptoCostModel = DEFAULT_CRYPTO_COSTS, hedge_ret: np.ndarray | None = None,
                        beta_window: int | None = None, beta_min_obs: int | None = None, return_weights: bool = False,
                        trim: bool = True, spec_hash: str | None = None) -> CryptoBacktestResult:
    """``lab.backtest.run_backtest`` on a crypto panel (see module docstring). ``beta_window`` defaults to 60 days of
    rows. ``hedge_ret`` for ``mode='lh'``: e.g. ``lab.universe.hedge_returns(panel, 'CRYPTO:BYBIT:BTCUSDT')`` -- the
    BTC perp's ``ret`` including funding, so the short hedge leg receives/pays funding with the right sign."""
    if not isinstance(panel, CryptoPanel):
        raise CryptoBacktestError(f"expected a CryptoPanel, got {type(panel).__name__}")
    if not isinstance(costs, CryptoCostModel):
        raise CryptoBacktestError("costs must be a CryptoCostModel (US costs on a crypto panel are wrong)")
    if not np.isfinite(cost_mult) or cost_mult < 1.0:
        raise CryptoBacktestError(f"cost_mult must be >= 1 (costs only get stricter), got {cost_mult}")
    if beta_window is None:
        beta_window = 60 * panel.bars_per_day
    proxy = SimpleNamespace(T=panel.T, N=panel.N, dates=panel.dates, ret=panel.ret, close=panel.close,
                            tradable=panel.tradable, mcap=np.full((panel.T, panel.N), np.nan),
                            snapshot_id=panel.snapshot_id, eval_start=None, eval_end=None)
    res = backtest.run_backtest(proxy, signal, universe, mode=mode, q=q, rebalance=rebalance, lag=lag,
                                cost_mult=cost_mult, hedge_ret=hedge_ret, costs=costs.as_backtest_model(),
                                beta_window=beta_window, beta_min_obs=beta_min_obs, return_weights=True,
                                trim=False, spec_hash=spec_hash)
    fund = costs_crypto.funding_contribution(res.weights, panel.funding_ret)
    meta = dict(res.meta)
    meta.update({"costs": costs.describe(), "costs_backtest_model": res.meta["costs"], "market": "crypto",
                 "interval": panel.interval, "bars_per_day": panel.bars_per_day, "units": "rows = bars",
                 "funding_in_ret": True, "funding_total": float(fund.sum()), "panel_meta": dict(panel.meta)})
    res = dataclasses.replace(res, meta=meta)
    if not return_weights:
        res = dataclasses.replace(res, weights=None, targets=None, decision_bps=None)
    if trim and (panel.eval_start is not None or panel.eval_end is not None):
        res, fund = _trim_days(res, fund, panel.eval_start, panel.eval_end)
    return CryptoBacktestResult(result=res, funding=fund)


# ----------------------------------------------------------------------------------------------------------------
# look-ahead protection
# ----------------------------------------------------------------------------------------------------------------
def perturb_after(panel: CryptoPanel, t: int, rng: np.random.Generator) -> CryptoPanel:
    """Copy of ``panel`` with every (T, N) field (``ARRAY_FIELDS``) replaced by garbage at rows ``> t``."""
    kw = {}
    for f in ARRAY_FIELDS:
        a = getattr(panel, f).copy()
        a[t + 1:] = garbage_like(a[t + 1:], rng)
        kw[f] = a
    return dataclasses.replace(panel, meta=dict(panel.meta), **kw)


def _copy(panel: CryptoPanel) -> CryptoPanel:
    return dataclasses.replace(panel, meta=dict(panel.meta), **{f: getattr(panel, f).copy() for f in ARRAY_FIELDS})


def assert_no_lookahead_crypto(fn: Callable[[CryptoPanel], np.ndarray], panel: CryptoPanel, n_trials: int = 20,
                               seed: int = 0, *, strict_prior: bool = False) -> None:
    """Assert that ``fn(panel)[:t+1]`` is unchanged when every panel field at rows ``> t`` is garbage.

    ``strict_prior=True`` checks the stricter universe contract: ``fn(panel)[:t+1]`` unchanged when rows ``>= t`` are
    garbage (membership on row ``t`` uses rows ``<= t-1`` only). Raises ``AssertionError`` with the first differing
    (row, col); ``ValueError`` if the base output is entirely non-finite/False (a vacuous test) or misshaped.
    """
    if panel.T < 3:
        raise ValueError("panel needs at least 3 rows")
    rng = np.random.default_rng(seed)
    with np.errstate(all="ignore"):
        base = np.asarray(fn(_copy(panel)), dtype=float)
    if base.ndim != 2 or base.shape[0] != panel.T:
        raise ValueError(f"fn must return a (T, ...) array, got {base.shape}")
    if not (np.isfinite(base) & (base != 0)).any():
        raise ValueError("output is entirely non-finite or zero; a look-ahead test on it would be vacuous")
    for _ in range(n_trials):
        t = int(rng.integers(1, panel.T - 1))
        cut = t - 1 if strict_prior else t
        pert = perturb_after(panel, cut, rng)
        with np.errstate(all="ignore"):
            out = np.asarray(fn(pert), dtype=float)
        loc = _first_diff(base[:t + 1], out[:t + 1])
        if loc is not None:
            raise AssertionError(f"look-ahead: output at row {loc[0]} col {loc[1]} changed when rows > {cut} were "
                                 f"perturbed ({base[loc]} -> {out[loc]})")
