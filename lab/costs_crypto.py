"""Crypto perpetual-futures cost model and funding accounting. Every number is an assumption, stated once
(``lab.labcfg``), reported with every result.

Trading cost
------------
One-way cost per side in bps of traded notional = taker fee + slippage (defaults 5.5 + 1.0 = 6.5, the old system's
``PERP_COST_BPS_SIDE``). Flat across names (no liquidity tiers yet: the old system had none, and a tiered model could
only make some names cheaper, which is not allowed). A model whose per-side total is below
``labcfg.CRYPTO_MIN_COST_BPS_SIDE`` raises, and ``stressed(mult)`` refuses ``mult < 1``: costs only get stricter.
No short borrow (a perp short borrows nothing) and no exchange fee beyond the taker fee. Hedge trades (a BTC perp,
mode ``'lh'``) pay the same per-side cost.

Funding (sign convention)
-------------------------
``rate`` is the fraction paid per settlement: **positive rate = longs pay shorts**. A position of signed notional
``w`` (fraction of NAV, short < 0) held through a settlement pays ``w * rate * mark/entry``. Funding is **not** a cost
stream here: it is part of the perp holder's return (``panel_crypto``: ``ret = price_ret + funding_ret``,
``funding_ret = -F * close[c]/close[p]``), so one sign serves both legs (a short with ``w < 0`` earns ``-w * F``) and
the backtest never charges it twice. ``attribute_funding`` is the single place that decides which bar a settlement
belongs to.

Settlement -> bar rule. Bars are labelled by their open time; a bar opening at ``o`` with length ``H`` covers
``(o, o + H]`` for funding purposes: a settlement at ``T`` belongs to the bar with ``o < T <= o + H``, i.e. a
08:00 settlement hits the 04:00-08:00 4h bar (open label 04:00), and the 00:00 settlement of day D+1 hits day D's
daily bar. It is paid by the positions held *during* that bar (``w_held[d-1]`` in the backtest); a trade executed at
that bar's close is treated as happening just after the settlement. If that bar is absent (no bar / incomplete /
outside the panel), the settlement moves to the next present bar, so a holder across a gap pays it on the bar where
its return is booked. Mark price at the settlement is approximated by the receiving bar's close (second-order error:
rate x intrabar move).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from lab import labcfg
from lab.costs_us import CostModel


class CryptoCostError(ValueError):
    """A cost model that would be cheaper than the floor, or an invalid input."""


@dataclass(frozen=True)
class CryptoCostModel:
    """Per-side trading cost of perps (bps of traded notional, one-way). See the module docstring."""

    taker_fee_bps: float = labcfg.CRYPTO_TAKER_FEE_BPS
    slippage_bps: float = labcfg.CRYPTO_SLIPPAGE_BPS
    stress_mult: float = 1.0

    def __post_init__(self) -> None:
        for name in ("taker_fee_bps", "slippage_bps", "stress_mult"):
            v = getattr(self, name)
            if not np.isfinite(v) or v < 0:
                raise CryptoCostError(f"{name} must be finite and >= 0, got {v}")
        if self.stress_mult < 1.0:
            raise CryptoCostError(f"stress_mult must be >= 1 (costs only get stricter), got {self.stress_mult}")
        if self.taker_fee_bps + self.slippage_bps < labcfg.CRYPTO_MIN_COST_BPS_SIDE:
            raise CryptoCostError(f"taker_fee_bps + slippage_bps = {self.taker_fee_bps + self.slippage_bps} is below "
                                  f"the floor {labcfg.CRYPTO_MIN_COST_BPS_SIDE} bps per side")

    @property
    def side_bps(self) -> float:
        """Total one-way cost in bps, including the stress multiplier."""
        return float((self.taker_fee_bps + self.slippage_bps) * self.stress_mult)

    def stressed(self, mult: float = labcfg.CRYPTO_STRESS_MULT) -> "CryptoCostModel":
        """Copy with ``stress_mult`` multiplied by ``mult`` (``mult >= 1``)."""
        if not np.isfinite(mult) or mult < 1.0:
            raise CryptoCostError(f"stress multiplier must be >= 1, got {mult}")
        return replace(self, stress_mult=self.stress_mult * float(mult))

    def as_backtest_model(self) -> CostModel:
        """The equivalent ``lab.costs_us.CostModel`` for ``lab.backtest.run_backtest``: every name (ranked or not) pays
        ``side_bps``, no SEC fee, no borrow, hedge trades pay ``side_bps``, no hedge carry."""
        b = self.side_bps
        return CostModel(bucket_edges=(1,), bucket_bps=(b, b), sec_fee_bps=0.0, borrow_rate_annual=0.0,
                         hedge_bps=b, hedge_carry_annual=0.0)

    def describe(self) -> dict:
        d = asdict(self)
        d.update({"side_bps": self.side_bps, "floor_bps_side": labcfg.CRYPTO_MIN_COST_BPS_SIDE,
                  "borrow": 0.0, "funding": "in returns (panel_crypto.ret), positive rate = longs pay",
                  "units": "bps one-way on traded notional / NAV"})
        return d


DEFAULT_CRYPTO_COSTS = CryptoCostModel()


def attribute_funding(grid: np.ndarray, step: np.timedelta64, present_rows: np.ndarray, settle_ts: np.ndarray,
                      rates: np.ndarray) -> tuple[np.ndarray, int]:
    """Sum of funding rates booked on each present bar (module docstring, "Settlement -> bar rule").

    ``grid`` (T,) datetime64 bar open times (regular, ascending); ``step`` the bar length; ``present_rows`` (k,) sorted
    row indices of the sid's present bars; ``settle_ts`` (m,) datetime64 settlement times; ``rates`` (m,).
    Returns ``(F (k,), n_unused)``: ``F[i]`` = sum of rates attributed to bar ``present_rows[i]``. A settlement whose
    receiving bar is the sid's first present bar (nobody could hold it) or lies after its last present bar is unused.
    """
    k = present_rows.size
    F = np.zeros(k)
    if settle_ts.size == 0 or k == 0:
        return F, int(settle_ts.size)
    unit = grid.dtype
    T = np.asarray(settle_ts).astype(unit)
    # bar row j with grid[j] < T <= grid[j] + step  <=>  j = ceil((T - grid0) / step) - 1
    off = (T - grid[0]) / step
    j = np.ceil(off).astype(np.int64) - 1
    pos = np.searchsorted(present_rows, j, side="left")       # first present bar with row >= j
    ok = (pos >= 1) & (pos < k)                                  # pos 0 = first present bar: no previous close
    np.add.at(F, pos[ok], np.asarray(rates, dtype=float)[ok])
    return F, int((~ok).sum())


def funding_contribution(weights_held: np.ndarray, funding_ret: np.ndarray) -> np.ndarray:
    """(T,) portfolio funding P&L per row: ``sum_i w_held[d-1, i] * funding_ret[d, i]`` (NaN -> 0).

    ``weights_held`` is ``BacktestResult.weights`` (after the close's trade, earns row ``d+1``); ``funding_ret`` the
    panel's funding component of ``ret``. Positive = funding received. Already inside ``gross``; this only splits it out.
    """
    w = np.asarray(weights_held, dtype=float)
    f = np.where(np.isfinite(funding_ret), funding_ret, 0.0)
    out = np.zeros(w.shape[0])
    if w.shape[0] > 1:
        out[1:] = np.sum(w[:-1] * f[1:], axis=1)
    return out
