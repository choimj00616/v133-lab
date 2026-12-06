"""US equity cost model (SPEC section 5). Every number here is an assumption, stated once, reported with results.

Units
-----
* Trading costs are in basis points (1 bp = 1e-4) of traded notional, **one-way**: a trade of notional ``x``
  (as a fraction of NAV) costs ``x * bps * 1e-4`` of NAV, whether it is a buy or a sell.
* Annual rates (short borrow, hedge carry) are fractions per year and are accrued per *trading day* as
  ``rate / TRADING_DAYS_PER_YEAR`` on the notional held during that day.
* ``cost_mult`` (applied by the backtest) scales every item linearly; nothing here depends on it.

Market-cap buckets
------------------
The one-way trading cost of a name depends on its point-in-time market-cap rank within the universe
(rank 1 = largest). Ranks are computed from ``Panel.mcap`` on the *decision* row, i.e. from data dated
``<= decision day - 1`` (see ``panel.py``), so the cost model itself cannot leak information. A name with no rank
(not in the universe on that row, or NaN market cap) is charged the most expensive bucket -- never zero.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

#: Day count used to accrue annual rates on trading days.
TRADING_DAYS_PER_YEAR: int = 252


@dataclass(frozen=True)
class CostModel:
    """All cost assumptions in one place.

    ``bucket_edges``/``bucket_bps``: ranks ``1..bucket_edges[0]`` pay ``bucket_bps[0]``, ranks
    ``bucket_edges[0]+1..bucket_edges[1]`` pay ``bucket_bps[1]``, ..., ranks beyond the last edge (and unranked
    names) pay ``bucket_bps[-1]``. ``len(bucket_bps) == len(bucket_edges) + 1``.
    """

    bucket_edges: tuple[int, ...] = (100, 300)
    bucket_bps: tuple[float, ...] = (3.0, 5.0, 10.0)  # commission + half spread + slippage, one-way
    sec_fee_bps: float = 0.2            # SEC Section 31 fee, on sells only (short sales are sells)
    borrow_rate_annual: float = 0.01    # 1.0 %/yr on short stock notional
    hedge_bps: float = 1.0              # hedge instrument, one-way
    hedge_carry_annual: float = 0.003   # 0.3 %/yr drag on |hedge notional|
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR

    def __post_init__(self) -> None:
        if len(self.bucket_bps) != len(self.bucket_edges) + 1:
            raise ValueError("bucket_bps must have exactly one more entry than bucket_edges")
        if list(self.bucket_edges) != sorted(self.bucket_edges) or any(e < 1 for e in self.bucket_edges):
            raise ValueError(f"bucket_edges must be ascending positive ranks, got {self.bucket_edges}")
        for name in ("sec_fee_bps", "borrow_rate_annual", "hedge_bps", "hedge_carry_annual"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if any(b < 0 for b in self.bucket_bps):
            raise ValueError("bucket_bps must be >= 0")
        if self.trading_days_per_year <= 0:
            raise ValueError("trading_days_per_year must be > 0")

    @property
    def max_bps(self) -> float:
        """One-way bps charged to unranked names (the most expensive bucket)."""
        return float(max(self.bucket_bps))

    def describe(self) -> dict:
        """Plain dict of every assumption (for ``BacktestResult.meta``)."""
        d = asdict(self)
        d["bucket_edges"] = list(self.bucket_edges)
        d["bucket_bps"] = list(self.bucket_bps)
        d["unranked_bps"] = self.max_bps
        d["units"] = ("trading bps one-way on traded notional / NAV; annual rates accrued per trading day "
                      "as rate/trading_days_per_year")
        return d


DEFAULT_COSTS = CostModel()


def mcap_rank(mcap_row: np.ndarray, universe_row: np.ndarray) -> np.ndarray:
    """Rank names by market cap within the universe (1 = largest); NaN where unranked.

    ``mcap_row``: (N,) float, ``universe_row``: (N,) bool. Only names that are in the universe *and* have a finite,
    positive market cap are ranked. Ties are broken by column index (lower index gets the better rank).
    Returns a float array (N,) with ranks ``1..k`` and NaN elsewhere.
    """
    mcap_row = np.asarray(mcap_row, dtype=float)
    universe_row = np.asarray(universe_row, dtype=bool)
    if mcap_row.shape != universe_row.shape or mcap_row.ndim != 1:
        raise ValueError("mcap_row and universe_row must be 1-D arrays of the same length")
    ok = universe_row & np.isfinite(mcap_row) & (mcap_row > 0)
    idx = np.flatnonzero(ok)
    out = np.full(mcap_row.shape, np.nan)
    if idx.size:
        order = idx[np.argsort(-mcap_row[idx], kind="stable")]
        out[order] = np.arange(1, idx.size + 1, dtype=float)
    return out


def bps_for_rank(rank: np.ndarray, model: CostModel = DEFAULT_COSTS) -> np.ndarray:
    """Map ranks (float, NaN = unranked) to one-way trading bps. Unranked -> most expensive bucket."""
    rank = np.asarray(rank, dtype=float)
    out = np.full(rank.shape, model.max_bps)
    finite = np.isfinite(rank)
    if finite.any():
        # bucket index = number of edges strictly below the rank, e.g. rank 100 -> 0, rank 101 -> 1
        b = np.searchsorted(np.asarray(model.bucket_edges, dtype=float), rank[finite], side="left")
        out[finite] = np.asarray(model.bucket_bps, dtype=float)[b]
    return out


def trade_bps(mcap_row: np.ndarray, universe_row: np.ndarray, model: CostModel = DEFAULT_COSTS) -> np.ndarray:
    """One-way trading cost in bps per name for trades decided on one row (rank -> bucket)."""
    return bps_for_rank(mcap_rank(mcap_row, universe_row), model)


def trading_cost(dw: np.ndarray, bps: np.ndarray, model: CostModel = DEFAULT_COSTS) -> tuple[float, float]:
    """Cost (fraction of NAV) of the weight changes ``dw`` (N,).

    Returns ``(trading, sec_fee)``: ``trading = sum |dw_i| * bps_i * 1e-4`` and
    ``sec_fee = sum max(-dw_i, 0) * sec_fee_bps * 1e-4`` (sells, including short sales; buys to cover pay none).
    """
    dw = np.asarray(dw, dtype=float)
    trading = float(np.sum(np.abs(dw) * bps) * 1e-4)
    sec = float(np.sum(np.maximum(-dw, 0.0)) * model.sec_fee_bps * 1e-4)
    return trading, sec


def borrow_cost_daily(w: np.ndarray, model: CostModel = DEFAULT_COSTS) -> float:
    """One trading day of short-borrow cost on the short stock notional of weights ``w`` (fraction of NAV)."""
    short = float(np.sum(np.maximum(-np.asarray(w, dtype=float), 0.0)))
    return short * model.borrow_rate_annual / model.trading_days_per_year


def hedge_carry_daily(hedge_notional: float, model: CostModel = DEFAULT_COSTS) -> float:
    """One trading day of carry drag on ``|hedge_notional|`` (fraction of NAV). No stock borrow on the hedge."""
    return abs(float(hedge_notional)) * model.hedge_carry_annual / model.trading_days_per_year


def hedge_trade_cost(d_hedge: float, model: CostModel = DEFAULT_COSTS) -> float:
    """Cost of changing the hedge notional by ``d_hedge`` (fraction of NAV), one-way."""
    return abs(float(d_hedge)) * model.hedge_bps * 1e-4
