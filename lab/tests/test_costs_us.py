"""Tests for lab.costs_us: rank buckets, per-item cost arithmetic, assumptions record."""
from __future__ import annotations

import unittest

import numpy as np

from lab import costs_us as C


class TestRanks(unittest.TestCase):
    def test_rank_within_universe_only(self):
        mcap = np.array([50.0, 500.0, np.nan, 300.0, 1000.0, -1.0])
        uni = np.array([True, True, True, True, False, True])
        r = C.mcap_rank(mcap, uni)
        # in universe with finite positive mcap: 500 (1), 300 (2), 50 (3); col 4 is out of universe
        np.testing.assert_array_equal(r[[1, 3, 0]], [1.0, 2.0, 3.0])
        self.assertTrue(np.isnan(r[[2, 4, 5]]).all())

    def test_ties_by_column_index(self):
        r = C.mcap_rank(np.array([5.0, 7.0, 5.0]), np.ones(3, dtype=bool))
        np.testing.assert_array_equal(r, [2.0, 1.0, 3.0])

    def test_bucket_boundaries(self):
        ranks = np.array([1, 100, 101, 300, 301, 5000, np.nan])
        np.testing.assert_array_equal(C.bps_for_rank(ranks), [3.0, 3.0, 5.0, 5.0, 10.0, 10.0, 10.0])

    def test_trade_bps_on_400_names(self):
        mcap = np.arange(400, 0, -1, dtype=float)      # col i has rank i+1
        uni = np.ones(400, dtype=bool)
        uni[399] = False
        b = C.trade_bps(mcap, uni)
        self.assertEqual(b[99], 3.0)
        self.assertEqual(b[100], 5.0)
        self.assertEqual(b[299], 5.0)
        self.assertEqual(b[300], 10.0)
        self.assertEqual(b[399], 10.0)                 # unranked -> most expensive, never 0


class TestCostItems(unittest.TestCase):
    def test_trading_and_sec_fee(self):
        dw = np.array([0.5, -0.3, 0.2, 0.0])
        bps = np.array([3.0, 5.0, 10.0, 3.0])
        tc, sec = C.trading_cost(dw, bps)
        self.assertAlmostEqual(tc, (0.5 * 3 + 0.3 * 5 + 0.2 * 10) * 1e-4, places=16)   # 5e-4
        self.assertAlmostEqual(sec, 0.3 * 0.2e-4, places=16)                             # sells only

    def test_borrow_and_hedge(self):
        self.assertAlmostEqual(C.borrow_cost_daily(np.array([1.0, -0.6, -0.4])), 1.0 * 0.01 / 252, places=16)
        self.assertEqual(C.borrow_cost_daily(np.array([1.0, 0.0])), 0.0)
        self.assertAlmostEqual(C.hedge_carry_daily(-0.8), 0.8 * 0.003 / 252, places=16)
        self.assertAlmostEqual(C.hedge_trade_cost(-0.25), 0.25 * 1e-4, places=16)

    def test_spec_defaults_and_describe(self):
        m = C.DEFAULT_COSTS
        self.assertEqual(m.bucket_edges, (100, 300))
        self.assertEqual(m.bucket_bps, (3.0, 5.0, 10.0))
        self.assertEqual((m.sec_fee_bps, m.borrow_rate_annual, m.hedge_bps, m.hedge_carry_annual),
                         (0.2, 0.01, 1.0, 0.003))
        d = m.describe()
        for k in ("bucket_edges", "bucket_bps", "sec_fee_bps", "borrow_rate_annual", "hedge_bps",
                  "hedge_carry_annual", "trading_days_per_year", "unranked_bps"):
            self.assertIn(k, d)
        self.assertEqual(d["unranked_bps"], 10.0)

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            C.CostModel(bucket_edges=(100,), bucket_bps=(1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            C.CostModel(bucket_edges=(300, 100))
        with self.assertRaises(ValueError):
            C.CostModel(sec_fee_bps=-0.1)


if __name__ == "__main__":
    unittest.main()
