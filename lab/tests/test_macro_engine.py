"""Engine and factor blocks of the rebuilt lab on synthetic data (accounting, timing, causality)."""
import unittest

import numpy as np

from lab.macro import engine as E
from lab.macro import factors as F


def _data(T=400, N=5, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0002, 0.01, (T, N))
    r[rng.random((T, N)) < 0.02] = np.nan
    r[:40, 4] = np.nan                      # a late starter
    return r


def _brute(ret, target, rb, bps, lag=1, mult=1.0):
    T, N = ret.shape
    nav = 1.0
    pos = np.zeros(N)                       # currency amounts
    net = np.zeros(T)
    for t in range(T):
        r = np.where(np.isfinite(ret[t]), ret[t], 0.0)
        nav0 = nav
        pnl = float(pos @ r)
        pos = pos * (1 + r)
        nav = nav + pnl
        td = t - lag
        if td >= 0 and td % rb == 0:
            tgt = np.where(np.isfinite(target[td]), target[td], 0.0) * nav
            tgt = np.where(np.isfinite(ret[t]), tgt, pos)
            c = float(np.abs(tgt - pos) @ (np.full(N, bps) * mult / 1e4))
            pos = tgt
            nav -= c
            pos = pos * (nav / (nav + c))   # cost paid proportionally (as the engine's NAV scaling)
        net[t] = nav / nav0 - 1
    return net


class TestBacktest(unittest.TestCase):
    def test_matches_brute_force(self):
        r = _data()
        rng = np.random.default_rng(1)
        tgt = rng.normal(0, 0.3, r.shape)
        res = E.backtest(r, tgt, rebalance=5, cost_bps=3.0)
        ref = _brute(r, tgt, 5, 3.0)
        # weights after a cost are fractions of post-cost NAV in both; returns agree to first order in cost
        np.testing.assert_allclose(res.net, ref, atol=2e-7)

    def test_zero_cost_exact(self):
        r = _data(seed=2)
        tgt = np.random.default_rng(3).normal(0, 0.3, r.shape)
        res = E.backtest(r, tgt, rebalance=7, cost_bps=0.0)
        np.testing.assert_allclose(res.net, _brute(r, tgt, 7, 0.0), atol=1e-12)
        np.testing.assert_allclose(res.net, res.gross)

    def test_timing_decision_then_next_close(self):
        r = np.zeros((6, 1))
        r[:, 0] = [0.0, 0.10, 0.10, 0.10, 0.10, 0.10]
        tgt = np.zeros((6, 1))
        tgt[0, 0] = 1.0                      # decided at close of row 0, executed at close of row 1
        res = E.backtest(r, tgt, rebalance=100, cost_bps=0.0)
        np.testing.assert_allclose(res.net, [0, 0, 0.10, 0.10, 0.10, 0.10])
        self.assertEqual(res.turnover[1], 1.0)

    def test_cost_and_multiplier(self):
        r = np.zeros((4, 2))
        tgt = np.zeros((4, 2))
        tgt[0] = [0.5, -0.5]
        a = E.backtest(r, tgt, rebalance=100, cost_bps=np.array([10.0, 20.0]))
        self.assertAlmostEqual(a.cost[1], 0.5 * 10e-4 + 0.5 * 20e-4)
        b = E.backtest(r, tgt, rebalance=100, cost_bps=np.array([10.0, 20.0]), cost_mult=2.0)
        self.assertAlmostEqual(b.cost[1], 2 * a.cost[1])
        self.assertAlmostEqual(a.net[1], -a.cost[1])

    def test_untradable_keeps_weight(self):
        r = np.array([[0.0, 0.0], [0.0, np.nan], [0.0, 0.0]])
        tgt = np.zeros((3, 2))
        tgt[0] = [0.5, 0.5]
        res = E.backtest(r, tgt, rebalance=100, cost_bps=0.0)
        np.testing.assert_allclose(res.weights[1], [0.5, 0.0])

    def test_wipe_out(self):
        r = np.array([[0.0], [0.0], [-1.5]])
        tgt = np.ones((3, 1))
        with self.assertRaises(ArithmeticError):
            E.backtest(r, tgt, rebalance=100, cost_bps=0.0)


class TestCausality(unittest.TestCase):
    def _sleeves(self, r):
        el = F.eligible_from(r, 30)
        return [F.xs_sleeve(F.cum_return(r, 63), el, k=2), F.ts_sleeve(F.cum_return(r, 120, skip=5), el),
                F.xs_sleeve(-F.rolling_moment(r, 60, "skew"), el, frac=0.34),
                F.xs_sleeve(-F.rolling_moment(r, 30, "vol"), el, k=1)]

    def test_blocks_do_not_see_the_future(self):
        r = _data(T=320, seed=5)
        cut = 250
        r2 = r.copy()
        r2[cut + 1:] = np.random.default_rng(9).normal(0, 0.05, r2[cut + 1:].shape)
        a, b = self._sleeves(r), self._sleeves(r2)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x[: cut + 1], y[: cut + 1])
        ca = E.combine_sleeves(r, a, rebalance=5)
        cb = E.combine_sleeves(r2, b, rebalance=5)
        np.testing.assert_array_equal(ca[: cut + 1], cb[: cut + 1])

    def test_hold_returns_timing(self):
        r = np.zeros((6, 1))
        r[:, 0] = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
        tgt = np.zeros((6, 1))
        tgt[0, 0] = 2.0
        hr = E.hold_returns(r, tgt, rebalance=100)
        np.testing.assert_allclose(hr, [0, 0, 0.06, 0.08, 0.10, 0.12])


class TestBlocks(unittest.TestCase):
    def test_cum_return_and_skip(self):
        r = np.full((10, 1), 0.01)
        c = F.cum_return(r, 5, min_obs=5)
        self.assertTrue(np.isnan(c[3, 0]))
        self.assertAlmostEqual(c[4, 0], 5 * np.log(1.01))
        r[9, 0] = 0.5
        self.assertAlmostEqual(F.cum_return(r, 5, skip=1, min_obs=5)[9, 0], 5 * np.log(1.01))

    def test_xs_sleeve(self):
        s = np.array([[3.0, 1.0, 2.0, np.nan, 5.0]])
        el = np.ones((1, 5), bool)
        w = F.xs_sleeve(s, el, k=1)
        np.testing.assert_allclose(w, [[0, -1, 0, 0, 1]])
        w = F.xs_sleeve(s, el, k=2)
        np.testing.assert_allclose(w, [[0.5, -0.5, -0.5, 0, 0.5]])
        self.assertEqual(np.abs(F.xs_sleeve(s, el, k=3)).sum(), 0.0)
        self.assertAlmostEqual(F.xs_sleeve(s, el, k=2).sum(), 0.0)

    def test_ts_sleeve(self):
        s = np.array([[0.2, -0.1, np.nan, 0.0]])
        w = F.ts_sleeve(s, np.ones((1, 4), bool))
        np.testing.assert_allclose(w, [[0.5, -0.5, 0, 0]])

    def test_moments(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 0.02, (300, 1))
        v = F.rolling_moment(x, 100, "vol")
        self.assertAlmostEqual(v[299, 0], np.std(x[200:300, 0], ddof=1))
        sk = F.rolling_moment(x, 100, "skew")
        a = x[200:300, 0]
        self.assertAlmostEqual(sk[299, 0], np.mean((a - a.mean()) ** 3) / np.std(a, ddof=1) ** 3)

    def test_combine_caps(self):
        r = _data(T=300, seed=7)
        el = F.eligible_from(r, 30)
        sl = [F.xs_sleeve(F.cum_return(r, 21), el, k=2)]
        c = E.combine_sleeves(r, sl, rebalance=5, max_gross=1.5, max_scale=50.0)
        g = np.nansum(np.abs(c), axis=1)
        self.assertTrue(np.nanmax(g) <= 1.5 + 1e-9)
        self.assertTrue(np.isnan(c[:60]).all())


if __name__ == "__main__":
    unittest.main()
