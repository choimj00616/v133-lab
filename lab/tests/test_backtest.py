"""Tests for lab.backtest: hand-computed known answers, timing, costs, untradable/universe/delisting rules,
look-ahead protection of the backtest itself and of signals (assert_no_lookahead)."""
from __future__ import annotations

import dataclasses
import unittest

import numpy as np

from lab import backtest as B
from lab.panel import Panel

BP = 1e-4
C3 = 3.0 * BP                 # one-way cost, rank 1-100
SEC = 0.2 * BP                # SEC fee on sells
BD = 0.01 / 252               # one trading day of 1 %/yr short borrow
HC = 0.003 / 252              # one trading day of 0.3 %/yr hedge carry
HB = 1.0 * BP                 # hedge one-way


def make_panel(ret, close=None, mcap=None, tradable=None, snapshot_id="snap"):
    ret = np.asarray(ret, dtype=float)
    T, N = ret.shape
    close = np.full((T, N), 10.0) if close is None else np.asarray(close, dtype=float)
    if mcap is None:
        mcap = np.tile(np.arange(N, 0, -1, dtype=float) * 100.0, (T, 1))   # col 0 largest
    tradable = np.ones((T, N), dtype=bool) if tradable is None else np.asarray(tradable, dtype=bool)
    dates = np.datetime64("2020-01-01", "D") + np.arange(T)
    vol = np.where(np.isfinite(close), 1000.0, np.nan)
    return Panel(dates=dates, sids=[f"S{i}" for i in range(N)], close=close, open=close.copy(),
                 high=close.copy(), low=close.copy(), volume=vol, ret=ret, mcap=np.asarray(mcap, dtype=float),
                 tradable=tradable, snapshot_id=snapshot_id)


def random_panel(T=80, N=10, seed=1):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.02, (T, N))
    ret[0] = np.nan
    ret[rng.random((T, N)) < 0.03] = np.nan
    close = 10 * np.exp(np.nancumsum(np.nan_to_num(ret), axis=0))
    close[np.isnan(ret) & (np.arange(T)[:, None] > 0)] = np.nan
    tradable = np.isfinite(close) & (rng.random((T, N)) > 0.05)
    mcap = rng.lognormal(10, 1, (T, N))
    p = make_panel(ret, close=close, mcap=mcap, tradable=tradable)
    signal = rng.normal(size=(T, N))
    signal[rng.random((T, N)) < 0.1] = np.nan
    universe = rng.random((T, N)) > 0.1
    hedge = rng.normal(0.0003, 0.01, T)
    return p, signal, universe, hedge


def ones_universe(p):
    return np.ones((p.T, p.N), dtype=bool)


class TestKnownAnswerLS(unittest.TestCase):
    """3 assets, 7 days, q=1/3 (1 name per leg), rebalance=3, lag=1. Decisions rows 0, 3, 6; executions at
    closes 1 and 4 (decision 6 would execute at row 7 = beyond the panel)."""

    def setUp(self):
        nan = np.nan
        self.ret = np.array([
            [nan, nan, nan],
            [0.01, 0.00, 0.02],
            [0.02, 0.00, -0.01],
            [-0.01, 0.00, 0.01],
            [0.03, 0.00, -0.02],
            [0.01, 0.00, 0.01],
            [-0.02, 0.00, 0.03],
        ])
        self.p = make_panel(self.ret)          # mcap ranks A=1, B=2, C=3 -> all 3 bp
        sig = np.full((7, 3), np.nan)          # non-decision rows NaN: they must not matter
        sig[0] = [3, 2, 1]                     # long A, short C
        sig[3] = [1, 2, 3]                     # long C, short A
        sig[6] = [5, 0, 9]
        self.sig = sig
        self.res = B.run_backtest(self.p, sig, ones_universe(self.p), mode="ls", q=1 / 3, rebalance=3, lag=1,
                                  return_weights=True)

    def test_daily_values(self):
        g, c, n, to = self.res.gross, self.res.cost, self.res.net, self.res.turnover
        # day 0: nothing held, nothing traded
        self.assertEqual((g[0], c[0], to[0]), (0.0, 0.0, 0.0))
        # day 1: nothing held (ret[1] is NOT earned); trade at close 1 to A=+1, C=-1:
        #   turnover = |+1| + |-1| = 2 ; cost = 2 * 3bp + 1 (sell C short) * 0.2bp = 6.2e-4
        self.assertEqual(g[1], 0.0)
        self.assertAlmostEqual(to[1], 2.0, places=15)
        self.assertAlmostEqual(c[1], 2 * C3 + SEC, places=15)
        self.assertAlmostEqual(n[1], -(2 * C3 + SEC), places=15)
        # day 2: w = [1, 0, -1]; gross = 0.02 - (-0.01) = 0.03 ; borrow on 1.0 short
        self.assertAlmostEqual(g[2], 0.03, places=15)
        self.assertAlmostEqual(c[2], BD, places=15)
        self.assertAlmostEqual(n[2], 0.03 - BD, places=15)
        # drift after day 2: wA = 1.02/1.03, wC = -0.99/1.03
        # day 3: gross = (1.02*-0.01 - 0.99*0.01)/1.03 = -0.0201/1.03 ; borrow on 0.99/1.03
        self.assertAlmostEqual(g[3], -0.0201 / 1.03, places=14)
        self.assertAlmostEqual(c[3], 0.99 / 1.03 * BD, places=15)
        self.assertEqual(to[3], 0.0)
        # drift after day 3: 1+g3 = 1.0099/1.03 -> wA = 1.0098/1.0099, wC = -0.9999/1.0099
        # day 4: gross = (1.0098*0.03 + 0.9999*0.02)/1.0099 = 0.050292/1.0099 ; borrow on 0.9999/1.0099
        self.assertAlmostEqual(g[4], 0.050292 / 1.0099, places=14)
        # pre-trade drift at close 4: 1+g4 = 1.060192/1.0099
        #   wA = 1.0098*1.03/1.060192 = 1.040094/1.060192 ; wC = -0.9999*0.98/1.060192 = -0.979902/1.060192
        # trade to A=-1, C=+1: |dA| = 1 + 1.040094/1.060192 (a sell), |dC| = 1 + 0.979902/1.060192 (a buy)
        dA = 1 + 1.040094 / 1.060192
        dC = 1 + 0.979902 / 1.060192
        self.assertAlmostEqual(to[4], dA + dC, places=13)
        self.assertAlmostEqual(c[4], 0.9999 / 1.0099 * BD + (dA + dC) * C3 + dA * SEC, places=14)
        # day 5: w = [-1, 0, 1]; gross = -0.01 + 0.01 = 0 ; borrow on 1.0
        self.assertAlmostEqual(g[5], 0.0, places=15)
        self.assertAlmostEqual(c[5], BD, places=15)
        # drift after day 5 (1+g = 1): wA = -1.01, wC = 1.01
        # day 6: gross = -1.01*-0.02 + 1.01*0.03 = 0.0505 ; borrow on 1.01 ; no execution (row 7 > T-1)
        self.assertAlmostEqual(g[6], 0.0505, places=14)
        self.assertAlmostEqual(c[6], 1.01 * BD, places=15)
        self.assertEqual(to[6], 0.0)
        # explicit hand values of net and turnover on every day
        c4 = 0.9999 / 1.0099 * BD + (dA + dC) * C3 + dA * SEC
        exp_net = [0.0, -(2 * C3 + SEC), 0.03 - BD, -0.0201 / 1.03 - 0.99 / 1.03 * BD, 0.050292 / 1.0099 - c4,
                   0.0 - BD, 0.0505 - 1.01 * BD]
        np.testing.assert_allclose(n, exp_net, rtol=0, atol=1e-14)
        np.testing.assert_allclose(to, [0, 2, 0, 0, dA + dC, 0, 0], rtol=0, atol=1e-13)
        np.testing.assert_array_equal(n, g - c)
        np.testing.assert_allclose(self.res.long_ret + self.res.short_ret, g, rtol=0, atol=1e-15)
        self.assertAlmostEqual(self.res.long_ret[2], 0.02, places=15)
        self.assertAlmostEqual(self.res.short_ret[2], 0.01, places=15)

    def test_counts_and_weights(self):
        np.testing.assert_array_equal(self.res.n_long, [0, 0, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(self.res.n_short, [0, 0, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(self.res.weights[1], [1.0, 0.0, -1.0])
        np.testing.assert_array_equal(self.res.weights[4], [-1.0, 0.0, 1.0])
        np.testing.assert_array_equal(self.res.targets[3], [-1.0, 0.0, 1.0])
        self.assertTrue(np.isnan(self.res.targets[1]).all())
        self.assertEqual(self.res.meta["n_executions"], 2)
        self.assertEqual(self.res.meta["first_exec_row"], 1)
        self.assertEqual(self.res.meta["snapshot_id"], "snap")
        self.assertIn("costs", self.res.meta)
        self.assertIn("code_commit", self.res.meta)
        self.assertIsNone(self.res.meta["spec_hash"])

    def test_params_hash_records_parameters(self):
        u = ones_universe(self.p)
        a = B.run_backtest(self.p, self.sig, u, mode="ls", q=1 / 3, rebalance=3, spec_hash="h1")
        b = B.run_backtest(self.p, self.sig, u, mode="ls", q=1 / 3, rebalance=3, spec_hash="h1")
        c = B.run_backtest(self.p, self.sig, u, mode="ls", q=1 / 3, rebalance=3, spec_hash="h1", cost_mult=2.0)
        self.assertEqual(a.meta["spec_hash"], "h1")
        self.assertEqual(a.meta["params_hash"], b.meta["params_hash"])
        self.assertNotEqual(a.meta["params_hash"], c.meta["params_hash"])


class TestKnownAnswerLH(unittest.TestCase):
    """3 assets, 8 days, q=1/3, rebalance=3, lag=1, beta_window=3. Decision 0: NaN signal -> flat.
    Decision 3: long A, beta from rows 1..3 = 0.5. Decision 6: long C, beta from rows 4..6 = 2.0."""

    def setUp(self):
        nan = np.nan
        x = np.array([nan, 0.01, -0.01, 0.02, 0.00, 0.01, -0.01, 0.005])      # hedge returns
        A = np.array([nan, 0.006, -0.004, 0.011, 0.02, -0.01, 0.01, 0.0])   # rows 1-3: 0.5*x + 0.001
        Cc = np.array([nan, 0.0, 0.0, 0.0, -0.002, 0.018, -0.022, 0.01])    # rows 4-6: 2*x - 0.002
        ret = np.column_stack([A, np.zeros(8), Cc])
        ret[0, 1] = nan
        self.p = make_panel(ret)
        sig = np.full((8, 3), np.nan)
        sig[3] = [3, 2, 1]
        sig[6] = [1, 2, 3]
        self.res = B.run_backtest(self.p, sig, ones_universe(self.p), mode="lh", q=1 / 3, rebalance=3, lag=1,
                                  hedge_ret=x, beta_window=3, beta_min_obs=3, return_weights=True)

    def test_beta_estimates(self):
        b3, n3 = B.estimate_beta(self.p.ret, np.array([np.nan, 0.01, -0.01, 0.02, 0, 0.01, -0.01, 0.005]),
                                 np.array([1.0, 0, 0]), 3, window=3, min_obs=3)
        self.assertAlmostEqual(b3, 0.5, places=12)
        self.assertEqual(n3, 3)

    def test_daily_values(self):
        g, c, n, to, ht, hn = (self.res.gross, self.res.cost, self.res.net, self.res.turnover,
                               self.res.hedge_turnover, self.res.hedge_notional)
        # days 0-3: flat (decision 0 had no valid signal)
        for d in range(4):
            self.assertEqual((g[d], c[d], to[d], hn[d]), (0.0, 0.0, 0.0, 0.0))
        # day 4: nothing held; trade at close 4: buy A 1.0 (3bp), short hedge 0.5 (1bp)
        self.assertEqual(g[4], 0.0)
        self.assertAlmostEqual(to[4], 1.0, places=15)
        self.assertAlmostEqual(ht[4], 0.5, places=12)
        self.assertAlmostEqual(hn[4], 0.5, places=12)
        self.assertAlmostEqual(c[4], C3 + 0.5 * HB, places=15)
        # day 5: A=1, h=0.5: gross = -0.01 - 0.5*0.01 = -0.015 ; carry 0.5*HC (no stock borrow)
        self.assertAlmostEqual(g[5], -0.015, places=12)
        self.assertAlmostEqual(self.res.long_ret[5], -0.01, places=15)
        self.assertAlmostEqual(self.res.short_ret[5], -0.005, places=12)
        self.assertAlmostEqual(c[5], 0.5 * HC, places=15)
        # drift: wA = 0.99/0.985, h = 0.505/0.985
        # day 6: gross = (0.99*0.01 + 0.505*0.01)/0.985 = 0.01495/0.985 ; carry (0.505/0.985)*HC
        self.assertAlmostEqual(g[6], 0.01495 / 0.985, places=12)
        self.assertAlmostEqual(c[6], 0.505 / 0.985 * HC, places=14)
        self.assertEqual(to[6], 0.0)
        # drift: 1+g6 = 0.99995/0.985 -> wA = 0.9999/0.99995, h = 0.49995/0.99995
        # day 7: gross = 0*wA - h*0.005 = -0.00249975/0.99995 ; carry h*HC
        self.assertAlmostEqual(g[7], -0.00249975 / 0.99995, places=12)
        # pre-trade at close 7: 1+g7 = 0.99745025/0.99995 -> wA = 0.9999/0.99745025,
        #   h = 0.49995*1.005/0.99745025 = 0.50244975/0.99745025
        # trade: sell all A (wA), buy C 1.0 ; hedge -> 2.0 * 1.0
        wA = 0.9999 / 0.99745025
        h_pre = 0.50244975 / 0.99745025
        self.assertAlmostEqual(to[7], wA + 1.0, places=11)
        self.assertAlmostEqual(hn[7], 2.0, places=11)
        self.assertAlmostEqual(ht[7], 2.0 - h_pre, places=11)
        exp_c7 = 0.49995 / 0.99995 * HC + (wA + 1.0) * C3 + wA * SEC + (2.0 - h_pre) * HB
        self.assertAlmostEqual(c[7], exp_c7, places=13)
        exp_net = [0, 0, 0, 0, -(C3 + 0.5 * HB), -0.015 - 0.5 * HC, 0.01495 / 0.985 - 0.505 / 0.985 * HC,
                   -0.00249975 / 0.99995 - exp_c7]
        np.testing.assert_allclose(n, exp_net, rtol=0, atol=1e-13)
        np.testing.assert_allclose(to, [0, 0, 0, 0, 1.0, 0, 0, wA + 1.0], rtol=0, atol=1e-11)
        np.testing.assert_allclose(ht, [0, 0, 0, 0, 0.5, 0, 0, 2.0 - h_pre], rtol=0, atol=1e-11)
        np.testing.assert_array_equal(n, g - c)
        np.testing.assert_array_equal(self.res.weights[7], [0.0, 0.0, 1.0])
        self.assertEqual(self.res.meta["n_beta_fallback"], 0)
        self.assertAlmostEqual(self.res.decision_beta[3], 0.5, places=12)
        self.assertAlmostEqual(self.res.decision_beta[6], 2.0, places=12)
        self.assertEqual(self.res.decision_beta[0], 0.0)          # flat decision -> no hedge
        self.assertTrue(np.isnan(self.res.decision_beta[1]))

    def test_lh_requires_hedge(self):
        with self.assertRaises(B.BacktestError):
            B.run_backtest(self.p, np.zeros((8, 3)), ones_universe(self.p), mode="lh", q=0.5)

    def test_beta_fallback_counted(self):
        sig = np.tile([3.0, 2.0, 1.0], (8, 1))
        res = B.run_backtest(self.p, sig, ones_universe(self.p), mode="lh", q=1 / 3, rebalance=3,
                             hedge_ret=np.zeros(8))          # zero hedge variance and < 60 obs -> fallback 1.0
        self.assertEqual(res.meta["n_beta_fallback"], 3)
        self.assertAlmostEqual(res.hedge_notional[1], 1.0, places=15)


class TestRules(unittest.TestCase):
    def test_zero_and_nan_signal_flat(self):
        p, _, uni, hedge = random_panel(T=30, N=6)
        for sig in (np.zeros((30, 6)), np.full((30, 6), np.nan), np.full((30, 6), 7.0)):
            for mode in ("ls", "lh"):
                r = B.run_backtest(p, sig, uni, mode=mode, q=0.3, hedge_ret=hedge, return_weights=True)
                for f in ("net", "gross", "cost", "turnover", "hedge_notional"):
                    self.assertFalse(np.any(getattr(r, f)), f"{mode} {f}")
                self.assertFalse(r.n_long.any() or r.n_short.any())
                self.assertFalse(r.weights.any())

    def test_too_few_names_flat(self):
        p, _, uni, _ = random_panel(T=20, N=3)
        r = B.run_backtest(p, np.tile([1.0, 2.0, 3.0], (20, 1)), ones_universe(p), mode="ls", q=0.2)
        self.assertFalse(r.turnover.any())                   # floor(0.2*3) = 0 names per leg

    def test_first_earned_return_is_t_plus_lag_plus_1(self):
        for lag in (1, 2, 3):
            ret = np.zeros((8, 3))
            ret[0] = np.nan
            ret[lag] = [0.5, 0.0, -0.5]                      # execution-day return: must NOT be earned
            ret[lag + 1] = [0.1, 0.0, -0.1]                  # first earned return
            p = make_panel(ret)
            sig = np.full((8, 3), np.nan)
            sig[0] = [3, 2, 1]
            r = B.run_backtest(p, sig, ones_universe(p), mode="ls", q=1 / 3, rebalance=100, lag=lag,
                               cost_mult=0.0)
            np.testing.assert_array_equal(r.gross[:lag + 1], 0.0)
            self.assertAlmostEqual(r.gross[lag + 1], 0.2, places=15)

    def test_constant_targets_turnover_only_from_drift(self):
        sig = np.tile([3.0, 2.0, 1.0], (7, 1))
        # zero returns: turnover exactly 0 after the first trade
        ret0 = np.zeros((7, 3))
        ret0[0] = np.nan
        p0 = make_panel(ret0)
        r0 = B.run_backtest(p0, sig, ones_universe(p0), mode="ls", q=1 / 3, rebalance=2, lag=1)
        self.assertEqual(r0.turnover[1], 2.0)
        np.testing.assert_array_equal(r0.turnover[2:], 0.0)
        # constant returns A=+1%, C=-1%: executions at closes 1, 3, 5; turnover at 3 and 5 is pure drift
        ret = np.tile([0.01, 0.0, -0.01], (7, 1))
        ret[0] = np.nan
        p = make_panel(ret)
        r = B.run_backtest(p, sig, ones_universe(p), mode="ls", q=1 / 3, rebalance=2, lag=1)
        # after days 2 and 3 from [1,0,-1]: day2 g = 0.02 -> [1.01, -0.99]/1.02 ;
        # day3 g = 0.02/1.02 -> [1.0201, -0.9801]/1.04 ; turnover = (1.04-1.0201 + 1.04-0.9801)/1.04
        self.assertAlmostEqual(r.turnover[3], 0.0798 / 1.04, places=14)
        self.assertAlmostEqual(r.turnover[5], 0.0798 / 1.04, places=14)
        self.assertEqual(r.turnover[2], 0.0)
        self.assertEqual(r.turnover[4], 0.0)

    def test_cost_mult_zero_and_doubling(self):
        p, sig, uni, hedge = random_panel()
        for mode in ("ls", "lh"):
            r0 = B.run_backtest(p, sig, uni, mode=mode, q=0.3, hedge_ret=hedge, cost_mult=0.0)
            r1 = B.run_backtest(p, sig, uni, mode=mode, q=0.3, hedge_ret=hedge, cost_mult=1.0)
            r2 = B.run_backtest(p, sig, uni, mode=mode, q=0.3, hedge_ret=hedge, cost_mult=2.0)
            np.testing.assert_array_equal(r0.net, r0.gross)
            np.testing.assert_array_equal(r0.cost, 0.0)
            np.testing.assert_array_equal(r2.cost, 2.0 * r1.cost)
            np.testing.assert_array_equal(r1.gross, r2.gross)
            self.assertGreater(r1.cost.sum(), 0.0)

    def test_lag1_vs_lag2_shift_by_one_day(self):
        T = 12
        ret = np.tile([0.004, -0.001, -0.003], (T, 1))
        ret[0] = np.nan
        p = make_panel(ret)
        sig = np.full((T, 3), np.nan)
        sig[0] = [3, 2, 1]
        kw = dict(mode="ls", q=1 / 3, rebalance=1000)
        r1 = B.run_backtest(p, sig, ones_universe(p), lag=1, **kw)
        r2 = B.run_backtest(p, sig, ones_universe(p), lag=2, **kw)
        self.assertTrue(np.any(r1.net != 0))
        self.assertEqual(r2.net[0], 0.0)
        for f in ("net", "gross", "cost", "turnover"):
            np.testing.assert_array_equal(getattr(r2, f)[1:], getattr(r1, f)[:-1], f)

    def test_untradable_keeps_weight_no_renormalisation(self):
        ret = np.zeros((7, 3))
        ret[0] = np.nan
        ret[2:] = [0.01, 0.0, 0.0]
        trad = np.ones((7, 3), dtype=bool)
        trad[1, 2] = False                                   # C cannot be shorted at the first execution
        p = make_panel(ret, tradable=trad)
        sig = np.tile([3.0, 2.0, 1.0], (7, 1))
        r = B.run_backtest(p, sig, ones_universe(p), mode="ls", q=1 / 3, rebalance=3, lag=1,
                           return_weights=True)
        np.testing.assert_array_equal(r.weights[1], [1.0, 0.0, 0.0])   # long leg 1.0, short leg empty
        self.assertEqual(r.turnover[1], 1.0)
        self.assertAlmostEqual(r.cost[1], C3, places=15)                 # buy only: no SEC fee
        self.assertEqual(r.n_short[2], 0)
        self.assertAlmostEqual(r.gross[2], 0.01, places=15)
        self.assertEqual(r.meta["n_frozen_untradable"], 1)
        # next execution (close 4): C tradable -> short established; A goes back to exactly 1.0
        np.testing.assert_array_equal(r.weights[4], [1.0, 0.0, -1.0])
        # A drifted to 1.0 * 1.01^3 / 1.01^3 = 1.0 (single-name book): only C trades
        self.assertAlmostEqual(r.turnover[4], 1.0, places=14)

    def test_untradable_held_name_keeps_drifted_weight(self):
        ret = np.zeros((7, 3))
        ret[0] = np.nan
        ret[2:] = [0.02, 0.0, 0.0]
        trad = np.ones((7, 3), dtype=bool)
        trad[4, 0] = False                                   # A cannot be sold at close 4
        p = make_panel(ret, tradable=trad)
        sig = np.full((7, 3), np.nan)
        sig[0] = [3, 2, 1]
        sig[3] = [1, 2, 3]                                   # wants A short, C long
        r = B.run_backtest(p, sig, ones_universe(p), mode="ls", q=1 / 3, rebalance=3, lag=1,
                           return_weights=True)
        w4_pre_A = r.weights[3, 0] * 1.02 / (1 + r.gross[4])
        self.assertAlmostEqual(r.weights[4, 0], w4_pre_A, places=15)    # unchanged by the trade
        self.assertEqual(r.weights[4, 2], 1.0)                           # C went exactly to target

    def test_universe_exit_closed_at_next_rebalance_with_unranked_cost(self):
        ret = np.zeros((7, 4))
        ret[0] = np.nan
        p = make_panel(ret)
        sig = np.tile([4.0, 3.0, 2.0, 1.0], (7, 1))
        uni = np.ones((7, 4), dtype=bool)
        uni[3:, 0] = False                                   # A leaves the universe from row 3 on
        r = B.run_backtest(p, sig, uni, mode="ls", q=0.5, rebalance=3, lag=1, return_weights=True)
        np.testing.assert_array_equal(r.weights[1], [0.5, 0.5, -0.5, -0.5])
        np.testing.assert_array_equal(r.weights[3], [0.5, 0.5, -0.5, -0.5])  # held until execution
        np.testing.assert_array_equal(r.weights[4], [0.0, 1.0, 0.0, -1.0])
        # trades at close 4: A -0.5 (sell, unranked -> 10bp), B +0.5, C +0.5 (cover), D -0.5 (sell), 3bp each
        # cost = 0.5*10bp + 1.5*3bp + (0.5+0.5)*0.2bp + borrow on 1.0 short held during day 4
        self.assertAlmostEqual(r.cost[4], 0.5 * 10 * BP + 1.5 * C3 + 1.0 * SEC + 1.0 * BD, places=15)
        self.assertAlmostEqual(r.turnover[4], 2.0, places=15)

    def test_delisting_return_borne_by_holders_then_cashed_out(self):
        ret = np.zeros((7, 3))
        ret[0] = np.nan
        close = np.full((7, 3), 10.0)
        ret[3, 2] = -0.30                                    # C (held short) delists: delisting row 3
        ret[4:, 2] = np.nan
        close[3:, 2] = np.nan
        trad = np.isfinite(close)
        ret[3, 0] = 0.01
        p = make_panel(ret, close=close, tradable=trad)
        sig = np.full((7, 3), np.nan)
        sig[0] = [3, 2, 1]
        r = B.run_backtest(p, sig, ones_universe(p), mode="ls", q=1 / 3, rebalance=100, lag=1,
                           return_weights=True)
        # day 3: gross = 1*0.01 + (-1)*(-0.30) = 0.31 -> the short holder gains the delisting return
        self.assertAlmostEqual(r.gross[3], 0.31, places=15)
        self.assertEqual(r.weights[3, 2], 0.0)               # cashed out at no cost
        self.assertEqual(r.turnover[3], 0.0)
        self.assertAlmostEqual(r.cost[3], BD, places=15)     # only the borrow on the short held during day 3
        self.assertEqual(r.n_short[4], 0)
        self.assertEqual(r.meta["n_delist_cashouts"], 1)
        self.assertEqual(r.cost[4], 0.0)                     # no short left -> no borrow

    def test_nan_return_held_contributes_zero(self):
        ret = np.zeros((6, 3))
        ret[0] = np.nan
        ret[2, 0] = np.nan                                   # gap day for A (close also NaN)
        ret[3, 0] = 0.05                                     # gap return lands on the next bar
        close = np.full((6, 3), 10.0)
        close[2, 0] = np.nan
        p = make_panel(ret, close=close, tradable=np.isfinite(close))
        sig = np.full((6, 3), np.nan)
        sig[0] = [3, 2, 1]
        r = B.run_backtest(p, sig, ones_universe(p), mode="ls", q=1 / 3, rebalance=100, return_weights=True,
                           cost_mult=0.0)
        self.assertEqual(r.gross[2], 0.0)
        np.testing.assert_array_equal(r.weights[2], [1.0, 0.0, -1.0])
        self.assertAlmostEqual(r.gross[3], 0.05, places=15)

    def test_validation(self):
        p, sig, uni, hedge = random_panel(T=10, N=4)
        bad = [dict(mode="xx"), dict(mode="ls", q=0.6), dict(mode="ls", lag=0), dict(mode="ls", rebalance=0),
               dict(mode="ls", cost_mult=-1), dict(mode="lh", q=0.3, hedge_ret=hedge[:-1])]
        for kw in bad:
            with self.assertRaises(B.BacktestError, msg=str(kw)):
                B.run_backtest(p, sig, uni, **kw)
        with self.assertRaises(B.BacktestError):
            B.run_backtest(p, sig, uni.astype(int), mode="ls")
        with self.assertRaises(B.BacktestError):
            B.run_backtest(p, sig, uni, mode="ls", weighting="mcap")

    def test_trim_to_eval_window(self):
        p, sig, uni, hedge = random_panel(T=40, N=6)
        full = B.run_backtest(p, sig, uni, mode="ls", q=0.3)
        pe = dataclasses.replace(p, eval_start=p.dates[10], eval_end=p.dates[29])
        tr = B.run_backtest(pe, sig, uni, mode="ls", q=0.3)
        self.assertEqual(tr.dates.size, 20)
        np.testing.assert_array_equal(tr.net, full.net[10:30])
        self.assertIn("trimmed_to", tr.meta)

    def test_speed_full_size(self):
        import time
        T, N = 4300, 2000
        rng = np.random.default_rng(0)
        ret = rng.normal(0, 0.02, (T, N))
        p = make_panel(ret, mcap=rng.lognormal(10, 1, (T, N)))
        sig = rng.normal(size=(T, N))
        t0 = time.perf_counter()
        r = B.run_backtest(p, sig, np.ones((T, N), dtype=bool), mode="lh", q=0.2, hedge_ret=ret.mean(axis=1))
        self.assertLess(time.perf_counter() - t0, 30.0)
        self.assertTrue(np.isfinite(r.net).all())


class TestBacktestNoLookahead(unittest.TestCase):
    """Perturbing every input at rows > t must leave decisions at rows <= t, held weights at rows <= t and all
    daily outputs at rows <= t unchanged."""

    def _perturb(self, p, sig, uni, hedge, t, rng):
        k = p.T - t - 1
        kw = {}
        for f in ("close", "open", "high", "low", "volume", "mcap"):
            a = getattr(p, f).copy()
            a[t + 1:] = B.garbage_like(a[t + 1:], rng)
            kw[f] = a
        ret = p.ret.copy()
        g = rng.uniform(-0.05, 0.05, (k, p.N))   # moderate: a wiped-out NAV after t would raise
        g[rng.random((k, p.N)) < 0.1] = np.nan              # includes "finite ret + NaN close" delisting rows
        ret[t + 1:] = g
        trad = p.tradable.copy()
        trad[t + 1:] = rng.random((k, p.N)) < 0.5
        s = sig.copy()
        s[t + 1:] = B.garbage_like(s[t + 1:], rng)
        u = uni.copy()
        u[t + 1:] = rng.random((k, p.N)) < 0.5
        h = hedge.copy()
        h[t + 1:] = rng.uniform(-0.02, 0.02, k)
        return dataclasses.replace(p, ret=ret, tradable=trad, **kw), s, u, h

    def test_prefix_invariance(self):
        rng = np.random.default_rng(42)
        p, sig, uni, hedge = random_panel(T=90, N=12, seed=3)
        for mode in ("ls", "lh"):
            for lag in (1, 2):
                kw = dict(mode=mode, q=0.25, rebalance=4, lag=lag, hedge_ret=hedge, beta_window=20,
                          return_weights=True)
                base = B.run_backtest(p, sig, uni, **kw)
                self.assertGreater(base.meta["n_executions"], 5)
                for _ in range(15):
                    t = int(rng.integers(5, p.T - 2))
                    pp, s2, u2, h2 = self._perturb(p, sig, uni, hedge, t, rng)
                    kw2 = dict(kw, hedge_ret=h2)
                    r = B.run_backtest(pp, s2, u2, **kw2)
                    # decision quantities on decision rows <= t (targets, cost bps, hedge beta)
                    np.testing.assert_array_equal(r.targets[:t + 1], base.targets[:t + 1])
                    np.testing.assert_array_equal(r.decision_bps[:t + 1], base.decision_bps[:t + 1])
                    np.testing.assert_array_equal(r.decision_beta[:t + 1], base.decision_beta[:t + 1])
                    np.testing.assert_array_equal(r.weights[:t + 1], base.weights[:t + 1])
                    for f in ("net", "gross", "cost", "turnover", "long_ret", "short_ret", "hedge_notional",
                              "hedge_turnover", "n_long", "n_short"):
                        np.testing.assert_array_equal(getattr(r, f)[:t + 1], getattr(base, f)[:t + 1],
                                                      f"{mode} lag={lag} t={t} {f}")

    def test_held_weight_for_day_uses_only_earlier_rows(self):
        # SPEC invariant 0.1: the weight held during day d (earning ret[d]) = weights[d-1]; perturbing rows >= d
        # must not change weights[:d]
        rng = np.random.default_rng(7)
        p, sig, uni, hedge = random_panel(T=60, N=8, seed=5)
        base = B.run_backtest(p, sig, uni, mode="ls", q=0.25, rebalance=3, return_weights=True)
        for _ in range(10):
            d = int(rng.integers(3, p.T - 1))
            pp, s2, u2, _ = self._perturb(p, sig, uni, hedge, d - 1, rng)   # rows >= d perturbed
            r = B.run_backtest(pp, s2, u2, mode="ls", q=0.25, rebalance=3, return_weights=True)
            np.testing.assert_array_equal(r.weights[:d], base.weights[:d])


class TestAssertNoLookahead(unittest.TestCase):
    def setUp(self):
        self.p, _, _, _ = random_panel(T=70, N=8, seed=11)

    @staticmethod
    def momentum(p):
        # 5-day sum of past returns up to and including t (uses rows t-4..t)
        r = np.nan_to_num(p.ret)
        c = np.cumsum(r, axis=0)
        out = np.full(r.shape, np.nan)
        out[5:] = c[5:] - c[:-5]
        return out

    def test_causal_signal_passes(self):
        B.assert_no_lookahead(self.momentum, self.p, n_trials=20, seed=0)
        B.assert_no_lookahead(lambda p: p.mcap * 1.0, self.p, n_trials=10, seed=1)

    def test_leaky_next_day_return_caught(self):
        def leaky(p):
            out = np.full(p.ret.shape, np.nan)
            out[:-1] = p.ret[1:]                       # uses ret[t+1]
            return out
        with self.assertRaises(AssertionError):
            B.assert_no_lookahead(leaky, self.p, n_trials=20, seed=0)

    def test_full_sample_normalisation_caught(self):
        def zscore_full(p):
            m = self.momentum(p)
            return (m - np.nanmean(m)) / np.nanstd(m)   # uses the whole sample's mean/std
        with self.assertRaises(AssertionError):
            B.assert_no_lookahead(zscore_full, self.p, n_trials=20, seed=0)

    def test_vacuous_signal_refused(self):
        with self.assertRaises(ValueError):
            B.assert_no_lookahead(lambda p: np.full(p.ret.shape, np.nan), self.p)

    def test_signal_fn_cannot_corrupt_panel(self):
        before = self.p.ret.copy()

        def mutating(p):
            p.ret[:] = 0.0
            return np.ones(p.ret.shape)
        B.assert_no_lookahead(mutating, self.p, n_trials=3)
        np.testing.assert_array_equal(self.p.ret, before)


if __name__ == "__main__":
    unittest.main()
