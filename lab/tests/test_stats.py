"""Tests for lab.stats against closed-form values and simulations."""
from __future__ import annotations

import math
import unittest
from statistics import NormalDist

import numpy as np
import pandas as pd

from lab import stats as S

Z = NormalDist()


class TestSharpeAndT(unittest.TestCase):
    def test_sharpe_closed_form(self):
        r = [0.01, -0.01, 0.02, 0.0, np.nan]          # NaN dropped
        # mean 0.005 ; deviations .005 -.015 .015 -.005 ; var(ddof=1) = 5e-4/3
        self.assertAlmostEqual(S.sharpe_ann(r), 0.005 / math.sqrt(5e-4 / 3) * math.sqrt(252), places=12)
        self.assertTrue(math.isnan(S.sharpe_ann([0.01])))
        self.assertTrue(math.isnan(S.sharpe_ann([0.01, 0.01, 0.01])))

    def test_nw_lag0_equals_classic_t(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0.001, 0.01, 777)
        classic = x.mean() / (x.std(ddof=1) / math.sqrt(x.size))
        self.assertAlmostEqual(S.t_stat(x, nw_lags=0), classic, places=12)

    def test_nw_variance_by_hand(self):
        # x = 1,2,3,4: xc = -1.5,-.5,.5,1.5 ; g0 = 5/3 ; g1 = (0.75 - 0.25 + 0.75)/3 = 1.25/3 ; w1 = 1/2
        # LRV = 5/3 + 2 * 0.5 * 1.25/3 = 6.25/3
        self.assertAlmostEqual(S.newey_west_var(np.array([1.0, 2, 3, 4]), 1), 6.25 / 3, places=14)
        self.assertAlmostEqual(S.t_stat([1.0, 2, 3, 4], nw_lags=1), 2.5 / math.sqrt(6.25 / 3 / 4), places=12)

    def test_positive_autocorrelation_lowers_t(self):
        rng = np.random.default_rng(1)
        n, phi = 5000, 0.6
        e = rng.normal(0, 1, n)
        x = np.empty(n)
        x[0] = e[0]
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        x += 0.1
        t0, t10 = S.t_stat(x, nw_lags=0), S.t_stat(x, nw_lags=10)
        self.assertGreater(abs(t0), abs(t10))
        # the long-run variance of AR(1) is var * (1+phi)/(1-phi) = 4x -> NW t should be about half (Bartlett
        # with 10 lags under-corrects somewhat, so only a loose bound)
        self.assertLess(abs(t10) / abs(t0), 0.7)

    def test_iid_nw_close_to_classic(self):
        x = np.random.default_rng(2).normal(0.0005, 0.01, 20000)
        self.assertAlmostEqual(S.t_stat(x, 5) / S.t_stat(x, 0), 1.0, delta=0.1)


class TestBootstrap(unittest.TestCase):
    def test_deterministic_under_seed(self):
        x = np.random.default_rng(3).normal(0.001, 0.01, 1000)
        a = S.block_bootstrap_ci(x, block=21, n=300, seed=7)
        b = S.block_bootstrap_ci(x, block=21, n=300, seed=7)
        c = S.block_bootstrap_ci(x, block=21, n=300, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertLess(a[0], S.sharpe_ann(x))
        self.assertGreater(a[1], S.sharpe_ann(x))

    def test_custom_stat_mean(self):
        x = np.random.default_rng(4).normal(0.0, 1.0, 2000)
        lo, hi = S.block_bootstrap_ci(x, block=1, n=1000, seed=0, stat=lambda v: float(np.mean(v)))
        # iid block=1: CI width ~ 2 * 1.96 / sqrt(2000) = 0.0877
        self.assertAlmostEqual(hi - lo, 2 * 1.96 / math.sqrt(2000), delta=0.015)


class TestDeflatedSharpe(unittest.TestCase):
    def test_expected_max_closed_form(self):
        g = 0.5772156649015329
        n, v = 100, 0.04
        expected = math.sqrt(v) * ((1 - g) * Z.inv_cdf(1 - 1 / n) + g * Z.inv_cdf(1 - 1 / (n * math.e)))
        self.assertAlmostEqual(S.expected_max_sr(n, v), expected, places=14)
        self.assertEqual(S.expected_max_sr(1, v), 0.0)

    def test_expected_max_matches_simulation(self):
        rng = np.random.default_rng(5)
        sim = rng.normal(size=(20000, 100)).max(axis=1).mean()      # E[max of 100 N(0,1)] ~ 2.5076
        self.assertAlmostEqual(S.expected_max_sr(100, 1.0), sim, delta=0.05)

    def test_monotone_decreasing_in_trials(self):
        vals = [S.deflated_sharpe(0.08, 1250, n, -0.2, 4.0, 0.0005) for n in (1, 2, 5, 10, 100, 1000)]
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])), vals)

    def test_spot_value_and_psr_limit(self):
        sr, T, n, sk, ku, v = 0.1, 1000, 10, 0.0, 3.0, 0.001
        sr0 = math.sqrt(v) * ((1 - S.EULER_GAMMA) * Z.inv_cdf(0.9) + S.EULER_GAMMA * Z.inv_cdf(1 - 1 / (10 * math.e)))
        exp = Z.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2))
        self.assertAlmostEqual(S.deflated_sharpe(sr, T, n, sk, ku, v), exp, places=14)
        # n_trials = 1 -> probabilistic Sharpe vs 0
        psr = Z.cdf(sr * math.sqrt(T - 1) / math.sqrt(1 + 2 / 4 * sr ** 2))
        self.assertAlmostEqual(S.deflated_sharpe(sr, T, 1, 0.0, 3.0, v), psr, places=14)


class TestThresholdsAndTable(unittest.TestCase):
    def test_bonferroni(self):
        self.assertAlmostEqual(S.bonferroni_t(0.05, 30), 2.94, places=2)
        self.assertAlmostEqual(S.bonferroni_t(0.05, 30), Z.inv_cdf(1 - 0.05 / 30), places=14)
        self.assertAlmostEqual(S.bonferroni_t(0.05, 1), 1.6448536, places=6)
        with self.assertRaises(ValueError):
            S.bonferroni_t(0.05, 0)

    def test_yearly_table(self):
        dates = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05", "2021-01-06"])
        r = [0.10, -0.10, 0.02, np.nan, 0.03]
        t = S.yearly_table(dates, r)
        self.assertEqual(list(t.index), [2020, 2021])
        self.assertEqual(t.loc[2020, "n_days"], 2)
        self.assertAlmostEqual(t.loc[2020, "cum_ret"], 1.1 * 0.9 - 1, places=14)
        self.assertAlmostEqual(t.loc[2020, "max_dd"], 0.99 / 1.1 - 1, places=14)
        self.assertAlmostEqual(t.loc[2020, "ann_ret"], 0.0, places=14)
        self.assertEqual(t.loc[2021, "n_days"], 2)
        self.assertAlmostEqual(t.loc[2021, "cum_ret"], 1.02 * 1.03 - 1, places=14)
        self.assertEqual(t.loc[2021, "max_dd"], 0.0)
        self.assertAlmostEqual(t.loc[2021, "ann_ret"], 0.025 * 252, places=12)


if __name__ == "__main__":
    unittest.main()
