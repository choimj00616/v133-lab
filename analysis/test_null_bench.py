#!/usr/bin/env python3
"""Synthetic tests for analysis/null_bench.py statistics (no DB / tick access).

run: /opt/v133_evo/venv/bin/python /opt/v133_evo/analysis/test_null_bench.py
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import null_bench as nb  # noqa: E402


class TestPValues(unittest.TestCase):
    def test_empirical_floor_and_ties(self):
        null = np.arange(100, dtype=float)                   # 0..99
        self.assertAlmostEqual(nb.empirical_pvalue(1000.0, null), 1 / 101)
        self.assertAlmostEqual(nb.empirical_pvalue(-1.0, null), 1.0)
        self.assertAlmostEqual(nb.empirical_pvalue(50.0, null), (1 + 50) / 101)  # >= counts ties

    def test_empirical_vector_and_nan(self):
        null = np.array([[0.0, 1.0, np.nan, 3.0], [np.nan] * 4])
        p = nb.empirical_pvalue(np.array([2.0, 1.0]), null)
        self.assertAlmostEqual(p[0], (1 + 1) / (1 + 3))
        self.assertTrue(np.isnan(p[1]))

    def test_uniform_under_null(self):
        rng = np.random.default_rng(0)
        null = rng.normal(size=(4000, 199))
        act = rng.normal(size=4000)
        p = nb.empirical_pvalue(act, null)
        self.assertAlmostEqual(np.mean(p < 0.05), 0.05, delta=0.015)
        pg, _ = nb.gaussian_pvalue(act, null.mean(1), null.std(1, ddof=1))
        self.assertAlmostEqual(np.mean(pg < 0.05), 0.05, delta=0.015)


class TestBH(unittest.TestCase):
    def test_all_null_few_discoveries(self):
        rng = np.random.default_rng(1)
        rej, q = nb.bh_fdr(rng.random(2000), 0.10)
        self.assertLessEqual(rej.sum(), 5)
        self.assertTrue(np.all((q >= 0) & (q <= 1)))

    def test_signals_found(self):
        rng = np.random.default_rng(2)
        p = np.r_[rng.random(900), np.full(100, 1e-6)]
        rej, _ = nb.bh_fdr(p, 0.10)
        self.assertTrue(rej[900:].all())
        self.assertLess(rej[:900].sum(), 20)

    def test_known_example_and_nan(self):
        p = np.array([0.01, 0.04, 0.03, 0.20, np.nan])
        rej, q = nb.bh_fdr(p, 0.10)
        # m=4: thresholds .025 .05 .075 .10 -> sorted .01 .03 .04 .20 -> first three rejected
        self.assertEqual(rej.tolist(), [True, True, True, False, False])
        self.assertTrue(np.isnan(q[4]))
        self.assertAlmostEqual(q[0], 0.04)            # min(.01*4, .03*4/2, .04*4/3)
        self.assertAlmostEqual(q[1], 0.04 * 4 / 3)


class TestDSR(unittest.TestCase):
    def _noise_trials(self, n_trials=1000, t=200, seed=3):
        rng = np.random.default_rng(seed)
        x = rng.normal(0, 10, size=(n_trials, t))
        srs = x.mean(1) / x.std(1, ddof=1)
        return x, srs

    def test_expected_max_matches_simulation(self):
        _, srs = self._noise_trials()
        e = nb.expected_max_sharpe(len(srs), srs.var(ddof=1))
        self.assertAlmostEqual(e, srs.max(), delta=0.08)

    def test_noise_best_is_not_significant(self):
        x, srs = self._noise_trials()
        v = srs.var(ddof=1)
        i = int(np.argmax(srs))
        sr, sk, ku = nb.sharpe_moments(x[i])
        dsr, sr0 = nb.deflated_sharpe(sr, x.shape[1], sk, ku, len(srs), v)
        psr = nb.probabilistic_sharpe(sr, x.shape[1], sk, ku, 0.0)
        self.assertGreater(psr, 0.99)          # naive PSR is fooled by selection
        self.assertLess(dsr, 0.90)             # deflated is not
        med = int(np.argsort(srs)[len(srs) // 2])
        sr, sk, ku = nb.sharpe_moments(x[med])
        self.assertLess(nb.deflated_sharpe(sr, x.shape[1], sk, ku, len(srs), v)[0], 0.01)

    def test_strong_edge_is_significant(self):
        _, srs = self._noise_trials()
        rng = np.random.default_rng(4)
        y = rng.normal(5, 10, size=500)        # true per-trade SR 0.5
        sr, sk, ku = nb.sharpe_moments(y)
        dsr, _ = nb.deflated_sharpe(sr, len(y), sk, ku, 3000, srs.var(ddof=1))
        self.assertGreater(dsr, 0.99)

    def test_negative_skew_fat_tails_penalised(self):
        a = nb.probabilistic_sharpe(0.2, 200, 0.0, 3.0, 0.0)
        b = nb.probabilistic_sharpe(0.2, 200, -3.0, 20.0, 0.0)
        self.assertLess(b, a)


class TestLookup(unittest.TestCase):
    def test_stale_and_pair_gross(self):
        ts = np.array([0.0, 2000.0, 4000.0, 100000.0])
        pa = np.array([100.0, 101.0, 102.0, 110.0])
        pb = np.array([50.0, 50.0, 50.0, 50.0])
        v, ok = nb.lookup(ts, pa, np.array([2500.0, 60000.0, -1.0]))
        self.assertEqual(v[0], 101.0)
        self.assertEqual(ok.tolist(), [True, False, False])
        g = nb.leg_gross([(ts, pa)], np.array([0.0]), np.array([4000.0]), np.array([-1.0]))
        self.assertAlmostEqual(g[0], -200.0)
        g2 = nb.leg_gross([(ts, pa), (ts, pb)], np.array([0.0]), np.array([2000.0]),
                          np.array([1.0]))
        self.assertAlmostEqual(g2[0], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
