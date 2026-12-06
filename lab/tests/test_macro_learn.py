"""Many-ingredient learner on synthetic data: causality of every ingredient, ranking, target timing, ridge."""
import unittest

import numpy as np

from lab.macro import features2 as F2
from lab.macro import learn as LN


def _panel(T=700, N=8, seed=0):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.006, (T, N))
    ret[rng.random((T, N)) < 0.01] = np.nan
    aux = {"carry": np.cumsum(rng.normal(0, 0.03, (T, N)), axis=0),
           "equity": np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0)) * 100,
           "cpi_yoy": 2 + np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0),
           "yield10": 3 + np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0),
           "reer": np.exp(np.cumsum(rng.normal(0, 0.003, (T, N)), axis=0)) * 100}
    for k in ("g_vix", "g_us10y", "g_us3m", "g_us_cpi_yoy", "g_us_yield10"):
        aux[k] = 10 + np.cumsum(rng.normal(0, 0.1, T))
    for k in ("g_spx", "g_gold", "g_oil", "g_copper", "g_us_equity"):
        aux[k] = np.exp(np.cumsum(rng.normal(0, 0.01, T))) * 100
    return ret, aux


class TestIngredients(unittest.TestCase):
    def test_names_and_causality(self):
        ret, aux = _panel()
        a = F2.compute(ret, aux)
        self.assertEqual(set(a), set(F2.NAMES))
        self.assertEqual(len(F2.NAMES), 36)
        cut = 600
        ret2 = ret.copy()
        ret2[cut + 1:] = 0.05
        aux2 = {k: v.copy() for k, v in aux.items()}
        for v in aux2.values():
            v[cut + 1:] = v[cut + 1:] * 3 + 7
        b = F2.compute(ret2, aux2)
        for n in F2.NAMES:
            np.testing.assert_array_equal(np.isnan(a[n][: cut + 1]), np.isnan(b[n][: cut + 1]), err_msg=n)
            m = np.isfinite(a[n][: cut + 1])
            np.testing.assert_allclose(a[n][: cut + 1][m], b[n][: cut + 1][m], rtol=1e-9, atol=1e-12, err_msg=n)
        for n in F2.NAMES:                                   # every ingredient produces values
            self.assertGreater(np.isfinite(a[n]).mean(), 0.2, n)

    def test_missing_inputs_are_neutral(self):
        ret, aux = _panel(T=400)
        a = F2.compute(ret, {"carry": aux["carry"]})
        self.assertTrue(np.isnan(a["eq_rel_63"]).all())
        self.assertTrue(np.isnan(a["beta_vix_126"]).all())
        self.assertTrue(np.isfinite(a["carry"]).any())

    def test_roll_beta(self):
        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, 300)
        y = np.c_[2.0 * x + rng.normal(0, 0.1, 300), -0.5 * x + rng.normal(0, 0.1, 300)]
        b, res = F2.roll_beta(y, x, 200)
        self.assertAlmostEqual(b[299, 0], np.polyfit(x[100:], y[100:, 0], 1)[0], places=8)
        self.assertAlmostEqual(b[299, 1], np.polyfit(x[100:], y[100:, 1], 1)[0], places=8)
        self.assertTrue(np.isnan(b[100, 0]))


class TestLearn(unittest.TestCase):
    def test_rank_rows(self):
        x = np.array([[1.0, 3.0, 2.0, np.nan], [5.0, 5.0, 1.0, 2.0]])
        m = np.ones((2, 4), bool)
        r = LN.rank_rows(x, m)
        np.testing.assert_allclose(r[0], [(0.5 / 3) - 0.5, (2.5 / 3) - 0.5, 0.0, 0.0])
        np.testing.assert_allclose(r[1], [(3.0 / 4) - 0.5, (3.0 / 4) - 0.5, (0.5 / 4) - 0.5, (1.5 / 4) - 0.5])
        self.assertAlmostEqual(r[1].sum(), 0.0)

    def test_target_timing(self):
        T, N = 40, 3
        ret = np.zeros((T, N))
        ret[12:17, 0] = 0.01                                  # rows 12..16
        m = np.ones((T, N), bool)
        y, known = LN.forward_target(ret, m, lag=1, horizon=5)
        self.assertEqual(known[10], 16)
        self.assertGreater(y[10, 0], y[10, 1])                # rows 12..16 = the window of decision row 10
        self.assertTrue(np.isnan(y[T - 5]).all())             # incomplete forward window
        ret2 = ret.copy()
        ret2[17:] = 0.5
        y2, _ = LN.forward_target(ret2, m, 1, 5)
        np.testing.assert_array_equal(y[:11], y2[:11])        # target of row t uses rows <= t + lag + horizon

    def test_fit_recovers_signal_and_respects_cut(self):
        rng = np.random.default_rng(2)
        T, N, K = 600, 12, 6
        feats = {f"f{k}": rng.normal(size=(T, N)) for k in range(K)}
        m = np.ones((T, N), bool)
        ret = np.zeros((T, N))
        ret[2:] = 0.002 * feats["f0"][:-2] + rng.normal(0, 0.002, (T - 2, N))     # f0 predicts the next-next row
        X = LN.rank_features(feats, [f"f{k}" for k in range(K)], m)
        y, known = LN.forward_target(ret, m, lag=1, horizon=1)
        dec = np.ones(T, bool)
        rows = LN.train_rows(T, known, dec, 400)
        self.assertTrue(rows[398] and not rows[399])          # row 399's target (row 401) is after the cut
        beta = LN.fit(X, y, rows, 1.0)
        self.assertEqual(int(np.argmax(np.abs(beta))), 0)
        self.assertGreater(beta[0], 5 * np.abs(beta[1:]).max())
        ret2 = ret.copy()
        ret2[401:] = rng.normal(0, 0.5, ret2[401:].shape)     # rows after the cut cannot change the fit
        y2, known2 = LN.forward_target(ret2, m, 1, 1)
        np.testing.assert_allclose(LN.fit(X, y2, LN.train_rows(T, known2, dec, 400), 1.0), beta)
        big = LN.fit(X, y, rows, 100.0)
        self.assertLess(np.abs(big).sum(), np.abs(beta).sum())              # more shrinkage, smaller weights
        s = LN.score(X, beta, m)
        self.assertEqual(s.shape, (T, N))


if __name__ == "__main__":
    unittest.main()
