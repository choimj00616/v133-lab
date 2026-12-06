"""US_P1 extraction rules (lab.search.simple) and the combined evaluator (lab.candidates3) on synthetic data."""
import dataclasses
import unittest

import numpy as np

from lab import candidates3 as C3
from lab.search import simple as S


class TestLibrary(unittest.TestCase):
    def test_size_and_form(self):
        lib = S.library(["c", "a", "b"])
        self.assertEqual(lib, ["f:a", "f:b", "f:c", "add(f:a,f:b)", "sub(f:a,f:b)", "add(f:a,f:c)",
                               "sub(f:a,f:c)", "add(f:b,f:c)", "sub(f:b,f:c)"])
        n = 71
        self.assertEqual(len(S.library([f"x{i}" for i in range(n)])), n + n * (n - 1))
        keys = S.keys_for(["f:a"])
        self.assertEqual(keys, ["f:a|rb5|q0.1|ls", "f:a|rb21|q0.1|ls"])
        self.assertEqual(S.mirror("add(f:a,f:b)|rb5|q0.1|ls"), "neg(add(f:a,f:b))|rb5|q0.1|ls")

    def test_library_parses(self):
        from lab.search import gp
        for e in S.library(["a", "b"]):
            gp.parse(e)
        gp.parse("neg(sub(f:a,f:b))")


class TestRules(unittest.TestCase):
    def test_rulesets(self):
        try:
            S.use_rules("US_P2")
            self.assertEqual((S.LIST_ID, S.GATE_T, S.FLIP_T), ("US_P2", 2.0, 1.5))
            self.assertTrue(S._passes((None, 2.0, 0.0, 0.01, 0.0)))
            self.assertFalse(S._passes((None, 2.5, 0.0, -0.01, 0.0)))
        finally:
            S.use_rules("US_P1")
        self.assertEqual((S.GATE_T, S.FLIP_T), (3.0, 2.5))


class TestGreedy(unittest.TestCase):
    def test_rho_rule_and_cap(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=(6, 500))
        net = {"k0": base[0], "k1": base[0] * 0.9 + base[1] * 0.1,     # rho ~0.99 with k0 -> skipped
               "k2": base[2], "k3": base[3], "k4": base[4], "k5": base[5], "k6": -base[2]}
        order = ["k0", "k1", "k2", "k6", "k3", "k4", "k5"]
        self.assertEqual(S.greedy(order, net, 0.4, 5), ["k0", "k2", "k3", "k4", "k5"])
        self.assertEqual(S.greedy(order, net, 0.4, 2), ["k0", "k2"])

    def test_boundary(self):
        x = np.r_[np.ones(50), -np.ones(50)]
        y = x * 0.4 + np.sqrt(1 - 0.16) * np.tile([1.0, -1.0], 50)
        r = np.corrcoef(x, y)[0, 1]
        self.assertTrue(r <= 0.4 + 1e-12)
        self.assertEqual(S.greedy(["a", "b"], {"a": x, "b": y}, float(r) + 1e-12), ["a", "b"])
        self.assertEqual(S.greedy(["a", "b"], {"a": x, "b": y}, float(r) - 1e-6), ["a"])

    def test_weights(self):
        w = S.inverse_vol_weights([np.array([1.0, -1.0] * 10), np.array([2.0, -2.0] * 10)])
        self.assertAlmostEqual(sum(w), 1.0)
        self.assertAlmostEqual(w[0], 2 / 3)


class TestCut(unittest.TestCase):
    def test_no_row_after_train_end(self):
        from lab.panel import Panel
        d = np.arange(np.datetime64("2011-12-20"), np.datetime64("2012-01-10")).astype("datetime64[D]")
        T, N = d.size, 2
        a = np.ones((T, N))
        p = Panel(dates=d, sids=["A", "B"], close=a, open=a, high=a, low=a, volume=a, ret=a * 0, mcap=a,
                  tradable=np.ones((T, N), bool), snapshot_id="x", eval_start=np.datetime64("2012-01-01"),
                  eval_end=np.datetime64("2017-12-31"))
        q, h = S._cut(p, np.zeros(T), "2011-12-31")
        self.assertEqual(str(q.dates[-1]), "2011-12-31")
        self.assertEqual(q.close.shape[0], q.dates.size)
        self.assertEqual(h.size, q.dates.size)
        self.assertIsNone(q.eval_start)


class TestCombine(unittest.TestCase):
    def test_weighted_sum_common_days(self):
        d1 = np.arange(np.datetime64("2012-01-01"), np.datetime64("2012-03-01")).astype("datetime64[D]")
        d2 = d1[5:]
        n1, n2 = np.full(d1.size, 0.01), np.full(d2.size, -0.02)
        r1 = {1.0: (d1, n1, n1, n1 * 0 + 0.001, n1 * 0 + 0.1), 2.0: (d1, n1 - 0.001)}
        r2 = {1.0: (d2, n2, n2, n2 * 0 + 0.002, n2 * 0 + 0.2), 2.0: (d2, n2 - 0.002)}
        days, net, net2, cost, turn = C3.combine([r1, r2], [0.75, 0.25], ("2012-01-01", "2012-12-31"))
        self.assertEqual(days[0], d2[0])
        self.assertEqual(days.size, d2.size)
        np.testing.assert_allclose(net, 0.75 * 0.01 + 0.25 * -0.02)
        np.testing.assert_allclose(net2, 0.75 * 0.009 + 0.25 * -0.022)
        np.testing.assert_allclose(cost, 0.75 * 0.001 + 0.25 * 0.002)
        np.testing.assert_allclose(turn, 0.75 * 0.1 + 0.25 * 0.2)

    def test_stages_and_threshold_rules(self):
        st = C3.CONSTANTS["us"]["stages"]
        self.assertEqual(st["prelim_long"]["stat_days"], ["2012-01-01", "2020-12-31"])
        self.assertEqual(st["prelim_long"]["window"], "validation")
        self.assertEqual(st["confirm"]["window"], "sealed")
        c = C3.CONSTANTS["us"]
        self.assertEqual(c["cost_mults"], [1.0, 2.0])
        self.assertEqual(c["min_positive_share"], 0.6)
        self.assertEqual(c["K_prior"], 32)


if __name__ == "__main__":
    unittest.main()


class TestFromAnchor(unittest.TestCase):
    def _panel(self, start, n):
        from lab.panel import Panel
        d = np.arange(np.datetime64(start), np.datetime64(start) + n).astype("datetime64[D]")
        a = np.arange(n * 2, dtype=float).reshape(n, 2)
        return Panel(dates=d, sids=["A", "B"], close=a, open=a, high=a, low=a, volume=a, ret=a, mcap=a,
                     tradable=np.ones((n, 2), bool), snapshot_id="x", eval_start=np.datetime64("2000-01-05"),
                     eval_end=np.datetime64("2000-01-09"))

    def test_cut_and_copy(self):
        p = self._panel("1999-12-30", 12)
        q, g0 = C3.from_anchor(p, "2000-01-03", 7)
        self.assertEqual((str(q.dates[0]), g0, q.close.shape[0]), ("2000-01-03", 0, 8))
        self.assertFalse(np.shares_memory(q.close, p.close))
        self.assertEqual(q.eval_start, p.eval_start)
        r, g = C3.from_anchor(q, "2000-01-03", 5)
        self.assertIs(r, q)
        self.assertEqual(g, 5)
