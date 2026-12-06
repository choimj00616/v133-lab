"""FX panel construction on synthetic series (quote convention, carry accrual, slicing)."""
import unittest

import numpy as np
import pandas as pd

from lab.macro import panel as P


class TestFxArrays(unittest.TestCase):
    def _mk(self):
        d = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
        spot = {"AAA": pd.Series([100.0, 99.0, 99.0, 110.0], index=d), "BBB": pd.Series([2.0, 2.0, np.nan, 2.0], index=d)}
        spot["BBB"] = spot["BBB"].dropna()
        rd = pd.to_datetime(["2019-12-01"])
        rate = {"AAA": pd.Series([5.0], index=rd), "BBB": pd.Series([1.0], index=rd)}
        usd = pd.Series([2.0, 3.0], index=pd.to_datetime(["2019-12-01", "2020-01-06"]))
        return spot, rate, usd

    def test_returns_and_carry(self):
        spot, rate, usd = self._mk()
        dates, ret, carry = P.fx_arrays(spot, rate, usd, ("AAA", "BBB"), "2020-01-01", 1)
        self.assertEqual([str(x) for x in dates], ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
        self.assertTrue(np.isnan(ret[0]).all())
        # falling ccy_per_usd = gain; 1 calendar day of (5 - 2)% carry
        self.assertAlmostEqual(ret[1, 0], 100 / 99 - 1 + 0.03 * 1 / 360)
        # over the weekend: 3 days, carry known on the previous row (Friday: usd 2%)
        self.assertAlmostEqual(ret[2, 0], 0.0 + 0.03 * 3 / 360)
        # Tuesday: carry of Monday (usd rate rose to 3%)
        self.assertAlmostEqual(ret[3, 0], 99 / 110 - 1 + 0.02 * 1 / 360)
        self.assertTrue(np.isnan(ret[2, 1]) and np.isnan(ret[3, 1]))       # missing quote on either side
        np.testing.assert_allclose(carry[:, 0], [3, 3, 2, 2])
        np.testing.assert_allclose(carry[:, 1], [-1, -1, -2, -2])

    def test_min_quotes_and_slice(self):
        spot, rate, usd = self._mk()
        dates, ret, carry = P.fx_arrays(spot, rate, usd, ("AAA", "BBB"), "2020-01-01", 2)
        self.assertEqual(len(dates), 3)
        p = P.MacroPanel("fx", dates, ("AAA", "BBB"), ret, {"carry": carry})
        q = P.slice_panel(p, "2020-01-03", "2020-01-07")
        self.assertEqual(q.T, 2)
        self.assertEqual(q.aux["carry"].shape, (2, 2))
        with self.assertRaises(ValueError):
            P.slice_panel(p, "2021-01-01", None)


if __name__ == "__main__":
    unittest.main()
