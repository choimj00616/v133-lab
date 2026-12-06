"""Tests for the pure rule helpers of lab.ops.exclude_unclean."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from lab.ops import exclude_unclean as X


def sh(rows):
    return pd.DataFrame({"asof": pd.to_datetime([r[0] for r in rows]), "period_end": pd.to_datetime([r[0] for r in rows]),
                         "shares": [float(r[1]) for r in rows], "source": "t"})


class Rules(unittest.TestCase):
    def test_drop_without_split_flagged_and_explained_drop_not(self):
        s = sh([("2015-01-01", 1e8), ("2015-04-01", 1.02e8), ("2015-07-01", 1.0e7)])
        self.assertEqual(len(X.drops_without_split(s, np.array([], dtype="datetime64[D]"))), 1)
        split = np.array(["2015-05-15"], dtype="datetime64[D]")             # a reverse split in between explains it
        self.assertEqual(X.drops_without_split(s, split), [])
        self.assertEqual(X.drops_without_split(sh([("2015-01-01", 1e8), ("2015-04-01", 0.6e8)]),
                                               np.array([], dtype="datetime64[D]")), [])   # 1.67x < 1.8x

    def test_mismatch_residual_removes_later_splits(self):
        d = np.array(["2026-06-01"], dtype="datetime64[D]")
        v = np.array([10.0])
        self.assertAlmostEqual(X.mismatch_residual(0.1, np.datetime64("2026-05-01"), d, v), 1.0)   # 10:1 after filing
        self.assertAlmostEqual(X.mismatch_residual(0.1, np.datetime64("2026-07-01"), d, v), 0.1)   # split before
        self.assertAlmostEqual(X.mismatch_residual(8.9, None, d, v), 8.9)

    def test_share_splits_skip_spinoff_factors(self):
        ev = pd.DataFrame({"date": pd.to_datetime(["2015-07-20", "2016-01-04", "2016-02-01"]),
                           "kind": ["split", "split", "dividend"], "value": [2.376, 2.0, 0.5]})
        d, v = X.share_splits(ev)
        self.assertEqual(list(v), [2.0])

    def test_level_switch_explained_by_split_or_after_2020_is_ignored(self):
        sw = [(np.datetime64("2023-02-03"), 20.1), (np.datetime64("2015-08-05"), 13.0), (np.datetime64("2014-08-04"), 0.08)]
        splits = np.array(["2014-01-13"], dtype="datetime64[D]")            # a 1:20 reverse split 7 months before
        self.assertEqual(X.unexplained_switches(sw, splits), [(np.datetime64("2015-08-05"), 13.0)])


if __name__ == "__main__":
    unittest.main()
