"""Tests for lab.ops.finalize_store (temp data dir, no network)."""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import pandas as pd

from lab import labcfg, store
from lab.ops import finalize_store as fs
from lab.tests.test_store import make_bars, make_identity, make_tickers


class FinalizeStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"LAB_DATA_DIR": self.tmp.name})
        self.env.start()
        store.write_identity(make_identity(("US:1:COM", "US:3:COM")))
        store.write_tickers(make_tickers())
        store.write_bars("US:1:COM", make_bars(5, "2012-03-01"))
        store.write_bars(fs.HEDGE_SID, make_bars(7, "2011-01-03"))

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_adds_hedge_and_fixes_dates_idempotently(self) -> None:
        s1 = fs.finalize()
        ident = store.read_identity().set_index("sid")
        self.assertIn(fs.HEDGE_SID, ident.index)
        self.assertEqual(ident.loc[fs.HEDGE_SID, "first_date"], pd.Timestamp("2011-01-03"))
        self.assertEqual(ident.loc["US:1:COM", "first_date"], pd.Timestamp("2012-03-01"))
        self.assertEqual(ident.loc["US:3:COM", "first_date"], pd.Timestamp("2010-01-04"))   # no bars: untouched
        t = store.read_tickers()
        self.assertEqual(t[(t.sid == "US:1:COM") & t.to_date.isna()].from_date.iloc[0], pd.Timestamp("2012-03-01"))
        self.assertEqual(t[(t.sid == "US:1:COM") & t.to_date.notna()].from_date.iloc[0], pd.Timestamp("2010-01-04"))
        self.assertEqual(labcfg.read_data_grade(), "survivors_only")
        self.assertEqual(store.verify_manifest(), [])
        s2 = fs.finalize()
        self.assertEqual(s2["identity_dates_changed"], 0)
        self.assertEqual(s2["ticker_from_dates_changed"], 0)
        self.assertNotIn("hedge_identity_added", s2)
        self.assertEqual(s1["snapshot_id"], s2["snapshot_id"])

    def test_bars_without_identity_raises(self) -> None:
        store.write_bars("US:9:COM", make_bars(3))
        with self.assertRaises(store.StoreError):
            fs.finalize(dry_run=True)


if __name__ == "__main__":
    unittest.main()
