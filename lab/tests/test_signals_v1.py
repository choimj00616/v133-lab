"""Tests for lab.signals_v1: point-in-time annual chain, staleness, restatements, derived concepts, causality,
definitions, financial exclusion and the V0 list hash staying unchanged. Synthetic data, temporary store."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from lab import signals_v1 as S


def frame(rows):
    df = pd.DataFrame(rows, columns=["asof", "period_end", "fiscal_period", "concept", "value", "accn"])
    df["unit"] = "USD"
    df["form"] = "10-K"
    for c in ("asof", "period_end"):
        df[c] = pd.to_datetime(df[c]).dt.date
    return df


def days(a="2013-01-01", b="2016-12-31"):
    d = np.arange(np.datetime64(a, "D"), np.datetime64(b, "D") + np.timedelta64(1, "D"))
    return d[np.is_busday(d)]


def at(dates, arr, day):
    return arr[int(np.searchsorted(dates, np.datetime64(day, "D")))]


class TestTable(unittest.TestCase):
    def setUp(self):
        self.d = days()
        rows = []
        for y, ta in ((2011, 100.0), (2012, 110.0), (2013, 121.0), (2014, 133.0)):
            asof = f"{y + 1}-03-01"
            rows.append((asof, f"{y}-12-31", "FY", "total_assets", ta, f"a{y}"))
            rows.append((asof, f"{y}-12-31", "FY", "net_income", ta / 10, f"a{y}"))
        rows.append(("2015-03-01", "2013-12-31", "FY", "total_assets", 120.0, "a2014"))   # restated comparative
        self.df = frame(rows)

    def test_chain_cutoff_restatement_staleness(self):
        t = S.sid_table(self.df, self.d)
        y0, y1, y2 = t["total_assets__y0"], t["total_assets__y1"], t["total_assets__y2"]
        # FY2013 filed Sat 2014-03-01: usable once dates[t-1] >= 03-01, i.e. from Tue 2014-03-04
        self.assertEqual(at(self.d, y0, "2014-03-03"), 110.0)
        self.assertEqual(at(self.d, y0, "2014-03-04"), 121.0)
        self.assertEqual(at(self.d, y1, "2014-03-04"), 110.0)
        self.assertEqual(at(self.d, y2, "2014-03-04"), 100.0)
        self.assertEqual(at(self.d, y1, "2015-03-04"), 120.0)          # restated comparative, known from its asof
        self.assertEqual(at(self.d, y1, "2015-02-27"), 110.0)          # ... not before
        self.assertEqual(at(self.d, y0, "2016-03-31"), 133.0)          # 2014-12-31 + 457 days = 2016-04-02
        self.assertTrue(np.isnan(at(self.d, y0, "2016-04-05")))        # stale, never filled from older years

    def test_prefix_invariance(self):
        full = S.sid_table(self.df, self.d)
        cut = np.datetime64("2014-06-30", "D")
        part = S.sid_table(self.df[pd.to_datetime(self.df["asof"]).to_numpy().astype("datetime64[D]") <= cut], self.d)
        rows = np.flatnonzero(np.r_[False, self.d[:-1] <= cut])
        for k in full:
            np.testing.assert_array_equal(full[k][rows], part[k][rows], err_msg=k)

    def test_derived_debt_and_gp(self):
        df = frame([("2014-03-03", "2013-12-31", "FY", "debt_long_term_noncurrent", 40.0, "x"),
                    ("2014-03-03", "2013-12-31", "FY", "debt_current", 2.0, "x"),
                    ("2014-03-03", "2013-12-31", "FY", "revenue", 50.0, "x"),
                    ("2014-03-03", "2013-12-31", "FY", "cost_of_revenue", 30.0, "x")])
        t = S.sid_table(df, self.d)
        self.assertEqual(at(self.d, t["debt__y0"], "2014-06-02"), 42.0)
        self.assertEqual(at(self.d, t["gross_profit__y0"], "2014-06-02"), 20.0)

    def test_debt_no_double_count_and_zero(self):
        df = frame([("2014-03-03", "2013-12-31", "FY", "debt_long_term_total", 100.0, "x"),
                    ("2014-03-03", "2013-12-31", "FY", "debt_long_term_current", 10.0, "x"),
                    ("2014-03-03", "2013-12-31", "FY", "debt_current", 15.0, "x"),     # 10 current LTD + 5 STB
                    ("2014-03-03", "2013-12-31", "FY", "short_term_borrowings", 5.0, "x"),
                    ("2014-03-03", "2012-12-31", "FY", "total_assets", 80.0, "x")])     # no debt tag for 2012
        t = S.sid_table(df, self.d)
        self.assertEqual(at(self.d, t["debt__y0"], "2014-06-02"), 105.0)
        self.assertEqual(at(self.d, t["debt__y1"], "2014-06-02"), 0.0)
        df2 = frame([("2014-03-03", "2013-12-31", "FY", "debt_long_term_total", 100.0, "x"),
                     ("2014-03-03", "2013-12-31", "FY", "short_term_borrowings", 5.0, "x")])
        self.assertEqual(at(self.d, S.sid_table(df2, self.d)["debt__y0"], "2014-06-02"), 105.0)

    def test_10q_comparative_does_not_define_a_year(self):
        df = frame([("2014-05-01", "2013-12-31", "FY", "total_assets", 50.0, "q")])
        df["form"] = "10-Q"
        t = S.sid_table(df, self.d)
        self.assertTrue(np.isnan(t["total_assets__y0"]).all())


class TestDefinitions(unittest.TestCase):
    def _panel(self, T=5, N=3):
        from lab.panel import Panel
        dates = days("2015-01-01", "2015-12-31")[:T]
        a = np.full((T, N), 10.0)
        return Panel(dates=dates, sids=["US:1:A", "US:2:B", "US:3:C"][:N], close=a.copy(), open=a.copy(),
                     high=a.copy(), low=a.copy(), volume=a.copy(), ret=np.zeros((T, N)), mcap=np.full((T, N), 100.0),
                     tradable=np.ones((T, N), dtype=bool), snapshot_id="x")

    def test_ratios_and_exclusions(self):
        p = self._panel()
        tabs = {f"{c}__y{k}": np.full((p.T, p.N), 2.0) for c in S.CONCEPTS for k in range(S.N_PRIOR + 1)}
        tabs["book_equity__y1"][:, 1] = -1.0
        bad = np.array([True, False, False])
        with mock.patch.object(S, "tables", lambda panel: tabs), mock.patch.dict(S._CACHE, {"bad": bad}):
            bm = S._v101_book_to_market(p, np.zeros(p.T))
            roe = S._v106_roe(p, np.zeros(p.T))
            ag = S._v107_asset_growth(p, np.zeros(p.T))
        self.assertTrue(np.isnan(bm[:, 0]).all())                      # financial
        np.testing.assert_allclose(bm[:, 2], 0.02)
        self.assertTrue(np.isnan(roe[:, 1]).all())                     # equity(Y-1) <= 0 -> excluded
        np.testing.assert_allclose(ag[:, 2], 0.0)

    def test_piotroski_counts(self):
        p = self._panel(T=200, N=3)
        tabs = {f"{c}__y{k}": np.full((p.T, p.N), 1.0) for c in S.CONCEPTS for k in range(S.N_PRIOR + 1)}
        tabs["net_income__y0"][:] = 2.0          # ROA > 0, ROA > ROA(-1)
        tabs["operating_cash_flow__y0"][:] = 3.0  # CFO > 0, CFO > ROA
        with mock.patch.object(S, "tables", lambda panel: tabs), \
                mock.patch.dict(S._CACHE, {"bad": np.zeros(3, dtype=bool)}), \
                mock.patch.object(S, "_h18_net_issuance_252", lambda panel, m: np.zeros((panel.T, panel.N))):
            f = S._v112_piotroski_f8(p, np.zeros(p.T))
        np.testing.assert_allclose(f, 5.0)                             # (1)(2)(3)(4) + (8); (5)(6)(7) equal -> 0


class TestRegistryAndV0Hash(unittest.TestCase):
    def test_table_matches_registry(self):
        from lab import track_a as TA
        md = (Path(TA.REPO_ROOT) / "lab" / "HYPOTHESES_US_V1.md").read_text(encoding="utf-8")
        t = TA.parse_hypothesis_table(md)
        reg = {k: {"name": v.name, "sign": v.sign, "speed": v.speed} for k, v in S.REGISTRY.items()}
        self.assertEqual(t, reg)
        self.assertEqual(len(t), 12)

    def test_v0_table_unchanged_by_regex(self):
        from lab import signals, track_a as TA
        md = (Path(TA.REPO_ROOT) / "lab" / "HYPOTHESES_US_V0.md").read_text(encoding="utf-8")
        t = TA.parse_hypothesis_table(md)
        self.assertEqual(sorted(t), sorted(signals.REGISTRY))


if __name__ == "__main__":
    unittest.main()
