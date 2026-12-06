"""Tests for lab.panel: total returns, delisting returns, point-in-time market cap, slicing, persistence."""
from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from lab import panel as P

DAYS = pd.date_range("2024-01-02", periods=12, freq="D")  # d0..d11 (any consecutive dates work as a calendar)


def bars(day_idx, closes, volume=1000.0):
    d = DAYS[list(day_idx)]
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"date": d, "open": c, "high": c, "low": c, "close": c,
                         "volume": np.full(c.size, volume), "source": "t", "fetched_at": pd.Timestamp("2024-02-01")})


def events(rows):
    """rows: list of (day index or Timestamp, kind, value)."""
    return pd.DataFrame({"date": [DAYS[d] if isinstance(d, int) else pd.Timestamp(d) for d, _, _ in rows],
                         "kind": [k for _, k, _ in rows], "value": [float(v) for _, _, v in rows]})


def shares(rows):
    """rows: list of (asof day idx, period_end day idx, shares)."""
    return pd.DataFrame({"asof": DAYS[[a for a, _, _ in rows]], "period_end": DAYS[[p for _, p, _ in rows]],
                         "shares": [float(s) for _, _, s in rows], "source": "t"})


def identity(sids, delisted=None, reasons=None):
    delisted = delisted or {}
    reasons = reasons or {}
    return pd.DataFrame({"sid": sids, "name": sids, "first_date": DAYS[0], "last_date": DAYS[-1],
                         "delisted": [bool(delisted.get(s, False)) for s in sids],
                         "delist_date": pd.NaT, "delist_reason": [reasons.get(s, "") for s in sids],
                         "source": "t"})


def calendar_sid(n=12):
    """A security trading every day d0..d{n-1}, used to define the union calendar."""
    return bars(range(n), np.full(n, 10.0))


def build(b, ev=None, sh=None, delisted=None, reasons=None, **kw):
    sids = sorted(b)
    return P.panel_from_frames(identity(sids, delisted, reasons), b, ev or {}, sh or {}, "snap-test", **kw)


def col(p, sid):
    return p.sids.index(sid)


class TestTotalReturn(unittest.TestCase):
    def test_plain_returns_and_first_bar_nan(self):
        p = build({"A": bars(range(3), [100, 110, 99])})
        r = p.ret[:, 0]
        self.assertTrue(np.isnan(r[0]))                       # no previous close
        self.assertAlmostEqual(r[1], 110 / 100 - 1, places=15)
        self.assertAlmostEqual(r[2], 99 / 110 - 1, places=15)

    def test_four_for_one_split(self):
        # close 104 on d1; 4-for-1 ex-date d2, close 26.5 -> holder of 1 old share has 4 shares worth 106
        p = build({"A": bars(range(4), [100, 104, 26.5, 27])}, ev={"A": events([(2, "split", 4.0)])})
        r = p.ret[:, 0]
        self.assertAlmostEqual(r[2], 26.5 * 4 / 104 - 1, places=15)   # +1.923 %
        self.assertAlmostEqual(r[3], 27 / 26.5 - 1, places=15)        # split applied only once

    def test_one_for_ten_reverse_split(self):
        # 1-for-10 reverse: ratio 0.1; close 2.1 -> 20.0 means 0.1 new share worth 2.0
        p = build({"A": bars(range(3), [2.0, 2.1, 20.0])}, ev={"A": events([(2, "split", 0.1)])})
        self.assertAlmostEqual(p.ret[2, 0], 20.0 * 0.1 / 2.1 - 1, places=15)   # -4.76 %

    def test_cash_dividend(self):
        # ex-date d2: price 51 -> 50.2 plus 1.00 cash
        p = build({"A": bars(range(3), [50, 51, 50.2])}, ev={"A": events([(2, "dividend", 1.0)])})
        self.assertAlmostEqual(p.ret[2, 0], (50.2 + 1.0) / 51 - 1, places=15)

    def test_split_and_dividend_same_day(self):
        # SPEC formula: (close*split + div)/prev - 1 ; dividend is per pre-split share
        p = build({"A": bars(range(3), [100, 100, 24.5])},
                  ev={"A": events([(2, "split", 4.0), (2, "dividend", 0.5)])})
        self.assertAlmostEqual(p.ret[2, 0], (24.5 * 4 + 0.5) / 100 - 1, places=15)   # = -0.015

    def test_gap_compounds_events_and_uses_last_close(self):
        # A has bars d0, d1, d4 only (d2, d3 missing; calendar comes from C).
        # Events in the gap: split 2 on d2, dividend 1.0 on d3 (paid on the 2 shares held then),
        # split 2 on d4 (ex-date = the bar day itself).
        # Hold 1 share from close 100 (d1): shares -> 2 (d2) -> cash 2*1.0 = 2 (d3) -> shares 4 (d4).
        # ret[d4] = (26 * 4 + 2) / 100 - 1 = 0.06
        b = {"A": bars([0, 1, 4], [100, 100, 26]), "C": calendar_sid(6)}
        ev = {"A": events([(2, "split", 2.0), (3, "dividend", 1.0), (4, "split", 2.0)])}
        p = build(b, ev)
        j = col(p, "A")
        self.assertTrue(np.isnan(p.ret[2, j]) and np.isnan(p.ret[3, j]))
        self.assertTrue(np.isnan(p.close[2, j]) and np.isnan(p.close[3, j]))
        self.assertFalse(p.tradable[2, j] or p.tradable[3, j])
        self.assertAlmostEqual(p.ret[4, j], (26 * 4 + 2.0) / 100 - 1, places=15)
        self.assertAlmostEqual(p.ret[4, j], 0.06, places=12)

    def test_event_on_non_calendar_date_carried_forward(self):
        # dividend with an ex-date that is in no security's calendar (between d1 and d3 when d2 is absent
        # everywhere) is attached to the next bar, not dropped
        b = {"A": bars([0, 1, 3], [10, 10, 9.5])}
        p = build(b, {"A": events([(2, "dividend", 0.5)])})
        self.assertEqual(p.T, 3)                                       # d2 not in the calendar
        self.assertAlmostEqual(p.ret[2, 0], (9.5 + 0.5) / 10 - 1, places=15)
        self.assertEqual(p.meta["n_events_unused"], 0)

    def test_events_outside_bars_counted(self):
        b = {"A": bars([1, 2], [10, 10]), "C": calendar_sid(5)}
        p = build(b, {"A": events([(0, "split", 2.0), (1, "dividend", 1.0), (4, "dividend", 1.0)])})
        self.assertEqual(p.meta["n_events_unused"], 3)
        self.assertAlmostEqual(p.ret[2, col(p, "A")], 0.0, places=15)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(P.PanelError):   # unsorted dates
            build({"A": bars([1, 0], [10, 11])})
        with self.assertRaises(P.PanelError):   # unknown event kind
            build({"A": bars([0, 1], [10, 11])}, {"A": events([(1, "spinoff", 1.0)])})
        with self.assertRaises(P.PanelError):   # non-positive split
            build({"A": bars([0, 1], [10, 11])}, {"A": events([(1, "split", 0.0)])})
        with self.assertRaises(P.PanelError):   # missing identity row
            P.panel_from_frames(identity(["B"]), {"A": bars([0, 1], [10, 11])}, {}, {}, "s")
        with self.assertRaises(P.PanelError):   # non-positive close
            build({"A": bars([0, 1], [10, 0])})


class TestDelisting(unittest.TestCase):
    def test_delisting_return_by_reason(self):
        reasons = {"BK": "bankrupt", "AQ": "acquired", "OT": "other", "UN": "unknown", "BL": ""}
        b = {s: bars([0, 1, 2], [10, 11, 12]) for s in reasons}
        b["C"] = calendar_sid(5)
        p = build(b, delisted={s: True for s in reasons}, reasons=reasons, delist_ret_perf=-0.30)
        for s, expected in [("BK", -0.30), ("AQ", 0.0), ("OT", -0.30), ("UN", -0.30), ("BL", -0.30)]:
            j = col(p, s)
            self.assertAlmostEqual(p.ret[2, j], 12 / 11 - 1, places=15)
            self.assertEqual(p.ret[3, j], expected, s)            # first calendar day after the last bar
            self.assertTrue(np.isnan(p.close[3, j]))              # finite ret + NaN close marks delisting
            self.assertTrue(np.isnan(p.ret[4, j]))                # NaN afterwards
            self.assertFalse(p.tradable[3, j])
        self.assertEqual(p.meta["n_delist_returns"], 5)
        self.assertEqual(p.meta["n_delist_perf"], 4)
        self.assertEqual(p.meta["n_delist_acquired"], 1)
        self.assertEqual(p.meta["n_delist_blank_reason"], 1)
        self.assertEqual(P.panel_meta(p)["n_delist_returns"], 5)

    def test_default_uses_labcfg(self):
        from lab import labcfg
        b = {"BK": bars([0, 1], [10, 11]), "C": calendar_sid(3)}
        p = build(b, delisted={"BK": True}, reasons={"BK": "bankrupt"})
        self.assertEqual(p.ret[2, col(p, "BK")], labcfg.DELIST_RET_PERF)

    def test_not_delisted_gets_nothing_and_unplaced_counted(self):
        b = {"ALIVE": bars([0, 1], [10, 11]), "LAST": bars([0, 1, 2], [10, 11, 12]), "C": calendar_sid(3)}
        p = build(b, delisted={"LAST": True}, reasons={"LAST": "bankrupt"})
        self.assertTrue(np.isnan(p.ret[2, col(p, "ALIVE")]))      # ended bars, not delisted -> NaN only
        self.assertEqual(p.meta["n_delist_unplaced"], 1)          # LAST's last bar is the last calendar day
        self.assertEqual(p.meta["n_delist_returns"], 0)

    def test_null_reason_treated_as_blank(self):
        b = {"N1": bars([0, 1], [10, 11]), "N2": bars([0, 1], [10, 11]), "N3": bars([0, 1], [10, 11]),
             "C": calendar_sid(3)}
        ident = identity(sorted(b), delisted={"N1": True, "N2": True, "N3": True})
        ident["delist_reason"] = ident["delist_reason"].astype(object)
        ident.loc[ident["sid"] == "N1", "delist_reason"] = None
        ident.loc[ident["sid"] == "N2", "delist_reason"] = np.nan
        ident.loc[ident["sid"] == "N3", "delist_reason"] = pd.NA
        p = P.panel_from_frames(ident, b, {}, {}, "s", delist_ret_perf=-0.30)
        for s in ("N1", "N2", "N3"):
            self.assertEqual(p.ret[2, col(p, s)], -0.30)
        self.assertEqual(p.meta["n_delist_blank_reason"], 3)

    def test_unknown_reason_raises(self):
        b = {"X": bars([0, 1], [10, 11]), "C": calendar_sid(3)}
        with self.assertRaises(P.PanelError):
            build(b, delisted={"X": True}, reasons={"X": "merged??"})

    def test_slice_uses_true_last_bar(self):
        # bankrupt security with bars to d5; a slice ending d3 must not show a delisting return
        b = {"BK": bars(range(6), np.arange(10, 16)), "C": calendar_sid(8)}
        p = build(b, delisted={"BK": True}, reasons={"BK": "bankrupt"})
        s = P.slice_panel(p, None, DAYS[3])
        self.assertTrue(np.all(np.isfinite(s.ret[1:, col(s, "BK")])))
        self.assertEqual(p.ret[6, col(p, "BK")], -0.30)


class TestMarketCap(unittest.TestCase):
    def test_pit_asof_and_split_after_observation(self):
        # shares observation: period_end d0, asof d2, 1000 shares. 4-for-1 split ex-date d4.
        closes = [10, 11, 12, 13, 3.5, 3.6, 3.7]
        b = {"A": bars(range(7), closes)}
        p = build(b, {"A": events([(4, "split", 4.0)])}, {"A": shares([(2, 0, 1000)])})
        m = p.mcap[:, 0]
        # mcap[t] uses dates[t-1]: asof d2 <= dates[t-1] first holds at t = 3
        self.assertTrue(np.all(np.isnan(m[:3])))
        self.assertAlmostEqual(m[3], 12 * 1000, places=9)            # close[d2] * 1000
        self.assertAlmostEqual(m[4], 13 * 1000, places=9)            # close[d3]; split on d4 not yet happened
        self.assertAlmostEqual(m[5], 3.5 * 1000 * 4, places=9)       # close[d4] post-split * shares * 4
        self.assertAlmostEqual(m[6], 3.6 * 1000 * 4, places=9)

    def test_split_between_period_end_and_asof(self):
        # period_end d0, split 2 on d1, filing asof d2: a filing made after the split reports the post-split count
        # (1000 here), so no further adjustment (amended 2026-11-28; before, this was multiplied by 2 again)
        b = {"A": bars(range(5), [20, 10, 10.5, 11, 11.5])}
        p = build(b, {"A": events([(1, "split", 2.0)])}, {"A": shares([(2, 0, 1000)])})
        self.assertAlmostEqual(p.mcap[3, 0], 10.5 * 1000, places=9)

    def test_filing_after_split_on_post_split_basis(self):
        # NFLX type: 1000 shares (asof d1), 7-for-1 split on d3, next filing (asof d4, period_end d0) reports 7070
        b = {"A": bars(range(7), [700, 700, 700, 100, 100, 100, 100])}
        p = build(b, {"A": events([(3, "split", 7.0)])}, {"A": shares([(1, 0, 1000), (4, 0, 7070)])})
        self.assertAlmostEqual(p.mcap[4, 0], 100 * 1000 * 7, places=6)        # before the new filing: scaled
        self.assertAlmostEqual(p.mcap[5, 0], 100 * 7070, places=6)            # new filing taken as post-split

    def test_filing_after_split_on_pre_split_basis(self):
        # FFIN type: 1000 shares, 2-for-1 split on d3, next filing (asof d4) still reports 1010 (pre-split basis)
        b = {"A": bars(range(7), [20, 20, 20, 10, 10, 10, 10])}
        p = build(b, {"A": events([(3, "split", 2.0)])}, {"A": shares([(1, 0, 1000), (4, 0, 1010), (5, 4, 2030)])})
        self.assertAlmostEqual(p.mcap[5, 0], 10 * 1010 * 2, places=6)         # adjusted from the previous filing
        self.assertAlmostEqual(p.mcap[6, 0], 10 * 2030, places=6)             # next filing is post-split again

    def test_filing_on_split_day_on_pre_split_basis(self):
        # PRAA type: 3-for-1 split and a filing on the same day d3 that reports the pre-split count
        b = {"A": bars(range(6), [90, 90, 90, 30, 30, 30])}
        p = build(b, {"A": events([(3, "split", 3.0)])}, {"A": shares([(1, 0, 1000), (3, 2, 1001)])})
        self.assertAlmostEqual(p.mcap[4, 0], 30 * 1001 * 3, places=6)

    def test_share_split_classification(self):
        for r in (2.0, 3.0, 1.5, 1.25, 4 / 3, 7.0, 10.0, 0.5, 0.1, 1 / 15, 1 / 35, 0.017778, 0.004, 1.0):
            self.assertTrue(P.is_share_split(r), r)
        for r in (2.376, 4.423, 2.798, 1.758, 1.275, 1.612, 1.241, 1.555, 1.234, 1.194, 1.0043, 0.0, -2.0,
                  float("nan")):
            self.assertFalse(P.is_share_split(r), r)

    def test_spinoff_factor_does_not_scale_shares_but_enters_returns(self):
        # spin-off adjustment recorded as split 2.376 on d2: shares unchanged; ret still uses the factor
        b = {"A": bars(range(5), [50, 50, 21.0, 21.5, 22.0])}
        p = build(b, {"A": events([(2, "split", 2.376)])}, {"A": shares([(0, 0, 1000)])})
        self.assertAlmostEqual(p.mcap[3, 0], 21.0 * 1000, places=9)          # not x 2.376
        self.assertAlmostEqual(p.ret[2, 0], 21.0 * 2.376 / 50 - 1, places=12)
        self.assertEqual(p.meta["n_split_events_not_share_split"], 1)

    def test_split_on_filing_day_counts_as_reflected(self):
        b = {"A": bars(range(5), [20, 21, 10.5, 11, 11.5])}
        p = build(b, {"A": events([(2, "split", 2.0)])}, {"A": shares([(2, 0, 1000)])})
        self.assertAlmostEqual(p.mcap[3, 0], 10.5 * 1000, places=9)
        self.assertAlmostEqual(p.mcap[4, 0], 11 * 1000, places=9)

    def test_latest_observation_and_same_day_not_used(self):
        b = {"A": bars(range(6), [10, 10, 10, 10, 10, 10])}
        sh = shares([(1, 0, 100), (3, 2, 200)])
        p = build(b, sh={"A": sh})
        m = p.mcap[:, 0]
        self.assertTrue(np.isnan(m[1]))                 # dates[0] < asof d1
        self.assertEqual(m[2], 10 * 100)                # asof d1 <= dates[1]
        self.assertEqual(m[3], 10 * 100)                # asof d3 is NOT <= dates[2]
        self.assertEqual(m[4], 10 * 200)                # asof d3 <= dates[3]

    def test_bad_observations_excluded_and_counted(self):
        b = {"A": bars(range(4), [10, 10, 10, 10])}
        sh = shares([(1, 2, 100), (1, 0, -5)])          # asof < period_end; negative shares
        p = build(b, sh={"A": sh})
        self.assertTrue(np.all(np.isnan(p.mcap[:, 0])))
        self.assertEqual(p.meta["n_shares_obs_excluded"], 2)

    def test_no_bar_on_previous_day_gives_nan(self):
        b = {"A": bars([0, 1, 3], [10, 10, 10]), "C": calendar_sid(4)}
        p = build(b, sh={"A": shares([(0, 0, 100)])})
        j = col(p, "A")
        self.assertEqual(p.mcap[2, j], 1000)
        self.assertTrue(np.isnan(p.mcap[3, j]))         # dates[2] has no bar for A


class TestSliceSaveLoad(unittest.TestCase):
    def setUp(self):
        b = {"A": bars(range(6), [10, 11, 12, 13, 14, 15]), "B": bars([1, 2, 4, 5], [5, 5, 6, 6], volume=0.0)}
        self.p = build(b, sh={"A": shares([(0, 0, 10)])})

    def test_tradable_needs_volume(self):
        self.assertFalse(self.p.tradable[:, col(self.p, "B")].any())
        self.assertTrue(self.p.tradable[:, col(self.p, "A")].all())

    def test_slice_keeps_values_computed_on_full_history(self):
        s = P.slice_panel(self.p, DAYS[2], DAYS[4])
        self.assertEqual(s.T, 3)
        np.testing.assert_array_equal(s.dates, self.p.dates[2:5])
        np.testing.assert_array_equal(s.ret, self.p.ret[2:5])          # ret at first sliced row is defined
        self.assertAlmostEqual(s.ret[0, col(s, "A")], 12 / 11 - 1)
        np.testing.assert_array_equal(s.mcap, self.p.mcap[2:5])
        with self.assertRaises(P.PanelError):
            P.slice_panel(self.p, "2030-01-01", None)

    def test_save_load_roundtrip(self):
        p = __import__("dataclasses").replace(self.p, eval_start=np.datetime64(DAYS[1].date(), "D"))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "p.npz")
            P.save_panel(p, path)
            q = P.load_panel(path)
        self.assertEqual(q.sids, p.sids)
        self.assertEqual(q.snapshot_id, p.snapshot_id)
        self.assertEqual(q.meta, p.meta)
        self.assertEqual(q.eval_start, p.eval_start)
        self.assertIsNone(q.eval_end)
        np.testing.assert_array_equal(q.dates, p.dates)
        for f in P.ARRAY_FIELDS:
            np.testing.assert_array_equal(getattr(q, f), getattr(p, f))

    def test_panel_shape_validation(self):
        with self.assertRaises(P.PanelError):
            __import__("dataclasses").replace(self.p, ret=self.p.ret[:-1])


_HAS_STORE = importlib.util.find_spec("lab.store") is not None


@unittest.skipUnless(_HAS_STORE, "lab/store.py not present yet (being written by the store builder)")
class TestBuildPanelFromStore(unittest.TestCase):
    def test_build_panel_from_temp_store(self):
        from lab import store
        with tempfile.TemporaryDirectory() as td:
            old = os.environ.get("LAB_DATA_DIR")
            os.environ["LAB_DATA_DIR"] = td
            try:
                ident = identity(["US:1:A", "US:2:B"], delisted={"US:2:B": True}, reasons={"US:2:B": "bankrupt"})
                ident["first_date"] = DAYS[0]
                ident["last_date"] = [DAYS[4], DAYS[2]]
                ident["delist_date"] = [pd.NaT, DAYS[3]]
                store.write_identity(ident)
                store.write_bars("US:1:A", bars(range(5), [100, 104, 26.5, 27, 28]))
                store.write_bars("US:2:B", bars(range(3), [10, 11, 12]))
                store.write_events("US:1:A", events([(2, "split", 4.0)]))
                store.write_shares("US:1:A", shares([(1, 0, 1000)]))
                snap = store.write_manifest()
                p = P.build_panel()
                self.assertEqual(p.snapshot_id, snap)
                self.assertEqual(p.sids, ["US:1:A", "US:2:B"])
                a, b = 0, 1
                self.assertAlmostEqual(p.ret[2, a], 26.5 * 4 / 104 - 1, places=12)
                self.assertEqual(p.ret[3, b], -0.30)
                self.assertAlmostEqual(p.mcap[3, a], 26.5 * 1000 * 4, places=6)
                s = P.build_panel(start=DAYS[2], end=DAYS[3])
                self.assertEqual(s.T, 2)
                np.testing.assert_array_equal(s.ret, p.ret[2:4])
            finally:
                if old is None:
                    os.environ.pop("LAB_DATA_DIR", None)
                else:
                    os.environ["LAB_DATA_DIR"] = old


if __name__ == "__main__":
    unittest.main()
