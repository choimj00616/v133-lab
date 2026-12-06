"""Tests for lab.universe: refresh timing, causality (rows > t and row t itself), top-n selection, multi-class
resolution, hedge exclusion, min_history, delisting persistence, coverage guard, hedge_returns, cik_of, meta."""
from __future__ import annotations

import dataclasses
import logging
import unittest

import numpy as np

from lab import universe as U
from lab.backtest import garbage_like, perturb_after
from lab.tests.test_signals import make_panel, random_panel, truncate

logging.getLogger("lab.universe").setLevel(logging.ERROR)

PANEL = random_panel()
KW = dict(n=10, refresh=21, min_history=60)


def hand_panel(T=40, N=6, seed=0, sids=None):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.01, (T, N))
    mcap = rng.uniform(1, 100, (T, N))
    mcap[0] = np.nan
    return make_panel(ret, close=np.full((T, N), 10.0), volume=np.full((T, N), 1000.0), mcap=mcap, sids=sids)


def members(u, t, p):
    return {p.sids[j] for j in np.flatnonzero(u[t])}


class TestCikOf(unittest.TestCase):

    def test_formats(self):
        self.assertEqual(U.cik_of("US:0000320193:AAPL"), "0000320193")
        self.assertEqual(U.cik_of("US:0001652044:GOOGL"), U.cik_of("US:0001652044:GOOG"))
        self.assertEqual(U.cik_of(U.HEDGE_SID), U.HEDGE_SID)
        self.assertEqual(U.cik_of("US:TEST:AAPL"), "US:TEST:AAPL")
        self.assertNotEqual(U.cik_of("US:TEST:AAPL"), U.cik_of("US:TEST:MSFT"))
        self.assertEqual(U.cik_of("weird"), "weird")
        self.assertEqual(U.cik_of("US:12:34:X"), "US:12:34:X")


class TestSelection(unittest.TestCase):

    def test_top_n_on_hand_made_mcap(self):
        p = hand_panel()
        u = U.build_universe(p, n=3, refresh=5, min_history=2, exclude_sids=())
        self.assertFalse(u[:5].any())                       # row 0 refresh: nothing before it
        for r in range(5, p.T, 5):
            exp = set(np.argsort(-p.mcap[r])[:3])
            for t in range(r, min(r + 5, p.T)):
                self.assertEqual(set(np.flatnonzero(u[t])), exp, (r, t))

    def test_ties_broken_by_sid(self):
        p = hand_panel(N=4, sids=["US:0000000004:D", "US:0000000003:C", "US:0000000002:B", "US:0000000001:A"])
        mcap = np.full((p.T, 4), 5.0)
        mcap[0] = np.nan
        p = dataclasses.replace(p, mcap=mcap)
        u = U.build_universe(p, n=2, refresh=5, min_history=2, exclude_sids=())
        self.assertEqual(members(u, 5, p), {"US:0000000001:A", "US:0000000002:B"})

    def test_refresh_timing_only_at_refresh_rows(self):
        u = U.build_universe(PANEL, **KW)
        self.assertTrue(u.any())
        changed = np.flatnonzero(np.any(u[1:] != u[:-1], axis=1)) + 1
        self.assertTrue(changed.size > 0)
        self.assertTrue(np.all(changed % KW["refresh"] == 0))
        for r in range(0, PANEL.T, KW["refresh"]):
            blk = u[r:r + KW["refresh"]]
            self.assertTrue((blk == blk[0]).all())
        self.assertTrue(np.all(u.sum(axis=1)[u.any(axis=1)] == KW["n"]))

    def test_multiclass_one_slot_more_liquid_class(self):
        sids = ["US:0000000001:A", "US:0000000001:B", "US:0000000002:C", "US:0000000003:D", "US:0000000004:E"]
        p = hand_panel(N=5, sids=sids)
        mcap = np.tile([100.0, 99.0, 50.0, 40.0, 30.0], (p.T, 1))
        mcap[0] = np.nan
        vol = np.tile([1000.0, 5000.0, 1000.0, 1000.0, 1000.0], (p.T, 1))
        p = dataclasses.replace(p, mcap=mcap, volume=vol)
        u = U.build_universe(p, n=2, refresh=5, min_history=2, exclude_sids=())
        for t in range(5, p.T):
            self.assertEqual(members(u, t, p), {"US:0000000001:B", "US:0000000002:C"})
        self.assertFalse(u[:, 0].any())
        # liquidity flips after row 20 (63-row mean over rows <= r-1): A takes over at a later refresh, never both
        vol2 = vol.copy()
        vol2[20:, 0] = 1e6
        u2 = U.build_universe(dataclasses.replace(p, volume=vol2), n=2, refresh=5, min_history=2, exclude_sids=())
        self.assertFalse((u2[:, 0] & u2[:, 1]).any())
        self.assertTrue(u2[25, 0] and not u2[25, 1])
        self.assertTrue(u2[20, 1] and not u2[20, 0])          # refresh 20 uses rows <= 19 only
        meta = U.universe_meta(p, u2)
        self.assertEqual(meta["n_multiclass_companies"], 1)
        self.assertEqual(meta["n_multiclass_violations"], 0)
        self.assertEqual(meta["n_class_switches"], 1)

    def test_hedge_excluded(self):
        sids = [U.HEDGE_SID, "US:0000000002:C", "US:0000000003:D", "US:0000000004:E"]
        p = hand_panel(N=4, sids=sids)
        mcap = np.tile([1e6, 3.0, 2.0, 1.0], (p.T, 1))
        mcap[0] = np.nan
        p = dataclasses.replace(p, mcap=mcap)
        u = U.build_universe(p, n=2, refresh=5, min_history=2)
        self.assertFalse(u[:, 0].any())
        self.assertEqual(members(u, 10, p), {"US:0000000002:C", "US:0000000003:D"})
        uall = U.build_universe(PANEL, **KW)
        self.assertFalse(uall[:, PANEL.sids.index(U.HEDGE_SID)].any())

    def test_min_history_and_bar_on_previous_row(self):
        p = hand_panel(N=4)
        close = p.close.copy()
        close[:10, 0] = np.nan          # history starts at row 10
        close[14, 1] = np.nan           # no bar on row 14 -> not eligible at refresh 15
        mcap = np.tile([100.0, 90.0, 2.0, 1.0], (p.T, 1))
        mcap[0] = np.nan
        p = dataclasses.replace(p, close=close, mcap=mcap)
        u = U.build_universe(p, n=2, refresh=5, min_history=8, exclude_sids=())
        # col 0: finite closes on rows 10..r-1 -> r-10 >= 8 -> r >= 18 -> first refresh 20
        self.assertFalse(u[15, 0])
        self.assertTrue(u[20, 0])
        self.assertFalse(u[15, 1])
        self.assertTrue(u[10, 1] and u[20, 1])

    def test_delisted_member_persists_until_next_refresh(self):
        p = hand_panel(N=4)
        close, ret, mcap = p.close.copy(), p.ret.copy(), np.tile([100.0, 3.0, 2.0, 1.0], (p.T, 1))
        mcap[0] = np.nan
        close[23:, 0] = np.nan          # last bar row 22
        ret[23, 0] = -0.3               # delisting return row
        ret[24:, 0] = np.nan
        mcap[24:, 0] = np.nan
        p = dataclasses.replace(p, close=close, ret=ret, mcap=mcap)
        u = U.build_universe(p, n=2, refresh=5, min_history=2, exclude_sids=())
        self.assertTrue(u[20:25, 0].all())
        self.assertFalse(u[25:, 0].any())

    def test_coverage_guard(self):
        p = hand_panel(N=10)
        mcap = p.mcap.copy()
        mcap[:, 4:] = np.nan
        mcap[22:, 4] = 7.0               # coverage 4 -> 5 from row 22
        p = dataclasses.replace(p, mcap=mcap)
        u = U.build_universe(p, n=10, refresh=5, min_history=2, exclude_sids=())
        self.assertFalse(u[:25].any())   # refreshes 5, 10, 15, 20 have 4 < 10 // 2 names with mcap
        self.assertEqual(int(u[25].sum()), 5)


class TestCausality(unittest.TestCase):

    def test_perturb_rows_after_t(self):
        base = U.build_universe(PANEL, **KW)
        rng = np.random.default_rng(1)
        cuts = [int(rng.integers(0, PANEL.T - 1)) for _ in range(20)] + [21 * k - 1 for k in range(3, 80, 7)]
        for t in cuts:
            u = U.build_universe(perturb_after(PANEL, t, rng), **KW)
            np.testing.assert_array_equal(u[:t + 1], base[:t + 1], err_msg=f"cut {t}")

    def test_truncation(self):
        base = U.build_universe(PANEL, **KW)
        for t in [100, 400, 777, 1000, 1259, 1260, 1261, 1799 - 1]:
            np.testing.assert_array_equal(U.build_universe(truncate(PANEL, t), **KW), base[:t + 1])

    def _perturb_row(self, p, t, rng, fields=("close", "open", "high", "low", "volume", "ret", "tradable")):
        kw = {}
        for f in fields:
            a = getattr(p, f).copy()
            a[t] = garbage_like(a[t:t + 1], rng)[0]
            kw[f] = a
        return dataclasses.replace(p, **kw)

    def test_row_t_market_data_unused_at_refresh_rows(self):
        """universe[t] for a refresh row t uses mcap[t] (built from t-1) and rows <= t-1 only: garbage in
        close/volume/ret/tradable/OHLC on row t itself cannot change it."""
        base = U.build_universe(PANEL, **KW)
        rng = np.random.default_rng(2)
        for t in range(KW["refresh"], PANEL.T, KW["refresh"]):
            u = U.build_universe(self._perturb_row(PANEL, t, rng), **KW)
            np.testing.assert_array_equal(u[:t + 1], base[:t + 1], err_msg=f"row {t}")

    def test_planted_leak_is_caught_by_row_t_check(self):
        def leaky(p):                   # "bar on the previous row" check silently reads close[t]
            c = p.close.copy()
            c[:-1] = p.close[1:]
            return U.build_universe(dataclasses.replace(p, close=c), **KW)
        base = leaky(PANEL)
        t = 21 * 40
        p2 = dataclasses.replace(PANEL, close=PANEL.close.copy())
        p2.close[t, base[t]] = np.nan
        self.assertFalse(np.array_equal(leaky(p2)[t], base[t]))
        # the real builder is immune to the same change
        np.testing.assert_array_equal(U.build_universe(p2, **KW)[t], U.build_universe(PANEL, **KW)[t])


def _screen_kw(p):
    """Thresholds that bite on the random panel: about the 40th percentile of dollar volume and of dv/mcap."""
    with np.errstate(invalid="ignore"):
        dv = p.close * p.volume
        q_dv = float(np.nanpercentile(dv, 40))
        q_turn = float(np.nanpercentile(dv / p.mcap, 40))
    return dict(KW, min_dollar_volume=q_dv, min_turnover=q_turn)


class TestLiquidityScreen(unittest.TestCase):

    def test_off_by_default_equals_zero_thresholds(self):
        np.testing.assert_array_equal(U.build_universe(PANEL, **KW),
                                      U.build_universe(PANEL, **KW, min_dollar_volume=0.0, min_turnover=0.0))

    def test_screen_bites_and_members_pass_it(self):
        kw = _screen_kw(PANEL)
        u = U.build_universe(PANEL, **kw)
        self.assertLess(int(u.sum()), int(U.build_universe(PANEL, **KW).sum()))
        for r in range(kw["refresh"], PANEL.T, kw["refresh"]):
            mem = np.flatnonzero(u[r])
            if mem.size == 0:
                continue
            ok = U.liquidity_screen(PANEL, r, PANEL.mcap[r], min_dollar_volume=kw["min_dollar_volume"],
                                    min_turnover=kw["min_turnover"])
            self.assertTrue(ok[mem].all(), r)

    def test_inflated_cap_with_tiny_dollar_volume_is_excluded(self):
        p = hand_panel(T=120, N=6)
        mcap = np.full((p.T, 6), 1.0e9)
        mcap[0] = np.nan
        mcap[:, 5] = 1.0e12                      # 1000x cap, same dollar volume as the others
        mcap[0, 5] = np.nan
        vol = np.full((p.T, 6), 1.0e6)           # close 10 -> $10M a day for everyone
        p = dataclasses.replace(p, mcap=mcap, volume=vol)
        kw = dict(n=3, refresh=5, min_history=2, exclude_sids=())
        self.assertTrue(U.build_universe(p, **kw)[100, 5])                       # unscreened: biggest cap wins
        u = U.build_universe(p, **kw, min_dollar_volume=1e6, min_turnover=2e-4)  # 1e7 / 1e12 = 1e-5 < 2e-4
        self.assertFalse(u[:, 5].any())
        self.assertEqual(int(u[100].sum()), 3)
        vol2 = vol.copy()
        vol2[:, 0] = 0.0                                                          # stale zero-volume bars
        u2 = U.build_universe(dataclasses.replace(p, volume=vol2), **kw, min_dollar_volume=1e6, min_turnover=0.0)
        self.assertFalse(u2[:, 0].any())

    def test_bad_thresholds_raise(self):
        for bad in (dict(min_dollar_volume=-1.0), dict(min_turnover=float("nan"))):
            with self.assertRaises(U.UniverseError):
                U.build_universe(PANEL, **KW, **bad)

    def test_causality_with_screen(self):
        kw = _screen_kw(PANEL)
        base = U.build_universe(PANEL, **kw)
        rng = np.random.default_rng(7)
        cuts = [int(rng.integers(0, PANEL.T - 1)) for _ in range(15)] + [21 * k - 1 for k in range(3, 80, 9)]
        for t in cuts:
            u = U.build_universe(perturb_after(PANEL, t, rng), **kw)
            np.testing.assert_array_equal(u[:t + 1], base[:t + 1], err_msg=f"cut {t}")
        for t in range(kw["refresh"], PANEL.T, kw["refresh"] * 5):     # garbage on row t itself
            u = U.build_universe(TestCausality()._perturb_row(PANEL, t, rng), **kw)
            np.testing.assert_array_equal(u[:t + 1], base[:t + 1], err_msg=f"row {t}")
        for t in [400, 1000, 1261]:
            np.testing.assert_array_equal(U.build_universe(truncate(PANEL, t), **kw), base[:t + 1])


class TestHedgeReturns(unittest.TestCase):

    def test_absent_raises(self):
        p = hand_panel(N=3)
        with self.assertRaises(U.UniverseError):
            U.hedge_returns(p)

    def test_nan_only_before_first_bar_and_gaps_zero(self):
        h = U.hedge_returns(PANEL)
        j = PANEL.sids.index(U.HEDGE_SID)
        self.assertTrue(np.isnan(h[:30]).all())
        self.assertTrue(np.isfinite(h[30:]).all())
        self.assertEqual(h[30], 0.0)                      # first bar: return undefined -> 0
        self.assertEqual(h[500], 0.0)                     # no-bar row
        np.testing.assert_array_equal(h[501], PANEL.ret[501, j])  # gap return lands on the next bar
        fin = np.isfinite(PANEL.ret[:, j])
        np.testing.assert_array_equal(h[fin], PANEL.ret[fin, j])

    def test_causal(self):
        base = U.hedge_returns(PANEL)
        rng = np.random.default_rng(3)
        for t in [10, 29, 30, 31, 499, 500, 1500]:
            h = U.hedge_returns(perturb_after(PANEL, t, rng))
            np.testing.assert_array_equal(h[:t + 1], base[:t + 1])
            np.testing.assert_array_equal(U.hedge_returns(truncate(PANEL, t)), base[:t + 1])


class TestMeta(unittest.TestCase):

    def test_meta_on_random_panel(self):
        u = U.build_universe(PANEL, **KW)
        m = U.universe_meta(PANEL, u)
        self.assertEqual(m["n_hedge_member_rows"], 0)
        self.assertEqual(m["n_multiclass_violations"], 0)
        self.assertEqual(m["n_multiclass_companies"], 1)
        self.assertEqual(m["members_max"], KW["n"])
        self.assertTrue(set(m["members_by_year"]) >= {2009, 2015})
        self.assertGreater(m["n_changes"], 0)
        self.assertTrue(0 < m["turnover_mean"] <= 1)
        self.assertTrue(np.isfinite(m["mcap_mean"]))


if __name__ == "__main__":
    unittest.main()
