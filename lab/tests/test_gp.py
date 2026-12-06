"""Tests for lab.search.gp (G3) and lab.search.market: tree syntax, causality of tree operators, ledger counting
before evaluation, resume without double counting, daily aggregation. Synthetic data, temporary ledger."""
from __future__ import annotations

import json
import os
import random
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import numpy as np

from lab import ledger as L
from lab.costs_us import DEFAULT_COSTS
from lab.search import features as F1
from lab.search import gp as GP
from lab.search import market as MK
from lab.search import mstats as MS
from lab.tests.test_search import synth_panel


def synth_ctx(tmp: Path, n_boot: int = 20) -> MK.MarketCtx:
    p, mkt = synth_panel(start="2010-01-01", end="2017-12-31", N=30)
    import dataclasses
    p = dataclasses.replace(p, eval_start=np.datetime64("2012-01-01", "D"), eval_end=np.datetime64("2017-12-31", "D"))
    uni = np.ones((p.T, p.N), dtype=bool)
    uni[:260] = False
    r0 = int(np.searchsorted(p.dates, p.eval_start))
    cols = np.arange(p.N)
    hedge = np.where(np.arange(p.T) == 0, 0.0, mkt)
    feats = F1.compute_all(F1.ctx_from_panel(p, cols, hedge), names=("mom_21_0", "vol_63", "mom_231_21", "max_21"))
    ctx = MK.MarketCtx(market="us", snapshot_id="synth", panel=p, universe=uni, hedge=hedge, costs=DEFAULT_COSTS,
                       cols=cols, r0=r0, rebalances=(5, 21), beta_window=60, search_dir=tmp / "search")
    orig = MS.stationary_counts
    with mock.patch.object(MS, "stationary_counts", lambda T: orig(T, n=n_boot)):
        return MK._finish(ctx, feats, p.dates[r0:])


class TestTrees(unittest.TestCase):
    def test_roundtrip_and_random_valid(self):
        rng = random.Random(1)
        names = ["a", "b_1", "c_2_3"]
        for _ in range(300):
            t = GP.random_tree(rng, names, GP.MAX_DEPTH)
            self.assertEqual(GP.parse(GP.to_str(t)), t)
            g = {"tree": t, "rb": 5, "q": 0.2, "mode": "ls"}
            self.assertEqual(GP.from_key(GP.key(g)), g)
            m = GP.mutate(rng, g, names, (5, 21))
            self.assertEqual(GP.parse(GP.to_str(m["tree"])), m["tree"])

    def test_tree_ops_causal_over_blocks(self):
        rng = np.random.default_rng(0)
        B, U = 40, 12
        member = rng.random((B, U)) > 0.2
        R = {k: np.where(member, rng.random((B, U)), np.nan) for k in ("a", "b")}
        trees = [GP.parse(s) for s in ("d4(f:a)", "m4(sub(f:a,f:b))", "chi(d1(f:b),m2(f:a))", "ext(mul(f:a,f:b))")]
        for b in (10, 25):
            R2 = {k: v.copy() for k, v in R.items()}
            for v in R2.values():
                v[b + 1:] = rng.random(v[b + 1:].shape)
            for t in trees:
                x, y = GP.eval_tree(t, R, member), GP.eval_tree(t, R2, member)
                np.testing.assert_array_equal(np.isnan(x[:b + 1]), np.isnan(y[:b + 1]))
                np.testing.assert_allclose(x[:b + 1], y[:b + 1], equal_nan=True)


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(self.dir / "data")})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_counts_before_eval_and_resume(self):
        ctx = synth_ctx(self.dir)
        led = L.Ledger(ledger_path=self.dir / "ledger.sqlite", data_grade="survivors_only")
        eng = GP.Engine("us", "g3t", workers=1, pop=12, offspring=8, seed=3, ledger=led, ctx=ctx)
        calls = []
        orig = eng._eval

        def spy(keys, pool):
            with closing(sqlite3.connect(self.dir / "ledger.sqlite")) as con:
                calls.append((len(keys), con.execute("SELECT COALESCE(SUM(n_evals),0) FROM trials").fetchone()[0]))
            return orig(keys, pool)
        eng._eval = spy
        eng.run(max_gens=3)
        # every evaluation batch was already recorded when it was evaluated
        total = 0
        for n, recorded in calls:
            total += n
            self.assertGreaterEqual(recorded, total)
        st = json.loads((eng.run_dir / "state.json").read_text())
        with closing(sqlite3.connect(self.dir / "ledger.sqlite")) as con:
            k = con.execute("SELECT SUM(n_evals) FROM trials WHERE family='G3'").fetchone()[0]
        self.assertEqual(k, st["n_evaluated"])
        self.assertTrue((eng.run_dir / "boot_max.npy").exists())
        self.assertTrue((eng.run_dir / "boot_max_test.npy").exists())
        # survival and diversity only ever see training days
        self.assertTrue(all(c["net"].size == ctx.train_days for c in eng.population))
        self.assertIn("critical_t", st)
        status = json.loads((ctx.search_dir / "status_us.json").read_text())
        self.assertEqual(status["gen"], 3)
        # resume: population re-scored, not recounted; new generations counted once
        eng2 = GP.Engine("us", "g3t", workers=1, pop=12, offspring=8, seed=3, ledger=led, ctx=ctx)
        eng2.run(max_gens=1)
        st2 = json.loads((eng2.run_dir / "state.json").read_text())
        with closing(sqlite3.connect(self.dir / "ledger.sqlite")) as con:
            k2 = con.execute("SELECT SUM(n_evals) FROM trials WHERE family='G3'").fetchone()[0]
        self.assertEqual(k2, st2["n_evaluated"])
        self.assertEqual(st2["gen"], 4)
        self.assertTrue(st2.get("test_backfill_done"))
        seen = (eng2.run_dir / "seen.txt").read_text().split()
        self.assertEqual(len(seen), len(set(seen)))

    def test_simulate_key_matches_run_backtest(self):
        from lab.backtest import run_backtest
        ctx = synth_ctx(self.dir)
        k = "sub(f:mom_21_0,f:vol_63)|rb5|q0.2|lh"
        net, _, _ = GP.simulate_key(ctx, k)
        g = GP.from_key(k)
        bl = ctx.blocks[5]
        Vd = GP.eval_tree(g["tree"], ctx.ranks[5], ctx.member[5])
        sig = np.full((ctx.panel.T, ctx.panel.N), np.nan)
        sig[bl.dec[:, None], ctx.cols[None, :]] = np.where(ctx.member[5], Vd, np.nan)
        ref = run_backtest(ctx.panel, sig, ctx.universe, mode="lh", q=0.2, rebalance=5, hedge_ret=ctx.hedge, trim=False)
        np.testing.assert_allclose(net, (ref.gross - ref.cost)[ctx.r0:], atol=1e-12)


class TestDaily(unittest.TestCase):
    def test_daily_compounding(self):
        ctx = MK.MarketCtx(market="crypto", snapshot_id="x", panel=None, universe=None, hedge=None, costs=None,
                           cols=None, r0=0, rebalances=(6,), beta_window=1)
        ctx.day_index = np.array([0, 0, 1, 1, 1])
        ctx.eval_days = np.array(["2022-01-01", "2022-01-02"], dtype="datetime64[D]")
        r = np.array([[0.1, -0.1, 0.0, 0.02, 0.01]])
        d = MK.daily(ctx, r)
        np.testing.assert_allclose(d[0], [1.1 * 0.9 - 1, 1.02 * 1.01 - 1])


if __name__ == "__main__":
    unittest.main()


class TestDvUniverseAndMemo(unittest.TestCase):
    def test_dv_universe_causal_and_one_class(self):
        p, _ = synth_panel(start="2014-01-01", end="2016-12-31", N=25)
        import dataclasses
        sids = list(p.sids)
        sids[1] = "US:0000000001:A"
        sids[2] = "US:0000000001:B"                       # two classes of one company
        p = dataclasses.replace(p, sids=sids)
        kw = dict(n=10, refresh=21, min_history=100, window=63, min_obs=50, min_dollar_volume=0.0)
        u = MK.dv_universe(p, **kw)
        self.assertTrue(u[300].sum() == 10)
        self.assertFalse(u[:, 1].any() and u[:, 2].any() and (u[:, 1] & u[:, 2]).any())
        t = 400
        q = dataclasses.replace(p, close=p.close.copy(), volume=p.volume.copy())
        q.close[t:] *= 50.0
        q.volume[t:] *= 1000.0
        np.testing.assert_array_equal(u[:t + 1], MK.dv_universe(q, **kw)[:t + 1])

    def test_memo_gives_identical_values(self):
        rng = np.random.default_rng(1)
        member = rng.random((30, 9)) > 0.1
        R = {k: np.where(member, rng.random((30, 9)), np.nan) for k in ("a", "b", "c")}
        t = GP.parse("sub(mul(f:a,d2(f:b)),chi(f:c,m2(mul(f:a,d2(f:b)))))")
        GP._MEMO.clear()
        v1 = GP.eval_tree(t, R, member).copy()
        v2 = GP.eval_tree(t, R, member)
        GP._MEMO.clear()
        v3 = GP._eval_node(t, R, member)
        np.testing.assert_array_equal(np.isnan(v1), np.isnan(v3))
        np.testing.assert_allclose(v1, v2, equal_nan=True)
        np.testing.assert_allclose(v1, v3, equal_nan=True)


class TestFastRank(unittest.TestCase):
    def test_equals_pandas(self):
        import pandas as pd
        rng = np.random.default_rng(7)
        for _ in range(20):
            x = rng.integers(0, 6, (15, 23)).astype(float)       # many ties
            x[rng.random(x.shape) < 0.2] = np.nan
            x[3] = np.nan                                          # an all-NaN row
            ref = pd.DataFrame(x).rank(axis=1, method="average", pct=True).to_numpy()
            np.testing.assert_allclose(GP._rank(x), ref, equal_nan=True, rtol=0, atol=1e-15)
        y = rng.normal(size=(40, 50))
        np.testing.assert_allclose(GP._rank(y), pd.DataFrame(y).rank(axis=1, pct=True).to_numpy(), atol=1e-15)

    def test_member_rank_equals_dense(self):
        import pandas as pd
        rng = np.random.default_rng(8)
        member = rng.random((30, 40)) > 0.4
        x = np.where(member, rng.integers(0, 9, (30, 40)).astype(float), np.nan)
        x[rng.random(x.shape) < 0.1] = np.nan
        ref = pd.DataFrame(x).rank(axis=1, method="average", pct=True).to_numpy()
        np.testing.assert_allclose(GP._rank(x, member), ref, equal_nan=True, atol=1e-15)


class TestCombo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(self.dir / "data")})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def _ctx_from(self, p, mkt):
        import dataclasses
        p = dataclasses.replace(p, eval_start=np.datetime64("2012-01-01", "D"), eval_end=np.datetime64("2017-12-31", "D"))
        uni = np.ones((p.T, p.N), dtype=bool)
        uni[:260] = False
        r0 = int(np.searchsorted(p.dates, p.eval_start))
        hedge = np.where(np.arange(p.T) == 0, 0.0, mkt)
        cols = np.arange(p.N)
        feats = F1.compute_all(F1.ctx_from_panel(p, cols, hedge), names=("mom_21_0", "vol_63", "max_21"))
        ctx = MK.MarketCtx(market="us", snapshot_id="synth", panel=p, universe=uni, hedge=hedge, costs=DEFAULT_COSTS,
                           cols=cols, r0=r0, rebalances=(5, 21), beta_window=60, search_dir=self.dir / "search")
        orig = MS.stationary_counts
        with mock.patch.object(MS, "stationary_counts", lambda T: orig(T, n=20)):
            return MK._finish(ctx, feats, p.dates[r0:])

    def test_no_lookahead_in_predictions(self):
        import dataclasses
        from lab.search import combo as CB
        p, mkt = synth_panel(start="2010-01-01", end="2017-12-31", N=30)
        base = self._ctx_from(p, mkt)
        CB._DESIGN.clear()
        P0 = CB.predictions(base, 21, 0.1, "exp")
        bl = base.blocks[21]
        c = int(np.flatnonzero(np.isfinite(P0).any(axis=1))[5])          # a block with a prediction
        t = int(bl.dec[c])
        rng = np.random.default_rng(3)
        ret = p.ret.copy()
        noise = rng.normal(0, 0.2, ret[t + 1:].shape)                     # every return after the decision row
        ret[t + 1:] = np.where(np.isfinite(p.close[t + 1:]), noise, ret[t + 1:])
        close = p.close.copy()
        q = dataclasses.replace(p, ret=ret, close=close)
        pert = self._ctx_from(q, mkt)
        CB._DESIGN.clear()
        P1 = CB.predictions(pert, 21, 0.1, "exp")
        np.testing.assert_allclose(P0[:c + 1], P1[:c + 1], equal_nan=True, atol=1e-12)
        self.assertFalse(np.allclose(np.nan_to_num(P0[c + 3:]), np.nan_to_num(P1[c + 3:])))

    def test_run_counts_grid_before_eval(self):
        from lab.search import combo as CB
        p, mkt = synth_panel(start="2010-01-01", end="2017-12-31", N=30)
        ctx = self._ctx_from(p, mkt)
        led = L.Ledger(ledger_path=self.dir / "ledger.sqlite", data_grade="survivors_only")
        orig = MS.stationary_counts
        with mock.patch.object(MS, "stationary_counts", lambda T: orig(T, n=20)):
                rd = CB.run("us", workers=1, ctx=ctx, ledger=led, run_id="g4t")
        import pandas as pd
        res = pd.read_feather(rd / "results.feather")
        self.assertEqual(len(res), 2 * 5 * 2 * 3 * 2)
        with closing(sqlite3.connect(self.dir / "ledger.sqlite")) as con:
            n = con.execute("SELECT SUM(n_evals) FROM trials WHERE family='G4'").fetchone()[0]
        self.assertEqual(n, len(res))
        with self.assertRaises(RuntimeError):
            CB.run("us", workers=1, ctx=ctx, ledger=led, run_id="g4t")      # a fixed grid runs once
