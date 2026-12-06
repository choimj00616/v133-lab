"""Tests for lab.search (track B): evaluator parity with run_backtest, feature causality, the selection-file guard,
the bootstrap correction and an end-to-end run on a temporary ledger. No network, no real lab_data."""
from __future__ import annotations

import dataclasses
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import numpy as np

from lab import ledger as L
from lab.backtest import run_backtest
from lab.panel import Panel, save_panel
from lab.search import fasteval as FE
from lab.search import features as F
from lab.search import grammar as GR
from lab.search import mstats as MS


def synth_panel(start="2010-01-01", end="2017-12-31", N=40, seed=3, nan_frac=0.01):
    rng = np.random.default_rng(seed)
    dates = np.arange(np.datetime64(start, "D"), np.datetime64(end, "D") + np.timedelta64(1, "D"))
    dates = dates[np.is_busday(dates)]
    T = dates.size
    mkt = rng.normal(0.0003, 0.01, T)
    beta = rng.uniform(0.5, 1.5, N)
    ret = beta * mkt[:, None] + rng.normal(0.0, 0.015, (T, N))
    ret[0] = np.nan
    ret[rng.random((T, N)) < nan_frac] = np.nan
    close = 20 * np.exp(np.cumsum(np.nan_to_num(ret), axis=0))
    close[np.isnan(ret) & (np.arange(T)[:, None] > 0)] = np.nan
    opn = close * np.exp(rng.normal(0, 0.003, (T, N)))
    high = np.fmax(close, opn) * (1 + np.abs(rng.normal(0, 0.005, (T, N))))
    low = np.fmin(close, opn) * (1 - np.abs(rng.normal(0, 0.005, (T, N))))
    vol = np.where(np.isfinite(close), rng.lognormal(12, 0.5, (T, N)), np.nan)
    mcap = np.vstack([np.full((1, N), np.nan), (close * rng.lognormal(18, 1, N))[:-1]])
    p = Panel(dates=dates, sids=[f"S{i:03d}" for i in range(N)], close=close, open=opn, high=high, low=low,
              volume=vol, ret=ret, mcap=mcap, tradable=np.ones((T, N), dtype=bool), snapshot_id="synth")
    return p, mkt


class TestParity(unittest.TestCase):
    """fasteval.simulate == run_backtest when every name is tradable (the evaluator's only simplification)."""

    def test_parity_ls_lh(self):
        p, mkt = synth_panel(start="2015-01-01", end="2017-06-30")
        rng = np.random.default_rng(5)
        uni = rng.random((p.T, p.N)) > 0.15
        r0 = 300
        cols = np.arange(p.N)
        sig = rng.normal(size=(p.T, p.N))
        sig[rng.random(sig.shape) < 0.05] = np.nan
        for rb in (5, 21):
            bl = FE.build_blocks(p, uni, mkt, cols, rb, r0)
            out = FE.simulate(bl, FE.gather(bl, sig), (0.1, 0.25), ("ls", "lh"))
            for iq, q in enumerate((0.1, 0.25)):
                for im, mode in enumerate(("ls", "lh")):
                    ref = run_backtest(p, sig, uni, mode=mode, q=q, rebalance=rb,
                                       hedge_ret=mkt if mode == "lh" else None, trim=False)
                    ci = iq * 2 + im
                    off = r0 - bl.row0
                    np.testing.assert_allclose(out.gross[ci][off:], ref.gross[r0:], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(out.cost[ci][off:], ref.cost[r0:], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(out.turnover[ci][off:], ref.turnover[r0:], atol=1e-12, rtol=0)

    def test_flat_when_no_dispersion(self):
        p, mkt = synth_panel(start="2015-01-01", end="2016-06-30")
        uni = np.ones((p.T, p.N), dtype=bool)
        bl = FE.build_blocks(p, uni, mkt, np.arange(p.N), 5, 200)
        out = FE.simulate(bl, np.ones_like(FE.gather(bl, p.ret)), (0.2,), ("ls",))
        self.assertEqual(float(np.abs(out.gross).sum()), 0.0)
        self.assertEqual(float(np.abs(out.cost).sum()), 0.0)


class TestFeatureCausality(unittest.TestCase):
    def test_rows_after_t_do_not_matter(self):
        p, mkt = synth_panel(start="2014-01-01", end="2015-12-31", N=12)
        cols = np.arange(p.N)
        base = F.compute_all(F.ctx_from_panel(p, cols, mkt))
        rng = np.random.default_rng(9)
        for t in (300, 420):
            q = dataclasses.replace(p, **{f: getattr(p, f).copy() for f in ("ret", "close", "open", "high", "low",
                                                                              "volume", "mcap")})
            for f in ("ret", "close", "open", "high", "low", "volume", "mcap"):
                a = getattr(q, f)
                a[t + 1:] = rng.lognormal(0, 2, a[t + 1:].shape) * np.sign(rng.normal(size=a[t + 1:].shape))
            m2 = mkt.copy()
            m2[t + 1:] = rng.normal(0, 0.5, m2[t + 1:].shape)
            pert = F.compute_all(F.ctx_from_panel(q, cols, m2))
            for n in F.FEATURE_NAMES:
                np.testing.assert_array_equal(np.isnan(base[n][:t + 1]), np.isnan(pert[n][:t + 1]), err_msg=n)
                np.testing.assert_allclose(base[n][:t + 1], pert[n][:t + 1], rtol=1e-9, atol=1e-12, err_msg=n)

    def test_feature_count_and_names_unique(self):
        self.assertEqual(len(set(F.FEATURE_NAMES)), len(F.FEATURE_NAMES))
        self.assertEqual(len(F.FEATURE_NAMES), 71)


class TestGrammar(unittest.TestCase):
    def test_counts(self):
        n = len(F.FEATURE_NAMES)
        sigs = list(GR.signals())
        pairs = n * (n - 1) // 2
        self.assertEqual(len(sigs), 2 * n + 12 * pairs + 2 * pairs + 4 * n * (n - 1))
        self.assertEqual(len(set(sigs)), len(sigs))
        self.assertEqual(len(GR.configs()), 12)

    def test_values(self):
        raw = {"a": np.array([[1.0, 2.0, 3.0, np.nan]]), "b": np.array([[4.0, 3.0, 2.0, 1.0]])}
        rank = {k: GR.pct_rank(v) for k, v in raw.items()}
        np.testing.assert_allclose(GR.signal_values("S|a|-", raw, rank)[0, :3], [-1, -2, -3])
        p = GR.signal_values("P|a|+|b|+|1/2", raw, rank)[0]
        self.assertTrue(np.isnan(p[3]))
        c = GR.signal_values("C|a|+|b|hi", raw, rank)[0]
        self.assertTrue(np.isfinite(c[0]) and np.isfinite(c[1]) and np.isnan(c[2]) and np.isnan(c[3]))


class TestBootstrap(unittest.TestCase):
    def test_counts_sum(self):
        W = MS.stationary_counts(200, n=50, block=10, seed=1)
        np.testing.assert_array_equal(W.sum(axis=1), np.full(50, 200.0))

    def test_null_fwer_and_monotone(self):
        rng = np.random.default_rng(0)
        T = 600
        W = MS.stationary_counts(T, n=400, block=10, seed=2)
        x = rng.normal(0, 0.01, (300, T))
        se = MS.nw_se(x)
        cv_all = MS.critical_value(MS.boot_max(x, se, W))
        cv_few = MS.critical_value(MS.boot_max(x[:5], se[:5], W))
        self.assertGreater(cv_all, cv_few)
        self.assertGreater(cv_all, 2.5)
        self.assertLess(cv_all, 4.5)
        # perfectly correlated candidates add nothing
        dup = np.repeat(x[:1], 50, axis=0)
        cv_dup = MS.critical_value(MS.boot_max(dup, MS.nw_se(dup), W))
        cv_one = MS.critical_value(MS.boot_max(x[:1], se[:1], W))
        self.assertAlmostEqual(cv_dup, cv_one, places=9)

    def test_nw_matches_lab_stats(self):
        from lab.stats import t_stat
        rng = np.random.default_rng(1)
        x = rng.normal(0.001, 0.01, (3, 500))
        t = x.mean(axis=1) / MS.nw_se(x)
        for i in range(3):
            self.assertAlmostEqual(t[i], t_stat(x[i], 5), places=10)


class TestSelectionGuardAndRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(self.dir / "data"),
                                                "LAB_BACKUP_DIR": str(self.dir / "bk")})
        self.env.start()
        (self.dir / "data").mkdir()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def _write_sel(self, end="2017-12-31", name="sel_us_test.npz"):
        from lab.search.prepare import search_dir
        p, mkt = synth_panel(end=end)
        p = dataclasses.replace(p, eval_start=np.datetime64("2012-01-01", "D"),
                                eval_end=np.datetime64("2017-12-31", "D"))
        d = search_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / name
        tmpp = d / "tmp_panel.npz"
        save_panel(p, tmpp)
        with np.load(tmpp) as z:
            arrays = {k: z[k] for k in z.files}
        tmpp.unlink()
        uni = np.ones((p.T, p.N), dtype=bool)
        uni[:260] = False
        rng = np.random.default_rng(11)
        from lab.search import fund as FD
        row0 = 2000
        fund = {f"fund__{k}": rng.lognormal(20, 1, (p.T - row0, p.N)).astype(np.float32) for k in FD.array_keys()}
        fin = np.zeros(p.N, dtype=bool)
        fin[:3] = True
        np.savez(path, universe=uni, hedge=np.where(np.arange(p.T) == 0, 0.0, mkt), fund_cols=np.arange(p.N),
                 fund_row0=np.array(row0), financial=fin, **fund, **arrays)
        path.with_suffix(".json").write_text(json.dumps({"snapshot_id": "synth"}))
        return path

    def _check_confirm(self, path):
        """Exact run_backtest re-check equals the fast t when every name is tradable; report is written."""
        from lab import labcfg
        from lab.search import confirm as CF
        L.Ledger(ledger_path=labcfg.ledger_path(), data_grade="survivors_only").record_trials(
            "us", "B", "G1", "x" * 64, 5)
        orig = MS.stationary_counts
        with mock.patch.object(CF, "all_runs_critical", lambda st: (-99.0, ["t1"])), \
                mock.patch.object(CF, "MAX_EXACT", 4), mock.patch.object(CF, "MIN_POS_YEARS", 0.0), \
                mock.patch.object(MS, "stationary_counts", lambda T: orig(T, n=10)):
            md = CF.confirm("t1")
        rep = json.loads(md.with_suffix(".json").read_text())
        self.assertEqual(rep["K_B_ledger"], 5)
        self.assertEqual(rep["n_exact_checked"], min(4, rep["n_screened_fast"]))
        for r in rep["exact"]:
            self.assertAlmostEqual(r["t_fast"], r["t_exact"], places=8)
        self.assertIn("예비", md.read_text(encoding="utf-8"))

    def test_end_to_end_g2(self):
        import pandas as pd
        from lab.search import run as R
        path = self._write_sel()
        led = L.Ledger(ledger_path=self.dir / "ledger.sqlite", data_grade="survivors_only")
        orig = MS.stationary_counts
        with mock.patch.object(MS, "stationary_counts", lambda T: orig(T, n=30)):
            rd = R.run("g2", workers=1, chunk=10, limit_signals=10, ledger=led, sel_path=path, grammar="G2")
        res = pd.read_feather(rd / "results.feather")
        self.assertEqual(len(res), 120)
        self.assertTrue(res["signal"].str.startswith("S|bm|").any())
        st = json.loads((rd / "state.json").read_text())
        self.assertEqual(st["grammar"], "G2")
        with closing(sqlite3.connect(self.dir / "ledger.sqlite")) as con:
            fam = con.execute("SELECT DISTINCT family FROM trials").fetchall()
        self.assertEqual(fam, [("G2",)])

    def test_refuses_rows_after_selection_end(self):
        from lab.search.prepare import SelectionFileError, load_selection
        path = self._write_sel(end="2018-03-30")
        with self.assertRaises(SelectionFileError):
            load_selection(path)

    def test_end_to_end_counts_trials(self):
        import pandas as pd
        from lab.search import run as R
        path = self._write_sel()
        led = L.Ledger(ledger_path=self.dir / "ledger.sqlite", data_grade="survivors_only")
        with mock.patch.object(MS, "BOOT_N", 60):
            orig = MS.stationary_counts
            with mock.patch.object(MS, "stationary_counts", lambda T: orig(T, n=60)):
                rd = R.run("t1", workers=1, chunk=7, limit_signals=20, ledger=led, sel_path=path)
                rd2 = R.run("t1", workers=1, chunk=7, limit_signals=20, ledger=led, sel_path=path)  # resume
        self.assertEqual(rd, rd2)
        self._check_confirm(path)
        res = pd.read_feather(rd / "results.feather")
        self.assertEqual(list((self.dir / "data").rglob("*.parquet")), [])   # store manifest must not see search output
        self.assertEqual(len(res), 20 * 12)
        self.assertTrue(np.isfinite(res["t"]).all())
        with closing(sqlite3.connect(self.dir / "ledger.sqlite")) as con:
            n, s = con.execute("SELECT COUNT(*), SUM(n_evals) FROM trials WHERE track='B'").fetchone()
        self.assertEqual((n, s), (3, 240))        # 3 batches recorded once, not again on resume
        self.assertEqual(np.load(rd / "boot_max.npy").shape, (60,))


if __name__ == "__main__":
    unittest.main()


def _fund_frame(rows):
    import pandas as pd
    df = pd.DataFrame(rows, columns=["asof", "period_end", "fiscal_period", "concept", "value", "accn"])
    df["unit"] = "USD"
    for c in ("asof", "period_end"):
        df[c] = pd.to_datetime(df[c]).dt.date
    return df


class TestFundPIT(unittest.TestCase):
    def setUp(self):
        d = np.arange(np.datetime64("2014-01-01", "D"), np.datetime64("2016-12-31", "D"))
        self.dates = d[np.is_busday(d)]
        self.rows = np.arange(self.dates.size)

    def _at(self, arr, day):
        return arr[int(np.searchsorted(self.dates, np.datetime64(day, "D")))]

    def test_annual_prior_restatement_staleness_cutoff(self):
        from lab.search import fund as FD
        df = _fund_frame([
            ("2014-03-03", "2013-12-31", "FY", "net_income", 10.0, "a1"),
            ("2014-03-03", "2012-12-31", "FY", "net_income", 8.0, "a1"),
            ("2015-03-02", "2014-12-31", "FY", "net_income", 12.0, "a2"),
            ("2015-03-02", "2013-12-31", "FY", "net_income", 9.5, "a2"),   # restated comparative
        ])
        a = FD.sid_arrays(df, self.dates, self.rows)
        a0, a1 = a["net_income__a0"], a["net_income__a1"]
        self.assertTrue(np.isnan(self._at(a0, "2014-03-03")))           # filed that day: usable from the next row
        self.assertEqual(self._at(a0, "2014-03-04"), 10.0)
        self.assertEqual(self._at(a1, "2014-03-04"), 8.0)
        self.assertEqual(self._at(a0, "2015-03-03"), 12.0)
        self.assertEqual(self._at(a1, "2015-03-03"), 9.5)               # restatement known from its asof on
        self.assertEqual(self._at(a0, "2016-03-31"), 12.0)              # 457 days after 2014-12-31 is 2016-04-02
        self.assertTrue(np.isnan(self._at(a0, "2016-04-05")))           # stale: never filled from older years

    def test_prefix_invariance(self):
        from lab.search import fund as FD
        rng = np.random.default_rng(4)
        rows = []
        for k in range(40):
            asof = np.datetime64("2014-01-15", "D") + np.timedelta64(int(rng.integers(0, 1000)), "D")
            pe = asof - np.timedelta64(int(rng.integers(30, 400)), "D")
            for c in ("total_assets", "net_income", "debt_total", "revenue", "cost_of_revenue"):
                rows.append((str(asof), str(pe), str(rng.choice(["FY", "Q1", "Q2"])), c, float(rng.normal(100, 10)),
                             f"x{k}"))
        df = _fund_frame(rows)
        full = FD.sid_arrays(df, self.dates, self.rows)
        cut = np.datetime64("2015-06-30", "D")
        part = FD.sid_arrays(df[df["asof"].astype("datetime64[s]").to_numpy().astype("datetime64[D]") <= cut],
                             self.dates, self.rows)
        upto = self.rows[self.dates <= cut + np.timedelta64(1, "D")]
        upto = upto[self.dates[np.maximum(upto - 1, 0)] <= cut]
        for k in full:
            np.testing.assert_array_equal(full[k][upto], part[k][upto], err_msg=k)

    def test_debt_and_gross_profit_derivation(self):
        from lab.search import fund as FD
        df = _fund_frame([
            ("2014-03-03", "2013-12-31", "FY", "debt_long_term_noncurrent", 50.0, "a"),
            ("2014-03-03", "2013-12-31", "FY", "short_term_borrowings", 5.0, "a"),
            ("2014-03-03", "2013-12-31", "FY", "revenue", 100.0, "a"),
            ("2014-03-03", "2013-12-31", "FY", "cost_of_revenue", 60.0, "a"),
        ])
        a = FD.sid_arrays(df, self.dates, self.rows)
        self.assertEqual(self._at(a["debt__a0"], "2014-06-02"), 55.0)
        self.assertEqual(self._at(a["debt__q"], "2014-06-02"), 55.0)
        self.assertEqual(self._at(a["gross_profit__a0"], "2014-06-02"), 40.0)
        self.assertTrue(np.isnan(self._at(a["debt__q"], "2014-08-01")))  # quarterly balance stale after 200 days


class TestG2(unittest.TestCase):
    def test_counts_and_disjoint_from_g1(self):
        from lab.search import features_fund as F2
        from lab.search import grammar_g2 as G2
        nf, npx = len(F2.FEATURE_NAMES), len(F.FEATURE_NAMES)
        self.assertEqual(nf, 37)
        self.assertFalse(set(F2.FEATURE_NAMES) & set(F.FEATURE_NAMES))
        sigs = list(G2.signals())
        pairs = nf * (nf - 1) // 2 + nf * npx
        self.assertEqual(len(sigs), 2 * nf + 14 * pairs + 4 * (nf * (nf - 1) + 2 * nf * npx))
        self.assertEqual(len(set(sigs)), len(sigs))
        self.assertFalse(set(sigs) & set(GR.signals()))

    def test_financials_nan_and_ratio_guard(self):
        from lab.search import fund as FD
        from lab.search import features_fund as F2
        T, N = 5, 4
        fund = {k: np.full((T, N), 2.0) for k in FD.array_keys()}
        fund["book_equity__a1"][:, 1] = -1.0
        mcap = np.full((T, N), 10.0)
        fin = np.array([True, False, False, False])
        out = F2.compute_all(fund, np.arange(N), fin, mcap, np.arange(N))
        self.assertTrue(np.isnan(out["bm"][:, 0]).all())
        np.testing.assert_allclose(out["bm"][:, 2], 0.2)
        self.assertTrue(np.isnan(out["roe"][:, 1]).all())               # negative prior equity -> excluded


class TestParityDelisting(unittest.TestCase):
    """fasteval == run_backtest with delisting rows (cash-out), names never delisting on their own execution day."""

    def test_parity_with_delistings(self):
        p, mkt = synth_panel(start="2015-01-01", end="2017-06-30", N=40, seed=11, nan_frac=0.0)
        rng = np.random.default_rng(8)
        T, N = p.T, p.N
        ret, close = p.ret.copy(), p.close.copy()
        uni = rng.random((T, N)) > 0.1
        dl_rows = {}
        for j in range(0, N, 4):                                      # 10 names delist at random rows
            d = int(rng.integers(320, T - 30))
            while (d - 1) % 5 == 0 or (d - 1) % 21 == 0:              # off both execution grids
                d += 1
            ret[d, j] = -0.30
            close[d:, j] = np.nan
            ret[d + 1:, j] = np.nan
            uni[d - 1:, j] = False                                    # membership uses rows <= t-1
            dl_rows[j] = d
        trad = np.isfinite(close)
        q_ = dataclasses.replace(p, ret=ret, close=close, tradable=trad)
        r0 = 300
        cols = np.arange(N)
        sig = rng.normal(size=(T, N))
        for i, j in enumerate(dl_rows):                               # held when they delist: longs and shorts
            sig[:, j] = 10.0 if i % 2 == 0 else -10.0
        for rb in (5, 21):
            # no delisting on an execution day (the documented simplification): shift such rows by one
            for j, d in dl_rows.items():
                self.assertNotEqual((d - 1) % rb, 0, "test design: move this delisting off an execution row")
            bl = FE.build_blocks(q_, uni, mkt, cols, rb, r0)
            self.assertTrue((bl.Ld <= rb).any())
            out = FE.simulate(bl, FE.gather(bl, sig), (0.1, 0.25), ("ls", "lh"))
            for iq, qq in enumerate((0.1, 0.25)):
                for im, mode in enumerate(("ls", "lh")):
                    ref = run_backtest(q_, sig, uni, mode=mode, q=qq, rebalance=rb,
                                       hedge_ret=mkt if mode == "lh" else None, trim=False)
                    self.assertGreater(ref.meta["n_delist_cashouts"], 0)
                    ci = iq * 2 + im
                    off = r0 - bl.row0
                    np.testing.assert_allclose(out.gross[ci][off:], ref.gross[r0:], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(out.cost[ci][off:], ref.cost[r0:], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(out.turnover[ci][off:], ref.turnover[r0:], atol=1e-12, rtol=0)
