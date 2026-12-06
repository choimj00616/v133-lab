"""Crypto-1d ingredients, extension alignment and procedure on synthetic data."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from lab.c1d import data as D
from lab.c1d import features as FE
from lab.c1d import model as M
from lab.c1d import tune as TU


def _arr(T=420, N=10, seed=0):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.04, (T, N))
    ret[rng.random((T, N)) < 0.01] = np.nan
    close = 10 * np.exp(np.cumsum(np.where(np.isfinite(ret), ret, 0), axis=0))
    sp = np.abs(rng.normal(0.03, 0.01, (T, N)))
    return {"ret": ret, "close": close, "high": close * (1 + sp), "low": close * (1 - sp),
            "turnover": np.abs(rng.normal(1e7, 2e6, (T, N))), "funding": rng.normal(1e-4, 3e-4, (T, N)),
            "age_days": np.arange(T)[:, None] + np.zeros((1, N)), "oi": np.abs(rng.normal(1e5, 1e4, (T, N))),
            "prem": rng.normal(0, 1e-3, (T, N)), "btc_col": 0}


class TestIngredients(unittest.TestCase):
    def test_all_present_and_causal(self):
        a = _arr()
        f = FE.compute(a)
        self.assertEqual(set(f), set(FE.NAMES))
        self.assertEqual(sum(len(v) for v in FE.GROUPS.values()), len(FE.NAMES))
        cut = 350
        b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        rng = np.random.default_rng(9)
        for k, v in b.items():
            if isinstance(v, np.ndarray):
                v[cut + 1:] = v[cut + 1:] * rng.uniform(0.5, 2.0) + rng.normal(0, 0.01, v[cut + 1:].shape)
        g = FE.compute(b)
        for n in FE.NAMES:
            np.testing.assert_array_equal(np.isnan(f[n][: cut + 1]), np.isnan(g[n][: cut + 1]), err_msg=n)
            m = np.isfinite(f[n][: cut + 1])
            np.testing.assert_allclose(f[n][: cut + 1][m], g[n][: cut + 1][m], rtol=1e-8, atol=1e-10, err_msg=n)
            self.assertGreater(np.isfinite(f[n]).mean(), 0.5, n)

    def test_corr_definition(self):
        a = _arr(T=200, N=3, seed=3)
        a["ret"] = np.where(np.isfinite(a["ret"]), a["ret"], 0.0)
        f = FE.compute(a)
        x, y = a["ret"][140:200, 0], a["ret"][140:200, 2]
        self.assertAlmostEqual(f["corr_btc_60"][199, 2], np.corrcoef(x, y)[0, 1], places=6)
        self.assertAlmostEqual(f["corr_btc_60"][199, 0], 1.0, places=6)


class TestExt(unittest.TestCase):
    def test_last_bucket_of_day_and_cut(self):
        d = np.datetime64("2024-01-01T00:00") + np.arange(5) * np.timedelta64(1440, "m")
        p = SimpleNamespace(T=5, N=2, dates=d.astype("datetime64[m]"), sids=["CRYPTO:BYBIT:AAAUSDT", "CRYPTO:BYBIT:BBBUSDT"])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "oi_4h").mkdir()
            ts0 = int(np.datetime64("2024-01-01T00:00").astype("datetime64[ms]").astype(np.int64))
            ts = ts0 + np.arange(6 * 7) * 4 * 3_600_000                  # 7 days of 4h buckets (2 beyond the panel)
            pd.DataFrame({"ts": ts, "oi": np.arange(ts.size, dtype=float)}).to_parquet(root / "oi_4h" / "AAAUSDT.parquet")
            x = D.daily_ext(p, "oi_4h", "oi", root)
            np.testing.assert_allclose(x[:, 0], [5, 11, 17, 23, 29])      # the 20:00 bucket of each day
            self.assertTrue(np.isnan(x[:, 1]).all())
            q = SimpleNamespace(T=3, N=2, dates=p.dates[:3], sids=p.sids)
            np.testing.assert_allclose(D.daily_ext(q, "oi_4h", "oi", root)[:, 0], [5, 11, 17])


class TestProcedure(unittest.TestCase):
    def test_fit_run_and_cost_floor(self):
        a = _arr(T=500, N=30, seed=5)
        a["ret"][8:] += 0.5 * a["funding"][:-8] * 50              # funding 8 days ago moves returns (learnable)
        mem = np.isfinite(a["ret"]) & (np.arange(500)[:, None] >= 30)
        from lab.macro import learn as LN
        X = LN.rank_features(FE.compute(a), list(FE.NAMES), mem)
        p = {"ingredients": list(FE.NAMES), "lam": 1.0, "horizon": 7, "frac": 0.2, "rebalance": 7, "lag": 1,
             "cost_bps": 10.0, "target_annual_vol": 0.2, "max_gross": 3.0}
        beta = M.fit(a, X, mem, p, 300)
        r = M.run(a, X, mem, p, beta)
        self.assertEqual(r.net.shape, (500,))
        self.assertTrue(np.abs(r.weights).sum(axis=1).max() <= 3.0 + 1e-9)
        a2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        a2["ret"][302:] = 0.0
        np.testing.assert_allclose(M.fit(a2, X, mem, p, 300), beta)        # rows after the cut do not matter
        with self.assertRaises(ValueError):
            M.run(a, X, mem, {**p, "cost_bps": 5.0}, beta)

    def test_grid_and_choice(self):
        c = TU.configs()
        self.assertEqual(len(c), 243)
        self.assertTrue(all(x["cost_bps"] == 10.0 and x["rebalance"] == x["horizon"] for x in c))
        res = [{"joined": {"t": 3.0}, "n_folds_pos_x2": 2}, {"joined": {"t": 2.0}, "n_folds_pos_x2": 3},
               {"joined": {"t": 2.5}, "n_folds_pos_x2": 4}]
        self.assertEqual(TU.choose(res)["joined"]["t"], 2.5)
        self.assertIsNone(TU.choose(res[:1]))


if __name__ == "__main__":
    unittest.main()


class TestConstruction(unittest.TestCase):
    def _setup(self):
        a = _arr(T=300, N=20, seed=11)
        a["ret"] = np.where(np.isfinite(a["ret"]), a["ret"], 0.0)
        a["ret"][:, 5:] *= np.linspace(0.5, 3.0, 15)[None, :]            # different volatilities
        mem = np.ones((300, 20), bool)
        mem[:70] = False
        sc = np.random.default_rng(1).normal(size=(300, 20))
        return a, mem, sc

    def test_inv_vol_and_beta_hedge(self):
        a, mem, sc = self._setup()
        p = {"frac": 0.2, "weighting": "inv_vol", "beta_hedge": False}
        w = M.sleeve(sc, mem, a, p)
        t = 250
        self.assertAlmostEqual(w[t][w[t] > 0].sum(), 1.0)
        self.assertAlmostEqual(w[t][w[t] < 0].sum(), -1.0)
        beta, vol = M.trailing_beta_vol(a)
        longs = np.flatnonzero(w[t] > 0)
        i, j = longs[0], longs[1]
        self.assertAlmostEqual(w[t, i] / w[t, j], vol[t, j] / vol[t, i], places=9)
        wh = M.sleeve(sc, mem, a, {**p, "beta_hedge": True})
        b = np.where(np.isfinite(beta[t]), beta[t], 1.0)
        self.assertAlmostEqual(float(np.sum(wh[t] * b)), 0.0, places=9)   # BTC column has beta 1 to itself
        eq = M.sleeve(sc, mem, a, {"frac": 0.2})
        self.assertEqual(sorted(set(np.round(np.abs(eq[t][eq[t] != 0]), 9))), [0.25])

    def test_construction_is_causal(self):
        a, mem, sc = self._setup()
        p = {"frac": 0.2, "weighting": "inv_vol", "beta_hedge": True}
        w1 = M.sleeve(sc, mem, a, p)
        b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        b["ret"][201:] = 0.3
        w2 = M.sleeve(sc, mem, b, p)
        np.testing.assert_allclose(w1[:201], w2[:201], atol=1e-12)

    def test_targets(self):
        a, mem, _ = self._setup()
        for kind in ("raw", "resid", "volscaled"):
            y, known = M.target(a, mem, {"lag": 1, "horizon": 7, "target": kind})
            self.assertEqual(known[100], 108)
            self.assertTrue(np.isnan(y[295]).all())
            b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
            b["ret"][109:] = 0.2
            y2, _ = M.target(b, mem, {"lag": 1, "horizon": 7, "target": kind})
            np.testing.assert_array_equal(y[:101], y2[:101])
        y, _ = M.target(a, mem, {"lag": 1, "horizon": 7, "target": "resid"})
        self.assertAlmostEqual(float(y[100, 0]), float(np.nanmedian(y[100])), places=1)   # BTC's own residual is 0
        self.assertEqual(len(TU.configs2()), 96)
