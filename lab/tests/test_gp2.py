"""G3E engine rules (lab.search.gp2) and F3E features (lab.search.features_crypto2) on synthetic data."""
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from lab.search import features_crypto2 as F
from lab.search import gp2


def _panel(T=400, syms=("AAAUSDT", "BBBUSDT", "CCCUSDT")):
    d = np.datetime64("2022-01-01T00:00") + np.arange(T) * np.timedelta64(240, "m")
    rng = np.random.default_rng(1)
    close = np.exp(np.cumsum(rng.normal(0, 0.02, (T, len(syms))), axis=0)) * 10
    return SimpleNamespace(T=T, N=len(syms), dates=d.astype("datetime64[m]"),
                           sids=[f"CRYPTO:BYBIT:{s}" for s in syms], close=close,
                           turnover=np.abs(rng.normal(1e6, 1e5, (T, len(syms)))))


def _write_ext(root: Path, panel, extra_rows=50):
    rng = np.random.default_rng(2)
    ms = panel.dates.astype("datetime64[ms]").astype(np.int64)
    ms = np.r_[ms, ms[-1] + np.arange(1, extra_rows + 1) * 4 * 3_600_000]     # rows after the panel end
    for kind, col in (("oi_4h", "oi"), ("prem_4h", "prem")):
        (root / kind).mkdir(parents=True, exist_ok=True)
        for s in panel.sids[:2]:                                               # third symbol has no file
            v = np.abs(rng.normal(1000, 50, ms.size)) if col == "oi" else rng.normal(0, 1e-3, ms.size)
            pd.DataFrame({"ts": ms, col: v}).to_parquet(root / kind / f"{s.split(':')[-1]}.parquet", index=False)


class TestFeatures(unittest.TestCase):
    def test_alignment_cut_and_missing(self):
        p = _panel()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_ext(root, p)
            x = F.load_ext(p, np.arange(3), "oi_4h", "oi", root)
            self.assertEqual(x.shape, (p.T, 3))
            self.assertTrue(np.isfinite(x[:, :2]).all())
            self.assertTrue(np.isnan(x[:, 2]).all())
            out = F.compute_all(p, np.arange(3), root)
            self.assertEqual(set(out), set(F.FEATURE_NAMES))

    def test_causal(self):
        p = _panel()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_ext(root, p)
            a = F.compute_all(p, np.arange(3), root)
            k = 300
            q = SimpleNamespace(**{**vars(p), "T": k, "dates": p.dates[:k], "close": p.close[:k],
                                   "turnover": p.turnover[:k]})
            b = F.compute_all(q, np.arange(3), root)
            for n in F.FEATURE_NAMES:
                np.testing.assert_array_equal(np.isnan(a[n][:k]), np.isnan(b[n]), err_msg=n)
                np.testing.assert_allclose(a[n][:k][np.isfinite(b[n])], b[n][np.isfinite(b[n])], err_msg=n)

    def test_stale_limit(self):
        a = np.array([[1.0], [np.nan], [np.nan], [np.nan]])
        np.testing.assert_array_equal(F._ffill_limited(a, 2)[:, 0], [1.0, 1.0, 1.0, np.nan])


class TestEngineRules(unittest.TestCase):
    def test_island_deterministic(self):
        k = "f:c_mom_6_0|rb6|q0.1|ls"
        self.assertEqual(gp2.island(k), gp2.island(k))
        self.assertTrue(0 <= gp2.island(k) < gp2.N_ISLANDS)
        counts = np.bincount([gp2.island(f"f:x{i}|rb6|q0.1|ls") for i in range(4000)], minlength=4)
        self.assertTrue(counts.min() > 850)

    def test_consistency_fit(self):
        rng = np.random.default_rng(0)
        good = rng.normal(0.002, 0.01, (1, 1000))
        half = np.c_[rng.normal(0.004, 0.01, (1, 500)), rng.normal(-0.001, 0.01, (1, 500))]
        f = gp2.consistency_fit(np.vstack([good, half]), np.array([1, 1]))
        self.assertGreater(f[0], f[1])
        from lab.search import mstats as MS
        h = good[:, :500]
        t1 = h.mean() / MS.nw_se(h)[0]
        h2 = good[:, 500:]
        t2 = h2.mean() / MS.nw_se(h2)[0]
        self.assertAlmostEqual(f[0], math.sqrt(2) * min(t1, t2) - 0.03, places=9)

    def test_niche_survive(self):
        rng = np.random.default_rng(3)
        base = rng.normal(size=(3, 300))
        items = [{"key": f"f:a{i}|rb6|q0.1|ls", "fit": 10 - i, "net": base[0] + 0.1 * rng.normal(size=300)}
                 for i in range(3)]
        items.append({"key": "f:b|rb6|q0.1|ls", "fit": 1.0, "net": base[1]})
        kept = gp2.niche_survive(items, 400)
        self.assertEqual([c["key"] for c in kept], ["f:a0|rb6|q0.1|ls", "f:b|rb6|q0.1|ls"])

    def test_registration_does_not_touch_g3(self):
        from lab.search import gp, market
        gp2.register()
        self.assertIsNone(gp.ALPHA["crypto_e2"])
        self.assertEqual(gp.FAMILY_BY_MARKET["crypto_e2"], "G3E")
        self.assertEqual(market.SPECS["crypto_e2"]["train_end"], "2024-04-30")
        self.assertEqual(gp.ALPHA["crypto"], 0.0125)


if __name__ == "__main__":
    unittest.main()


class TestWiring(unittest.TestCase):
    def test_condense_and_evaluator(self):
        from lab.search import condense
        runs = [r[0] for r in condense.RULES["C2"]["crypto"][0]]
        self.assertEqual(runs[-1], "G3E_crypto_e2_20261129")
        self.assertEqual(condense.RULES["C2"]["crypto"][1], 2)
        self.assertEqual(condense.EVALUATOR_BY_LIST["CR_C3"], "lab.candidates4")
        self.assertEqual(condense.UNIVERSE_NAME["crypto_e2"], "crypto_top100")
        from lab import candidates2, candidates4
        self.assertEqual(candidates4.EVALUATOR, "lab.candidates4")
        self.assertEqual(candidates4.SPEC_PREFIX, "track_c4_")
        self.assertIn("features_crypto2", candidates4.evaluator_sources())
        self.assertEqual(candidates2.EVALUATOR, "lab.candidates2")
        c2 = {k: v for k, v in candidates2.CONSTANTS["crypto"].items()}
        c4 = {k: v for k, v in candidates4.CONSTANTS["crypto"].items() if k != "ext_features"}
        self.assertEqual(c2, c4)
        from lab.ops import forward_record, forward_monitor
        self.assertIn(("CR_C3", "lab.candidates4"), forward_record.LISTS)
        self.assertIn(("CR_C3", "lab.candidates4"), forward_monitor.LISTS)


class TestMonitorDate(unittest.TestCase):
    def test_too_early(self):
        from lab.ops import forward_monitor as FM
        self.assertTrue(FM.too_early("2026-12-04"))
        self.assertTrue(FM.too_early("2026-12-24"))
        self.assertFalse(FM.too_early("2026-12-25"))
