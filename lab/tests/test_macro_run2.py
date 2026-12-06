"""Runner of the many-ingredient learner end to end on a synthetic panel with a temporary ledger."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lab import ledger as L
from lab.macro import panel as P
from lab.macro import panel2 as P2
from lab.macro import run as R
from lab.macro import run2 as R2
from lab.tests.test_macro_run import WINDOWS


def synth_panel() -> P.MacroPanel:
    d = np.arange(np.datetime64("1996-01-01"), np.datetime64("2010-01-01"))
    d = d[(d.astype("datetime64[D]").view("int64") - 4) % 7 < 5]
    rng = np.random.default_rng(0)
    T, N = d.size, 12
    carry = np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0) + rng.normal(0, 2, N)
    ret = rng.normal(0, 0.006, (T, N)) + carry / 100 / 360 * 4
    ret[0] = np.nan
    aux = {"carry": carry, "reer": np.exp(np.cumsum(rng.normal(0, 0.003, (T, N)), axis=0)) * 100,
           "g_vix": 15 + np.cumsum(rng.normal(0, 0.2, T))}
    return P.MacroPanel("fx", d.astype("datetime64[D]"), tuple(f"C{i}" for i in range(N)), ret, aux, snapshot_id="syn")


class TestRunner2(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        (root / "windows.json").write_text(json.dumps(WINDOWS))
        doc = json.loads((R.REPO_ROOT / "lab" / "MACRO_FX_V2.json").read_text())
        doc["spec"] = "MACRO_T_V2"
        doc["universe"]["assets"] = [f"C{i}" for i in range(12)]
        doc["cost_bps_one_way"]["high_cost_assets"] = ["C10", "C11"]
        doc["stages"]["prelim"].update(train_cut="2003-12-31", stat_days=["2004-01-01", "2006-12-31"])
        doc["stages"]["confirm"]["train_cut"] = "2006-12-31"
        (root / "MACRO_T_V2.json").write_text(json.dumps(doc))
        self.doc = doc
        self.led = L.Ledger(ledger_path=root / "led.sqlite", windows_path=root / "windows.json", data_grade="pit",
                            slicer=P.slice_panel)
        self.saved = (R.ledger_for, R.spec_path, R.DATA, R.git_commit, R.data_grade, R2.build_panel)
        R.ledger_for = lambda m: self.led
        R.spec_path = lambda s: root / f"{s}.json"
        R.DATA = root / "data"
        R.git_commit = lambda: ("deadbeef", False)
        R.data_grade = lambda m: "pit"
        R2.build_panel = lambda doc: synth_panel()

    def tearDown(self):
        R.ledger_for, R.spec_path, R.DATA, R.git_commit, R.data_grade, R2.build_panel = self.saved
        self.td.cleanup()

    def test_full_sequence(self):
        self.assertEqual(R2.main(["run", "--spec", "MACRO_T_V2", "--stage", "prelim"]), R2.EXIT_REFUSED)
        self.assertEqual(R2.main(["freeze", "--spec", "MACRO_T_V2"]), 0)
        self.assertEqual(R2.main(["selfcheck", "--spec", "MACRO_T_V2"]), 0)
        self.assertEqual(R2.main(["run", "--spec", "MACRO_T_V2", "--stage", "confirm"]), R2.EXIT_REFUSED)  # no prelim
        self.assertEqual(self.led.counts("fx")["reads"]["sealed"]["total"], 0)
        self.assertEqual(R2.main(["run", "--spec", "MACRO_T_V2", "--stage", "prelim"]), 0)
        pre = json.loads((R.DATA / "fx" / "reports" / "MACRO_T_V2_prelim.json").read_text())
        self.assertLessEqual(pre["result"]["model"]["train_last_row"], "2003-12-31")
        self.assertLessEqual(pre["confirm_model"]["train_last_row"], "2006-12-31")
        self.assertGreater(pre["confirm_model"]["n_samples"], pre["result"]["model"]["n_samples"])
        self.assertEqual(len(pre["result"]["weights_by_ingredient"]), 36)
        self.assertEqual(R2.main(["run", "--spec", "MACRO_T_V2", "--stage", "confirm"]), 0)
        con = json.loads((R.DATA / "fx" / "reports" / "MACRO_T_V2_confirm.json").read_text())
        self.assertEqual(con["result"]["model"]["sha256"], pre["confirm_model"]["sha256"])
        self.assertGreaterEqual(con["result"]["stat"]["first_day"], "2007-01-01")
        c = self.led.counts("fx")["reads"]
        self.assertEqual((c["validation"]["total"], c["sealed"]["total"], c["sealed"]["closed"]), (1, 1, 1))

    def test_training_cut_blocks_later_rows(self):
        p = synth_panel()
        X, mem = R2.design(p, self.doc)
        a = R2.fit_model(p, self.doc, X, mem, "2003-12-31")
        i = int(np.searchsorted(p.dates, np.datetime64("2004-01-01")))
        ret2 = p.ret.copy()
        ret2[i:] = np.random.default_rng(5).normal(0, 0.05, ret2[i:].shape)
        import dataclasses
        q = dataclasses.replace(p, ret=ret2)
        X2, mem2 = R2.design(q, self.doc)
        b = R2.fit_model(q, self.doc, X2, mem2, "2003-12-31")
        np.testing.assert_allclose(a["beta"], b["beta"], rtol=1e-9, atol=1e-12)

    def test_members_and_costs(self):
        p = synth_panel()
        c = p.aux["carry"].copy()
        c[:, 0] = 45.0                                   # hyper-inflation regime: never a member
        ret = p.ret.copy()
        ret[:, 1] = 1e-6                                 # hard peg: never a member
        import dataclasses
        q = dataclasses.replace(p, ret=ret, aux={**p.aux, "carry": c})
        m = R2.members(q, self.doc)
        self.assertFalse(m[:, 0].any())
        self.assertFalse(m[:, 1].any())
        self.assertTrue(m[400:, 2].all())
        self.assertFalse(m[:251].any())
        np.testing.assert_allclose(R2.cost_vector(p, self.doc), [2.0] * 10 + [10.0] * 2)


class TestPanel2Helpers(unittest.TestCase):
    def test_availability_lag_and_asof(self):
        s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-01", "2020-02-01"]))
        a = P2.available_monthly(s, 75)
        self.assertEqual(str(a.index[0].date()), "2020-04-15")           # Jan 31 + 75 days
        q = P2.available_monthly(s, 60, quarterly=True)
        self.assertEqual(str(q.index[-1].date()), "2020-05-30")          # both months -> quarter end Mar 31 + 60
        d = pd.to_datetime(["2020-04-14", "2020-04-15", "2020-05-20", "2021-06-01"])
        np.testing.assert_array_equal(np.isnan(P2.asof(a, d, 200)), [True, False, False, True])
        self.assertEqual(P2.asof(a, d, 200)[2], 2.0)

    def test_yoy(self):
        idx = pd.date_range("2019-01-01", periods=14, freq="MS")
        s = pd.Series(np.r_[np.full(12, 100.0), 103.0, 105.0], index=idx)
        y = P2.yoy(s)
        self.assertAlmostEqual(y.loc["2020-01-01"], 3.0)
        self.assertAlmostEqual(y.loc["2020-02-01"], 5.0)
        self.assertEqual(len(y), 2)


if __name__ == "__main__":
    unittest.main()
