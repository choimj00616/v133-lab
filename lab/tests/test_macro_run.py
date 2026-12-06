"""Runner of the rebuilt lab end to end on a synthetic panel with a temporary ledger (no real data, no real ledger)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab import ledger as L
from lab.macro import panel as P
from lab.macro import run as R

WINDOWS = {"frozen": False, "note": "test", "markets": {"fx": {
    "selection": ["1999-01-04", "2003-12-31"], "validation": ["2004-01-01", "2006-12-31"],
    "sealed": ["2007-01-01", "2009-12-31"],
    "budgets": {"validation_per_quarter": 2, "validation_lifetime": 4, "sealed_lifetime": 2}}}}


def synth_panel() -> P.MacroPanel:
    d = np.arange(np.datetime64("1999-01-04"), np.datetime64("2010-01-01"))
    d = d[(d.astype("datetime64[D]").view("int64") - 4) % 7 < 5]            # weekdays
    rng = np.random.default_rng(0)
    T, N = d.size, 9
    carry = np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0) + rng.normal(0, 2, N)
    ret = rng.normal(0, 0.006, (T, N)) + carry / 100 / 360 * 3
    ret[0] = np.nan
    return P.MacroPanel("fx", d.astype("datetime64[D]"), tuple(f"C{i}" for i in range(N)), ret, {"carry": carry},
                        snapshot_id="synthetic")


class TestRunner(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        (root / "windows.json").write_text(json.dumps(WINDOWS))
        doc = json.loads((R.REPO_ROOT / "lab" / "MACRO_FX_V1.json").read_text())
        doc["spec"] = "MACRO_T_V1"
        doc["universe"]["assets"] = [f"C{i}" for i in range(9)]
        doc["stages"]["prelim"]["stat_days"] = ["2004-01-01", "2006-12-31"]
        (root / "MACRO_T_V1.json").write_text(json.dumps(doc))
        self.doc = doc
        self.led = L.Ledger(ledger_path=root / "led.sqlite", windows_path=root / "windows.json", data_grade="pit",
                            slicer=P.slice_panel)
        self.saved = (R.ledger_for, R.build_panel, R.spec_path, R.DATA, R.git_commit, R.data_grade)
        R.ledger_for = lambda m: self.led
        R.build_panel = lambda doc: synth_panel()
        R.spec_path = lambda s: root / f"{s}.json"
        R.DATA = root / "data"
        R.git_commit = lambda: ("deadbeef", False)
        R.data_grade = lambda m: "pit"

    def tearDown(self):
        R.ledger_for, R.build_panel, R.spec_path, R.DATA, R.git_commit, R.data_grade = self.saved
        self.td.cleanup()

    def test_order_and_single_run(self):
        self.assertEqual(R.main(["run", "--spec", "MACRO_T_V1", "--stage", "prelim"]), R.EXIT_REFUSED)   # not frozen
        self.assertEqual(R.main(["freeze", "--spec", "MACRO_T_V1"]), 0)
        self.assertEqual(R.main(["run", "--spec", "MACRO_T_V1", "--stage", "prelim"]), R.EXIT_REFUSED)   # no selfcheck
        self.assertEqual(R.main(["selfcheck", "--spec", "MACRO_T_V1"]), 0)
        chk = json.loads((R.DATA / "fx" / "reports" / "MACRO_T_V1_selfcheck.json").read_text())
        self.assertLessEqual(chk["last_row"], "2003-12-31")
        self.assertEqual(R.main(["run", "--spec", "MACRO_T_V1", "--stage", "prelim"]), 0)
        self.assertEqual(R.main(["run", "--spec", "MACRO_T_V1", "--stage", "prelim"]), 0)                # not re-run
        c = self.led.counts("fx")
        self.assertEqual(c["reads"]["validation"]["total"], 1)
        self.assertEqual(R.main(["run", "--spec", "MACRO_T_V1", "--stage", "confirm"]), 0)
        c = self.led.counts("fx")
        self.assertEqual((c["reads"]["sealed"]["total"], c["reads"]["sealed"]["closed"]), (1, 1))
        rep = json.loads((R.DATA / "fx" / "reports" / "MACRO_T_V1_confirm.json").read_text())
        self.assertEqual(rep["stat_days"], ["2007-01-01", "2009-12-31"])
        self.assertGreaterEqual(rep["result"]["stat"]["first_day"], "2007-01-01")
        self.assertEqual(rep["t_threshold"], 2.5)

    def test_changed_spec_is_refused(self):
        R.main(["freeze", "--spec", "MACRO_T_V1"])
        self.doc["cost_bps_one_way"] = 0.5
        R.spec_path("MACRO_T_V1").write_text(json.dumps(self.doc))
        self.assertEqual(R.main(["selfcheck", "--spec", "MACRO_T_V1"]), R.EXIT_REFUSED)

    def test_slice_equals_full_history(self):
        """The sealed slice (800 days of warm-up, anchored phase) gives the full-history daily returns."""
        full = synth_panel()
        span = ("2007-01-01", "2009-12-31")
        a = R.evaluate(full, self.doc, 0, span, 2.5)
        start = np.datetime64("2007-01-01") - np.timedelta64(L.MAX_WARMUP_DAYS, "D")
        sl = P.slice_panel(full, start, "2009-12-31")
        ph = R.phase_of(full.dates, sl.dates[0], int(self.doc["rebalance"]))
        b = R.evaluate(sl, self.doc, ph, span, 2.5)
        np.testing.assert_array_equal(a["_daily"]["days"], b["_daily"]["days"])
        np.testing.assert_allclose(a["_daily"]["net"], b["_daily"]["net"], atol=1e-12)

    def test_threshold_floor(self):
        R.main(["freeze", "--spec", "MACRO_T_V1"])
        sp = R.load(self.led, "MACRO_T_V1")
        self.assertEqual(sp["K_total"], 1)
        self.assertEqual(sp["t_threshold"], 2.5)


if __name__ == "__main__":
    unittest.main()
