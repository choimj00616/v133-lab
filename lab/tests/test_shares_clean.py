"""Tests for lab.collectors.shares_clean (synthetic data only; temp data dir; no network, no real lab_data)."""
from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from lab import store
from lab.collectors import shares_clean as sc

DEI = "dei:EntityCommonStockSharesOutstanding"
CSO = "us-gaap:CommonStockSharesOutstanding"
WA = "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic"
PH = date(2026, 7, 31)


def frame(rows) -> pd.DataFrame:
    """rows: (asof, period_end, shares, source) with ISO strings."""
    return pd.DataFrame({"asof": pd.to_datetime([r[0] for r in rows]),
                         "period_end": pd.to_datetime([r[1] for r in rows]),
                         "shares": [float(r[2]) for r in rows], "source": [r[3] for r in rows]})


def quarterly(values, concept=DEI, start=date(2015, 2, 1), step=90):
    """One row per filing, period_end = asof - 3 days."""
    out = []
    for i, v in enumerate(values):
        a = start + timedelta(days=step * i)
        out.append((a.isoformat(), (a - timedelta(days=3)).isoformat(), v, concept))
    return out


def vals(res: sc.CleanResult) -> list[float]:
    return [round(x) for x in res.frame["shares"].tolist()]


def same_frames(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if len(a) != len(b):
        return False
    return (a["asof"].tolist() == b["asof"].tolist() and a["period_end"].tolist() == b["period_end"].tolist()
            and a["source"].tolist() == b["source"].tolist() and np.allclose(a["shares"], b["shares"], rtol=1e-12))


class EnvCase(unittest.TestCase):
    """Temp LAB_DATA_DIR per test."""

    def setUp(self):
        self._old = os.environ.get("LAB_DATA_DIR")
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["LAB_DATA_DIR"] = self._tmp.name
        self.root = Path(self._tmp.name)

    def tearDown(self):
        if self._old is None:
            os.environ.pop("LAB_DATA_DIR", None)
        else:
            os.environ["LAB_DATA_DIR"] = self._old
        self._tmp.cleanup()


def identity_frame(entries) -> pd.DataFrame:
    """entries: (sid, covered: bool)."""
    rows = []
    for sid, covered in entries:
        fd = pd.Timestamp("2016-01-04") if covered else pd.Timestamp(PH)
        rows.append({"sid": sid, "name": "n " + sid, "first_date": fd, "last_date": pd.Timestamp(PH),
                     "delisted": False, "delist_date": pd.NaT, "delist_reason": "", "source": "t"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------
class Rule1Tests(unittest.TestCase):
    def test_classification(self):
        ident = identity_frame([
            ("US:0000000001:GOOGL", True), ("US:0000000001:GOOG", False), ("US:0000000001:GOOGM", False),
            ("US:0000000002:FCNC", True), ("US:0000000002:FCNCP", False), ("US:0000000002:FCNCO", False),
            ("US:0000000003:VYNE", False), ("US:0000000003:YARW", True),
            ("US:0000000004:ENTXW", True), ("US:0000000004:ENTX", False),
            ("US:0000000005:AAA", True), ("US:0000000005:AAAB", True),      # all covered -> both kept
            ("US:0000000006:SOLO", False),                                    # single sid: kept even w/o coverage
            ("US:0000000007:STRC", False), ("US:0000000007:MSTR", True),
        ])
        d = sc.classify_secondaries(ident)
        act = {k.split(":")[2]: v for k, v in d.items()}
        self.assertEqual(act["GOOGL"].action, "keep")
        self.assertEqual((act["GOOG"].action, act["GOOG"].category), ("keep", "genuine_second_class"))
        self.assertEqual((act["GOOGM"].action, act["GOOGM"].category), ("remove", "unrelated_ticker"))
        self.assertEqual((act["FCNCP"].action, act["FCNCP"].category), ("remove", "suffix_of_primary"))
        self.assertEqual(act["FCNCO"].action, "remove")
        self.assertEqual((act["VYNE"].action, act["VYNE"].category), ("remove", "unrelated_ticker"))
        self.assertEqual(act["YARW"].action, "keep")
        self.assertEqual((act["ENTXW"].action, act["ENTXW"].category), ("remove", "derivative_primary"))
        self.assertEqual((act["ENTX"].action, act["ENTX"].category), ("keep", "common_behind_derivative_primary"))
        self.assertEqual((act["AAA"].action, act["AAAB"].action), ("keep", "keep"))
        self.assertEqual(act["SOLO"].action, "keep")
        self.assertEqual((act["STRC"].action, act["STRC"].category), ("remove", "unrelated_ticker"))

    def test_genuine_requires_matching_primary(self):
        ident = identity_frame([("US:0000000009:ZZ", True), ("US:0000000009:GOOG", False)])
        self.assertEqual(sc.classify_secondaries(ident)["US:0000000009:GOOG"].action, "remove")


class Rule1StoreTests(EnvCase):
    def test_files_removed_identity_untouched(self):
        ident = identity_frame([("US:0000000001:GOOGL", True), ("US:0000000001:GOOG", False),
                                ("US:0000000001:GOOGM", False)])
        store.write_identity(ident)
        series = frame(quarterly([1e8, 1.01e8, 1.02e8, 1.03e8]))
        for sid in ident["sid"]:
            store.write_shares(sid, series)
        rep = sc.run(tdir=self.root / "no_terminal")
        self.assertEqual(store.list_sids("shares"), ["US:0000000001:GOOG", "US:0000000001:GOOGL"])
        self.assertEqual(rep["per_rule"]["r1_secondary_sids_removed"], 1)
        self.assertEqual(rep["secondary"]["removed"][0]["ticker"], "GOOGM")
        self.assertEqual(len(store.read_identity()), 3)                     # identity rows untouched
        self.assertEqual({d["ticker"] for d in rep["secondary"]["kept_second_classes"]}, {"GOOG"})


# --------------------------------------------------------------------------------------------------------
class Rule2Tests(unittest.TestCase):
    def test_stale_comparatives_same_asof(self):
        df = frame([("2020-05-01", "2019-12-31", 5e7, CSO), ("2020-05-01", "2020-03-31", 6e7, CSO),
                    ("2020-05-01", "2020-04-28", 6.1e7, DEI)])
        r = sc.clean_series(df)
        self.assertEqual(vals(r), [61_000_000])
        self.assertEqual(r.counts["r2_stale_same_asof"], 2)

    def test_kinds_are_separate(self):
        # the weighted average of an older period must not be killed by the newer instant of the same filing
        d, n_same, _ = sc.drop_stale(frame([("2020-05-01", "2020-03-31", 6e7, WA), ("2020-05-01", "2020-04-28", 6.1e7, DEI)]))
        self.assertEqual((len(d), n_same), (2, 0))

    def test_amendment_restating_old_period_dropped_and_causal(self):
        rows = [("2020-05-01", "2020-04-28", 6e7, DEI), ("2020-08-01", "2020-07-28", 6.1e7, DEI),
                ("2020-09-01", "2019-12-31", 5e7, CSO),                       # amendment: old period
                ("2020-11-01", "2020-10-28", 6.2e7, DEI)]
        d, n_same, n_reg = sc.drop_stale(frame(rows))
        self.assertEqual((n_same, n_reg), (0, 1))
        self.assertEqual(len(d), 3)

    def test_intra_filing_scale_check(self):
        # cover page 1000x too large vs two balance-sheet comparatives of the same filing (WTBA-like)
        df = frame([("2011-07-29", "2010-12-31", 1.74e7, CSO), ("2011-07-29", "2011-06-30", 1.74e7, CSO),
                    ("2011-07-29", "2011-07-28", 1.74e10, DEI)])
        r = sc.clean_series(df)
        self.assertEqual(vals(r), [17_400_000])
        self.assertIn("|rescaled1e3", r.frame["source"].iloc[0])
        self.assertEqual(r.counts["r2c_intra_filing_rescaled"], 1)

    def test_intra_filing_check_keeps_cover_when_balance_sheet_in_thousands(self):
        df = frame([("2011-10-14", "2011-05-31", 8932, CSO), ("2011-10-14", "2011-08-31", 8932, CSO),
                    ("2011-10-14", "2011-09-30", 8931928, DEI)])
        r = sc.clean_series(df)
        self.assertEqual(vals(r), [8_931_928])
        self.assertEqual(r.counts["r2c_intra_filing_rescaled"], 0)


class Rule3Tests(unittest.TestCase):
    def test_wavg_dropped_within_400_days_of_instant_only(self):
        rows = [("2020-01-01", "2019-12-01", 100e6, DEI),
                ("2020-06-01", "2020-03-31", 99e6, WA),      # 152 d after instant -> dropped
                ("2021-03-01", "2020-12-31", 98e6, WA),      # 425 d after the instant -> kept
                ("2021-06-01", "2021-03-31", 97e6, WA)]      # still no instant in 400 d -> kept
        d, n = sc.prefer_instant(frame(rows))
        self.assertEqual(n, 1)
        self.assertEqual(sorted(d["shares"].round().astype(int).tolist()), [97_000_000, 98_000_000, 100_000_000])

    def test_later_instant_does_not_drop_earlier_wavg(self):
        rows = [("2020-01-01", "2019-12-01", 99e6, WA), ("2020-02-01", "2020-01-20", 100e6, DEI)]
        d, n = sc.prefer_instant(frame(rows))
        self.assertEqual(n, 0)
        self.assertEqual(len(d), 2)

    def test_same_asof_instant_beats_wavg(self):
        d, n = sc.prefer_instant(frame([("2020-01-01", "2019-12-01", 99e6, WA), ("2020-01-01", "2019-12-31", 100e6, DEI)]))
        self.assertEqual((n, len(d)), (1, 1))


# --------------------------------------------------------------------------------------------------------
class Rule4Tests(unittest.TestCase):
    def run_vals(self, values):
        res = sc.scale_filter(values)
        return [round(v) for v, k in zip(res.values, res.keep) if k], res

    def test_normal_series_untouched(self):
        v = [100e6, 101e6, 103e6, 102e6, 150e6, 160e6]
        kept, res = self.run_vals(v)
        self.assertEqual(kept, [round(x) for x in v])
        self.assertEqual(sum(res.counts[k] for k in ("rescaled_1e3", "rescaled_1e6", "pending_dropped")), 0)

    def test_amd_like_isolated_spike_1e6(self):
        base = [707e6, 710e6, 715e6, 720e6, 725e6]
        v = base + [707_555_106_000_000.0, 729e6, 735e6]
        kept, res = self.run_vals(v)
        self.assertEqual(res.marks[5], "1e6")
        self.assertAlmostEqual(kept[5] / 707_555_106, 1.0, places=6)
        self.assertEqual(len(kept), 8)
        self.assertEqual(res.counts["rescaled_1e6"], 1)

    def test_isolated_small_error_is_rescaled_up(self):
        kept, res = self.run_vals([50e6, 51e6, 52e6, 52_000.0, 53e6])
        self.assertEqual(res.marks[3], "1e3")
        self.assertEqual(kept[3], 52_000_000)

    def test_unexplained_isolated_spike_dropped(self):
        v = [100e6, 101e6, 102e6, 103e6, 5e9, 104e6, 105e6]    # x48: neither 1e3 nor a confirmed new level
        kept, res = self.run_vals(v)
        self.assertEqual(res.counts["pending_dropped"], 1)
        self.assertEqual(len(kept), 6)
        self.assertNotIn(5_000_000_000, kept)

    def test_rpay_like_persistent_x1000_run_rescaled_row_by_row(self):
        # real RPAY shape: one SPAC value, wavg ~88M for 3 filings, then a 3-row comparative block with stale
        # periods (rule 2 keeps only the newest) and a persistent x1000 run
        raw = [("2018-08-10", "2018-06-18", 6.46875e6, CSO),
               ("2022-05-10", "2022-03-31", 8.860766e7, WA), ("2022-08-09", "2022-06-30", 8.890367e7, WA),
               ("2022-11-09", "2022-09-30", 8.873552e7, WA), ("2022-12-20", "2022-12-01", 8.88e7, WA),
               ("2023-03-01", "2020-12-31", 5.218091e10, WA), ("2023-03-01", "2021-12-31", 8.331819e10, WA),
               ("2023-03-01", "2022-12-31", 8.879245e10, WA),
               ("2023-05-10", "2023-03-31", 8.861576e10, WA), ("2023-08-09", "2023-06-30", 8.917081e10, WA),
               ("2023-11-09", "2023-09-30", 9.116042e10, WA)]
        r = sc.clean_series(frame(raw))
        self.assertEqual(r.counts["r2_stale_same_asof"], 2)                  # 5.2e10 / 8.3e10 comparatives gone
        out = r.frame
        run = out[out["asof"] >= pd.Timestamp("2023-03-01")]
        self.assertEqual(len(run), 4)
        self.assertTrue(all("|rescaled1e3" in s for s in run["source"]))
        self.assertTrue(((run["shares"] > 8.7e7) & (run["shares"] < 9.2e7)).all())
        self.assertEqual(r.counts["r4_rescaled_1e3"], 4)
        # the SPAC value then the first 88M value: switch with one confirmation (provisional first value)
        self.assertEqual(r.counts["r4_unverifiable_first"], 1)
        self.assertEqual(out["shares"].iloc[0], 6.46875e6)                   # first value stays in the file

    def test_aktx_like_smooth_growth_not_detectable_and_above_ceiling_dropped(self):
        v = [1.2e9, 1.18e9, 1.5e9, 2.2e9, 3.8e9, 4.7e9, 7.4e9, 1.3e10, 2.4e10, 4.95e10, 5.3e10, 9.15e10]
        kept, res = self.run_vals(v)
        self.assertEqual(kept[:9], [round(x) for x in v[:9]])               # smooth steps < 8x: all accepted
        self.assertEqual(res.counts["level_switches"], 0)
        self.assertEqual(res.counts["implausible_high"], 3)                  # > 3e10 cannot be real: dropped
        self.assertEqual(max(kept), round(2.4e10))

    def test_genuine_20x_jump_is_recognised_with_two_filing_delay(self):
        v = [100e6, 101e6, 102e6, 103e6, 104e6, 2.0e9, 2.02e9, 2.05e9, 2.1e9, 2.12e9]
        kept, res = self.run_vals(v)
        self.assertEqual(res.keep.tolist(), [True] * 5 + [False, False, True, True, True])
        self.assertEqual(res.counts["level_switches"], 1)
        self.assertEqual(res.counts["unverifiable_first"], 0)
        self.assertEqual(kept[5:], [2_050_000_000, 2_100_000_000, 2_120_000_000])

    def test_first_value_wrong_second_third_agree(self):
        v = [9.0e9, 1.0e6, 1.01e6, 1.02e6, 1.03e6]
        res = sc.scale_filter(v)
        self.assertEqual(res.keep.tolist(), [True, False, True, True, True])
        self.assertEqual(res.counts["unverifiable_first"], 1)
        self.assertEqual(res.switches[0]["unverifiable_first"], True)

    def test_no_rescale_with_fewer_than_three_reference_values(self):
        res = sc.scale_filter([50e6, 51e6, 51_000.0 * 1000 / 1000, 52e6])   # 3rd = 51_000 -> implausible anyway
        self.assertFalse(res.keep[2])
        res = sc.scale_filter([50e6, 51e6, 51e9, 52e6, 53e6])                # x1000 with only 2 reference values
        self.assertEqual(res.marks[2], "")
        self.assertFalse(res.keep[2])
        res = sc.scale_filter([50e6, 51e6, 52e6, 51e9])                      # 3 reference values: rescaled
        self.assertEqual(res.marks[3], "1e3")

    def test_implausibly_small_counts_dropped_and_do_not_anchor(self):
        res = sc.scale_filter([8932.0, 9055.0, 8.93e6, 9.05e6, 9.18e6, 9.2e6])
        self.assertEqual(res.keep.tolist(), [False, False, True, True, True, True])
        self.assertEqual(res.counts["implausible_dropped"], 2)

    def test_pending_run_cleared_by_return_to_old_scale(self):
        v = [100e6, 101e6, 102e6, 103e6, 1e9, 2.1e9, 104e6, 105e6]          # two disagreeing far values, then old level
        res = sc.scale_filter(v)
        self.assertEqual(res.keep.tolist(), [True] * 4 + [False, False, True, True])
        self.assertEqual(res.counts["level_switches"], 0)


# --------------------------------------------------------------------------------------------------------
class Rule5Tests(EnvCase):
    def test_adr_division_and_mark(self):
        df = frame(quarterly([1.3e9, 1.31e9, 1.32e9]))
        r = sc.clean_series(df, adr_ratio=13.0)
        self.assertTrue(np.allclose(r.frame["shares"], [1e8, 1.31e9 / 13, 1.32e9 / 13]))
        self.assertTrue(all("|adr13" in s and s.endswith("|clean1") for s in r.frame["source"]))
        self.assertEqual(r.counts["r5_adr_rows"], 3)

    def test_loader_applies_verified_rows_and_reports_ambiguous(self):
        p = self.root / "adr.csv"
        pd.DataFrame([
            {"cik": 1651308, "ticker": "ONC", "ratio": 13.0, "source": "10-K cover (1 ADS = 13 ordinary shares)", "verified": "2026-08-04"},
            {"cik": 5, "ticker": "XXX", "ratio": 5.0, "source": "blog says ratio 5", "verified": ""},
            {"cik": 6, "ticker": "YYY", "ratio": 4.0, "source": "1 ADS = 5 ordinary shares", "verified": ""},
        ]).to_csv(p, index=False)
        m, info = sc.load_adr_ratios(p)
        self.assertEqual(m, {"US:0001651308:ONC": 13.0})
        self.assertEqual(len(info["ambiguous"]), 2)
        self.assertEqual(info["columns"], ["cik", "ticker", "ratio", "source", "verified"])

    def test_missing_file_is_reported_not_silent(self):
        m, info = sc.load_adr_ratios(self.root / "nope.csv")
        self.assertEqual((m, info["status"]), ({}, "file_missing"))


class Rule6Tests(EnvCase):
    def test_sid_left_without_rows_gets_file_removed_and_listed(self):
        store.write_identity(identity_frame([("US:0000000001:AAA", True), ("US:0000000002:BBB", True)]))
        store.write_shares("US:0000000001:AAA", frame([("2020-01-01", "2019-12-31", 500.0, DEI)]))   # implausible
        store.write_shares("US:0000000002:BBB", frame(quarterly([1e8, 1.01e8, 1.02e8])))
        rep = sc.run(tdir=self.root / "x")
        self.assertEqual(rep["removed_empty_sids"], ["US:0000000001:AAA"])
        self.assertEqual(store.list_sids("shares"), ["US:0000000002:BBB"])

    def test_output_sorted_unique_positive(self):
        df = frame([("2020-02-01", "2020-01-20", 1e8, DEI), ("2020-01-01", "2019-12-20", 1e8, DEI)])
        out = sc.clean_series(df).frame
        self.assertTrue(out["asof"].is_monotonic_increasing)
        self.assertFalse(out.duplicated(["asof", "period_end"]).any())
        self.assertTrue((out["shares"] > 0).all())


# --------------------------------------------------------------------------------------------------------
class IdempotenceTests(EnvCase):
    def build(self):
        store.write_identity(identity_frame([("US:0000000001:AAA", True), ("US:0000000002:BBB", True),
                                             ("US:0000000002:BBBW", False)]))
        store.write_shares("US:0000000001:AAA", frame(quarterly([1e8, 1.01e8, 1.02e8, 1.03e11, 1.04e8, 2.5e9, 2.6e9, 2.7e9])))
        store.write_shares("US:0000000002:BBB", frame(quarterly([5e7, 5.1e7, 5.2e7, 5.3e7])))
        store.write_shares("US:0000000002:BBBW", frame(quarterly([5e7, 5.1e7, 5.2e7, 5.3e7])))

    def snapshot_files(self):
        return {s: store.read_shares(s) for s in store.list_sids("shares")}

    def test_second_run_changes_nothing_and_keeps_report(self):
        self.build()
        r1 = sc.run(tdir=self.root / "x")
        files1 = self.snapshot_files()
        hashes1 = {p.name: p.read_bytes() for p in (self.root / "shares").glob("*.parquet")}
        rep_text = (self.root / sc.REPORT_NAME).read_text(encoding="utf-8")
        r2 = sc.run(tdir=self.root / "x")
        files2 = self.snapshot_files()
        self.assertEqual(list(files1), list(files2))
        for s in files1:
            self.assertTrue(same_frames(files1[s], files2[s]))
        self.assertEqual({p.name: p.read_bytes() for p in (self.root / "shares").glob("*.parquet")}, hashes1)
        self.assertEqual(r2["counts"]["files_cleaned"], 0)
        self.assertEqual(r2["counts"]["files_skipped_already_clean"], len(files1))
        self.assertEqual((self.root / sc.REPORT_NAME).read_text(encoding="utf-8"), rep_text)   # not overwritten
        self.assertTrue((self.root / sc.RERUN_REPORT_NAME).exists())
        self.assertGreater(r1["per_rule"]["r4_pending_dropped"] + r1["per_rule"]["r4a_implausible_dropped"], 0)
        for f in files1.values():
            self.assertTrue(all(s.endswith("|clean1") for s in f["source"]))

    def test_dry_run_writes_nothing(self):
        self.build()
        before = {p.name: p.read_bytes() for p in (self.root / "shares").glob("*.parquet")}
        rep = sc.run(dry_run=True, tdir=self.root / "x")
        after = {p.name: p.read_bytes() for p in (self.root / "shares").glob("*.parquet")}
        self.assertEqual(before, after)
        self.assertTrue((self.root / sc.DRYRUN_REPORT_NAME).exists())
        self.assertFalse((self.root / sc.REPORT_NAME).exists())
        self.assertTrue(rep["dry_run"])

    def test_sids_option_limits_scope(self):
        self.build()
        sc.run(sids=["US:0000000001:AAA"], tdir=self.root / "x")
        self.assertTrue(all(s.endswith("|clean1") for s in store.read_shares("US:0000000001:AAA")["source"]))
        self.assertFalse(any(s.endswith("|clean1") for s in store.read_shares("US:0000000002:BBB")["source"]))
        self.assertIn("US:0000000002:BBBW", store.list_sids("shares"))        # secondary untouched outside scope

    def test_mixed_marked_and_unmarked_raises(self):
        df = frame(quarterly([1e8, 1.01e8, 1.02e8]))
        df.loc[0, "source"] += "|clean1"
        with self.assertRaises(sc.CleanError):
            sc.clean_series(df)

    def test_clean_series_is_idempotent_on_cleaned_frame(self):
        r = sc.clean_series(frame(quarterly([1e8, 1.01e8, 1.02e8, 1.03e8])), adr_ratio=2.0)
        r2 = sc.clean_series(r.frame, adr_ratio=2.0)
        self.assertTrue(r2.skipped)
        self.assertTrue(same_frames(r.frame, r2.frame))

    def test_nothing_written_if_one_file_is_mixed(self):
        self.build()
        bad = frame(quarterly([1e8, 1.01e8, 1.02e8]))
        bad.loc[0, "source"] += "|clean1"
        store.write_shares("US:0000000001:AAA", bad)
        before = {p.name: p.read_bytes() for p in (self.root / "shares").glob("*.parquet")}
        with self.assertRaises(sc.CleanError):
            sc.run(tdir=self.root / "x")
        self.assertEqual(before, {p.name: p.read_bytes() for p in (self.root / "shares").glob("*.parquet")})


class ImporterRescaleTests(unittest.TestCase):
    def test_importer_marks_are_reverted_and_rejudged_causally(self):
        # importer scaled 52_000 -> 52_000_000 using the later neighbour as well; we revert and re-decide
        raw = quarterly([50e6, 51e6, 52e6, 52_000_000.0, 53e6])
        raw[3] = (raw[3][0], raw[3][1], 52_000_000.0, DEI + "|rescaledx1000")
        r = sc.clean_series(frame(raw))
        self.assertEqual(r.counts["importer_rescale_reverted"], 1)
        self.assertEqual(r.counts["r4_rescaled_1e3"], 1)                      # re-rescaled by the causal rule 4
        self.assertIn("|rescaled1e3", r.frame["source"].iloc[3])
        self.assertNotIn("rescaledx1000", r.frame["source"].iloc[3])


# --------------------------------------------------------------------------------------------------------
def random_filings(rng: random.Random, n_filings: int) -> pd.DataFrame:
    """Random multi-concept series with stale comparatives, spikes, level shifts, a real jump and junk values."""
    level = rng.choice([2e6, 3e7, 4e8, 5e9])
    rows: list[tuple] = []
    a = date(2012, 1, 15)
    shift_until = -1
    mult = 1.0
    seen: set[tuple[str, str]] = set()

    def add(asof, pe, v, src):
        k = (asof.isoformat(), pe.isoformat())
        if k not in seen:
            seen.add(k)
            rows.append((k[0], k[1], v, src))

    for i in range(n_filings):
        a = a + timedelta(days=rng.choice([30, 60, 90, 90, 90, 120]))
        level *= 1 + rng.uniform(-0.01, 0.04)
        if rng.random() < 0.02:
            level *= rng.choice([20.0, 0.05, 1 / 7.0])                 # genuine split-like jump
        if shift_until < i and rng.random() < 0.02:
            shift_until, mult = i + rng.randint(3, 8), rng.choice([1e3, 1e-3, 1e6])
        factor = mult if i <= shift_until else 1.0
        v = level * factor
        if rng.random() < 0.04:
            v *= rng.choice([1e3, 1e6, 1e-3, 50.0, 0.01, 1e-6])         # spike
        if rng.random() < 0.01:
            v = rng.choice([100.0, 12.0, 3e11, 8932.0])                 # junk
        kind = rng.random()
        if kind < 0.65:                                                 # instant filing: cover + comparatives
            add(a, a - timedelta(days=rng.randint(1, 20)), v, DEI)
            if rng.random() < 0.8:
                add(a, a - timedelta(days=rng.randint(40, 100)), v * rng.uniform(0.97, 1.0), CSO)
            if rng.random() < 0.5:
                add(a, a - timedelta(days=rng.randint(300, 420)), v * rng.uniform(0.7, 1.0), CSO)
        elif kind < 0.9:                                                # weighted-average only
            add(a, a - timedelta(days=rng.randint(30, 90)), v * rng.uniform(0.9, 1.0), WA)
            if rng.random() < 0.7:
                add(a, a - timedelta(days=rng.randint(380, 460)), v * rng.uniform(0.6, 1.0), WA)
        else:                                                           # amendment restating an old period
            add(a, a - timedelta(days=rng.randint(500, 800)), v * rng.uniform(0.5, 1.0), CSO)
        if rng.random() < 0.05:                                         # importer-marked row
            add(a, a - timedelta(days=rng.randint(2, 9)), v * 1000, WA + "|rescaledx1000")
    return frame(rows)


class CausalityTests(unittest.TestCase):
    def check_prefix(self, df: pd.DataFrame, adr=None):
        full = sc.clean_series(df, adr)
        asofs = sorted(df["asof"].unique())
        cuts = [asofs[k] for k in range(0, len(asofs), max(1, len(asofs) // 7))] + [asofs[-1]]
        for c in cuts:
            part = sc.clean_series(df[df["asof"] <= c], adr)
            expect = full.frame[full.frame["asof"] <= c].reset_index(drop=True)
            self.assertTrue(same_frames(part.frame, expect),
                            f"prefix invariance broken at cut {c}: {len(part.frame)} vs {len(expect)}")

    def test_prefix_invariance_random_series(self):
        n_pending = n_resc = n_switch = n_impl = n_stale = 0
        for seed in range(120):
            rng = random.Random(seed)
            df = random_filings(rng, rng.randint(15, 70))
            self.check_prefix(df)
            r = sc.clean_series(df)
            n_pending += r.counts["r4_pending_dropped"]
            n_resc += r.counts["r4_rescaled_1e3"] + r.counts["r4_rescaled_1e6"] + r.counts["r2c_intra_filing_rescaled"]
            n_switch += r.counts["r4_level_switches"]
            n_impl += r.counts["r4a_implausible_dropped"]
            n_stale += r.counts["r2_stale_same_asof"] + r.counts["r2_stale_regress"]
        # the generator really exercises every branch (otherwise the property would be vacuous)
        self.assertGreater(n_pending, 5)
        self.assertGreater(n_resc, 5)
        self.assertGreater(n_switch, 3)
        self.assertGreater(n_impl, 3)
        self.assertGreater(n_stale, 50)

    def test_prefix_invariance_with_adr_and_shuffled_input_order(self):
        rng = random.Random(7)
        df = random_filings(rng, 50).sample(frac=1.0, random_state=3).reset_index(drop=True)
        self.check_prefix(df, adr=13.0)

    def test_future_observation_cannot_change_past_result(self):
        base = frame(quarterly([100e6, 101e6, 102e6, 103e6, 104e6, 2.0e9]))
        before = sc.clean_series(base).frame
        for tail in ([2.0e9, 2.1e9], [105e6], [2.0e11], [104e3]):
            ext = frame(quarterly([100e6, 101e6, 102e6, 103e6, 104e6, 2.0e9] + tail))
            after = sc.clean_series(ext).frame
            self.assertTrue(same_frames(before, after[after["asof"] <= base["asof"].max()].reset_index(drop=True)))

    def test_scale_filter_prefix_invariance_on_values(self):
        rng = random.Random(11)
        for _ in range(200):
            n = rng.randint(3, 40)
            v = [10 ** rng.uniform(5.5, 10.4) * rng.choice([1, 1, 1, 1e3, 1e-3, 1e6, 20]) for _ in range(n)]
            full = sc.scale_filter(v)
            k = rng.randint(1, n)
            part = sc.scale_filter(v[:k])
            self.assertEqual(part.keep.tolist(), full.keep[:k].tolist())
            self.assertTrue(np.allclose(part.values[part.keep], full.values[:k][full.keep[:k]]))
            self.assertEqual(part.marks, full.marks[:k])


class ReportTests(EnvCase):
    def test_report_shape_and_table(self):
        store.write_identity(identity_frame([("US:0000000001:BIG", True), ("US:0000000002:SMALL", True)]))
        store.write_shares("US:0000000001:BIG", frame(quarterly([1e9, 1.01e9, 1.02e9, 1.03e9])))
        store.write_shares("US:0000000002:SMALL", frame(quarterly([1e6, 1.01e6, 1.02e6, 1.03e6])))
        tdir = self.root / "term"
        tdir.mkdir()
        pd.DataFrame({"cik": [1, 2], "ticker": ["BIG", "SMALL"], "exchange": ["NASDAQ"] * 2, "close": [100.0, 5.0],
                      "price_asof": ["2026-07-31"] * 2, "shares": [1.03e9, 1.03e6], "shares_filed": ["x"] * 2,
                      "mcap": [1.03e11, 5.15e6]}).to_parquet(tdir / "live_snapshot.parquet")
        rep = sc.run(tdir=tdir)
        top = rep["top60_table"]
        self.assertEqual([t["ticker"] for t in top], ["BIG", "SMALL"])
        self.assertAlmostEqual(top[0]["implied_mcap"], 1.03e11)
        self.assertEqual(rep["counts"]["rows_before"], 8)
        self.assertEqual(rep["counts"]["rows_after"], 8)
        data = json.loads((self.root / sc.REPORT_NAME).read_text(encoding="utf-8"))
        for k in ("per_rule", "counts", "secondary", "adr", "level_switches", "top40_by_latest_implied_size",
                  "deviations_gt3x_cap_gt20B", "limitations", "per_sid"):
            self.assertIn(k, data)
        self.assertEqual(data["adr"]["status"], "file_missing")

    def test_deviation_filter(self):
        rows = [{"implied_mcap": 50e9, "ratio_vs_snapshot": 4.0, "sid": "a"},
                {"implied_mcap": 50e9, "ratio_vs_snapshot": 0.2, "sid": "b"},
                {"implied_mcap": 50e9, "ratio_vs_snapshot": 1.1, "sid": "c"},
                {"implied_mcap": 5e9, "ratio_vs_snapshot": 9.0, "sid": "d"},
                {"implied_mcap": 50e9, "ratio_vs_snapshot": None, "sid": "e"}]
        self.assertEqual([r["sid"] for r in sc.deviations(rows)], ["a", "b"])


class AdsLabTableTests(EnvCase):
    def test_loader_applies_only_ads_ratio_rows(self):
        p = self.root / "ads_ratios_lab.csv"
        pd.DataFrame([
            {"sid": "US:0000000001:A", "ratio": 13.0, "rule": "ads_ratio"},
            {"sid": "US:0000000002:B", "ratio": 1.0, "rule": "consistent"},
            {"sid": "US:0000000003:C", "ratio": 4.0, "rule": "unresolved"},
            {"sid": "US:0000000004:D", "ratio": 0.5, "rule": "ads_ratio"},
        ]).to_csv(p, index=False)
        m, info = sc.load_lab_ads_ratios(p)
        self.assertEqual(m, {"US:0000000001:A": 13.0, "US:0000000004:D": 0.5})
        self.assertEqual(info["rule_counts"], {"ads_ratio": 2, "consistent": 1, "unresolved": 1})
        self.assertEqual(sc.load_lab_ads_ratios(self.root / "none.csv")[1]["status"], "file_missing")

    def test_division_precedes_plausibility_band(self):
        # 9e10 ordinary shares / 13 = 6.9e9 ADS: plausible; without the ratio every row is above the 3e10 ceiling
        df = frame(quarterly([9.0e10, 9.1e10, 9.2e10, 9.3e10]))
        self.assertEqual(len(sc.clean_series(df).frame), 0)
        r = sc.clean_series(df, adr_ratio=13.0)
        self.assertEqual(len(r.frame), 4)
        self.assertAlmostEqual(r.frame["shares"].iloc[0], 9.0e10 / 13)
        self.assertTrue(all("|adr13|clean1" in x for x in r.frame["source"]))
        r2 = sc.clean_series(frame(quarterly([1.0e6, 1.01e6, 1.02e6, 1.03e6])), adr_ratio=0.5)   # fractional ADS
        self.assertAlmostEqual(r2.frame["shares"].iloc[0], 2.0e6)
        self.assertIn("|adr0.5|", r2.frame["source"].iloc[0])

    def test_prefix_invariance_with_static_ads_ratio(self):
        for ratio in (13.0, 0.5, 2000.0):
            for seed in range(25):
                rng = random.Random(1000 + seed)
                df = random_filings(rng, rng.randint(15, 60))
                full = sc.clean_series(df, ratio)
                asofs = sorted(df["asof"].unique())
                for c in [asofs[k] for k in range(0, len(asofs), max(1, len(asofs) // 5))] + [asofs[-1]]:
                    part = sc.clean_series(df[df["asof"] <= c], ratio)
                    self.assertTrue(same_frames(part.frame, full.frame[full.frame["asof"] <= c].reset_index(drop=True)),
                                    f"ratio {ratio} seed {seed} cut {c}")

    def test_lab_table_takes_precedence_and_run_is_idempotent(self):
        store.write_identity(identity_frame([("US:0000000001:ADSX", True), ("US:0000000002:PLAIN", True)]))
        store.write_shares("US:0000000001:ADSX", frame(quarterly([1.3e9, 1.31e9, 1.32e9, 1.33e9])))
        store.write_shares("US:0000000002:PLAIN", frame(quarterly([1e8, 1.01e8, 1.02e8, 1.03e8])))
        pd.DataFrame([{"cik": 1, "ticker": "ADSX", "ratio": 5.0, "source": "1 ADS = 5 ordinary shares", "verified": "x"}]
                     ).to_csv(self.root / "adr.csv", index=False)
        pd.DataFrame([{"sid": "US:0000000001:ADSX", "ratio": 13.0, "rule": "ads_ratio", "ratio_raw": 12.9},
                      {"sid": "US:0000000002:PLAIN", "ratio": 1.0, "rule": "consistent", "ratio_raw": 1.0}]
                     ).to_csv(self.root / sc.LAB_ADS_CSV, index=False)
        rep = sc.run(tdir=self.root, adr_file=self.root / "adr.csv")
        a = store.read_shares("US:0000000001:ADSX")
        self.assertAlmostEqual(a["shares"].iloc[0], 1.3e9 / 13)                     # lab 13 beats terminal 5
        self.assertTrue(all("|adr13|clean1" in x for x in a["source"]))
        self.assertFalse(any("adr" in x for x in store.read_shares("US:0000000002:PLAIN")["source"]))
        self.assertEqual(rep["adr"]["lab_overrides_terminal"], [{"sid": "US:0000000001:ADSX", "terminal": 5.0, "lab": 13.0}])
        before = {q.name: q.read_bytes() for q in (self.root / "shares").glob("*.parquet")}
        sc.run(tdir=self.root, adr_file=self.root / "adr.csv")
        self.assertEqual(before, {q.name: q.read_bytes() for q in (self.root / "shares").glob("*.parquet")})

    def test_yahoo_reference_in_size_table(self):
        latest = {"US:0000000001:AAA": {"asof": "2026-05-01", "shares": 1e9, "source": DEI, "period_end": "2026-05-01"},
                  "US:0000000002:BBB": {"asof": "2026-05-01", "shares": 5e9, "source": DEI, "period_end": "2026-05-01"}}
        yahoo = {"AAA": {"market_cap": 1.0e10, "last_price": 10.0}, "BBB": {"market_cap": 1.0e9, "last_price": 3.0}}
        rows = sc.size_table(latest, None, yahoo=yahoo)
        self.assertEqual([r["ticker"] for r in rows], ["BBB", "AAA"])             # 1.5e10 > 1e10
        by = {r["ticker"]: r for r in rows}
        self.assertAlmostEqual(by["AAA"]["ratio_vs_yahoo"], 1.0)
        self.assertAlmostEqual(by["BBB"]["ratio_vs_yahoo"], 15.0)
        self.assertEqual([r["ticker"] for r in sc.deviations(rows, min_cap=1e9, ratio_key="ratio_vs_yahoo")], ["BBB"])


if __name__ == "__main__":
    unittest.main()
