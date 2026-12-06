"""Tests for lab.qa: every check fires on a crafted bad case and stays silent on a clean one.

Bad stored files bypass the validating writers via ``write_raw`` (type coercion only), as external corruption would.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from lab import qa, store
from lab.store import StoreError


def clean_bars(n: int = 120, start: str = "2020-01-02", base: float = 50.0, seed: int = 0) -> pd.DataFrame:
    """Consistent as-traded bars: gentle random walk, no jumps (daily moves < 3 %)."""
    rng = np.random.default_rng(seed)
    close = base * np.cumprod(1.0 + rng.uniform(-0.02, 0.02, n))
    open_ = np.concatenate([[base], close[:-1]])
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    return pd.DataFrame({
        "date": pd.bdate_range(start, periods=n), "open": open_, "high": high, "low": low, "close": close,
        "volume": np.full(n, 10_000.0), "source": "test",
        "fetched_at": pd.Timestamp("2021-01-01", tz="UTC"),
    })


def identity_rows(spec: list[tuple[str, bool]]) -> pd.DataFrame:
    rows = []
    for sid, delisted in spec:
        rows.append({"sid": sid, "name": sid, "first_date": pd.Timestamp("2020-01-02"),
                     "last_date": pd.Timestamp("2020-12-31"), "delisted": delisted,
                     "delist_date": pd.Timestamp("2021-01-04") if delisted else pd.NaT,
                     "delist_reason": "bankrupt" if delisted else "", "source": "test"})
    return pd.DataFrame(rows)


def shares_for(sid_years: list[int], asof_offset_days: int = 60) -> pd.DataFrame:
    """One observation per listed year, period_end Dec 31 of the previous year, asof 60 days later."""
    pe = pd.to_datetime([f"{y - 1}-12-31" for y in sid_years])
    return pd.DataFrame({"asof": pe + pd.Timedelta(days=asof_offset_days), "period_end": pe,
                         "shares": 1.0e6, "source": "sec"})


def write_raw(kind: str, sid: str, df: pd.DataFrame) -> None:
    """Write a frame the way the store would, but without business validation (type coercion only)."""
    spec = {"bars": store.BARS_SPEC, "events": store.EVENTS_SPEC, "shares": store.SHARES_SPEC}[kind]
    path = {"bars": store.bars_path, "events": store.events_path, "shares": store.shares_path}[kind](sid)
    frame = store._coerce(df, spec, kind)  # noqa: SLF001
    store._atomic_write_table(store._to_table(frame, spec), path)  # noqa: SLF001


class QATestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        p = mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(Path(self._tmp.name) / "lab_data")})
        p.start()
        self.addCleanup(p.stop)

    def build_clean_store(self) -> None:
        """Two securities, one delisted, shares for every year, a visible 4-for-1 split in AAA."""
        store.write_identity(identity_rows([("AAA", False), ("BBB", True)]))
        a = clean_bars(seed=1)
        a.loc[60:, ["open", "high", "low", "close"]] *= 0.25  # as-traded 4-for-1 split visible at row 60
        # keep the day-60 bar internally consistent (open of the new day is post-split)
        a.loc[60, "open"] = a.loc[59, "close"] * 0.25
        a.loc[60, "high"] = max(a.loc[60, ["open", "close"]]) * 1.005
        a.loc[60, "low"] = min(a.loc[60, ["open", "close"]]) * 0.995
        store.write_bars("AAA", a)
        store.write_events("AAA", pd.DataFrame({"date": [a.loc[60, "date"]], "kind": ["split"], "value": [4.0]}))
        store.write_shares("AAA", shares_for([2020]))
        store.write_bars("BBB", clean_bars(seed=2, base=20.0))
        store.write_shares("BBB", shares_for([2020]))

    def codes(self, rep: qa.QAReport, sid: str | None = None) -> set[str]:
        return {f.code for f in rep.findings if sid is None or f.sid == sid}


class TestCleanStore(QATestCase):
    def test_clean_store_is_silent_and_passes(self) -> None:
        self.build_clean_store()
        rep = qa.run_qa()
        self.assertEqual([(f.code, f.sid, f.message) for f in rep.findings], [])
        self.assertEqual(rep.exit_code, 0)
        self.assertEqual(rep.n_sids, 2)
        self.assertEqual(rep.delisted_count, 1)
        self.assertEqual(rep.shares_coverage, 1.0)
        self.assertEqual(rep.n_compared, 0)
        self.assertTrue(all(v == 0 for v in rep.check_counts.values()))

    def test_markdown_is_prominent_about_delisted_and_compared(self) -> None:
        self.build_clean_store()
        md = qa.run_qa().to_markdown()
        self.assertIn("Lab data QA: PASS", md)
        self.assertIn("**DELISTED SECURITIES: 1**", md)
        self.assertIn("**0 securities compared**", md)
        self.assertIn("survivors_only", md)

    def test_subset_of_sids(self) -> None:
        self.build_clean_store()
        write_raw("bars", "BBB", clean_bars(seed=2).assign(low=1000.0))  # break BBB only
        self.assertEqual(qa.run_qa(["AAA"]).exit_code, 0)
        self.assertEqual(qa.run_qa(["BBB"]).exit_code, 1)

    def test_unknown_sid_is_a_finding_not_an_exception(self) -> None:
        self.build_clean_store()
        rep = qa.run_qa(["AAA", "ZZZ"])
        self.assertIn("bars_unreadable", self.codes(rep, "ZZZ"))
        self.assertEqual(rep.exit_code, 1)


class TestCheck1Ohlc(QATestCase):
    def test_close_below_low_close_on_different_adjustment_basis(self) -> None:
        """Past failure (b): close adjusted (scaled), open/high/low raw => close < low."""
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        b["close"] = b["close"] * 0.6
        write_raw("bars", "BBB", b)
        rep = qa.run_qa()
        f = [x for x in rep.findings if x.code == "ohlc_inconsistent" and x.sid == "BBB"]
        self.assertEqual(len(f), 1)
        self.assertGreater(f[0].count, 100)
        self.assertEqual(rep.exit_code, 1)
        self.assertGreater(rep.check_counts[1], 0)

    def test_high_below_open_and_low_above_close(self) -> None:
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        b.loc[3, "high"] = b.loc[3, "open"] - 0.5
        b.loc[7, "low"] = b.loc[7, "close"] + 0.5
        write_raw("bars", "BBB", b)
        rep = qa.run_qa()
        f = next(x for x in rep.findings if x.code == "ohlc_inconsistent")
        self.assertEqual(f.count, 2)
        self.assertIn(str(b.loc[3, "date"].date()), f.message)


class TestCheck2Prices(QATestCase):
    def test_zero_ohl_rows_on_halt_days(self) -> None:
        """Past failure (c): halted days stored with open=high=low=0 and a positive close."""
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        halt = [10, 11, 12]
        b.loc[halt, ["open", "high", "low"]] = 0.0
        b.loc[halt, "volume"] = 0.0
        write_raw("bars", "BBB", b)
        rep = qa.run_qa()
        c = rep.counts
        self.assertEqual(c["nonpositive_or_nan_price"], 3)
        self.assertEqual(c["ohlc_inconsistent"], 3)
        self.assertEqual(rep.exit_code, 1)

    def test_nan_and_negative_prices_and_volume(self) -> None:
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        b.loc[2, "open"] = np.nan
        b.loc[4, "close"] = -1.0
        b.loc[6, "volume"] = -5.0
        b.loc[8, "volume"] = np.nan
        write_raw("bars", "BBB", b)
        rep = qa.run_qa()
        self.assertEqual(rep.counts["nonpositive_or_nan_price"], 2)
        self.assertEqual(rep.counts["negative_or_nan_volume"], 2)
        self.assertEqual(rep.exit_code, 1)

    def test_zero_volume_flat_bars_counted_but_not_errors(self) -> None:
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        for i in (5, 6):
            b.loc[i, ["open", "high", "low", "close"]] = 20.0
            b.loc[i, "volume"] = 0.0
        write_raw("bars", "BBB", b)
        rep = qa.run_qa()
        self.assertEqual(rep.counts["zero_volume_flat_bar"], 2)
        self.assertNotIn("ohlc_inconsistent", rep.counts)
        self.assertEqual(rep.exit_code, 0)  # informational: "not tradable"
        self.assertIn("not tradable", [f for f in rep.findings if f.code == "zero_volume_flat_bar"][0].message)

    def test_zero_volume_with_range_is_not_flat(self) -> None:
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        b.loc[5, "volume"] = 0.0  # high != low
        write_raw("bars", "BBB", b)
        self.assertNotIn("zero_volume_flat_bar", qa.run_qa().counts)


class TestCheck3Splits(QATestCase):
    def split_case(self, bars: pd.DataFrame, events: pd.DataFrame) -> qa.QAReport:
        self.build_clean_store()
        write_raw("bars", "BBB", bars)
        write_raw("events", "BBB", events)
        return qa.run_qa(["BBB"])

    def test_double_split_adjustment_is_flagged(self) -> None:
        """Past failure (a): bars already split-adjusted, but a 4-for-1 split event is recorded as well."""
        b = clean_bars(seed=2, base=20.0)  # smooth: no price drop at the ex-date
        ev = pd.DataFrame({"date": [b.loc[60, "date"]], "kind": ["split"], "value": [4.0]})
        rep = self.split_case(b, ev)
        self.assertEqual(rep.counts.get("split_not_visible"), 1)
        self.assertNotIn("unexplained_jump", rep.counts)
        self.assertEqual(rep.exit_code, 1)

    def test_reverse_split_not_visible_is_flagged(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        ev = pd.DataFrame({"date": [b.loc[60, "date"]], "kind": ["split"], "value": [0.1]})
        self.assertEqual(self.split_case(b, ev).counts.get("split_not_visible"), 1)

    def test_visible_split_is_clean(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        b.loc[60:, ["open", "high", "low", "close"]] *= 0.25
        ev = pd.DataFrame({"date": [b.loc[60, "date"]], "kind": ["split"], "value": [4.0]})
        rep = self.split_case(b, ev)
        self.assertNotIn("split_not_visible", rep.counts)
        self.assertNotIn("unexplained_jump", rep.counts)

    def test_visible_reverse_split_is_clean(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        b.loc[60:, ["open", "high", "low", "close"]] *= 10.0
        ev = pd.DataFrame({"date": [b.loc[60, "date"]], "kind": ["split"], "value": [0.1]})
        rep = self.split_case(b, ev)
        self.assertNotIn("split_not_visible", rep.counts)
        self.assertNotIn("unexplained_jump", rep.counts)

    def test_split_exdate_on_non_trading_day_maps_to_next_bar(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        dates = b["date"]
        # first weekend day inside the bar range: no bar exists for it, the split applies to the next bar
        weekend = next(d + pd.Timedelta(days=1) for d in dates if d.dayofweek == 4)
        idx = int(np.searchsorted(dates.to_numpy(), np.datetime64(weekend)))
        self.assertEqual(dates[idx].dayofweek, 0)
        b.loc[idx:, ["open", "high", "low", "close"]] *= 0.25
        ev = pd.DataFrame({"date": [weekend], "kind": ["split"], "value": [4.0]})
        rep = self.split_case(b, ev)
        self.assertNotIn("split_not_visible", rep.counts)
        self.assertNotIn("unexplained_jump", rep.counts)

    def test_unexplained_jump_without_split_event(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        b.loc[60:, ["open", "high", "low", "close"]] *= 0.25  # looks like a split, but no event recorded
        rep = self.split_case(b, pd.DataFrame({"date": [], "kind": [], "value": []}))
        self.assertEqual(rep.counts.get("unexplained_jump"), 1)
        self.assertEqual(rep.exit_code, 1)

    def test_upward_jump_without_event(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        b.loc[30:, ["open", "high", "low", "close"]] *= 1.8
        rep = self.split_case(b, pd.DataFrame({"date": [], "kind": [], "value": []}))
        self.assertEqual(rep.counts.get("unexplained_jump"), 1)

    def test_dividends_never_explain_a_jump(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        b.loc[60:, ["open", "high", "low", "close"]] *= 0.25
        ev = pd.DataFrame({"date": [b.loc[60, "date"]], "kind": ["dividend"], "value": [1.0]})
        self.assertEqual(self.split_case(b, ev).counts.get("unexplained_jump"), 1)

    def test_moves_below_threshold_are_silent(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        b.loc[40:, ["open", "high", "low", "close"]] *= 1.45  # +45 % < 50 %
        rep = self.split_case(b, pd.DataFrame({"date": [], "kind": [], "value": []}))
        self.assertNotIn("unexplained_jump", rep.counts)

    def test_split_outside_bar_range_is_ignored(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        ev = pd.DataFrame({"date": pd.to_datetime(["2015-01-05", "2030-01-02"]), "kind": ["split", "split"],
                           "value": [2.0, 2.0]})
        rep = self.split_case(b, ev)
        self.assertNotIn("split_not_visible", rep.counts)

    def test_two_splits_same_bar_multiply(self) -> None:
        b = clean_bars(seed=2, base=20.0)
        b.loc[60:, ["open", "high", "low", "close"]] *= 1.0 / 6.0  # 2 x 3 on the same ex-date
        d = b.loc[60, "date"]
        ev = pd.DataFrame({"date": [d, d], "kind": ["split", "split"], "value": [2.0, 3.0]})
        # two rows with same (date, kind) would be rejected by the writer, so write raw
        rep = self.split_case(b, ev)
        self.assertNotIn("split_not_visible", rep.counts)

    def test_unreadable_events_is_a_finding(self) -> None:
        self.build_clean_store()
        store.events_path("BBB").parent.mkdir(parents=True, exist_ok=True)
        store.events_path("BBB").write_bytes(b"junk")
        rep = qa.run_qa()
        self.assertIn("events_unreadable", self.codes(rep, "BBB"))
        self.assertEqual(rep.exit_code, 1)


class TestCheck4Dates(QATestCase):
    def test_duplicate_dates(self) -> None:
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        write_raw("bars", "BBB", pd.concat([b, b.iloc[[10]]], ignore_index=True).sort_values("date", kind="stable"))
        rep = qa.run_qa()
        self.assertEqual(rep.counts["duplicate_dates"], 1)
        self.assertEqual(rep.exit_code, 1)

    def test_unsorted_dates(self) -> None:
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        b = pd.concat([b.iloc[10:20], b.iloc[:10], b.iloc[20:]], ignore_index=True)
        write_raw("bars", "BBB", b)
        rep = qa.run_qa()
        self.assertEqual(rep.counts["unsorted_dates"], 1)
        self.assertNotIn("duplicate_dates", rep.counts)
        self.assertEqual(rep.exit_code, 1)

    def test_unsorted_does_not_cause_false_jump_findings(self) -> None:
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        write_raw("bars", "BBB", pd.concat([b.iloc[10:20], b.iloc[:10], b.iloc[20:]], ignore_index=True))
        self.assertNotIn("unexplained_jump", qa.run_qa().counts)

    def test_gap_longer_than_10_business_days(self) -> None:
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        b = b.drop(index=range(40, 52)).reset_index(drop=True)  # 12 missing weekdays
        write_raw("bars", "BBB", b)
        rep = qa.run_qa()
        self.assertEqual(rep.counts["gap_over_10_bdays"], 1)
        self.assertEqual(rep.exit_code, 0)  # warning only

    def test_gap_of_exactly_10_business_days_is_silent(self) -> None:
        self.build_clean_store()
        b = clean_bars(seed=2, base=20.0)
        b = b.drop(index=range(40, 50)).reset_index(drop=True)  # 10 missing weekdays
        write_raw("bars", "BBB", b)
        self.assertNotIn("gap_over_10_bdays", qa.run_qa().counts)


class TestCheck5Delisted(QATestCase):
    def test_zero_delisted_is_failure(self) -> None:
        store.write_identity(identity_rows([("AAA", False), ("BBB", False)]))
        store.write_bars("AAA", clean_bars(seed=1))
        store.write_bars("BBB", clean_bars(seed=2))
        rep = qa.run_qa()
        self.assertEqual(rep.delisted_count, 0)
        self.assertIn("no_delisted", self.codes(rep))
        self.assertEqual(rep.exit_code, 1)
        md = rep.to_markdown()
        self.assertIn("**DELISTED SECURITIES: 0**", md)
        self.assertIn("survivors-only", md)
        self.assertIn("Lab data QA: FAIL", md)

    def test_delisted_count_uses_whole_identity_even_for_subset(self) -> None:
        self.build_clean_store()
        rep = qa.run_qa(["AAA"])  # AAA itself is not delisted, BBB is
        self.assertEqual(rep.delisted_count, 1)
        self.assertNotIn("no_delisted", self.codes(rep))

    def test_identity_missing_is_failure(self) -> None:
        store.write_bars("AAA", clean_bars(seed=1))
        rep = qa.run_qa()
        self.assertIn("identity_unavailable", self.codes(rep))
        self.assertEqual(rep.exit_code, 1)

    def test_bars_without_identity_row_warns(self) -> None:
        self.build_clean_store()
        store.write_bars("CCC", clean_bars(seed=3))
        rep = qa.run_qa()
        self.assertIn("bars_without_identity", self.codes(rep))
        self.assertEqual(rep.exit_code, 0)

    def test_no_bars_at_all_is_failure(self) -> None:
        store.write_identity(identity_rows([("AAA", True)]))
        rep = qa.run_qa()
        self.assertIn("no_bars", self.codes(rep))
        self.assertEqual(rep.exit_code, 1)
        (Path(store.identity_path()).parent / "bars").mkdir()
        self.assertIn("no_bars", self.codes(qa.run_qa()))


class TestCheck6Shares(QATestCase):
    def test_coverage_fraction(self) -> None:
        store.write_identity(identity_rows([("AAA", False), ("BBB", True)]))
        a = clean_bars(n=600, start="2020-01-02", seed=1)  # spans 2020, 2021, 2022
        store.write_bars("AAA", a)
        store.write_bars("BBB", clean_bars(n=120, seed=2))  # spans 2020 only
        store.write_shares("AAA", shares_for([2020, 2022]))  # asof in 2020, 2022 -> 2 of 3 years
        # BBB has no shares file: 0 of 1 year
        rep = qa.run_qa()
        self.assertEqual((rep.shares_pairs_covered, rep.shares_pairs_total), (2, 4))
        self.assertAlmostEqual(rep.shares_coverage, 0.5)
        self.assertNotIn("shares_low_coverage", rep.counts)  # exactly at the 50 % threshold
        self.assertIn("50.0% (2/4)", rep.to_markdown())

    def test_low_coverage_warns(self) -> None:
        store.write_identity(identity_rows([("AAA", False), ("BBB", True)]))
        store.write_bars("AAA", clean_bars(seed=1))
        store.write_bars("BBB", clean_bars(seed=2))
        rep = qa.run_qa()
        self.assertEqual(rep.shares_coverage, 0.0)
        self.assertIn("shares_low_coverage", rep.counts)
        self.assertEqual(rep.exit_code, 0)

    def test_asof_before_period_end_is_flagged(self) -> None:
        self.build_clean_store()
        bad = shares_for([2020])
        bad.loc[0, "asof"] = pd.Timestamp("2019-06-30")  # earlier than period_end 2019-12-31
        write_raw("shares", "BBB", bad)
        rep = qa.run_qa()
        self.assertEqual(rep.counts["shares_asof_before_period_end"], 1)
        self.assertEqual(rep.exit_code, 1)

    def test_asof_equal_period_end_is_allowed(self) -> None:
        self.build_clean_store()
        ok = shares_for([2020])
        ok["asof"] = ok["period_end"]
        write_raw("shares", "BBB", ok)
        self.assertNotIn("shares_asof_before_period_end", qa.run_qa().counts)


class TestCheck7Compare(QATestCase):
    def test_compare_bars_fraction(self) -> None:
        a = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=4), "close": [100.0, 100.0, 100.0, 100.0]})
        b = a.copy()
        self.assertEqual(qa.compare_bars(a, b), 0.0)
        b.loc[1, "close"] = 101.0  # 1 % off
        self.assertEqual(qa.compare_bars(a, b), 0.25)
        self.assertEqual(qa.compare_bars(a, b, tol=0.02), 0.0)
        b.loc[1, "close"] = 100.4  # 0.4 % < 0.5 %
        self.assertEqual(qa.compare_bars(a, b), 0.0)

    def test_compare_bars_only_common_dates_and_nan_counts_as_mismatch(self) -> None:
        a = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=4), "close": [1.0, 1.0, np.nan, 1.0]})
        b = pd.DataFrame({"date": pd.bdate_range("2020-01-03", periods=4), "close": [1.0, 1.0, 1.0, 1.0]})
        # common dates: Jan 3 (a=nan) and Jan 6 (a=1.0)
        self.assertEqual(qa.compare_bars(a, b), 0.5)

    def test_compare_bars_errors(self) -> None:
        a = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=3), "close": 1.0})
        far = pd.DataFrame({"date": pd.bdate_range("2021-01-01", periods=3), "close": 1.0})
        with self.assertRaises(StoreError):
            qa.compare_bars(a, far)
        with self.assertRaises(StoreError):
            qa.compare_bars(a, pd.concat([a, a]))
        with self.assertRaises(StoreError):
            qa.compare_bars(a, a.drop(columns=["close"]))
        with self.assertRaises(StoreError):
            qa.compare_bars(a, a, tol=-1)

    def test_run_qa_with_alt_source_counts_compared(self) -> None:
        self.build_clean_store()
        alt_bars = {"AAA": store.read_bars("AAA")[["date", "close"]],
                    "BBB": store.read_bars("BBB")[["date", "close"]].assign(close=lambda d: d["close"] * 1.2)}
        rep = qa.run_qa(alt_source=lambda sid: alt_bars.get(sid))
        self.assertEqual(rep.n_compared, 2)
        self.assertEqual(rep.compare_fractions["AAA"], 0.0)
        self.assertEqual(rep.compare_fractions["BBB"], 1.0)
        self.assertEqual(self.codes(rep), {"cross_source_mismatch"})
        self.assertEqual(rep.exit_code, 0)  # warning
        self.assertIn("**2 securities compared**", rep.to_markdown())

    def test_alt_source_without_data_counts_zero(self) -> None:
        self.build_clean_store()
        rep = qa.run_qa(alt_source=lambda sid: None)
        self.assertEqual(rep.n_compared, 0)
        self.assertIn("**0 securities compared**", rep.to_markdown())

    def test_alt_source_without_overlap_is_a_finding(self) -> None:
        self.build_clean_store()
        far = pd.DataFrame({"date": pd.bdate_range("2000-01-03", periods=5), "close": 1.0})
        rep = qa.run_qa(["AAA"], alt_source=lambda sid: far)
        self.assertIn("cross_source_no_overlap", self.codes(rep))
        self.assertEqual(rep.n_compared, 1)


class TestReport(QATestCase):
    def test_exit_code_only_from_errors(self) -> None:
        rep = qa.QAReport(findings=[qa.Finding("gap_over_10_bdays", "A", 1, "x"),
                                    qa.Finding("zero_volume_flat_bar", "A", 3, "y")])
        self.assertEqual(rep.exit_code, 0)
        rep.findings.append(qa.Finding("ohlc_inconsistent", "A", 1, "z"))
        self.assertEqual(rep.exit_code, 1)
        self.assertEqual(rep.check_counts[1], 1)
        self.assertEqual(rep.check_counts[2], 3)

    def test_every_check_has_a_row_and_zero_delisted_banner_on_empty_report(self) -> None:
        md = qa.QAReport().to_markdown()
        for i in range(8):
            self.assertIn(f"| {i} |", md)
        self.assertIn("**DELISTED SECURITIES: 0**", md)

    def test_markdown_states_truncation(self) -> None:
        rep = qa.QAReport(findings=[qa.Finding("ohlc_inconsistent", f"S{i}", 1, "m|x") for i in range(qa.MAX_MD_FINDINGS + 7)])
        md = rep.to_markdown()
        self.assertIn("7 further findings omitted", md)
        self.assertNotIn("m|x", md)  # pipes in details are escaped so the table stays intact

    def test_findings_have_valid_codes(self) -> None:
        self.assertEqual({v[1] for v in qa.CHECK_SEVERITY.values()} - {"error", "warn", "info"}, set())
        self.assertEqual({v[0] for v in qa.CHECK_SEVERITY.values()}, set(range(8)))

    def test_cli_main_returns_exit_code(self) -> None:
        self.build_clean_store()
        with mock.patch("sys.stdout") as out:
            self.assertEqual(qa.main([]), 0)
        self.assertTrue(out.write.called)


if __name__ == "__main__":
    unittest.main()
