"""Unit tests for the pure parsing helpers of lab.macro.collect_fx_extra (no network)."""
import unittest

import numpy as np
import pandas as pd

from lab.macro import collect_fx_extra as cx

BIS_BULK = """\
STRUCTURE,STRUCTURE_ID,ACTION,FREQ:Frequency,EER_TYPE:Type,EER_BASKET:Basket,REF_AREA:Reference area,TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value
dataflow,BIS:WS_EER(1.0),I,M: Monthly,R: Real,B: Broad (64 economies),US: United States,2024-01,101.5
dataflow,BIS:WS_EER(1.0),I,M: Monthly,R: Real,B: Broad (64 economies),US: United States,2024-02,NaN
dataflow,BIS:WS_EER(1.0),I,M: Monthly,N: Nominal,B: Broad (64 economies),US: United States,2024-01,99.0
dataflow,BIS:WS_EER(1.0),I,M: Monthly,N: Nominal,"N: Narrow (27 economies)",US: United States,2024-01,98.0
dataflow,BIS:WS_EER(1.0),I,D: Daily,N: Nominal,B: Broad (64 economies),US: United States,2024-01-02,99.5
dataflow,BIS:WS_EER(1.0),I,A: Annual,N: Nominal,B: Broad (64 economies),US: United States,2024,97.0
dataflow,BIS:WS_EER(1.0),I,M: Monthly,R: Real,B: Broad (64 economies),FR: France,2024-01,100.0
dataflow,BIS:WS_EER(1.0),I,M: Monthly,R: Real,B: Broad (64 economies),XM: Euro area,2024-01,
short,row
"""

OECD = """\
DATAFLOW,REF_AREA,FREQ,MEASURE,UNIT_MEASURE,TIME_PERIOD,OBS_VALUE,OBS_STATUS
X,USA,M,IRLT,PA,2024-02,4.2,A
X,USA,M,IRLT,PA,2024-01,4.1,A
X,USA,M,SHARE,IX,2024-01,150.5,A
X,USA,Q,IRLT,PA,2024-Q1,4.15,A
X,JPN,M,IRLT,PA,2024-01,,M
X,JPN,M,IRLT,PA,2024-02,NaN,A
X,JPN,M,IRLT,PA,2024-03,-0.05,A
"""


def yahoo_payload(ts, close, tz="Asia/Tokyo", gran="1d"):
    return {"chart": {"error": None, "result": [{
        "meta": {"currency": "JPY", "exchangeTimezoneName": tz, "longName": "Idx",
                 "dataGranularity": gran},
        "timestamp": ts, "indicators": {"quote": [{"close": close}]}}]}}


class PeriodTests(unittest.TestCase):
    def test_period_to_date(self):
        self.assertEqual(cx.period_to_date("2024-03"), "2024-03-01")
        self.assertEqual(cx.period_to_date("2024-Q1"), "2024-01-01")
        self.assertEqual(cx.period_to_date("2024-Q4"), "2024-10-01")
        self.assertEqual(cx.period_to_date("1999"), "1999-01-01")
        self.assertEqual(cx.period_to_date(" 2024-03-15 "), "2024-03-15")

    def test_period_to_date_rejects_garbage(self):
        for bad in ["2024-13", "2024-Q5", "2024-W05", "", "24-01", "2024-02-30"]:
            with self.assertRaises(ValueError, msg=bad):
                cx.period_to_date(bad)

    def test_series_frame_sorts_and_dedups(self):
        df = cx.series_frame([("2024-02", 2.0), ("2024-01", 1.0), ("2024-02", 3.0)], "value")
        self.assertEqual(list(df.columns), ["period", "value"])
        self.assertEqual(df["value"].tolist(), [1.0, 3.0])
        self.assertEqual(str(df["period"].dtype), "datetime64[s]")
        self.assertEqual(df["period"].iloc[1], pd.Timestamp("2024-02-01"))

    def test_series_frame_empty(self):
        df = cx.series_frame([], "value", key="date")
        self.assertEqual(list(df.columns), ["date", "value"])
        self.assertEqual(len(df), 0)

    def test_merge_columns_outer(self):
        r = cx.series_frame([("2024-01", 1.0), ("2024-02", 2.0)], "reer")
        n = cx.series_frame([("2024-02", 20.0), ("2024-03", 30.0)], "neer")
        m = cx.merge_columns({"reer": r, "neer": n})
        self.assertEqual(list(m.columns), ["period", "reer", "neer"])
        self.assertEqual(len(m), 3)
        self.assertTrue(np.isnan(m["neer"].iloc[0]) and np.isnan(m["reer"].iloc[2]))
        self.assertEqual(m["reer"].iloc[1], 2.0)

    def test_merge_columns_missing_frame_gives_nan_column(self):
        r = cx.series_frame([("2024-01", 1.0)], "a")
        m = cx.merge_columns({"a": r, "b": cx.series_frame([], "b")})
        self.assertEqual(list(m.columns), ["period", "a", "b"])
        self.assertTrue(np.isnan(m["b"].iloc[0]))
        self.assertEqual(len(cx.merge_columns({"a": None, "b": None})), 0)


class BisTests(unittest.TestCase):
    def parse(self, **kw):
        return cx.parse_bis_keyed(BIS_BULK.splitlines(), "REF_AREA", {"US", "XM"}, **kw)

    def test_keys_and_filters(self):
        data, dropped = self.parse(filters={"FREQ": {"M", "D"}},
                                   key_cols=("FREQ", "EER_TYPE", "EER_BASKET"))
        self.assertEqual(data[("US", "M", "R", "B")], [("2024-01", 101.5)])
        self.assertEqual(data[("US", "M", "N", "B")], [("2024-01", 99.0)])
        self.assertEqual(data[("US", "M", "N", "N")], [("2024-01", 98.0)])
        self.assertEqual(data[("US", "D", "N", "B")], [("2024-01-02", 99.5)])
        self.assertNotIn(("US", "A", "N", "B"), data)          # annual filtered out
        self.assertFalse(any(k[0] == "FR" for k in data))      # area not wanted
        self.assertFalse(any(k[0] == "XM" for k in data))      # only an empty value
        self.assertEqual(dropped, 2)                           # NaN + empty

    def test_no_key_cols(self):
        data, _ = self.parse(filters={"FREQ": {"M"}, "EER_TYPE": {"R"}, "EER_BASKET": {"B"}})
        self.assertEqual(data, {("US",): [("2024-01", 101.5)]})

    def test_missing_column_raises(self):
        with self.assertRaises(ValueError):
            cx.parse_bis_keyed(BIS_BULK.splitlines(), "BORROWERS_CTY", {"US"}, {})

    def test_empty_input(self):
        self.assertEqual(cx.parse_bis_keyed([], "REF_AREA", {"US"}, {}), ({}, 0))


class OecdTests(unittest.TestCase):
    def test_parse_keyed(self):
        d = cx.parse_oecd_keyed(OECD, ("MEASURE",), freq="M")
        self.assertEqual(d[("USA", "IRLT")], [("2024-02", 4.2), ("2024-01", 4.1)])
        self.assertEqual(d[("USA", "SHARE")], [("2024-01", 150.5)])
        self.assertEqual(d[("JPN", "IRLT")], [("2024-03", -0.05)])   # empty and NaN skipped
        df = cx.series_frame(d[("USA", "IRLT")], "value")
        self.assertEqual(df["value"].tolist(), [4.1, 4.2])

    def test_quarterly(self):
        d = cx.parse_oecd_keyed(OECD, (), freq="Q")
        self.assertEqual(d, {("USA",): [("2024-Q1", 4.15)]})


class YahooTests(unittest.TestCase):
    def test_exchange_timezone_date_and_nulls(self):
        # 2024-01-04 00:00 UTC = 09:00 Tokyo same day; 2024-01-04 16:00 UTC = 01:00 Tokyo next day
        ts = [1704326400, 1704384000, 1704470400]
        df, meta = cx.parse_yahoo_close(yahoo_payload(ts, [100.0, None, 102.0]), "^X")
        self.assertEqual([str(d.date()) for d in df["date"]], ["2024-01-04", "2024-01-06"])
        self.assertEqual(df["close"].tolist(), [100.0, 102.0])
        self.assertEqual(meta["currency"], "JPY")
        self.assertEqual(meta["granularity"], "1d")
        df2, _ = cx.parse_yahoo_close(yahoo_payload([1704384000], [5.0]), "^X")
        self.assertEqual(str(df2["date"].iloc[0].date()), "2024-01-05")

    def test_negative_timestamp(self):
        df, _ = cx.parse_yahoo_close(yahoo_payload([-1325583000], [17.66], tz="America/New_York"), "^G")
        self.assertEqual(str(df["date"].iloc[0].date()), "1927-12-30")

    def test_duplicate_dates_keep_last(self):
        df, _ = cx.parse_yahoo_close(yahoo_payload([1704326400, 1704330000], [1.0, 2.0]), "^X")
        self.assertEqual(df["close"].tolist(), [2.0])

    def test_errors(self):
        with self.assertRaises(ValueError):
            cx.parse_yahoo_close({"chart": {"error": {"code": "Not Found"}, "result": None}}, "^X")
        with self.assertRaises(ValueError):
            cx.parse_yahoo_close({"chart": {"error": None, "result": []}}, "^X")
        with self.assertRaises(ValueError):
            cx.parse_yahoo_close(yahoo_payload([1, 2], [1.0]), "^X")

    def test_no_timestamp_key_gives_empty_frame(self):
        p = {"chart": {"error": None, "result": [{"meta": {}, "indicators": {"quote": [{}]}}]}}
        df, meta = cx.parse_yahoo_close(p, "^X")
        self.assertEqual(len(df), 0)
        self.assertEqual(meta["tz"], "UTC")

    def test_pick_longest(self):
        def f(first, n):
            return pd.DataFrame({"date": pd.date_range(first, periods=n), "close": 1.0})
        self.assertEqual(cx.pick_longest([("A", f("2007-01-01", 300)), ("B", f("1990-01-01", 300))]), "B")
        self.assertEqual(cx.pick_longest([("A", f("2007-01-01", 300)), ("B", f("1990-01-01", 5))]), "A")
        self.assertEqual(cx.pick_longest([("A", f("2000-01-01", 300)), ("B", f("2000-01-01", 400))]), "A")
        self.assertIsNone(cx.pick_longest([("A", None), ("B", f("1990-01-01", 1))]))
        self.assertIsNone(cx.pick_longest([]))


class QaFactTests(unittest.TestCase):
    def test_missing_periods_monthly(self):
        n, first = cx.missing_periods(["2024-01-01", "2024-02-01", "2024-05-01"], 1)
        self.assertEqual((n, first), (2, "2024-03-01"))
        self.assertEqual(cx.missing_periods(["2024-01-01"], 1), (0, None))

    def test_missing_periods_quarterly(self):
        n, first = cx.missing_periods(["2023-10-01", "2024-01-01", "2024-07-01"], 3)
        self.assertEqual((n, first), (1, "2024-04-01"))
        self.assertEqual(cx.missing_periods(["2023-10-01", "2024-01-01"], 3), (0, None))

    def test_daily_gap_facts(self):
        n, longest, span = cx.daily_gap_facts(["2024-01-01", "2024-01-02", "2024-01-20", "2024-01-22"])
        self.assertEqual((n, longest), (1, 18))
        self.assertEqual(span, "2024-01-02 -> 2024-01-20")
        self.assertEqual(cx.daily_gap_facts(["2024-01-01"]), (0, 0, "-"))

    def test_level_facts(self):
        s = cx.level_facts([100.0, 100.0, 100.0, 1.0, float("nan"), -2.0, 3.0])
        self.assertEqual(s["non_finite"], 1)
        self.assertEqual(s["non_positive"], 1)
        self.assertEqual(s["n_jumps"], 2)           # 100 -> 1 and 1 -> 3 among positive values
        self.assertEqual(s["longest_flat"], 3)
        self.assertEqual((s["min"], s["max"]), (-2.0, 100.0))
        e = cx.level_facts([])
        self.assertIsNone(e["min"])
        self.assertEqual(e["longest_flat"], 0)

    def test_dataset_failed_is_strictly_more_than_half(self):
        self.assertFalse(cx.dataset_failed(27, 7))
        self.assertFalse(cx.dataset_failed(10, 5))
        self.assertTrue(cx.dataset_failed(10, 6))
        self.assertTrue(cx.dataset_failed(27, 14))
        self.assertFalse(cx.dataset_failed(0, 0))

    def test_static_tables_cover_27_areas(self):
        self.assertEqual(len(cx.CCYS), 27)
        self.assertEqual(set(cx.EQUITY_CANDIDATES), set(cx.CCYS))
        self.assertEqual(set(cx.OECD_AREA), set(cx.CCYS))
        self.assertEqual(len(cx.GLOBAL_SYMBOLS), 11)


if __name__ == "__main__":
    unittest.main()
