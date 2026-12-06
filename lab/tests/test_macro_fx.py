"""Unit tests for lab.macro.collect_fx pure parsing / convention functions (no network)."""
import io
import unittest

import numpy as np
import pandas as pd

from lab.macro import collect_fx as cf

BULK = '''STRUCTURE,STRUCTURE_ID,ACTION,FREQ:Frequency,REF_AREA:Reference area,CURRENCY:Currency,COLLECTION:Collection,TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value,TITLE:Title
dataflow,BIS:WS_XRU(1.0): US dollar exchange rates,I,D: Daily,JP: Japan,JPY: Yen,A: Average of observations through period,2024-01-02,141.5,"Title, with comma"
dataflow,BIS:WS_XRU(1.0): US dollar exchange rates,I,D: Daily,JP: Japan,JPY: Yen,A: Average of observations through period,2024-01-03,NaN,x
dataflow,BIS:WS_XRU(1.0): US dollar exchange rates,I,D: Daily,JP: Japan,JPY: Yen,E: End of period,2024-01-04,999,x
dataflow,BIS:WS_XRU(1.0): US dollar exchange rates,I,M: Monthly,JP: Japan,JPY: Yen,A: Average of observations through period,2024-01,140,x
dataflow,BIS:WS_XRU(1.0): US dollar exchange rates,I,D: Daily,XM: Euro area,EUR: Euro,A: Average of observations through period,2024-01-02,0.91,x
dataflow,BIS:WS_XRU(1.0): US dollar exchange rates,I,D: Daily,ML: Mali,XOF: CFA franc,A: Average of observations through period,2024-01-02,600,x
dataflow,BIS:WS_XRU(1.0): US dollar exchange rates,I,D: Daily,JP: Japan,JPY: Yen,A: Average of observations through period,2024-01-05,,x
'''
API = '''FREQ,REF_AREA,CURRENCY,COLLECTION,UNIT_MULT,TITLE,TIME_PERIOD,OBS_VALUE,OBS_STATUS
D,JP,JPY,A,0,t,2026-11-02,157.899429,A
D,JP,JPY,A,0,t,2026-11-03,158.287861,A
'''
CBPOL = '''STRUCTURE,STRUCTURE_ID,ACTION,FREQ:Frequency,REF_AREA:Reference area,TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value,UNIT_MEASURE:Unit of measure,COMPILATION:Compilation
dataflow,BIS:WS_CBPOL(1.0): Central bank policy rates,I,D: Daily,US: United States,2024-01-01,5.375,368: Per cent per year,"note, with: colon and comma"
dataflow,BIS:WS_CBPOL(1.0): Central bank policy rates,I,D: Daily,US: United States,2024-01-02,5.375,368: Per cent per year,n
dataflow,BIS:WS_CBPOL(1.0): Central bank policy rates,I,M: Monthly,US: United States,2024-01,5.375,368: Per cent per year,n
'''


class TestBisParse(unittest.TestCase):
    def test_bulk_format_filters(self):
        data, missing = cf.parse_bis_flat(io.StringIO(BULK), {"JP", "XM"}, "D", "A")
        self.assertEqual(data["JP"], [("2024-01-02", 141.5)])        # NaN, blank, E and M dropped
        self.assertEqual(missing["JP"], 2)
        self.assertEqual(data["XM"], [("2024-01-02", 0.91)])
        self.assertNotIn("ML", data)

    def test_api_format(self):
        data, missing = cf.parse_bis_flat(io.StringIO(API), {"JP"}, "D", "A")
        self.assertEqual(len(data["JP"]), 2)
        self.assertAlmostEqual(data["JP"][1][1], 158.287861)
        self.assertEqual(missing, {})

    def test_policy_rate_no_collection_column(self):
        data, _ = cf.parse_bis_flat(io.StringIO(CBPOL), {"US"}, "D", None)
        self.assertEqual(data["US"], [("2024-01-01", 5.375), ("2024-01-02", 5.375)])

    def test_missing_column_raises(self):
        with self.assertRaises(ValueError):
            cf.parse_bis_flat(io.StringIO("A,B\n1,2\n"), {"JP"})

    def test_empty_input(self):
        self.assertEqual(cf.parse_bis_flat(io.StringIO(""), {"JP"}), ({}, {}))

    def test_series_frame_sorted_dedup(self):
        df = cf.series_frame([("2024-01-03", 2.0), ("2024-01-02", 1.0), ("2024-01-03", 3.0)], "ccy_per_usd")
        self.assertEqual(list(df.columns), ["date", "ccy_per_usd"])
        self.assertEqual(df["ccy_per_usd"].tolist(), [1.0, 3.0])
        self.assertTrue(str(df["date"].dtype).startswith("datetime64"))
        self.assertEqual(len(cf.series_frame([], "rate")), 0)


class TestConvention(unittest.TestCase):
    def test_not_inverted_is_identity(self):
        np.testing.assert_allclose(cf.yahoo_to_ccy_per_usd([150.0, 151.0], False), [150.0, 151.0])

    def test_inverted(self):
        out = cf.yahoo_to_ccy_per_usd([1.25, 0.0, np.nan], True)
        self.assertAlmostEqual(out[0], 0.8)
        self.assertTrue(np.isnan(out[1]) and np.isnan(out[2]))

    def test_symbol_map_is_ccy_per_usd(self):
        self.assertEqual(set(cf.YAHOO_SYMBOL), set(cf.UNIVERSE))
        for ccy, (sym, inv) in cf.YAHOO_SYMBOL.items():
            self.assertEqual(sym, f"{ccy}=X")
            self.assertFalse(inv)

    def test_universe_fixed(self):
        self.assertEqual(cf.G10, ["EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK"])
        self.assertEqual(len(cf.EM), 17)
        self.assertTrue(set(cf.UNIVERSE) <= set(cf.BIS_AREA))
        self.assertEqual(cf.BIS_AREA["EUR"], "XM")


def _chart(ts, o, h, l, c):
    return {"chart": {"error": None, "result": [{
        "meta": {}, "timestamp": ts,
        "indicators": {"quote": [{"open": o, "high": h, "low": l, "close": c}]}}]}}


class TestYahooParse(unittest.TestCase):
    def test_basic_and_london_date(self):
        # 2024-01-02 00:00 UTC (GMT) ; 2024-07-01 23:00 UTC == 2024-07-02 00:00 BST ; null-close row
        ts = [1704153600, 1719874800, 1719961200]
        df = cf.parse_yahoo_chart(_chart(ts, [1, 2, 3], [1.5, 2.5, 3.5], [0.5, 1.5, 2.5], [1.2, 2.2, None]), "JPY=X")
        self.assertEqual([str(d.date()) for d in df["date"]], ["2024-01-02", "2024-07-02"])
        self.assertEqual(df["ccy_per_usd"].tolist(), [1.2, 2.2])
        self.assertEqual(list(df.columns), ["date", "open", "high", "low", "close", "ccy_per_usd", "symbol"])

    def test_inverted_keeps_raw(self):
        df = cf.parse_yahoo_chart(_chart([1704153600], [1.25], [1.3], [1.2], [1.25]), "EURUSD=X", inverted=True)
        self.assertEqual(df["close"].iloc[0], 1.25)
        self.assertAlmostEqual(df["ccy_per_usd"].iloc[0], 0.8)

    def test_duplicate_date_keeps_last(self):
        df = cf.parse_yahoo_chart(_chart([1704153600, 1704160000], [1, 2], [1, 2], [1, 2], [1, 2]), "X")
        self.assertEqual(df["close"].tolist(), [2.0])

    def test_errors(self):
        with self.assertRaises(ValueError):
            cf.parse_yahoo_chart({"chart": {"error": {"code": "Not Found"}, "result": None}}, "X")
        with self.assertRaises(ValueError):
            cf.parse_yahoo_chart({"chart": {"error": None, "result": []}}, "X")
        with self.assertRaises(ValueError):
            cf.parse_yahoo_chart(_chart([1, 2], [1], [1], [1], [1]), "X")


class TestOecd(unittest.TestCase):
    def test_parse(self):
        txt = ("DATAFLOW,REF_AREA,FREQ,MEASURE,TIME_PERIOD,OBS_VALUE\n"
               "x,USA,M,IR3TIB,2024-02,5.22\nx,USA,M,IR3TIB,2024-01,5.3\n"
               "x,JPN,M,IR3TIB,2024-01,\nx,JPN,Q,IR3TIB,2024-Q1,1\n")
        out = cf.parse_oecd_csv(txt)
        self.assertEqual(list(out), ["USA"])
        self.assertEqual([str(d.date()) for d in out["USA"]["date"]], ["2024-01-01", "2024-02-01"])
        self.assertEqual(out["USA"]["rate"].tolist(), [5.3, 5.22])


class TestQaHelpers(unittest.TestCase):
    def test_gap_stats(self):
        # Mon 1 Jan .. Fri 5 Jan 2024, then Mon 15 Jan (10-day gap, 5 weekdays missing), dup
        d = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-15", "2024-01-15"]
        g = cf.gap_stats(d)
        self.assertEqual(g["n_gaps"], 1)
        self.assertEqual(g["longest_gap_days"], 10)
        self.assertEqual((g["longest_gap_from"], g["longest_gap_to"]), ("2024-01-05", "2024-01-15"))
        self.assertEqual(g["missing_weekdays"], 5)
        self.assertEqual(g["duplicates"], 1)

    def test_gap_stats_weekend_only(self):
        g = cf.gap_stats(["2024-01-05", "2024-01-08", "2024-01-09"])
        self.assertEqual((g["n_gaps"], g["missing_weekdays"]), (0, 0))
        self.assertEqual(cf.gap_stats(["2024-01-05"])["n_gaps"], 0)

    def test_value_sanity(self):
        s = cf.value_sanity([1.0, 1.01, 2.0, -1.0, np.nan, 0.0])
        self.assertEqual((s["n"], s["non_finite"], s["non_positive"]), (6, 1, 2))
        self.assertEqual((s["min"], s["max"]), (-1.0, 2.0))
        self.assertEqual(s["n_jumps"], 1)

    def test_median_abs_rel_diff(self):
        a = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]), "x": [1.0, 1.1, 5.0]})
        b = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]), "y": [1.0, 5.0, 1.0]})
        n, m = cf.median_abs_rel_diff(a, b, "x", "y")
        self.assertEqual(n, 2)
        self.assertAlmostEqual(m, 0.05)
        self.assertEqual(cf.median_abs_rel_diff(a.iloc[:1], b, "x", "y"), (0, None))


if __name__ == "__main__":
    unittest.main()
