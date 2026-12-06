"""Tests for lab.collectors.ads_ratio (synthetic only: fake fetcher, temp data dir, no network)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from lab import store
from lab.collectors import ads_ratio as ar

DEI = "dei:EntityCommonStockSharesOutstanding"
CSO = "us-gaap:CommonStockSharesOutstanding"
WA = "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic"


def frame(rows):
    return pd.DataFrame({"asof": pd.to_datetime([r[0] for r in rows]), "period_end": pd.to_datetime([r[1] for r in rows]),
                         "shares": [float(r[2]) for r in rows], "source": [r[3] for r in rows]})


class PureTests(unittest.TestCase):
    def test_looks_foreign(self):
        for n in ("BEONE MEDICINES LTD.", "ZAI LAB LIMITED", "Akari Therapeutics Plc", "Sea S.A.", "Prosus N.V.",
                  "Foo Holdings Ltd", "Bar AG", "Baz SE", "X ADR"):
            self.assertTrue(ar.looks_foreign(n), n)
        for n in ("CME Group Inc.", "Interactive Brokers Group, Inc.", "Affirm Holdings, Inc.", "FOX CORPORATION",
                  "Alphabet Inc.", "", "SEAGATE TECHNOLOGY"):
            self.assertFalse(ar.looks_foreign(n), n)

    def test_match_ads_ratio(self):
        self.assertEqual(ar.match_ads_ratio(12.65), 13.0)
        self.assertEqual(ar.match_ads_ratio(0.52), 0.5)
        self.assertEqual(ar.match_ads_ratio(0.26), 0.25)
        self.assertEqual(ar.match_ads_ratio(4.1), 4.0)
        self.assertIsNone(ar.match_ads_ratio(7.0))          # 6 and 8 are both > 6 % away
        self.assertIsNone(ar.match_ads_ratio(39000))      # the table stops at 2000
        self.assertEqual(ar.match_ads_ratio(1990), 2000.0)
        self.assertIsNone(ar.match_ads_ratio(2.2))          # 10 % off 2

    def test_classify_boundaries(self):
        self.assertEqual(ar.classify(0.8, "Foo Inc"), ("consistent", 1.0))
        self.assertEqual(ar.classify(1.25, "Foo Inc"), ("consistent", 1.0))
        self.assertEqual(ar.classify(0.79, "Foo Inc")[0], "minor_deviation")
        self.assertEqual(ar.classify(1.26, "Foo Inc")[0], "minor_deviation")
        self.assertEqual(ar.classify(1.26, "Foo Ltd")[0], "minor_deviation")   # no ADS candidate near 1.26

    def test_classify_ads_needs_foreign_name_and_single_class(self):
        self.assertEqual(ar.classify(12.65, "BEONE MEDICINES LTD."), ("ads_ratio", 13.0))
        self.assertEqual(ar.classify(0.5, "ASTRAZENECA PLC"), ("ads_ratio", 0.5))
        self.assertEqual(ar.classify(5.0, "Foo Inc"), ("unresolved", 1.0))               # domestic name
        self.assertEqual(ar.classify(4.0, "Liberty Global Ltd", multi_class=True), ("unresolved", 1.0))
        self.assertEqual(ar.classify(2.05, "Foo Ltd"), ("ads_ratio", 2.0))
        self.assertEqual(ar.classify(2.05, "Foo Inc"), ("unresolved", 1.0))              # outside [0.5, 2]
        self.assertEqual(ar.classify(1.9, "Foo Inc"), ("minor_deviation", 1.0))
        self.assertEqual(ar.classify(0.49, "Foo Inc"), ("unresolved", 1.0))
        self.assertEqual(ar.classify(39367.0, "Akari Therapeutics Plc"), ("ads_ratio_derived", 39400.0))
        self.assertEqual(ar.classify(39367.0, "Akari Inc"), ("unresolved", 1.0))               # domestic name
        self.assertEqual(ar.classify(39367.0, "Akari Plc", multi_class=True), ("unresolved", 1.0))
        self.assertEqual(ar.classify(2100.0, "Foo Plc"), ("ads_ratio", 2000.0))               # table match wins
        self.assertEqual(ar.classify(2200.0, "Foo Plc")[0], "ads_ratio_derived")
        self.assertEqual(ar.classify(float("nan"), "x")[0], "unresolved")
        self.assertEqual(ar.classify(None, "x")[0], "unresolved")

    def test_latest_instant_shares(self):
        df = frame([("2020-01-01", "2019-12-01", 100, DEI), ("2020-06-01", "2020-05-01", 90, WA),
                    ("2020-03-01", "2020-02-01", 110, CSO + "|rescaledx1000"), ("2020-03-01", "2020-02-20", 120, DEI)])
        r = ar.latest_instant_shares(df)
        self.assertEqual((r["shares"], r["asof"]), (120.0, "2020-03-01"))        # wavg ignored, tie -> latest period_end
        self.assertIsNone(ar.latest_instant_shares(frame([("2020-06-01", "2020-05-01", 90, WA)])))
        self.assertIsNone(ar.latest_instant_shares(frame([])))

    def test_reference_shares_order_and_fallback(self):
        self.assertEqual(ar.reference_shares({"shares": 5e6, "info_shares": 6e6, "market_cap": 1e9, "last_price": 10}),
                         (5e6, "fast_info.shares"))
        self.assertEqual(ar.reference_shares({"shares": None, "info_shares": 6e6}), (6e6, "info.sharesOutstanding"))
        v, f = ar.reference_shares({"shares": None, "market_cap": 1e9, "last_price": 10.0})
        self.assertEqual((v, f), (1e8, "cap_over_price"))
        self.assertEqual(ar.reference_shares({"error": "boom"})[1], "error")
        self.assertIsNone(ar.reference_shares({"shares": 0, "market_cap": None})[0])

    def test_yahoo_symbol(self):
        self.assertEqual(ar.yahoo_symbol("BRK.B"), "BRK-B")


class BuildRowsTests(unittest.TestCase):
    def test_rows_and_rules(self):
        sec = {"US:0000000001:ONC": {"shares": 1.445e9, "asof": "2026-05-06", "source": DEI},
               "US:0000000002:AAA": {"shares": 100e6, "asof": "2026-05-06", "source": DEI},
               "US:0000000003:NOY": {"shares": 100e6, "asof": "2026-05-06", "source": DEI},
               "US:0000000004:CMEX": {"shares": 360e6, "asof": "2026-05-06", "source": DEI},
               "US:0000000005:NOSEC": None,
               "US:0000000006:NOFETCH": {"shares": 1e6, "asof": "2026-05-06", "source": DEI},
               "US:0000000007:GOOA": {"shares": 12e9, "asof": "2026-05-06", "source": DEI},
               "US:0000000007:GOOB": {"shares": 12e9, "asof": "2026-05-06", "source": DEI}}
        cache = {"ONC": {"shares": 114226079, "market_cap": 4.7e10, "last_price": 414.0, "fetched_at": "t"},
                 "AAA": {"shares": 99e6, "market_cap": 1e9, "last_price": 10.0, "fetched_at": "t"},
                 "NOY": {"shares": None, "error": "no data"},
                 "CMEX": {"shares": 66e6, "market_cap": 2e10, "last_price": 300.0, "fetched_at": "t"},
                 "NOSEC": {"shares": 1e6, "market_cap": 1e7, "last_price": 10.0},
                 "GOOA": {"shares": 3e9, "market_cap": 2e12, "last_price": 300.0, "fetched_at": "t"},
                 "GOOB": {"shares": 2.9e9, "market_cap": 2e12, "last_price": 300.0, "fetched_at": "t"}}
        names = {"US:0000000001:ONC": "BEONE MEDICINES LTD.", "US:0000000002:AAA": "Alpha Inc",
                 "US:0000000004:CMEX": "CMEX Group Inc.", "US:0000000007:GOOA": "Goo Holdings Ltd",
                 "US:0000000007:GOOB": "Goo Holdings Ltd"}
        rows = {r["ticker"]: r for r in ar.build_rows(sec, cache, names, {"0000000007"})}
        self.assertEqual((rows["ONC"]["rule"], rows["ONC"]["ratio"]), ("ads_ratio", 13.0))
        self.assertEqual((rows["AAA"]["rule"], rows["AAA"]["ratio"]), ("consistent", 1.0))
        self.assertEqual(rows["NOY"]["rule"], "no_yahoo")
        self.assertEqual(rows["CMEX"]["rule"], "unresolved")                       # 5.45 but domestic name: not corrected
        self.assertEqual(rows["NOSEC"]["rule"], "no_sec")
        self.assertEqual(rows["NOFETCH"]["rule"], "no_yahoo")
        self.assertEqual(rows["NOFETCH"]["yahoo_field"], "not_fetched")
        self.assertEqual(rows["GOOA"]["rule"], "unresolved")                       # multi-class CIK: never corrected
        self.assertEqual(rows["GOOB"]["rule"], "unresolved")
        self.assertAlmostEqual(rows["ONC"]["ratio_raw"], 1.445e9 / 114226079)


class FetchTests(unittest.TestCase):
    def test_cache_skips_successes_retries_failures_records_errors(self):
        calls = []

        def fetcher(sym):
            calls.append(sym)
            if sym == "BAD":
                return {"symbol": sym, "shares": None, "market_cap": None, "last_price": None, "info_shares": None,
                        "error": "no price data"}
            return {"symbol": sym, "shares": 1e6, "market_cap": 1e7, "last_price": 10.0, "info_shares": None, "error": ""}

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.json"
            c1 = ar.fetch_all(["AAA", "BAD", "BRK.B"], path, fetcher, sleep=0.0)
            self.assertEqual(calls, ["AAA", "BAD", "BRK-B"])
            self.assertIn("no price data", c1["BAD"]["error"])
            self.assertTrue(all("fetched_at" in v for v in c1.values()))
            calls.clear()
            ar.fetch_all(["AAA", "BAD", "BRK.B"], path, fetcher, sleep=0.0)
            self.assertEqual(calls, ["BAD"])                                          # only the failure is retried
            calls.clear()
            ar.fetch_all(["AAA", "BAD"], path, fetcher, sleep=0.0, retry_failed=False)
            self.assertEqual(calls, [])
            self.assertEqual(sorted(json.loads(path.read_text(encoding="utf-8"))["tickers"]), ["AAA", "BAD", "BRK.B"])

    def test_limit(self):
        with tempfile.TemporaryDirectory() as d:
            c = ar.fetch_all(["A", "B", "C"], Path(d) / "c.json",
                             lambda s: {"shares": 1e6, "market_cap": 1e7, "last_price": 10.0, "error": ""}, sleep=0.0, limit=2)
            self.assertEqual(sorted(c), ["A", "B"])


class RunTests(unittest.TestCase):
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

    def test_end_to_end_no_network(self):
        sids = {"US:0000000001:ONC": ("BEONE MEDICINES LTD.", 1.445e9),
                "US:0000000002:AAA": ("Alpha Inc", 100e6),
                "US:0000000003:AZNX": ("ASTRAZENECA PLC", 3.1e9)}
        rows = []
        for sid, (nm, _) in sids.items():
            rows.append({"sid": sid, "name": nm, "first_date": pd.Timestamp("2016-01-04"),
                         "last_date": pd.Timestamp("2026-07-31"), "delisted": False, "delist_date": pd.NaT,
                         "delist_reason": "", "source": "t"})
        store.write_identity(pd.DataFrame(rows))
        raw = self.root / "raw"
        raw.mkdir()
        for sid, (_, sh) in sids.items():
            store.write_shares(sid, frame([("2026-05-06", "2026-05-01", sh, DEI)]))
            fn = store.sid_to_filename(sid) + ".parquet"
            (self.root / "shares" / fn).replace(raw / fn)

        def fetcher(sym):
            ys = {"ONC": 114226079, "AAA": 99e6, "AZNX": 6.2e9}[sym]
            return {"symbol": sym, "shares": ys, "market_cap": ys * 10.0, "last_price": 10.0, "info_shares": None, "error": ""}

        rep = ar.run(raw, fetch=True, sleep=0.0, fetcher=fetcher)
        self.assertEqual(rep["class_counts"], {"ads_ratio": 2, "consistent": 1})
        csv = pd.read_csv(self.root / ar.CSV_NAME)
        self.assertEqual(list(csv.columns), ["sid", "cik", "ticker", "ratio", "ratio_raw", "sec_shares", "yahoo_shares",
                                             "yahoo_field", "fetched_at", "rule"])
        r = csv.set_index("ticker")
        self.assertAlmostEqual(r.loc["ONC", "ratio"], 13.0)
        self.assertAlmostEqual(r.loc["AZNX", "ratio"], 0.5)
        self.assertEqual(r.loc["AAA", "rule"], "consistent")
        self.assertEqual(rep["anchors"]["ONC"]["rule"], "ads_ratio")
        self.assertEqual(rep["anchors"]["PDD"], {"expected": 4.0, "in_store": False})
        self.assertTrue((self.root / ar.REPORT_NAME).exists())
        # cache re-use: a second run with a fetcher that must not be called
        ar.run(raw, fetch=True, sleep=0.0, fetcher=lambda s: self.fail("refetched " + s))


if __name__ == "__main__":
    unittest.main()
