"""Tests for lab.collectors.nasdaq_listings on hand-made sample text (old and new formats). No network: a fake
session answers CDX and replay requests; all paths are temp dirs."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from lab.collectors import nasdaq_listings as NL

OLD_NL = (
    "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size\r\n"
    "AACC|Asset Acceptance Capital Corp. - COMMON STOCK|Q|N|N|100\r\n"
    "AAME|Atlantic American Corporation - Common Stock|G|N|N|100\r\n"
    "ZYZZZ|UNISYS OPS CHECK A|G|Y|D|100\r\n"
    "File Creation Time: 0104200817:03|||||\r\n"
).encode()

NEW_NL = (
    "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\r\n"
    "AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N\r\n"
    "QQQ|Invesco QQQ Trust, Series 1|G|N|N|100|Y|N\r\n"
    "ZVZZT|NASDAQ TEST STOCK|G|Y|N|100|N|N\r\n"
    "File Creation Time: 0214202011:01|||||||\r\n"
).encode()

OLD_OL = (
    "Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue\r\n"
    "A|AGILENT TECH INC|N|A|N|100|N\r\n"
    "AA|ALCOA INC|N|AA|N|100|N\r\n"
    "ZZJ|SM LISTED TEST|N|ZZJ|N|100|Y\r\n"
    "File Creation Time: 0919200817:03||||||\r\n"
).encode()

NEW_OL = (
    "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
    "BRK.B|Berkshire Hathaway Inc. Class B|N|BRK.B|N|100|N|BRK.B\n"
    "SPY|SPDR S&P 500 ETF Trust|P|SPY|Y|100|N|SPY\n"
    "IEXX|Some IEX listing|V|IEXX|N|100|N|IEXX\n"
    "File Creation Time: 1018202617:59|||||||\n"
).encode()

TRADED = (
    "Nasdaq Traded|Symbol|Security Name|Listing Exchange|Market Category|ETF|Round Lot Size|Test Issue|"
    "Financial Status|CQS Symbol|NASDAQ Symbol|NextShares\n"
    "Y|AAPL|Apple Inc. - Common Stock|Q|Q|N|100|N|N||AAPL|N\n"
    "Y|WMT|Walmart Inc.|N| |N|100|N||WMT|WMT|N\n"
    "File Creation Time: 0713201500:14|||||||\n"
).encode()


class ParseTests(unittest.TestCase):
    def test_old_nasdaqlisted_has_no_etf_column(self):
        p = NL.parse_listing(OLD_NL, "nasdaqlisted")
        self.assertEqual(p.file_date, date(2008, 1, 4))
        self.assertEqual(p.file_time, "17:03")
        self.assertEqual(len(p.rows), 3)
        self.assertTrue(all(r["exchange"] == "NASDAQ" for r in p.rows))
        self.assertTrue(all(pd.isna(r["etf"]) for r in p.rows))          # absent column -> NA, not False
        test = {r["ticker"]: r["test_issue"] for r in p.rows}
        self.assertIs(test["ZYZZZ"], True)
        self.assertIs(test["AACC"], False)                                # CRLF stripped: 'N' really parsed
        self.assertEqual(p.rows[2]["financial_status"], "D")
        self.assertEqual(p.rows[0]["market_category"], "Q")

    def test_new_nasdaqlisted_has_etf_flag(self):
        p = NL.parse_listing(NEW_NL, "nasdaqlisted")
        etf = {r["ticker"]: r["etf"] for r in p.rows}
        self.assertEqual(etf, {"AAPL": False, "QQQ": True, "ZVZZT": False})
        self.assertEqual(p.file_date, date(2020, 2, 14))
        self.assertEqual(p.n_bad_rows, 0)

    def test_otherlisted_old_and_new_headers(self):
        old = NL.parse_listing(OLD_OL, "otherlisted")
        self.assertEqual({r["exchange"] for r in old.rows}, {"NYSE"})
        self.assertEqual(old.rows[0]["ticker"], "A")
        self.assertIs(old.rows[2]["test_issue"], True)
        new = NL.parse_listing(NEW_OL, "otherlisted")
        ex = {r["ticker"]: r["exchange"] for r in new.rows}
        self.assertEqual(ex, {"BRK.B": "NYSE", "SPY": "NYSE Arca", "IEXX": "IEX"})
        self.assertEqual(new.rows[0]["ticker_norm"], "BRK-B")
        self.assertIs(new.rows[1]["etf"], True)
        self.assertEqual(new.file_date, date(2026, 10, 18))

    def test_nasdaqtraded_listing_exchange(self):
        p = NL.parse_listing(TRADED, "nasdaqtraded")
        ex = {r["ticker"]: r["exchange"] for r in p.rows}
        self.assertEqual(ex, {"AAPL": "NASDAQ", "WMT": "NYSE"})

    def test_truncated_missing_footer_fails(self):
        cut = NEW_NL.decode().rsplit("File Creation", 1)[0].encode()
        with self.assertRaises(NL.ListingsError) as cm:
            NL.parse_listing(cut, "nasdaqlisted")
        self.assertIn("footer", str(cm.exception))

    def test_html_and_unknown_header_fail(self):
        html = b"<html><title>Internet Archive: Temporarily Offline</title></html>"
        self.assertFalse(NL.looks_like_listing(html))
        with self.assertRaises(NL.ListingsError):
            NL.parse_listing(html, "nasdaqlisted")
        with self.assertRaises(NL.ListingsError):
            NL.parse_listing(b"Foo|Bar\nx|y\nFile Creation Time: 0101201000:00|\n", "nasdaqlisted")
        self.assertTrue(NL.looks_like_listing(OLD_NL))

    def test_malformed_rows_counted_not_silent(self):
        bad = NEW_NL.decode().replace("QQQ|Invesco QQQ Trust, Series 1|G|N|N|100|Y|N",
                                      "QQQ|broken|G|N").encode()
        p = NL.parse_listing(bad, "nasdaqlisted")
        self.assertEqual(p.n_bad_rows, 1)
        self.assertEqual({r["ticker"] for r in p.rows}, {"AAPL", "ZVZZT"})

    def test_invalid_footer_date(self):
        bad = NEW_NL.replace(b"0214202011:01", b"1399202011:01")
        with self.assertRaises(NL.ListingsError):
            NL.parse_listing(bad, "nasdaqlisted")

    def test_norm_ticker(self):
        self.assertEqual(NL.norm_ticker("BRK.B"), "BRK-B")
        self.assertEqual(NL.norm_ticker("brk b"), "BRK-B")
        self.assertEqual(NL.norm_ticker("AAPL"), "AAPL")


class Resp:
    def __init__(self, code=200, content=b""):
        self.status_code, self.content = code, content


class FakeSession:
    """Answers CDX queries from ``cdx`` (url -> rows) and replays from ``files`` (ts -> bytes); ``script`` may
    pre-empt answers (list of Resp consumed first)."""

    def __init__(self, cdx, files, script=()):
        self.cdx, self.files, self.script = cdx, files, list(script)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None, allow_redirects=True):
        self.calls.append((url, params, headers, allow_redirects))
        if self.script:
            return self.script.pop(0)
        if "cdx/search" in url:
            rows = self.cdx.get(params["url"], [])
            if not rows:
                return Resp(200, b"")
            data = [["timestamp", "original", "statuscode", "digest", "length"]] + rows
            return Resp(200, json.dumps(data).encode())
        ts = url.split("/web/")[1].split("id_/")[0]
        if ts in self.files:
            return Resp(200, self.files[ts])
        return Resp(404, b"")


def fast_fetcher(session):
    return NL.Fetcher(session, sleep=lambda s: None, clock=iter(range(10 ** 6)).__next__, min_interval=0)


class FetcherTests(unittest.TestCase):
    def test_retry_then_success_and_ua_and_no_redirect(self):
        s = FakeSession({}, {}, script=[Resp(503), Resp(200, b"<html>Temporarily Offline"), Resp(200, OLD_NL)])
        f = fast_fetcher(s)
        body = f.get("http://x/y", validate=NL.looks_like_listing)
        self.assertEqual(body, OLD_NL)
        self.assertEqual(f.n_requests, 3)
        for _, _, headers, redir in s.calls:
            self.assertEqual(headers, {"User-Agent": "lab-research-bot"})
            self.assertFalse(redir)

    def test_exhausted_retries_raise(self):
        s = FakeSession({}, {}, script=[Resp(500)] * 10)
        with self.assertRaises(NL.ListingsError):
            fast_fetcher(s).get("http://x/y")

    def test_definitive_4xx_and_redirect_raise_without_retry(self):
        for code in (404, 302):
            s = FakeSession({}, {}, script=[Resp(code)] * 10)
            f = fast_fetcher(s)
            with self.assertRaises(NL.ListingsError):
                f.get("http://x/y")
            self.assertEqual(f.n_requests, 1)

    def test_throttle_enforces_min_interval(self):
        sleeps, t = [], [0.0]
        f = NL.Fetcher(FakeSession({}, {}, script=[Resp(200, b"a"), Resp(200, b"b")]),
                       sleep=lambda s: (sleeps.append(s), t.__setitem__(0, t[0] + s)),
                       clock=lambda: t[0], min_interval=1.2)
        f.get("u")
        f.get("u")
        self.assertEqual(len(sleeps), 1)
        self.assertGreaterEqual(sleeps[0], 1.19)


def cdx_row(ts, original):
    return [ts, original, "200", "DIG", "100"]


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        nl = "nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
        ol = "nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
        self.cdx = {
            nl: [cdx_row("20080105054058", "http://www.nasdaqtrader.com:80/dynamic/symdir/nasdaqlisted.txt"),
                 cdx_row("20080106000000", "http://www.nasdaqtrader.com:80/dynamic/symdir/nasdaqlisted.txt"),
                 cdx_row("20200215000000", "http://www.nasdaqtrader.com:80/dynamic/symdir/nasdaqlisted.txt"),
                 cdx_row("20200301000000", "http://www.nasdaqtrader.com:80/dynamic/symdir/nasdaqlisted.txt")],
            ol: [cdx_row("20080921234036", "http://www.nasdaqtrader.com:80/dynamic/SymDir/otherlisted.txt")],
            "nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt":
                [cdx_row("20150713001435", "http://nasdaqtrader.com:80/dynamic/SymDir/nasdaqtraded.txt")],
        }
        self.files = {"20080105054058": OLD_NL, "20080106000000": OLD_NL,    # same file date -> duplicate
                      "20200215000000": NEW_NL, "20080921234036": OLD_OL, "20150713001435": TRADED}
        # 20200301000000 is absent from the replay (-> 404): must be reported as failed

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_run(self):
        s = FakeSession(self.cdx, self.files)
        st = NL.run(self.out, fetcher=fast_fetcher(s))
        self.assertEqual([f["ts"] for f in st["failed"]], ["20200301000000"])
        self.assertEqual(st["failed"][0]["stage"], "fetch")
        self.assertEqual([d["ts"] for d in st["duplicates"]], ["20080106000000"])
        nas = pd.read_parquet(self.out / "nasdaq_listings.parquet")
        oth = pd.read_parquet(self.out / "other_listings.parquet")
        self.assertEqual(list(nas.columns), NL.OUT_COLUMNS)
        # nasdaqlisted 2008 (3) + 2020 (3) + nasdaqtraded Q rows (1)
        self.assertEqual(len(nas), 7)
        self.assertEqual(set(nas["source"]), {"nasdaqlisted", "nasdaqtraded"})
        self.assertEqual(str(nas.snapshot_date.min().date()), "2008-01-04")
        self.assertEqual(str(nas[nas.source == "nasdaqtraded"].snapshot_date.iloc[0].date()), "2015-07-13")
        self.assertEqual(len(oth), 3 + 1)                       # otherlisted 3 rows + traded WMT
        self.assertEqual(set(oth.exchange), {"NYSE"})
        self.assertTrue(nas["etf"].dtype.name == "boolean")
        # raw cache written, status written
        self.assertTrue((self.out / "raw" / "nasdaqlisted_20080105054058.txt").exists())
        self.assertFalse((self.out / "raw" / "nasdaqlisted_20200301000000.txt").exists())
        saved = json.loads((self.out / "status.json").read_text())
        self.assertEqual(saved["n_failed"], 1)

    def test_cache_never_refetched_and_failed_retried(self):
        s = FakeSession(self.cdx, self.files)
        NL.run(self.out, fetcher=fast_fetcher(s))
        s2 = FakeSession(self.cdx, self.files)
        s2.files["20200301000000"] = NEW_NL.replace(b"0214202011:01", b"0301202011:01")   # now available
        st = NL.run(self.out, fetcher=fast_fetcher(s2))
        replays = [c[0] for c in s2.calls if "/web/" in c[0]]
        self.assertEqual(len(replays), 1)                       # only the previously failed one
        self.assertIn("20200301000000", replays[0])
        self.assertEqual(st["failed"], [])

    def test_error_page_not_cached(self):
        files = dict(self.files)
        files["20080921234036"] = b"<html>Temporarily Offline</html>"
        st = NL.run(self.out, fetcher=fast_fetcher(FakeSession(self.cdx, files)))
        self.assertIn("20080921234036", [f["ts"] for f in st["failed"]])
        self.assertFalse((self.out / "raw" / "otherlisted_20080921234036.txt").exists())

    def test_truncated_cached_snapshot_reported_as_parse_failure(self):
        files = dict(self.files)
        files["20200215000000"] = NEW_NL.decode().rsplit("File Creation", 1)[0].encode()
        st = NL.run(self.out, fetcher=fast_fetcher(FakeSession(self.cdx, files)))
        parse_fail = [f for f in st["failed"] if f["stage"] == "parse"]
        self.assertEqual([f["ts"] for f in parse_fail], ["20200215000000"])

    def test_cdx_empty_body_is_zero_rows_and_cdx_error_recorded(self):
        st = NL.run(self.out, fetcher=fast_fetcher(FakeSession({}, {})))
        self.assertEqual(st["cdx_counts"], {"nasdaqlisted": 0, "otherlisted": 0, "nasdaqtraded": 0})
        self.assertEqual(st["cdx_errors"], [])
        s = FakeSession({}, {}, script=[Resp(200, b"<html>down</html>")] * 100)
        st = NL.run(self.out, fetcher=fast_fetcher(s))
        self.assertEqual(len(st["cdx_errors"]), 3)

    def test_max_fetch_reports_not_attempted(self):
        st = NL.run(self.out, fetcher=fast_fetcher(FakeSession(self.cdx, self.files)), max_fetch=1)
        self.assertEqual(len(st["not_attempted"]), 5)


if __name__ == "__main__":
    unittest.main()


class VariantTests(unittest.TestCase):
    def test_url_variants(self):
        v = NL.url_variants("http://www.nasdaqtrader.com:80/dynamic/SymDir/nasdaqlisted.txt")
        self.assertEqual(v[0], "http://www.nasdaqtrader.com:80/dynamic/SymDir/nasdaqlisted.txt")
        self.assertIn("http://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", v)
        self.assertIn("https://nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", v)
        self.assertEqual(len(v), len(set(v)))

    def test_fetch_falls_back_to_other_spelling_when_replay_redirects(self):
        class S(FakeSession):
            def get(self, url, params=None, headers=None, timeout=None, allow_redirects=True):
                if "/web/" in url and ":80" in url:
                    return Resp(302)            # the ':80' spelling is redirected to another capture
                return super().get(url, params, headers, timeout, allow_redirects)
        with tempfile.TemporaryDirectory() as td:
            cdx = {"nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt":
                   [cdx_row("20150628013536", "http://www.nasdaqtrader.com:80/dynamic/SymDir/nasdaqlisted.txt")]}
            st = NL.run(Path(td), fetcher=fast_fetcher(S(cdx, {"20150628013536": NEW_NL})))
            self.assertEqual(st["failed"], [])
            self.assertEqual(len(st["snapshots"]), 1)

    def test_all_variants_failing_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            cdx = {"nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt":
                   [cdx_row("20150628013536", "http://www.nasdaqtrader.com:80/dynamic/SymDir/nasdaqlisted.txt")]}
            st = NL.run(Path(td), fetcher=fast_fetcher(FakeSession(cdx, {})))
            self.assertEqual(len(st["failed"]), 1)
            self.assertIn("URL variants failed", st["failed"][0]["error"])


class CoverageTests(unittest.TestCase):
    def test_build_coverage_on_synthetic_run(self):
        from lab.collectors import nasdaq_listings_coverage as C
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            nl12 = NEW_NL.replace(b"0214202011:01", b"0615201211:01")   # a '2012' NASDAQ snapshot
            ol12 = NEW_OL.replace(b"1018202617:59", b"0315201317:59")
            cdx = {
                "nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt": [
                    cdx_row("20120616000000", "http://x/nasdaqlisted.txt"),
                    cdx_row("20140101000000", "http://x/nasdaqlisted.txt")],
                "nasdaqtrader.com/dynamic/SymDir/otherlisted.txt": [cdx_row("20130316000000", "http://x/o.txt")],
            }
            files = {"20120616000000": nl12, "20140101000000": NEW_NL.replace(b"0214202011:01", b"0101201400:00"),
                     "20130316000000": ol12}
            NL.run(out, fetcher=fast_fetcher(FakeSession(cdx, files)))
            store = out / "store.parquet"
            pd.DataFrame({"ticker": ["AAPL"], "exchange": ["NASDAQ"]}).to_parquet(store)
            md = C.build_coverage(out, store)
        self.assertIn("Snapshots per year", md)
        self.assertIn("| 2012 | 1 | 0 | 0 | 1 | 1 |", md)
        self.assertIn("AAPL:yes", md)
        self.assertIn("No failed snapshots", md)
        self.assertIn("| all non-ETF non-test | 1 | 0 |", md)   # only AAPL: ZVZZT is test, QQQ is an ETF
