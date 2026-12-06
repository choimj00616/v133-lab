"""Unit tests of lab.macro.collect_cmdty parsing/bookkeeping functions (synthetic payloads, no network)."""
from __future__ import annotations

import json
import logging
import struct
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from lab.macro import collect_cmdty as cc

NOW = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)


def setUpModule():
    logging.disable(logging.CRITICAL)        # expected per-symbol failures would only clutter the test output


def tearDownModule():
    logging.disable(logging.NOTSET)


def _ts(y, m, d, h=14, mi=30):
    return int(datetime(y, m, d, h, mi, tzinfo=timezone.utc).timestamp())


def _payload(ts, close, *, adj="same", tz="America/New_York", **quote):
    n = len(ts)
    q = {"open": close, "high": close, "low": close, "close": close, "volume": [100] * n}
    q.update(quote)
    ind = {"quote": [q]}
    if adj == "same":
        ind["adjclose"] = [{"adjclose": list(close)}]
    elif adj is not None:
        ind["adjclose"] = [{"adjclose": adj}]
    meta = {"symbol": "TEST", "currency": "USD", "instrumentType": "ETF", "exchangeName": "PCX",
            "exchangeTimezoneName": tz, "gmtoffset": -18000, "dataGranularity": "1d",
            "regularMarketPrice": 12.5, "regularMarketTime": _ts(2026, 12, 4, 21, 0), "shortName": "Test Fund"}
    return {"chart": {"result": [{"meta": meta, "timestamp": ts, "indicators": ind}], "error": None}}


class ParseChartTests(unittest.TestCase):
    def test_basic_frame(self):
        p = _payload([_ts(2026, 12, 1), _ts(2026, 12, 2), _ts(2026, 12, 3)], [10.0, 11.0, 12.0], adj=[9.0, 10.0, 11.0])
        df, info = cc.parse_chart(p, now=NOW)
        self.assertEqual(list(df.columns), cc.BAR_COLUMNS)
        self.assertEqual([d.date() for d in df["date"]], [date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3)])
        self.assertEqual(list(df["close"]), [10.0, 11.0, 12.0])
        self.assertEqual(list(df["adj_close"]), [9.0, 10.0, 11.0])
        self.assertEqual(info["currency"], "USD")
        self.assertEqual(info["raw_rows"], 3)
        self.assertEqual(info["dropped_null_close"], 0)
        self.assertEqual(info["adj_close_source"], "adjclose")

    def test_null_close_rows_dropped_and_counted(self):
        p = _payload([_ts(2026, 12, 1), _ts(2026, 12, 2), _ts(2026, 12, 3)], [10.0, None, 12.0])
        df, info = cc.parse_chart(p, now=NOW)
        self.assertEqual(len(df), 2)
        self.assertEqual(info["dropped_null_close"], 1)

    def test_current_local_day_dropped(self):
        # now = 2026-12-04 20:00 UTC = 15:00 New York: the 12-04 bar may be unfinished
        now = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)
        p = _payload([_ts(2026, 12, 3), _ts(2026, 12, 4)], [10.0, 11.0])
        df, info = cc.parse_chart(p, now=now)
        self.assertEqual([d.date() for d in df["date"]], [date(2026, 12, 3)])
        self.assertEqual(info["dropped_current_day"], 1)

    def test_local_date_uses_exchange_timezone(self):
        # futures-style stamp 2026-12-02 04:00 UTC is still 2026-12-01 in New York; in London it is 12-02
        t = _ts(2026, 12, 2, 4, 0)
        df, _ = cc.parse_chart(_payload([t], [5.0]), now=NOW)
        self.assertEqual(df["date"].iloc[0].date(), date(2026, 12, 1))
        df, _ = cc.parse_chart(_payload([t], [5.0], tz="Europe/London"), now=NOW)
        self.assertEqual(df["date"].iloc[0].date(), date(2026, 12, 2))

    def test_unknown_timezone_falls_back_to_gmtoffset(self):
        t = _ts(2026, 12, 2, 4, 0)
        df, _ = cc.parse_chart(_payload([t], [5.0], tz="Not/AZone"), now=NOW)
        self.assertEqual(df["date"].iloc[0].date(), date(2026, 12, 1))     # gmtoffset -18000

    def test_duplicate_dates_keep_last(self):
        p = _payload([_ts(2026, 12, 1, 14, 30), _ts(2026, 12, 1, 21, 0), _ts(2026, 12, 2)], [10.0, 10.5, 11.0])
        df, info = cc.parse_chart(p, now=NOW)
        self.assertEqual(list(df["close"]), [10.5, 11.0])
        self.assertEqual(info["dropped_duplicate_dates"], 1)

    def test_missing_adjclose_falls_back_to_close(self):
        df, info = cc.parse_chart(_payload([_ts(2026, 12, 1)], [10.0], adj=None), now=NOW)
        self.assertEqual(list(df["adj_close"]), [10.0])
        self.assertIn("no adjclose", info["adj_close_source"])

    def test_yahoo_error_is_not_found(self):
        p = {"chart": {"result": None, "error": {"code": "Not Found", "description": "No data found"}}}
        with self.assertRaises(cc.FetchError) as cm:
            cc.parse_chart(p, now=NOW)
        self.assertEqual(cm.exception.kind, "not_found")

    def test_symbol_without_history(self):
        p = _payload([], [])
        with self.assertRaises(cc.FetchError) as cm:
            cc.parse_chart(p, now=NOW)
        self.assertEqual(cm.exception.kind, "no_history")
        with self.assertRaises(cc.FetchError) as cm:
            cc.parse_chart(_payload([_ts(2026, 12, 1)], [None]), now=NOW)
        self.assertEqual(cm.exception.kind, "no_history")

    def test_malformed(self):
        for bad in (None, {}, {"chart": {"result": [{"meta": {}, "timestamp": [1, 2],
                                                     "indicators": {"quote": [{"close": [1.0]}]}}]}}):
            with self.assertRaises(cc.FetchError) as cm:
                cc.parse_chart(bad, now=NOW)
            self.assertEqual(cm.exception.kind, "malformed")

    def test_parse_quote(self):
        q = cc.parse_quote(_payload([], []))
        self.assertEqual(q["price"], 12.5)
        self.assertEqual(q["market_time"], datetime(2026, 12, 4, 21, 0, tzinfo=timezone.utc))
        with self.assertRaises(cc.FetchError):
            cc.parse_quote({"chart": {"result": None, "error": {"code": "Not Found"}}})


class SymbolTests(unittest.TestCase):
    def test_chart_url_quotes_symbol(self):
        u = cc.chart_url("^SPGSCI", 1796000000)
        self.assertIn("/chart/%5ESPGSCI?", u)
        self.assertIn("period1=0&period2=1796000000&interval=1d", u)
        self.assertIn("/chart/GC%3DF?", cc.chart_url("GC=F", 1))

    def test_contract_symbols_window_and_year_wrap(self):
        s = cc.contract_symbols("CL", "NYM", date(2026, 12, 5), months_back=3, months_ahead=2)
        self.assertEqual(s, ["CLU26.NYM", "CLV26.NYM", "CLX26.NYM", "CLZ26.NYM", "CLF27.NYM", "CLG27.NYM"])
        s = cc.contract_symbols("GC", "CMX", date(2009, 1, 15), months_back=1, months_ahead=0)
        self.assertEqual(s, ["GCZ08.CMX", "GCF09.CMX"])

    def test_lists_are_consistent(self):
        self.assertEqual(len(cc.FUT_ROOTS), 23)
        self.assertEqual(len(set(cc.ETF_TICKERS)), len(cc.ETF_TICKERS))
        self.assertNotIn("URA", cc.ETF_TICKERS)
        self.assertNotIn("WOOD", cc.ETF_TICKERS)
        self.assertEqual(len(cc.EIA_SERIES), 16)
        self.assertEqual(len(cc.ETC_MIL), len(cc.ETC_LSE))
        self.assertEqual(cc.ETC_MIL["COFF.MI"], "coffee")


def _rk_int(v):                       # RK record value: 30-bit integer
    return (v << 2) | 2


def _rec(op, body):
    return struct.pack("<HH", op, len(body)) + body


def _fake_xls(rows, pad_to=8192):
    """Smallest OLE2 file with a BIFF8 'Workbook' stream: globals, a contents sheet, a data sheet with `rows`
    (excel serial, value) written as RK (dates) and NUMBER / RK-div-100 (values)."""
    bof, eof = _rec(0x0809, b"\0" * 16), _rec(0x000A, b"")
    data = b""
    for i, (serial, val) in enumerate(rows):
        data += _rec(0x027E, struct.pack("<HHHI", 3 + i, 0, 0, _rk_int(serial)))
        if i % 2:
            data += _rec(0x027E, struct.pack("<HHHI", 3 + i, 1, 0, (int(round(val * 100)) << 2) | 3))
        else:
            data += _rec(0x0203, struct.pack("<HHHd", 3 + i, 1, 0, val))
    contents = _rec(0x0203, struct.pack("<HHHd", 0, 0, 0, 45000.0))            # a lone numeric cell, no column B
    wb = bof + eof + bof + contents + eof + bof + data + eof
    wb += b"\0" * (pad_to - len(wb))                                           # >= mini-stream cutoff (4096)
    ssz = 512
    nsec = len(wb) // ssz
    # sector 0: FAT, sector 1: directory, sectors 2..: workbook
    fat = [0xFFFFFFFD, 0xFFFFFFFE] + [i + 1 for i in range(2, 2 + nsec - 1)] + [0xFFFFFFFE]
    fat += [0xFFFFFFFF] * (ssz // 4 - len(fat))

    def dirent(name, typ, start, size):
        nm = name.encode("utf-16-le") + b"\0\0"
        e = nm + b"\0" * (64 - len(nm)) + struct.pack("<H", len(nm)) + bytes([typ, 1])
        e += struct.pack("<III", 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF) + b"\0" * 36
        e += struct.pack("<III", start, size, 0)
        return e

    d = dirent("Root Entry", 5, 0xFFFFFFFE, 0) + dirent("Workbook", 2, 2, len(wb))
    d += b"\0" * (ssz - len(d))
    hdr = bytes.fromhex("D0CF11E0A1B11AE1") + b"\0" * 16 + struct.pack("<HHHHH", 0x3E, 3, 0xFFFE, 9, 6)
    hdr += b"\0" * 6 + struct.pack("<IIIIIIIII", 0, 1, 1, 0, 4096, 0xFFFFFFFE, 0, 0xFFFFFFFE, 0)
    hdr += struct.pack("<109I", 0, *([0xFFFFFFFF] * 108))
    assert len(hdr) == 512
    return hdr + struct.pack(f"<{ssz // 4}I", *fat) + d + wb


class EiaXlsTests(unittest.TestCase):
    def test_parse_fake_workbook(self):
        # 30410 = 1983-04-04, 45387 = 2024-04-05
        blob = _fake_xls([(30410, 29.44), (30411, 29.71), (45387, 86.91)])
        df = cc.parse_eia_xls(blob)
        self.assertEqual(list(df.columns), ["date", "value"])
        self.assertEqual([d.date() for d in df["date"]], [date(1983, 4, 4), date(1983, 4, 5), date(2024, 4, 5)])
        self.assertEqual(list(df["value"]), [29.44, 29.71, 86.91])

    def test_not_xls(self):
        with self.assertRaises(cc.FetchError) as cm:
            cc.parse_eia_xls(b"<html>blocked</html>" + b"\0" * 600)
        self.assertEqual(cm.exception.kind, "malformed")

    def test_no_data_rows(self):
        with self.assertRaises(cc.FetchError) as cm:
            cc.parse_eia_xls(_fake_xls([]))
        self.assertEqual(cm.exception.kind, "no_history")

    def test_rk_decoding(self):
        self.assertEqual(cc._rk(_rk_int(12345)), 12345.0)
        self.assertEqual(cc._rk((2944 << 2) | 3), 29.44)
        self.assertEqual(cc._rk((-5 & 0x3FFFFFFF) << 2 | 2), -5.0)
        hi = struct.unpack("<I", struct.pack("<d", 1.5)[4:])[0]
        self.assertEqual(cc._rk(hi), 1.5)


class _Resp:
    def __init__(self, status, payload=None, content=b""):
        self.status_code, self._p, self.content = status, payload, content

    def json(self):
        if self._p is None:
            raise ValueError("no json")
        return self._p


class _Session:
    """Fake requests.Session: URL substring -> list of responses (consumed in order, last one repeats)."""

    def __init__(self, routes):
        self.routes, self.headers, self.calls = routes, {}, []

    def get(self, url, timeout=None):
        self.calls.append(url)
        for key, resps in self.routes.items():
            if key in url:
                return resps.pop(0) if len(resps) > 1 else resps[0]
        return _Resp(404, {"chart": {"result": None, "error": {"code": "Not Found", "description": "No data found"}}})


class CollectTests(unittest.TestCase):
    def _fetcher(self, routes):
        s = _Session(routes)
        return cc.Fetcher(session=s, sleep=lambda x: None, min_interval=0.0), s

    def test_retry_then_success_and_manifest(self):
        ok = _Resp(200, _payload([_ts(2026, 12, 1), _ts(2026, 12, 2)], [10.0, 11.0]))
        f, s = self._fetcher({"/chart/GLD?": [_Resp(429), _Resp(503), ok]})
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            m = cc.collect(out, fetcher=f, now=NOW, datasets={"etf"})
            self.assertEqual(sum("/chart/GLD?" in u for u in s.calls), 3)
            e = m["files"]["etf/GLD.parquet"]
            self.assertEqual((e["rows"], e["first_date"], e["last_date"]), (2, "2026-12-01", "2026-12-02"))
            self.assertEqual(e["sha256"], cc.sha256_file(out / "etf/GLD.parquet"))
            self.assertIn("/chart/GLD?", e["source_url"])
            self.assertEqual(m["failed"]["etf/JJC"]["kind"], "not_found")       # per-symbol error, run continued
            self.assertEqual(list(pd.read_parquet(out / "etf/GLD.parquet").columns), cc.BAR_COLUMNS)
            self.assertEqual(json.loads((out / "MANIFEST.json").read_text())["collected"], m["collected"])
            self.assertFalse([p for p in out.rglob("*.tmp")])

    def test_retries_exhausted_is_transport_failure(self):
        f, _ = self._fetcher({"/chart/": [_Resp(429)]})
        with tempfile.TemporaryDirectory() as td:
            m = cc.collect(Path(td), fetcher=f, now=NOW, datasets={"index"})
            self.assertEqual(m["files"], {})
            self.assertEqual(m["failed"]["index/^SPGSCI"]["kind"], "transport")

    def test_expired_contract_file_is_kept_and_marked_stale(self):
        ok = _Resp(200, _payload([_ts(2026, 12, 1)], [70.0]))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            f, _ = self._fetcher({"/chart/CLZ26.NYM?": [ok]})
            m1 = cc.collect(out, fetcher=f, now=NOW, datasets={"fut_contracts"})
            self.assertEqual(list(m1["files"]), ["fut_contracts/CL/CLZ26.NYM.parquet"])
            self.assertEqual(m1["failed"], {})                                   # 404 contracts are not "failures"
            f2, _ = self._fetcher({})                                            # Yahoo dropped the contract
            later = datetime(2027, 1, 20, tzinfo=timezone.utc)
            m2 = cc.collect(out, fetcher=f2, now=later, datasets={"fut_contracts"})
            e = m2["files"]["fut_contracts/CL/CLZ26.NYM.parquet"]
            self.assertTrue(e["stale"])
            self.assertEqual(e["collected"], m1["collected"])
            self.assertTrue((out / "fut_contracts/CL/CLZ26.NYM.parquet").is_file())

    def test_partial_run_keeps_other_datasets_in_manifest(self):
        ok = _Resp(200, _payload([_ts(2026, 12, 1)], [10.0]))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            f, _ = self._fetcher({"/chart/GLD?": [ok]})
            cc.collect(out, fetcher=f, now=NOW, datasets={"etf"})
            f, _ = self._fetcher({"/chart/%5ESPGSCI?": [ok]})
            m = cc.collect(out, fetcher=f, now=NOW, datasets={"index"})
            self.assertIn("index/SPGSCI.parquet", m["files"])
            self.assertNotIn("stale", m["files"]["etf/GLD.parquet"])             # etf was not attempted this time
            self.assertEqual(m["failed"]["etf/JJC"]["kind"], "not_found")        # earlier failure record kept

    def test_index_snapshot_appends(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            f, _ = self._fetcher({"/chart/": [_Resp(200, _payload([], []))]})
            cc.collect(out, fetcher=f, now=NOW, datasets={"index_snap"})
            p2 = _payload([], [])
            p2["chart"]["result"][0]["meta"]["regularMarketTime"] = _ts(2026, 12, 7, 21, 0)
            f, _ = self._fetcher({"/chart/": [_Resp(200, p2)]})
            cc.collect(out, fetcher=f, now=NOW, datasets={"index_snap"})
            snap = pd.read_parquet(out / "index_snap/gsci_quotes.parquet")
            self.assertEqual(len(snap), 2)                                       # fake symbol "TEST", two dates
            self.assertEqual(sorted(d.date() for d in snap["asof_date"]), [date(2026, 12, 4), date(2026, 12, 7)])

    def test_eia_dataset(self):
        blob = _fake_xls([(30410, 29.44), (30411, 29.71)])
        f, _ = self._fetcher({"eia.gov": [_Resp(200, content=blob)]})
        with tempfile.TemporaryDirectory() as td:
            m = cc.collect(Path(td), fetcher=f, now=NOW, datasets={"eia_fut"})
            self.assertEqual(len(m["files"]), 16)
            self.assertEqual(m["files"]["eia_fut/RCLC1.parquet"]["first_date"], "1983-04-04")


if __name__ == "__main__":
    unittest.main()
