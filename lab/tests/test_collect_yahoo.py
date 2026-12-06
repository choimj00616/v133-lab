"""Tests for lab.collectors.yahoo: pure conversion on synthetic chart payloads, retry logic and the store round
trip with a fake HTTP session. No network, no real lab_data (a temp ``LAB_DATA_DIR`` is used)."""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest import mock

import numpy as np
import pandas as pd
import requests

from lab import qa, store
from lab.collectors import yahoo as Y
from lab.collectors.yahoo import CollectError

UTC = timezone.utc
NOW = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)   # far after every synthetic bar: nothing is "today"


def ts_of(d: str, hour_utc: int = 15) -> int:
    """UTC timestamp of ``d`` at ``hour_utc`` (15:00 UTC is 10:00/11:00 in New York: same local date all year)."""
    return int(datetime.fromisoformat(d).replace(hour=hour_utc, tzinfo=UTC).timestamp())


def make_payload(rows, splits=(), dividends=(), symbol="TEST", tz="America/New_York", meta_extra=None):
    """Chart payload as Yahoo would return it. ``rows``: (date, o, h, l, c, v) in YAHOO terms (already split-adjusted
    as of fetch time). ``splits``: (date, numerator, denominator). ``dividends``: (date, yahoo amount)."""
    meta = {"symbol": symbol, "exchangeTimezoneName": tz, "gmtoffset": -18000, "fullExchangeName": "NasdaqGS",
            "instrumentType": "EQUITY"}
    meta.update(meta_extra or {})
    cols = list(zip(*rows)) if rows else [[]] * 6
    ev = {}
    if splits:
        ev["splits"] = {str(ts_of(d)): {"date": ts_of(d), "numerator": n, "denominator": m,
                                        "splitRatio": f"{n}:{m}"} for d, n, m in splits}
    if dividends:
        ev["dividends"] = {str(ts_of(d)): {"date": ts_of(d), "amount": a} for d, a in dividends}
    res = {"meta": meta, "timestamp": [ts_of(r[0]) for r in rows],
           "indicators": {"quote": [{"open": list(cols[1]), "high": list(cols[2]), "low": list(cols[3]),
                                     "close": list(cols[4]), "volume": list(cols[5])}],
                          "adjclose": [{"adjclose": list(cols[4])}]}}
    if ev:
        res["events"] = ev
    return {"chart": {"result": [res], "error": None}}


def flat(d, px, vol=1000.0):
    """A flat bar (O=H=L=C=px)."""
    return (d, px, px, px, px, vol)


class ConversionTests(unittest.TestCase):
    def conv(self, payload, now=NOW):
        return Y.convert_chart(payload, ticker="TEST", now=now, fetched_at=now)

    def test_no_events_is_identity(self):
        p = make_payload([(f"2020-01-0{i}", 10 + i, 11 + i, 9 + i, 10.5 + i, 100.0 * i) for i in (2, 3, 6)])
        c = self.conv(p)
        self.assertEqual(list(c.bars["close"]), [12.5, 13.5, 16.5])
        self.assertEqual(list(c.bars["volume"]), [200.0, 300.0, 600.0])
        self.assertEqual(c.bars["source"].unique().tolist(), ["yahoo_chart"])
        self.assertTrue(c.events.empty)
        self.assertEqual(c.stats["n_splits"], 0)

    def test_forward_split_4_for_1(self):
        # as traded: 400, 404 before the 4:1 ex-date 2020-01-06; 101 after. Yahoo shows the first two / 4.
        p = make_payload([flat("2020-01-02", 100.0, 4000), flat("2020-01-03", 101.0, 5000),
                          flat("2020-01-06", 101.0, 20000)], splits=[("2020-01-06", 4, 1)])
        c = self.conv(p)
        self.assertEqual(list(c.bars["close"]), [400.0, 404.0, 101.0])           # x F, ex-date bar unscaled
        self.assertEqual(list(c.bars["volume"]), [1000.0, 1250.0, 20000.0])     # / F
        self.assertEqual(c.events.to_dict("records")[0]["value"], 4.0)
        self.assertEqual(c.events.iloc[0]["kind"], "split")
        self.assertEqual(c.events.iloc[0]["date"], pd.Timestamp("2020-01-06"))

    def test_reverse_split_1_for_10(self):
        # as traded: 2.0 / 2.2 before the 1:10 reverse split; 20.5 after. Yahoo shows the old prices x10.
        p = make_payload([flat("2020-01-02", 20.0, 100), flat("2020-01-03", 22.0, 100), flat("2020-01-06", 20.5, 900)],
                         splits=[("2020-01-06", 1, 10)])
        c = self.conv(p)
        self.assertEqual(list(c.bars["close"]), [2.0, 2.2, 20.5])
        self.assertEqual(list(c.bars["volume"]), [1000.0, 1000.0, 900.0])
        self.assertAlmostEqual(c.events.iloc[0]["value"], 0.1)

    def test_reverse_split_volume_quantization_is_reported(self):
        # 1:10 reverse split: yahoo integer volume 0 and 3 before the split become 0 and 30 shares as traded;
        # the zero-volume bar with a price range is counted, the quantum is 10 shares.
        p = make_payload([("2020-01-02", 20.0, 21.0, 19.0, 20.0, 0.0), ("2020-01-03", 20.0, 21.0, 19.0, 20.0, 3.0),
                          flat("2020-01-06", 2.0, 500)], splits=[("2020-01-06", 1, 10)])
        c = self.conv(p)
        self.assertEqual(c.bars["volume"].tolist(), [0.0, 30.0, 500.0])
        self.assertEqual(c.stats["zero_volume_range_bars"], 1)
        self.assertAlmostEqual(c.stats["volume_quantum_max"], 10.0)

    def test_float32_noise_removed_after_scaling(self):
        # yahoo serves float32: 111.7775 arrives as 111.77749633789...; x20 must come back as 2235.55 exactly.
        y = float(np.float32(111.7775))
        p = make_payload([flat("2020-01-02", y), flat("2020-01-06", 110.0)], splits=[("2020-01-06", 20, 1)])
        c = self.conv(p)
        self.assertEqual(c.bars["close"].iloc[0], 2235.55)
        self.assertEqual(self.conv(make_payload([flat("2020-01-02", float(np.float32(90.015)))])).bars["close"].iloc[0], 90.015)

    def test_two_splits(self):
        # 2:1 on 01-06 then 3:1 on 01-08. Yahoo prices before 01-06 are traded/6, between are traded/3.
        p = make_payload([flat("2020-01-02", 10.0, 600), flat("2020-01-06", 20.0, 300), flat("2020-01-07", 21.0, 300),
                          flat("2020-01-08", 7.0, 50), flat("2020-01-09", 7.5, 50)],
                         splits=[("2020-01-06", 2, 1), ("2020-01-08", 3, 1)])
        c = self.conv(p)
        self.assertEqual(list(c.bars["close"]), [60.0, 60.0, 63.0, 7.0, 7.5])
        self.assertEqual(list(c.bars["volume"]), [100.0, 100.0, 100.0, 50.0, 50.0])
        self.assertEqual(c.events[c.events.kind == "split"]["value"].tolist(), [2.0, 3.0])

    def test_dividends_before_and_after_split(self):
        # as-traded dividends: 1.20 (before the 4:1 split, yahoo shows 0.30), 0.40 on the split date itself
        # (yahoo 0.40: no later split), 0.50 after (yahoo 0.50).
        p = make_payload([flat("2020-01-02", 100.0), flat("2020-01-06", 101.0), flat("2020-01-08", 101.0)],
                         splits=[("2020-01-06", 4, 1)],
                         dividends=[("2020-01-03", 0.30), ("2020-01-06", 0.40), ("2020-01-08", 0.50)])
        c = self.conv(p)
        d = c.events[c.events.kind == "dividend"]
        self.assertEqual(d["date"].dt.strftime("%Y-%m-%d").tolist(), ["2020-01-03", "2020-01-06", "2020-01-08"])
        np.testing.assert_allclose(d["value"].to_numpy(), [1.20, 0.40, 0.50])
        self.assertEqual(c.stats["n_dividends"], 3)

    def test_dividend_noise_is_rounded(self):
        # AAPL-like: yahoo 0.094643 x 28 would show 2.650004; stored as 2.65.
        p = make_payload([flat("2020-01-02", 10.0), flat("2020-01-06", 11.0)], splits=[("2020-01-06", 28, 1)],
                         dividends=[("2020-01-03", 0.094643)])
        c = self.conv(p)
        self.assertEqual(c.events[c.events.kind == "dividend"]["value"].tolist(), [2.65])

    def test_events_sorted_by_date_then_kind_and_valid_for_store(self):
        p = make_payload([flat("2020-01-02", 10.0), flat("2020-01-06", 11.0)], splits=[("2020-01-06", 2, 1)],
                         dividends=[("2020-01-06", 0.1)])
        c = self.conv(p)
        self.assertEqual(c.events["kind"].tolist(), ["dividend", "split"])

    def test_null_rows_dropped_and_counted(self):
        rows = [flat("2020-01-02", 10.0), (("2020-01-03"), None, None, None, None, None),
                ("2020-01-06", None, 11.0, 9.0, 10.0, 100.0),            # null open with a close: dropped
                ("2020-01-07", 10.0, 11.0, 9.0, 10.0, None),            # null volume: dropped
                flat("2020-01-08", 10.0), flat("2020-01-09", 0.0)]      # non-positive price: dropped
        c = self.conv(make_payload(rows))
        self.assertEqual(c.bars["date"].dt.strftime("%Y-%m-%d").tolist(), ["2020-01-02", "2020-01-08"])
        s = c.stats
        self.assertEqual((s["null_close"], s["null_ohl"], s["null_volume"], s["nonpositive_price"]), (1, 1, 1, 1))
        self.assertEqual((s["dropped_bad_bars"], s["dropped_bad_bar_dates"]), (1, ["2020-01-09"]))

    def test_empty_and_error_payloads_fail(self):
        with self.assertRaises(CollectError):
            self.conv({"chart": {"result": None, "error": {"code": "Not Found", "description": "No data found"}}})
        with self.assertRaises(CollectError):
            self.conv({"chart": {"result": [], "error": None}})
        with self.assertRaises(CollectError):
            self.conv({})
        with self.assertRaises(CollectError):
            self.conv(make_payload([]))
        with self.assertRaises(CollectError):                     # all rows null
            self.conv(make_payload([("2020-01-02", None, None, None, None, None)]))

    def test_symbol_mismatch_fails(self):
        with self.assertRaises(CollectError):
            self.conv(make_payload([flat("2020-01-02", 1.0)], symbol="OTHER"))

    def test_duplicate_dates_keep_last(self):
        p = make_payload([flat("2020-01-02", 10.0), flat("2020-01-03", 11.0), flat("2020-01-03", 12.0)])
        c = self.conv(p)
        self.assertEqual(list(c.bars["close"]), [10.0, 12.0])
        self.assertEqual(c.stats["duplicate_dates"], 1)

    def test_partial_bar_today_excluded_until_after_close(self):
        # "today" 2020-01-08 in New York. Close 16:00 EST = 21:00 UTC; margin 20 min.
        rows = [flat("2020-01-07", 10.0), flat("2020-01-08", 11.0)]
        during = datetime(2020, 1, 8, 18, 0, tzinfo=UTC)          # 13:00 EST
        just_closed = datetime(2020, 1, 8, 21, 5, tzinfo=UTC)     # 16:05 EST, inside the margin
        after = datetime(2020, 1, 8, 21, 30, tzinfo=UTC)          # 16:30 EST
        for now, n, excl in ((during, 1, 1), (just_closed, 1, 1), (after, 2, 0)):
            c = Y.convert_chart(make_payload(rows), ticker="TEST", now=now)
            self.assertEqual(len(c.bars), n)
            self.assertEqual(c.stats["partial_bar_excluded"], excl)

    def test_partial_bar_uses_meta_regular_end_when_same_day(self):
        # half day: regular session ends 13:00 EST = 18:00 UTC
        rows = [flat("2020-01-07", 10.0), flat("2020-01-08", 11.0)]
        meta = {"currentTradingPeriod": {"regular": {"end": int(datetime(2020, 1, 8, 18, 0, tzinfo=UTC).timestamp())}}}
        c = Y.convert_chart(make_payload(rows, meta_extra=meta), ticker="TEST",
                            now=datetime(2020, 1, 8, 18, 30, tzinfo=UTC))
        self.assertEqual(len(c.bars), 2)

    def test_exchange_local_date(self):
        # 2020-01-02 03:00 UTC is still Jan 1 (22:00) in New York but already Jan 2 in Tokyo.
        t = int(datetime(2020, 1, 2, 3, 0, tzinfo=UTC).timestamp())
        self.assertEqual(Y._local_date(t, Y._exchange_tz({"exchangeTimezoneName": "America/New_York"})), date(2020, 1, 1))
        self.assertEqual(Y._local_date(t, Y._exchange_tz({"exchangeTimezoneName": "Asia/Tokyo"})), date(2020, 1, 2))
        self.assertEqual(Y._local_date(t, Y._exchange_tz({"gmtoffset": -18000})), date(2020, 1, 1))   # fallback
        with self.assertRaises(CollectError):
            Y._exchange_tz({})

    def test_ohlc_rounding_clipped_but_real_violation_fails(self):
        ok = make_payload([("2020-01-02", 10.0, 10.0, 10.0, 10.0005, 100.0)])   # high < close by 5e-5 relative
        c = self.conv(ok)
        self.assertEqual(c.stats["ohlc_clips"], 1)
        self.assertEqual(c.bars["high"].iloc[0], 10.0005)
        self.assertEqual(c.stats["dropped_bad_bars"], 0)
        # 5 of 10 bars with a 5 % violation: more than max(3, 0.2 %) bad bars -> the ticker fails
        rows = [("2020-01-%02d" % d, 10.0, 10.0, 10.0, 10.5 if d % 2 == 0 else 10.0, 100.0) for d in range(1, 11)]
        with self.assertRaises(CollectError) as cm:
            self.conv(make_payload(rows))
        self.assertEqual(cm.exception.kind, Y.BAD_BARS)

    def test_converted_frames_pass_store_and_qa_split_visibility(self):
        # 4:1 split with as-traded closes 400 -> 100; QA's split-visibility check must be satisfied.
        rows = [flat(f"2020-01-{d:02d}", 100.0, 1000) for d in (2, 3, 6, 7, 8)]
        p = make_payload(rows, splits=[("2020-01-07", 4, 1)], dividends=[("2020-01-03", 0.25)])
        c = self.conv(p)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LAB_DATA_DIR": tmp}):
            store.write_bars("US:TEST:TEST", c.bars)
            store.write_events("US:TEST:TEST", c.events)
            rep = qa.run_qa(["US:TEST:TEST"])
            self.assertFalse([f for f in rep.findings if f.code in ("split_not_visible", "unexplained_jump")], rep.findings)
            b = store.read_bars("US:TEST:TEST")
            self.assertEqual(b["close"].tolist(), [400.0, 400.0, 400.0, 100.0, 100.0])

    def test_double_adjustment_is_visible_to_qa(self):
        """Guard for the failure this project had before: if the factor were applied to the already
        as-traded series again, QA must flag it (here: the split event with bars NOT dropping)."""
        rows = [flat(f"2020-01-{d:02d}", 100.0, 1000) for d in (2, 3, 6, 7, 8)]
        c = self.conv(make_payload(rows))                        # no split in the bars ...
        ev = pd.DataFrame({"date": [pd.Timestamp("2020-01-07")], "kind": ["split"], "value": [4.0]})  # ... but event
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LAB_DATA_DIR": tmp}):
            store.write_bars("US:TEST:TEST", c.bars)
            store.write_events("US:TEST:TEST", ev)
            rep = qa.run_qa(["US:TEST:TEST"])
            self.assertTrue([f for f in rep.findings if f.code == "split_not_visible"])


class FakeResp:
    def __init__(self, status=200, body=None, headers=None, text=""):
        self.status_code, self._body, self.headers, self.text = status, body, headers or {}, text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeSession:
    """Returns the queued responses in order (an Exception instance is raised); records the calls."""

    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, params, headers, timeout))
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return r


class FetchTests(unittest.TestCase):
    def test_retry_on_429_and_5xx_then_success(self):
        s = FakeSession([FakeResp(429), FakeResp(503), requests.Timeout("slow"), FakeResp(200, {"chart": {}})])
        slept = []
        out = Y.fetch_chart("AAPL", date(2000, 1, 1), session=s, now=NOW, sleep=slept.append)
        self.assertEqual(out, {"chart": {}})
        self.assertEqual(len(s.calls), 4)
        self.assertEqual(slept, [1.0, 2.0, 4.0])                  # exponential backoff

    def test_gives_up_after_max_retries(self):
        s = FakeSession([FakeResp(500)])
        slept = []
        with self.assertRaises(CollectError):
            Y.fetch_chart("AAPL", date(2000, 1, 1), session=s, now=NOW, sleep=slept.append)
        self.assertEqual(len(s.calls), Y.MAX_RETRIES + 1)
        self.assertEqual(len(slept), Y.MAX_RETRIES)

    def test_404_is_immediate_failure(self):
        s = FakeSession([FakeResp(404, {"chart": {"error": {"code": "Not Found", "description": "No data found"}}})])
        with self.assertRaises(CollectError) as cm:
            Y.fetch_chart("ZZZZ", date(2000, 1, 1), session=s, now=NOW, sleep=lambda _: None)
        self.assertEqual(len(s.calls), 1)
        self.assertIn("No data found", str(cm.exception))

    def test_request_shape(self):
        s = FakeSession([FakeResp(200, {"chart": {}})])
        Y.fetch_chart("BRK.B", date(2000, 1, 1), session=s, now=NOW, sleep=lambda _: None)
        url, params, headers, timeout = s.calls[0]
        self.assertTrue(url.endswith("/v8/finance/chart/BRK-B"))
        self.assertEqual((params["interval"], params["events"], params["includeAdjustedClose"]),
                         ("1d", "div,splits", "true"))
        self.assertEqual(params["period1"], 946684800)
        self.assertGreater(params["period2"], int(NOW.timestamp()))   # always to "now" (+1 day)
        self.assertIn("Mozilla", headers["User-Agent"])
        self.assertIsNotNone(timeout)


class CollectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.dict(os.environ, {"LAB_DATA_DIR": self.tmp.name})
        p.start()
        self.addCleanup(p.stop)
        rows = [flat(f"2020-01-{d:02d}", 100.0, 1000) for d in (2, 3, 6, 7, 8)]
        self.payload = make_payload(rows, splits=[("2020-01-07", 4, 1)], dividends=[("2020-01-03", 0.25)])

    def test_collect_one_writes_store_and_status(self):
        s = FakeSession([FakeResp(200, self.payload)])
        rec = Y.collect_one("US:TEST:TEST", "TEST", date(2000, 1, 1), None, session=s, now=NOW)
        self.assertTrue(rec["ok"], rec)
        self.assertEqual((rec["rows"], rec["n_splits"], rec["n_dividends"]), (5, 1, 1))
        self.assertEqual(rec["first_date"], "2020-01-02")
        b = store.read_bars("US:TEST:TEST")
        self.assertEqual(b["close"].tolist(), [400.0, 400.0, 400.0, 100.0, 100.0])
        self.assertEqual(store.read_events("US:TEST:TEST")["value"].tolist(), [1.0, 4.0])

    def test_end_filters_bars_but_split_adjustment_uses_later_splits(self):
        s = FakeSession([FakeResp(200, self.payload)])
        rec = Y.collect_one("US:TEST:TEST", "TEST", date(2000, 1, 1), date(2020, 1, 3), session=s, now=NOW)
        self.assertTrue(rec["ok"], rec)
        b = store.read_bars("US:TEST:TEST")
        self.assertEqual(b["date"].dt.strftime("%Y-%m-%d").tolist(), ["2020-01-02", "2020-01-03"])
        self.assertEqual(b["close"].tolist(), [400.0, 400.0])        # still x4 although the split is after --end
        self.assertEqual(store.read_events("US:TEST:TEST")["kind"].tolist(), ["dividend"])

    def test_failure_writes_nothing_and_keeps_old_file(self):
        s = FakeSession([FakeResp(200, self.payload)])
        Y.collect_one("US:TEST:TEST", "TEST", date(2000, 1, 1), None, session=s, now=NOW)
        before = store.read_bars("US:TEST:TEST")
        empty = {"chart": {"result": None, "error": {"code": "Not Found", "description": "x"}}}
        rec = Y.collect_one("US:TEST:TEST", "TEST", date(2000, 1, 1), None,
                            session=FakeSession([FakeResp(200, empty)]), now=NOW)
        self.assertFalse(rec["ok"])
        self.assertIn("CollectError", rec["reason"])
        pd.testing.assert_frame_equal(before, store.read_bars("US:TEST:TEST"))

    def test_run_status_resume_and_exit_code(self):
        good = FakeResp(200, self.payload)
        bad = FakeResp(404, {"chart": {"error": {"code": "Not Found", "description": "gone"}}})
        pairs = [("US:TEST:TEST", "TEST"), ("US:TEST:NOPE", "NOPE")]

        class Router:
            calls: list[str] = []

            def get(self_, url, **kw):
                Router.calls.append(url)
                return good if url.endswith("/TEST") else bad

        with mock.patch.object(Y.time, "sleep"):
            n_ok, n_fail, n_skip = Y.run(pairs, date(2000, 1, 1), None, session=Router(), sleep_s=0.0)
        self.assertEqual((n_ok, n_fail, n_skip), (1, 1, 0))
        st = Y.load_status()
        self.assertTrue(st["US:TEST:TEST"]["ok"])
        self.assertFalse(st["US:TEST:NOPE"]["ok"])
        self.assertIn("gone", st["US:TEST:NOPE"]["reason"])
        Router.calls.clear()
        with mock.patch.object(Y.time, "sleep"):
            n_ok, n_fail, n_skip = Y.run(pairs, date(2000, 1, 1), None, session=Router(), sleep_s=0.0, resume=True)
        self.assertEqual((n_ok, n_fail, n_skip), (0, 1, 1))             # the ok sid is skipped, the failed retried
        self.assertEqual(len(Router.calls), 1)

    def test_cli_exit_codes(self):
        with mock.patch.object(Y, "run", return_value=(1, 1, 0)):
            self.assertEqual(Y.main(["--start", "2000-01-01", "--tickers", "AAPL,MSFT"]), 1)
        with mock.patch.object(Y, "run", return_value=(2, 0, 0)) as r:
            self.assertEqual(Y.main(["--start", "2000-01-01", "--tickers", "AAPL,MSFT", "--limit", "1"]), 0)
            pairs = r.call_args[0][0]
            self.assertEqual(pairs, [("US:TEST:AAPL", "AAPL"), ("US:TEST:MSFT", "MSFT")])

    def test_pairs_from_identity_picks_open_ticker(self):
        t = pd.DataFrame({"sid": ["A", "A", "B"], "ticker": ["OLD", "NEW", "BBB"], "exchange": ["X"] * 3,
                          "from_date": pd.to_datetime(["2010-01-01", "2015-01-01", "2012-01-01"]),
                          "to_date": pd.to_datetime(["2014-12-31", None, "2020-01-01"])})
        store.write_tickers(t)
        self.assertEqual(Y.pairs_from_identity(), [("A", "NEW")])        # B's ticker is closed


def long_rows(n, start="2010-01-04", px=50.0):
    """``n`` business-day rows of a slowly rising, OHLC-consistent series (yahoo terms)."""
    days = pd.bdate_range(start, periods=n)
    return [(str(d.date()), px + i * 0.01, px + i * 0.01 + 0.5, px + i * 0.01 - 0.5, px + i * 0.01 + 0.1, 1000.0)
            for i, d in enumerate(days)]


def corrupt(rows, idx, field="open", value=None):
    """Copy of ``rows`` with one OHLC field of row ``idx`` replaced (default: open far above the high)."""
    pos = {"open": 1, "high": 2, "low": 3, "close": 4}[field]
    r = list(rows[idx])
    r[pos] = value if value is not None else r[2] * 1.5
    out = list(rows)
    out[idx] = tuple(r)
    return out


def rescale_from(rows, idx, k):
    """Rows with the prices of rows ``idx`` and later divided by ``k`` (an unadjusted split visible in the bars)."""
    return [r if i < idx else (r[0],) + tuple(x / k for x in r[1:5]) + (r[5],) for i, r in enumerate(rows)]


class BadBarPolicyTests(unittest.TestCase):
    def conv(self, payload):
        return Y.convert_chart(payload, ticker="TEST", now=NOW, fetched_at=NOW)

    def test_one_bad_bar_among_1000_is_dropped_and_counted(self):
        rows = long_rows(1000)
        bad_date = rows[500][0]
        c = self.conv(make_payload(corrupt(rows, 500)))
        self.assertEqual(len(c.bars), 999)
        self.assertNotIn(pd.Timestamp(bad_date), set(c.bars["date"]))
        self.assertEqual(c.stats["dropped_bad_bars"], 1)
        self.assertEqual(c.stats["dropped_bad_bar_dates"], [bad_date])
        self.assertEqual(c.stats["ohlc_violations"], 1)
        # the neighbours are untouched: nothing repaired or invented
        self.assertEqual(c.bars["close"].iloc[499], round(rows[499][4], 2))
        self.assertEqual(c.bars["close"].iloc[500], round(rows[501][4], 2))

    def test_limit_is_max_3_or_0p2_percent_of_raw_rows(self):
        def with_bad(n_rows, k):
            r = long_rows(n_rows)
            for i in range(k):
                r = corrupt(r, 100 + 10 * i)
            return make_payload(r)
        self.assertEqual(self.conv(with_bad(1000, 3)).stats["dropped_bad_bars"], 3)     # 0.2 % = 2 -> floor of 3
        with self.assertRaises(CollectError) as cm:
            self.conv(with_bad(1000, 4))
        self.assertEqual((cm.exception.kind, cm.exception.stats["dropped_bad_bars"]), (Y.BAD_BARS, 4))
        self.assertEqual(self.conv(with_bad(3000, 6)).stats["dropped_bad_bars"], 6)     # 0.2 % of 3000 = 6
        with self.assertRaises(CollectError):
            self.conv(with_bad(3000, 7))

    def test_many_bad_bars_fail_with_class_and_listed_dates(self):
        rows = long_rows(200)
        for i in range(10):
            rows = corrupt(rows, 20 + 5 * i)
        with self.assertRaises(CollectError) as cm:
            self.conv(make_payload(rows))
        e = cm.exception
        self.assertEqual(e.kind, Y.BAD_BARS)
        self.assertEqual(e.stats["dropped_bad_bars"], 10)
        self.assertEqual(len(e.stats["dropped_bad_bar_dates"]), 10)
        self.assertIn("10 bad bars", str(e))

    def test_nonpositive_and_ohlc_bars_share_one_budget_and_dates_are_capped_at_20(self):
        r = long_rows(12000)                                      # allowed = 0.2 % x 12000 = 24
        for i in range(24):
            r = corrupt(r, 100 + 10 * i) if i % 2 else corrupt(r, 100 + 10 * i, "close", 0.0)
        c = self.conv(make_payload(r))
        self.assertEqual(c.stats["dropped_bad_bars"], 24)
        self.assertEqual(len(c.stats["dropped_bad_bar_dates"]), 20)
        self.assertEqual((c.stats["nonpositive_price"], c.stats["ohlc_violations"]), (12, 12))
        self.assertEqual(len(c.bars), 12000 - 24)
        with self.assertRaises(CollectError):
            self.conv(make_payload(corrupt(r, 11000)))            # a 25th bad bar

    def test_bad_bar_next_to_a_split_is_dropped_not_repaired(self):
        rows = long_rows(30)
        c = self.conv(make_payload(corrupt(rows, 10), splits=[(rows[15][0], 2, 1)]))
        self.assertEqual(len(c.bars), 29)
        self.assertEqual(c.stats["dropped_bad_bars"], 1)


class BadEventPolicyTests(unittest.TestCase):
    def conv(self, payload):
        return Y.convert_chart(payload, ticker="TEST", now=NOW, fetched_at=NOW)

    def test_bad_dividends_dropped_and_counted_good_ones_kept(self):
        rows = long_rows(50)
        divs = [(rows[5][0], 0.0), (rows[10][0], -0.2), (rows[15][0], float("nan")), (rows[20][0], 0.25)]
        c = self.conv(make_payload(rows, dividends=divs))
        self.assertEqual(c.events["kind"].tolist(), ["dividend"])
        self.assertEqual(c.events["value"].tolist(), [0.25])
        self.assertEqual(c.stats["dropped_bad_events"], 3)
        self.assertEqual({e["date"] for e in c.stats["dropped_bad_event_dates"]}, {rows[5][0], rows[10][0], rows[15][0]})
        self.assertNotIn("warning", c.stats)                      # a dropped dividend needs no warning
        self.assertEqual(c.stats["nonpositive_dividends_dropped"], 3)

    def test_dividend_that_rounds_to_zero_after_split_scaling_is_dropped(self):
        # SUNE 2021-09-29: yahoo 3.5 x F(1/600000) = 5.8e-6 -> 0.0 at 4 decimals, which the store rejects.
        rows = long_rows(40)
        p = make_payload(rows, splits=[(rows[30][0], 1, 600000)],
                         dividends=[(rows[5][0], 3.5), (rows[10][0], 2100000.0)])
        c = self.conv(p)
        d = c.events[c.events.kind == "dividend"]
        self.assertEqual(d["date"].dt.strftime("%Y-%m-%d").tolist(), [rows[10][0]])
        np.testing.assert_allclose(d["value"].to_numpy(), [3.5])
        self.assertEqual(c.stats["dropped_bad_events"], 1)
        self.assertEqual(c.stats["dropped_bad_event_dates"][0]["kind"], "dividend")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LAB_DATA_DIR": tmp}):
            store.write_events("US:TEST:TEST", c.events)          # the store accepts what the collector keeps

    def test_bad_split_without_price_discontinuity_is_ok_with_warning(self):
        rows = long_rows(60)
        c = self.conv(make_payload(rows, splits=[(rows[30][0], 0, 1), (rows[40][0], 2, 1)]))   # numerator 0: invalid
        self.assertEqual(c.stats["warning"], "split_event_dropped")
        self.assertEqual(c.stats["dropped_bad_events"], 1)
        self.assertEqual(c.stats["dropped_bad_event_dates"][0]["kind"], "split")
        self.assertEqual(c.events[c.events.kind == "split"]["value"].tolist(), [2.0])
        # the dropped split's factor is NOT applied: bars before row 30 are scaled by the valid 2:1 split only
        self.assertAlmostEqual(c.bars["close"].iloc[0], round(rows[0][4] * 2, 2))

    def test_bad_split_with_price_discontinuity_fails(self):
        rows = rescale_from(long_rows(60), 30, 4)                 # prices fall 4:1 at row 30 although unadjusted
        for field, bad in (("denominator", 0), ("numerator", 0), ("numerator", float("nan"))):
            p = make_payload(rows, splits=[(rows[30][0], 4, 1)])
            next(iter(p["chart"]["result"][0]["events"]["splits"].values()))[field] = bad
            with self.assertRaises(CollectError) as cm:
                self.conv(p)
            self.assertEqual(cm.exception.kind, Y.BAD_EVENTS)
            self.assertIn("jumps", str(cm.exception))

    def test_discontinuity_window_is_one_row_each_side_of_the_event_date(self):
        # dropped split dated row 30; a 50 % price drop between rows (k-1, k) is inside the window for k = 30, 31
        def payload(k):
            rows = rescale_from(long_rows(60), k, 2)
            return make_payload(rows, splits=[(rows[30][0], 0, 1)])
        for k, ok in ((27, True), (28, True), (29, True), (30, False), (31, False), (32, True), (33, True)):
            if ok:
                self.assertEqual(self.conv(payload(k)).stats["warning"], "split_event_dropped", k)
            else:
                with self.assertRaises(CollectError, msg=k):
                    self.conv(payload(k))

    def test_split_without_usable_date_fails(self):
        rows = long_rows(30)
        p = make_payload(rows, splits=[(rows[10][0], 2, 1)])
        del next(iter(p["chart"]["result"][0]["events"]["splits"].values()))["date"]
        with self.assertRaises(CollectError) as cm:
            self.conv(p)
        self.assertEqual(cm.exception.kind, Y.BAD_EVENTS)


class NoHistoryTests(unittest.TestCase):
    def conv(self, payload):
        return Y.convert_chart(payload, ticker="TEST", now=NOW, fetched_at=NOW)

    def assertNoHistory(self, payload):
        with self.assertRaises(CollectError) as cm:
            self.conv(payload)
        self.assertEqual(cm.exception.kind, Y.NO_HISTORY, str(cm.exception))
        self.assertIn("no_history_at_source", str(cm.exception))
        return cm.exception

    def test_empty_history_is_no_history_at_source(self):
        e = self.assertNoHistory(make_payload([]))
        self.assertEqual(e.stats["raw_rows"], 0)

    def test_not_found_error_is_no_history_at_source(self):
        self.assertNoHistory({"chart": {"result": None, "error": {"code": "Not Found", "description": "No data found"}}})

    def test_single_stub_bar_with_zero_open_is_no_history_at_source(self):
        # WBD / BLFS / SLP / LPSN / SKYT / ATAI: one row, open 0.0
        e = self.assertNoHistory(make_payload([("2026-10-05", 0.0, 30.99, 30.94, 30.95, 40.0)]))
        self.assertEqual((e.stats["raw_rows"], e.stats["nonpositive_price"], e.stats["dropped_bad_bars"]), (1, 1, 1))

    def test_single_stub_bar_with_inconsistent_ohlc_is_no_history_at_source(self):
        # RLYB / CYCN / BNZI / OABIW / PSKY: one row whose close lies outside [low, high]
        e = self.assertNoHistory(make_payload([("2026-11-20", 15.32, 15.70, 15.15, 30.94, 55493.0)]))
        self.assertEqual((e.stats["raw_rows"], e.stats["ohlc_violations"]), (1, 1))

    def test_many_unusable_rows_are_not_a_stub(self):
        rows = [("2020-01-%02d" % d, 0.0, 1.0, 1.0, 1.0, 1.0) for d in range(1, 21)]
        with self.assertRaises(CollectError) as cm:
            self.conv(make_payload(rows))
        self.assertEqual(cm.exception.kind, Y.NO_VALID_BARS)

    def test_only_todays_unfinished_bar_is_not_no_history(self):
        with self.assertRaises(CollectError) as cm:
            Y.convert_chart(make_payload([flat("2020-01-08", 11.0)]), ticker="TEST",
                            now=datetime(2020, 1, 8, 18, 0, tzinfo=UTC))
        self.assertEqual(cm.exception.kind, Y.NO_VALID_BARS)

    def test_one_valid_bar_is_not_an_error(self):
        c = self.conv(make_payload([("2020-01-02", 10.0, 11.0, 9.0, 10.5, 100.0)]))
        self.assertEqual(len(c.bars), 1)

    def test_transport_failure_is_distinct_from_no_history(self):
        with mock.patch.object(Y.time, "sleep"), tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"LAB_DATA_DIR": tmp}):
            rec = Y.collect_one("US:TEST:TEST", "TEST", date(2000, 1, 1), None, session=FakeSession([FakeResp(503)]),
                                now=NOW, pause_s=0.0)
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["failure_class"], Y.TRANSPORT)
        self.assertNotIn("no_history_at_source", rec["reason"])


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.dict(os.environ, {"LAB_DATA_DIR": self.tmp.name})
        p.start()
        self.addCleanup(p.stop)
        self.one_row = make_payload([("2026-10-05", 0.0, 30.99, 30.94, 30.95, 40.0)])
        self.full_rows = long_rows(30, start="1999-10-01") + long_rows(30, start="2010-01-04")
        self.full = make_payload(self.full_rows, meta_extra={"dataGranularity": "1d"})

    def collect(self, responses, **kw):
        s = FakeSession(responses)
        with mock.patch.object(Y.time, "sleep"):
            rec = Y.collect_one("US:TEST:TEST", "TEST", date(2000, 1, 1), None, session=s, now=NOW, **kw)
        return rec, s

    def test_fallback_used_when_primary_returns_one_row(self):
        rec, s = self.collect([FakeResp(200, self.one_row), FakeResp(200, self.full)])
        self.assertTrue(rec["ok"], rec)
        self.assertEqual(rec["fetch_path"], Y.PATH_FALLBACK)
        self.assertEqual(len(s.calls), 2)
        (u1, p1, *_), (u2, p2, *_) = s.calls
        self.assertIn("query1.finance.yahoo.com", u1)
        self.assertEqual(p1["period1"], 946684800)
        self.assertIn("query2.finance.yahoo.com", u2)
        self.assertEqual(p2["period1"], 0)
        self.assertNotIn("range", p2)
        # --start is enforced on the fallback data (it asked for everything since 1970)
        self.assertEqual((rec["rows"], rec["first_date"], rec["fallback_rows"]), (30, "2010-01-04", 60))
        self.assertEqual(store.read_bars("US:TEST:TEST")["date"].min(), pd.Timestamp("2010-01-04"))

    def test_fallback_used_when_primary_is_empty_history(self):
        rec, _ = self.collect([FakeResp(200, make_payload([])), FakeResp(200, self.full)])
        self.assertTrue(rec["ok"], rec)
        self.assertEqual(rec["fetch_path"], Y.PATH_FALLBACK)

    def test_fallback_not_used_for_a_healthy_primary(self):
        rec, s = self.collect([FakeResp(200, self.full)])
        self.assertTrue(rec["ok"], rec)
        self.assertEqual((rec["fetch_path"], len(s.calls)), (Y.PATH_PRIMARY, 1))
        self.assertNotIn("fallback_tried", rec)

    def test_fallback_that_does_not_help_keeps_the_primary_diagnosis(self):
        rec, s = self.collect([FakeResp(200, self.one_row), FakeResp(200, self.one_row)])
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["failure_class"], Y.NO_HISTORY)
        self.assertEqual((rec["fetch_path"], rec["fallback_tried"], rec["fallback_rows"]),
                         (Y.PATH_PRIMARY, Y.PATH_FALLBACK, 1))
        self.assertEqual(len(s.calls), 2)
        self.assertEqual(rec["detail"]["raw_rows"], 1)

    def test_coarse_granularity_fallback_is_rejected(self):
        coarse = make_payload(self.full_rows, meta_extra={"dataGranularity": "3mo"})
        rec, _ = self.collect([FakeResp(200, self.one_row), FakeResp(200, coarse)])
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["failure_class"], Y.NO_HISTORY)

    def test_fallback_error_is_recorded_not_hidden(self):
        forbidden = FakeResp(403, {"chart": {"error": {"code": "Forbidden", "description": "x"}}})
        rec, _ = self.collect([FakeResp(200, self.one_row), forbidden])
        self.assertFalse(rec["ok"])
        self.assertIn("http_error", rec["fallback_error"])

    def test_no_fallback_on_404_and_none_when_disabled(self):
        nf = FakeResp(404, {"chart": {"error": {"code": "Not Found", "description": "No data found"}}})
        rec, s = self.collect([nf])
        self.assertEqual((rec["failure_class"], len(s.calls)), (Y.NO_HISTORY, 1))
        rec, s = self.collect([FakeResp(200, self.one_row)], fallback=False)
        self.assertEqual((rec["failure_class"], len(s.calls)), (Y.NO_HISTORY, 1))

    def test_fallback_waits_between_requests(self):
        s = FakeSession([FakeResp(200, self.one_row), FakeResp(200, self.full)])
        with mock.patch.object(Y.time, "sleep") as sl:
            Y.fetch_with_fallback("TEST", date(2000, 1, 1), session=s, now=NOW, pause_s=0.4)
        sl.assert_called_once_with(0.4)


class StatusAndCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.dict(os.environ, {"LAB_DATA_DIR": self.tmp.name})
        p.start()
        self.addCleanup(p.stop)

    def test_status_carries_the_new_fields_and_survives_json(self):
        rows = long_rows(100)
        p = make_payload(corrupt(rows, 50), dividends=[(rows[10][0], 0.0)], splits=[(rows[20][0], 0, 1)])
        rec = Y.collect_one("US:TEST:TEST", "TEST", date(2000, 1, 1), None, session=FakeSession([FakeResp(200, p)]),
                            now=NOW)
        self.assertTrue(rec["ok"], rec)
        self.assertEqual((rec["dropped_bad_bars"], rec["dropped_bad_events"], rec["warning"], rec["fetch_path"]),
                         (1, 2, "split_event_dropped", Y.PATH_PRIMARY))
        Y.save_status({"US:TEST:TEST": rec})
        back = Y.load_status()["US:TEST:TEST"]
        self.assertEqual(back["dropped_bad_bar_dates"], [rows[50][0]])
        self.assertEqual(sorted(e["kind"] for e in back["dropped_bad_event_dates"]), ["dividend", "split"])

    def test_summarize_and_cli_summary_line(self):
        st = {"a": {"ok": True, "dropped_bad_bars": 2, "dropped_bad_events": 1, "warning": "split_event_dropped",
                    "fetch_path": Y.PATH_FALLBACK},
              "b": {"ok": True, "dropped_bad_bars": 1},
              "c": {"ok": False, "failure_class": Y.NO_HISTORY}, "d": {"ok": False, "failure_class": Y.NO_HISTORY},
              "e": {"ok": False, "failure_class": Y.BAD_BARS}, "f": {"ok": False}}
        sm = Y.summarize(st, ["a", "b", "c", "d", "e", "f", "missing"])
        self.assertEqual((sm["dropped_bad_bars"], sm["dropped_bad_events"], sm["warnings"], sm["fallback_used"]),
                         (3, 1, 1, 1))
        self.assertEqual(sm["failure_classes"], {Y.NO_HISTORY: 2, Y.BAD_BARS: 1, Y.OTHER: 1})
        Y.save_status({"US:TEST:A": st["a"], "US:TEST:B": st["c"]})
        buf = io.StringIO()
        with mock.patch.object(Y, "run", return_value=(1, 1, 0)), contextlib.redirect_stdout(buf):
            code = Y.main(["--start", "2000-01-01", "--tickers", "A,B"])
        self.assertEqual(code, 1)                                  # a failed sid keeps the exit code non-zero
        for frag in ("dropped_bad_bars=2", "dropped_bad_events=1", "warnings=1", "fallback_used=1",
                     "failure_classes=no_history_at_source=1"):
            self.assertIn(frag, buf.getvalue())


if __name__ == "__main__":
    unittest.main()
