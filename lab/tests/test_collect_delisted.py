"""Tests for lab.collectors.delisted on hand-made data: Sina parsing, WIKI events, the WIKI->Sina stitch and its
guards, identity/tickers merging and the end-to-end run with a fake HTTP session. No network, no real lab_data."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lab import store
from lab.collectors import delisted as D
from lab.collectors.delisted import CollectError, Segment, SecuritySpec

NOW = datetime(2030, 1, 2, 12, 0, tzinfo=timezone.utc)
TODAY = NOW.date()
WEND = pd.Timestamp(D.WIKI_LAST_DATE)


def wiki_frame(dates, close, *, volume=1000.0, splits=None, divs=None):
    """WIKI-format frame (as traded) with flat-ish bars around ``close``."""
    c = np.asarray(close, dtype=float) if np.ndim(close) else np.full(len(dates), float(close))
    df = pd.DataFrame({"date": pd.to_datetime(list(dates)), "open": c, "high": c * 1.01, "low": c * 0.99,
                       "close": c, "volume": float(volume), "ex_dividend": 0.0, "split_ratio": 1.0})
    for d, r in (splits or {}).items():
        df.loc[df["date"] == pd.Timestamp(d), "split_ratio"] = r
    for d, v in (divs or {}).items():
        df.loc[df["date"] == pd.Timestamp(d), "ex_dividend"] = v
    return df


def sina_text(dates, close, *, volume=1000.0, opens=None):
    c = np.asarray(close, dtype=float) if np.ndim(close) else np.full(len(dates), float(close))
    o = c if opens is None else np.asarray(opens, dtype=float)
    rows = [{"d": str(pd.Timestamp(d).date()), "o": f"{o[i]:.4f}", "h": f"{max(o[i], c[i]) * 1.01:.4f}",
             "l": f"{min(o[i], c[i]) * 0.99:.4f}", "c": f"{c[i]:.4f}", "v": str(int(volume)), "a": "0"}
            for i, d in enumerate(dates)]
    return "/*<script>location.href='//sina.com';</script>*/\nvar _x=(" + json.dumps(rows) + ");"


def wiki_dates(n=100):
    return pd.bdate_range(end=WEND, periods=n)


def tail_dates(n=40, start=None):
    return pd.bdate_range(start=start or WEND + pd.offsets.BDay(1), periods=n)


class SinaParseTests(unittest.TestCase):
    def test_parse_rows(self):
        df = D.parse_sina(sina_text(pd.bdate_range("2020-01-01", periods=3), [10, 11, 12], volume=5), "X")
        self.assertEqual(list(df.columns), list(D.RAW_BAR_COLUMNS))
        self.assertEqual(df["close"].tolist(), [10.0, 11.0, 12.0])
        self.assertEqual(df["volume"].tolist(), [5.0, 5.0, 5.0])

    def test_null_is_no_history(self):
        with self.assertRaises(CollectError) as cm:
            D.parse_sina("/*x*/\nvar _x=(null);", "ZZZZ")
        self.assertEqual(cm.exception.kind, D.NO_HISTORY)

    def test_garbage_is_malformed(self):
        with self.assertRaises(CollectError) as cm:
            D.parse_sina("<html>blocked</html>", "X")
        self.assertEqual(cm.exception.kind, D.MALFORMED)


class WikiEventTests(unittest.TestCase):
    def test_split_and_dividend_as_traded(self):
        d = pd.bdate_range("2014-06-05", periods=5)
        w = wiki_frame(d, [645, 646, 93.7, 94, 94.5], splits={d[2]: 7.0}, divs={d[1]: 3.29, d[4]: 0.47})
        ev = D.wiki_events(w)
        self.assertEqual(ev["kind"].tolist(), ["dividend", "split", "dividend"])
        self.assertEqual(ev["value"].tolist(), [3.29, 7.0, 0.47])
        store._validate_events(store._coerce(ev, store.EVENTS_SPEC, "ev"), "X")   # store-valid

    def test_cache_build_from_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = ("ticker,date,open,high,low,close,volume,ex-dividend,split_ratio,adj_open,adj_high,adj_low,"
                   "adj_close,adj_volume\nAAA,2018-03-26,10,11,9,10.5,100,0,1,1,1,1,1,1\n"
                   "AAA,2018-03-27,10,11,9,10.0,100,0.2,1,1,1,1,1,1\nBBB,2018-03-27,5,6,4,5,10,0,2,1,1,1,1,1\n")
            zp = Path(tmp) / "kaggle_wiki" / D.WIKI_ZIP_NAME
            zp.parent.mkdir(parents=True)
            with zipfile.ZipFile(zp, "w") as z:
                z.writestr(D.WIKI_CSV_NAME, csv)
            got = D.load_wiki(Path(tmp), ["aaa", "BBB", "CCC"], download=False)
            self.assertEqual(sorted(got), ["AAA", "BBB"])
            self.assertEqual(got["AAA"]["ex_dividend"].tolist(), [0.0, 0.2])
            self.assertEqual(got["BBB"]["split_ratio"].tolist(), [2.0])


class CleanTests(unittest.TestCase):
    def test_bad_bars_dropped_within_allowance(self):
        d = pd.bdate_range("2020-01-01", periods=10)
        df = wiki_frame(d, 10.0)[list(D.RAW_BAR_COLUMNS)]
        df.loc[3, "low"] = 12.0          # low above close: bad bar
        df.loc[5, "close"] = np.nan      # null row
        out, st = D.clean_bars(df, "X")
        self.assertEqual(len(out), 8)
        self.assertEqual(st["dropped_bad_bars"], 1)
        self.assertEqual(st["null_rows"], 1)

    def test_too_many_bad_bars_fail(self):
        d = pd.bdate_range("2020-01-01", periods=10)
        df = wiki_frame(d, 10.0)[list(D.RAW_BAR_COLUMNS)]
        df.loc[0:4, "open"] = -1.0
        with self.assertRaises(CollectError) as cm:
            D.clean_bars(df, "X")
        self.assertEqual(cm.exception.kind, D.BAD_BARS)


class StitchTests(unittest.TestCase):
    def build(self, specs_or_seg, wiki, sina=None, **kw):
        spec = specs_or_seg if isinstance(specs_or_seg, SecuritySpec) else \
            SecuritySpec("US:0000000001:AAA", [specs_or_seg], "AAA INC", None, "acquired")
        getter = None if sina is None else (lambda t: sina[t])
        return D.build_security(spec, wiki, getter, today=TODAY, fetched_at=NOW, **kw)

    def test_wiki_then_sina_tail(self):
        wd, td = wiki_dates(), tail_dates()
        w = wiki_frame(wd, 20.0, divs={wd[50]: 0.25}, splits={wd[10]: 2.0})
        w.loc[:9, ["open", "high", "low", "close"]] *= 2.0          # pre-split prices, as traded
        s = sina_text(list(wd) + list(td), np.r_[w["close"].to_numpy(), np.full(len(td), 21.0)])
        b = self.build(Segment("AAA"), {"AAA": w}, {"AAA": s})
        self.assertEqual(len(b.bars), len(wd) + len(td))
        self.assertFalse(b.bars["date"].duplicated().any())
        self.assertEqual((b.bars["source"] == D.SOURCE_WIKI).sum(), len(wd))
        self.assertEqual((b.bars["source"] == D.SOURCE_SINA).sum(), len(td))
        self.assertTrue((b.bars.loc[b.bars["source"] == D.SOURCE_SINA, "date"] > WEND).all())
        self.assertEqual(b.stats["n_splits"], 1)
        self.assertEqual(b.stats["n_dividends"], 1)
        self.assertIn("events_missing_after", b.stats["warnings"])
        seg = b.stats["segments"][0]
        self.assertEqual(seg["events_missing_after"], str(WEND.date()))
        self.assertEqual(seg["seam_common_days"], D.SEAM_DAYS)
        store._validate_bars(store._coerce(b.bars, store.BARS_SPEC, "b"), "X")

    def test_sina_never_replaces_wiki_rows(self):
        wd, td = wiki_dates(), tail_dates()
        w = wiki_frame(wd, 20.0)
        sc = np.r_[np.full(len(wd), 20.0), np.full(len(td), 20.0)]
        sc[5] = 10.0                                               # Sina outlier inside the WIKI range
        b = self.build(Segment("AAA"), {"AAA": w}, {"AAA": sina_text(list(wd) + list(td), sc)})
        self.assertEqual(b.bars.loc[b.bars["date"] == wd[5], "close"].iloc[0], 20.0)
        self.assertEqual(b.stats["segments"][0]["overlap"]["n_disagree"], 1)
        self.assertIn("wiki_sina_disagree", b.stats["warnings"])

    def test_seam_mismatch_fails(self):
        wd, td = wiki_dates(), tail_dates()
        w = wiki_frame(wd, 20.0)
        s = sina_text(list(wd) + list(td), 10.0)                     # Sina at half the WIKI basis
        with self.assertRaises(CollectError) as cm:
            self.build(Segment("AAA"), {"AAA": w}, {"AAA": s})
        self.assertEqual(cm.exception.kind, D.SEAM_MISMATCH)

    def test_seam_volume_mismatch_fails(self):
        wd, td = wiki_dates(), tail_dates()
        s = sina_text(list(wd) + list(td), 20.0, volume=5000)       # volume in another unit
        with self.assertRaises(CollectError) as cm:
            self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 20.0)}, {"AAA": s})
        self.assertEqual(cm.exception.kind, D.SEAM_MISMATCH)

    def test_wiki_ended_early_needs_no_sina(self):
        wd = pd.bdate_range("2017-01-02", "2017-06-16")
        b = self.build(Segment("AAA", end=date(2017, 6, 16)), {"AAA": wiki_frame(wd, 50.0)}, None)
        self.assertEqual(set(b.bars["source"]), {D.SOURCE_WIKI})
        self.assertNotIn("warnings", b.stats)

    def test_sina_only_is_flagged_unverified(self):
        d = pd.bdate_range("2019-01-02", periods=50)
        b = self.build(Segment("BBB"), {}, {"BBB": sina_text(d, 7.0)})
        self.assertEqual(set(b.bars["source"]), {D.SOURCE_SINA})
        self.assertIn("basis_unverified", b.stats["warnings"])
        self.assertEqual(b.stats["n_splits"] + b.stats["n_dividends"], 0)

    def test_suspected_split_in_tail_fails_or_is_allowed(self):
        wd, td = wiki_dates(), tail_dates()
        tc = np.full(len(td), 20.0)
        tc[10:] = 10.0                                              # 2-for-1 at the open, no event
        opens = tc.copy()
        s = sina_text(list(wd) + list(td), np.r_[np.full(len(wd), 20.0), tc],
                      opens=np.r_[np.full(len(wd), 20.0), opens])
        with self.assertRaises(CollectError) as cm:
            self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 20.0)}, {"AAA": s})
        self.assertEqual(cm.exception.kind, D.SUSPECTED_SPLIT)
        b = self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 20.0)}, {"AAA": s}, allow_suspected_splits=True)
        self.assertIn("suspected_splits_allowed", b.stats["warnings"])
        self.assertEqual(b.stats["n_splits"], 0)                    # never fabricated

    def test_three_for_two_split_is_suspected(self):
        wd, td = wiki_dates(), tail_dates()
        tc = np.full(len(td), 30.0)
        tc[10:] = 20.0                                              # 3:2 split (-33 %), below the 40 % move limit
        s = sina_text(list(wd) + list(td), np.r_[np.full(len(wd), 30.0), tc])
        with self.assertRaises(CollectError) as cm:
            self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 30.0)}, {"AAA": s})
        self.assertEqual(cm.exception.kind, D.SUSPECTED_SPLIT)
        self.assertEqual(cm.exception.stats["suspected_splits"][0]["implied_split"], 1.5)

    def test_up_moves_are_not_small_reverse_splits(self):
        wd, td = wiki_dates(), tail_dates()
        tc = np.full(len(td), 100.0)
        tc[10:] = 129.2                                             # ALXN 2020-12-14 takeover news, open = close
        s = sina_text(list(wd) + list(td), np.r_[np.full(len(wd), 100.0), tc])
        b = self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 100.0)}, {"AAA": s})
        self.assertEqual(b.stats["segments"][0]["suspected_splits"], [])
        tc[10:] = 1000.0                                            # 1-for-10 reverse split
        s = sina_text(list(wd) + list(td), np.r_[np.full(len(wd), 100.0), tc])
        with self.assertRaises(CollectError) as cm:
            self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 100.0)}, {"AAA": s})
        self.assertEqual(cm.exception.stats["suspected_splits"][0]["implied_split"], 0.1)

    def test_news_gap_near_split_ratio_is_not_a_split(self):
        wd, td = wiki_dates(), tail_dates()
        tc = np.full(len(td), 30.0)
        tc[10:] = 23.76                                             # TWTR 2019-10-24 shape: close 0.792, open 0.821
        opens = tc.copy()
        opens[10] = 24.62
        s = sina_text(list(wd) + list(td), np.r_[np.full(len(wd), 30.0), tc],
                      opens=np.r_[np.full(len(wd), 30.0), opens])
        b = self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 30.0)}, {"AAA": s})
        self.assertEqual(b.stats["segments"][0]["suspected_splits"], [])

    def test_wiki_ended_early_is_extended_by_sina(self):
        wd = pd.bdate_range("2016-01-04", "2016-12-30")             # WIKI coverage stopped, trading went on
        more = pd.bdate_range("2017-01-02", periods=80)
        s = sina_text(list(wd) + list(more), 40.0)
        b = self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 40.0)}, {"AAA": s})
        self.assertEqual(b.bars["date"].iloc[-1], more[-1])
        self.assertIn("wiki_ended_early_extended", b.stats["warnings"])
        # with an explicit end inside the Sina continuation the series is no longer a range mismatch
        b2 = self.build(Segment("AAA", end=more[39].date()), {"AAA": wiki_frame(wd, 40.0)}, {"AAA": s})
        self.assertEqual(b2.bars["date"].iloc[-1], more[39])

    def test_wiki_ended_early_sina_resumes_much_later_is_ambiguous(self):
        wd = pd.bdate_range("2016-01-04", "2016-12-30")
        later = pd.bdate_range("2018-01-02", periods=40)            # same symbol, a year later
        s = sina_text(list(wd) + list(later), 40.0)
        with self.assertRaises(CollectError) as cm:
            self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 40.0)}, {"AAA": s})
        self.assertEqual(cm.exception.kind, D.AMBIGUOUS_REUSE)

    def test_wiki_ended_early_without_continuation_needs_no_seam(self):
        wd = pd.bdate_range("2016-01-04", "2016-12-30")
        s = sina_text(wd, 10.0)                                     # other basis but no tail: must not fail
        b = self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 40.0)}, {"AAA": s})
        self.assertEqual(set(b.bars["source"]), {D.SOURCE_WIKI})
        self.assertEqual(b.stats["segments"][0]["overlap"]["basis_mismatch_years"], [2016])

    def test_market_crash_is_kept_as_large_move(self):
        wd, td = wiki_dates(), tail_dates()
        tc = np.full(len(td), 267.83)
        tc[-1] = 106.04                                             # SIVB 2023-03-09 shape: open -34 %, close -60 %
        opens = tc.copy()
        opens[-1] = 176.55
        s = sina_text(list(wd) + list(td), np.r_[np.full(len(wd), 267.83), tc],
                      opens=np.r_[np.full(len(wd), 267.83), opens])
        b = self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 267.83)}, {"AAA": s})
        self.assertIn("large_moves", b.stats["warnings"])
        self.assertEqual(b.stats["segments"][0]["large_moves"][0]["date"], str(td[-1].date()))

    def test_end_clips_rows(self):
        wd, td = wiki_dates(), tail_dates(40)
        s = sina_text(list(wd) + list(td), 20.0)
        b = self.build(Segment("AAA", end=td[19].date()), {"AAA": wiki_frame(wd, 20.0)}, {"AAA": s})
        self.assertEqual(b.bars["date"].iloc[-1], td[19])
        self.assertEqual(b.stats["segments"][0]["sina_rows_after_end"], 20)

    def test_start_clips_rows(self):
        wd = wiki_dates()
        b = self.build(Segment("AAA", start=wd[30].date(), end=wd[-1].date()), {"AAA": wiki_frame(wd, 20.0)}, None)
        self.assertEqual(b.bars["date"].iloc[0], wd[30])

    def test_reused_ticker_needs_explicit_end(self):
        wd = wiki_dates()
        old = tail_dates(40)
        new = tail_dates(30, start=old[-1] + pd.offsets.BDay(200))  # same symbol, another company later
        s = sina_text(list(wd) + list(old) + list(new), 20.0)
        with self.assertRaises(CollectError) as cm:
            self.build(Segment("AAA"), {"AAA": wiki_frame(wd, 20.0)}, {"AAA": s})
        self.assertEqual(cm.exception.kind, D.AMBIGUOUS_REUSE)
        b = self.build(Segment("AAA", end=old[-1].date()), {"AAA": wiki_frame(wd, 20.0)}, {"AAA": s})
        self.assertEqual(b.bars["date"].iloc[-1], old[-1])

    def test_reused_ticker_by_date_range_two_securities(self):
        # the later company gets its own sid and start date; the earlier one ends before
        old = pd.bdate_range("2019-01-02", periods=60)
        new = pd.bdate_range("2021-01-04", periods=60)
        s = {"CCC": sina_text(list(old) + list(new), np.r_[np.full(60, 5.0), np.full(60, 80.0)])}
        a = self.build(SecuritySpec("US:1:CCC", [Segment("CCC", end=old[-1].date())]), {}, s)
        b = self.build(SecuritySpec("US:2:CCC", [Segment("CCC", start=new[0].date())]), {}, s)
        self.assertEqual(a.bars["close"].unique().tolist(), [5.0])
        self.assertEqual(b.bars["close"].unique().tolist(), [80.0])

    def test_range_mismatch_when_series_ends_early(self):
        wd = wiki_dates()
        with self.assertRaises(CollectError) as cm:
            self.build(Segment("AAA", end=date(2019, 6, 1)), {"AAA": wiki_frame(wd, 20.0)},
                       {"AAA": sina_text(list(wd) + list(tail_dates(20)), 20.0)})
        self.assertEqual(cm.exception.kind, D.RANGE_MISMATCH)

    def test_recent_last_bar_is_not_delisted(self):
        d = pd.bdate_range(end=pd.Timestamp(TODAY) - pd.offsets.BDay(2), periods=50)
        with self.assertRaises(CollectError) as cm:
            self.build(Segment("LIVE"), {}, {"LIVE": sina_text(d, 30.0)})
        self.assertEqual(cm.exception.kind, D.NOT_DELISTED)

    def test_ticker_change_segments(self):
        a = pd.bdate_range("2017-01-02", "2017-06-16")
        b = pd.bdate_range("2017-06-19", periods=80)
        spec = SecuritySpec("US:9:YHOO", [Segment("YHOO", end=a[-1].date()), Segment("AABA", start=b[0].date())],
                            "X", None, "other")
        got = self.build(spec, {"YHOO": wiki_frame(a, 50.0)}, {"AABA": sina_text(b, 60.0),
                                                              "YHOO": sina_text(a, 50.0)})
        self.assertEqual(len(got.bars), len(a) + len(b))
        self.assertEqual(got.tickers["ticker"].tolist(), ["YHOO", "AABA"])
        self.assertEqual(got.tickers["to_date"].iloc[0], a[-1])


class SpecTests(unittest.TestCase):
    def test_grouping_and_defaults(self):
        df = pd.DataFrame({"sid": ["A", "A", "B"], "ticker": ["yhoo", "aaba", "SIVB"],
                           "start": ["", "2017-06-19", ""], "end": ["2017-06-16", "", ""],
                           "delist_reason": ["", "other", "bankrupt"]})
        specs = D.specs_from_frame(df)
        self.assertEqual([s.sid for s in specs], ["A", "B"])
        self.assertEqual([g.ticker for g in specs[0].segments], ["YHOO", "AABA"])
        self.assertEqual(specs[0].delist_reason, "other")
        self.assertEqual(specs[1].delist_reason, "bankrupt")

    def test_overlap_and_bad_reason(self):
        with self.assertRaises(CollectError):
            D.specs_from_frame(pd.DataFrame({"sid": ["A", "A"], "ticker": ["X", "Y"]}))
        with self.assertRaises(CollectError):
            D.specs_from_frame(pd.DataFrame({"sid": ["A"], "ticker": ["X"], "delist_reason": ["merged"]}))
        with self.assertRaises(CollectError):
            D.specs_from_frame(pd.DataFrame({"sid": ["A"], "ticker": ["X"], "start": ["2020-02-01"],
                                             "end": ["2020-01-01"]}))


class FakeResp:
    def __init__(self, text, status=200):
        self.text, self.status_code = text, status


class FakeSession:
    def __init__(self, texts):
        self.texts, self.urls, self.headers = texts, [], []

    def get(self, url, **kw):
        self.urls.append(url)
        self.headers.append(kw.get("headers"))
        sym = url.split("symbol=")[1].split("&")[0]
        return FakeResp(self.texts[sym]) if sym in self.texts else FakeResp("var _x=(null);")


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "lab_data"
        self.raw = Path(self.tmp.name) / "raw"
        self.env = mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(self.data)})
        self.env.start()
        wd = wiki_dates()
        w = wiki_frame(wd, 20.0, divs={wd[40]: 0.1})
        w.insert(0, "ticker", "AAA")
        w["date"] = w["date"].dt.date
        cache = D.wiki_cache_path(self.raw)
        cache.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pandas(w[[f.name for f in D._WIKI_SCHEMA]], schema=D._WIKI_SCHEMA,
                                            preserve_index=False), cache)
        self.texts = {"aaa": sina_text(list(wd) + list(tail_dates()), 20.0),
                      "bbb": sina_text(pd.bdate_range("2019-01-02", periods=50), 7.0)}

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def specs(self):
        return D.specs_from_frame(pd.DataFrame({"sid": ["US:1:AAA", "US:2:BBB", "US:3:ZZZ"],
                                                "ticker": ["AAA", "BBB", "ZZZ"],
                                                "delist_reason": ["acquired", "bankrupt", ""]}))

    def test_end_to_end_merge_throttle_cache(self):
        store.write_identity(pd.DataFrame({"sid": ["US:0:OLD"], "name": ["old"], "first_date": ["2010-01-04"],
                                           "last_date": ["2020-01-03"], "delisted": [False],
                                           "delist_date": [None], "delist_reason": [""], "source": ["yahoo"]}))
        store.write_tickers(pd.DataFrame({"sid": ["US:0:OLD"], "ticker": ["OLD"], "exchange": ["NASDAQ"],
                                          "from_date": ["2010-01-04"], "to_date": [None]}))
        sess, sleeps = FakeSession(self.texts), []
        ok, fail, skip = D.run(self.specs(), raw_dir=self.raw, session=sess, now=NOW, sleep=sleeps.append,
                               sleep_s=0.1)
        self.assertEqual((ok, fail, skip), (2, 1, 0))
        self.assertEqual(len(sess.urls), 3)
        self.assertEqual(sleeps, [D.MIN_SLEEP_S, D.MIN_SLEEP_S])        # floor applied between the 3 requests
        self.assertEqual({h["User-Agent"] for h in sess.headers}, {D.USER_AGENT})   # generic UA only
        ident = store.read_identity().set_index("sid")
        self.assertEqual(sorted(ident.index), ["US:0:OLD", "US:1:AAA", "US:2:BBB"])
        self.assertFalse(ident.loc["US:0:OLD", "delisted"])
        self.assertTrue(ident.loc["US:1:AAA", "delisted"])
        self.assertEqual(ident.loc["US:2:BBB", "delist_reason"], "bankrupt")
        self.assertEqual(ident.loc["US:1:AAA", "delist_date"], ident.loc["US:1:AAA", "last_date"])
        self.assertEqual(sorted(store.read_tickers()["sid"]), ["US:0:OLD", "US:1:AAA", "US:2:BBB"])
        self.assertEqual(len(store.read_events("US:1:AAA")), 1)
        st = D.load_status()
        self.assertEqual(st["US:3:ZZZ"]["failure_class"], D.NO_HISTORY)
        self.assertTrue(D.sina_cache_path(self.raw, "AAA").is_file())
        # rerun: ok sids skipped, the failed one re-read from the raw cache (no request at all)
        sess2 = FakeSession({})
        ok2, fail2, skip2 = D.run(self.specs(), raw_dir=self.raw, session=sess2, now=NOW, sleep=sleeps.append,
                                  resume=True)
        self.assertEqual((ok2, skip2), (0, 2))
        self.assertEqual((fail2, sess2.urls), (1, []))

    def test_unparsable_cache_is_refetched(self):
        path = D.sina_cache_path(self.raw, "BBB")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("<html>blocked</html>", encoding="utf-8")
        sess = FakeSession(self.texts)
        text, net = D.fetch_sina("BBB", self.raw, session=sess)
        self.assertTrue(net)
        self.assertEqual(len(sess.urls), 1)
        self.assertEqual(path.read_text(encoding="utf-8"), self.texts["bbb"])
        text2, net2 = D.fetch_sina("BBB", self.raw, session=sess)
        self.assertFalse(net2)

    def test_main_refuses_without_env(self):
        with mock.patch.dict(os.environ, {"LAB_DATA_DIR": ""}), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(D.main(["--specs", "nonexistent.csv"]), 1)
        self.assertIn("refused", err.getvalue())


if __name__ == "__main__":
    unittest.main()
