"""Tests for lab.ledger (SPEC section 6): windows, freezing, budgets, tokens, bans, triggers, concurrency.

All tests use temporary directories and explicit paths/grade/clock/slicer; they never import ``lab.labcfg`` or
``lab.panel`` (except one guarded smoke test of the module-level wrappers, which runs with ``LAB_DATA_DIR`` pointed
at a temporary directory) and never touch the network or the real ``lab_data``.
"""
from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import numpy as np

from lab import ledger as L

UTC = dt.timezone.utc
REPO_WINDOWS = Path(L.__file__).resolve().parent / "windows.json"

DEFAULT_DOC = {
    "frozen": False,
    "markets": {
        "us": {
            "selection": ["2010-01-01", "2017-12-31"],
            "validation": ["2018-01-01", "2020-12-31"],
            "sealed": ["2021-01-01", "2026-11-27"],
            "budgets": {"validation_per_quarter": 20, "validation_lifetime": 60, "sealed_lifetime": 3},
        }
    },
}

FORBIDDEN_WORDS = ("reset", "delete", "clear", "force", "override", "unfreeze")


def make_doc(**budgets: int) -> dict:
    doc = copy.deepcopy(DEFAULT_DOC)
    doc["markets"]["us"]["budgets"].update(budgets)
    return doc


def write_doc(path: Path, doc: dict, **dump_kw) -> None:
    path.write_text(json.dumps(doc, **dump_kw), encoding="utf-8")


class Clock:
    """Injectable clock: returns ``self.t``; ``advance`` moves it forward."""

    def __init__(self, t: dt.datetime) -> None:
        self.t = t

    def __call__(self) -> dt.datetime:
        return self.t

    def advance(self, **kw) -> None:
        self.t = self.t + dt.timedelta(**kw)


@dataclasses.dataclass(frozen=True)
class FakePanel:
    """Stand-in for lab.panel.Panel: ``dates`` (T,) datetime64[D] ascending and one (T,) value array."""

    dates: np.ndarray
    close: np.ndarray


def make_panel(start: str = "2008-01-01", end: str = "2026-11-27") -> FakePanel:
    d = np.arange(np.datetime64(start, "D"), np.datetime64(end, "D") + 1)
    d = d[np.is_busday(d)]
    return FakePanel(dates=d, close=np.arange(d.size, dtype=float))


def fake_slice(panel: FakePanel, start: np.datetime64, end: np.datetime64) -> FakePanel:
    m = (panel.dates >= start) & (panel.dates <= end)
    return FakePanel(dates=panel.dates[m], close=panel.close[m])


def leaky_slice(panel: FakePanel, start: np.datetime64, end: np.datetime64) -> FakePanel:
    return panel  # ignores the bounds: must be caught by the ledger


def end_exclusive_slice(panel: FakePanel, start: np.datetime64, end: np.datetime64) -> FakePanel:
    m = (panel.dates >= start) & (panel.dates < end)  # wrong convention: drops the last evaluation day
    return FakePanel(dates=panel.dates[m], close=panel.close[m])


@dataclasses.dataclass(frozen=True)
class FakeEvalPanel:
    """Stand-in that, like lab.panel.Panel, declares optional eval_start/eval_end fields."""

    dates: np.ndarray
    eval_start: np.datetime64 | None = None
    eval_end: np.datetime64 | None = None


def eval_panel_slice(panel: FakeEvalPanel, start: np.datetime64, end: np.datetime64) -> FakeEvalPanel:
    return FakeEvalPanel(dates=panel.dates[(panel.dates >= start) & (panel.dates <= end)])


def raw_connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(str(path), isolation_level=None, timeout=30)


# ------------------------------------------------------------------ multiprocessing worker (top level, spawn-safe)
def _mp_race_worker(db: str, windows: str, window: str, idx: int, start_evt, out_q) -> None:
    from lab import ledger as LL
    led = LL.Ledger(db, windows, "pit")
    start_evt.wait(60)
    try:
        tok = led.authorize_read("us", window, f"mp-spec-{idx}", "race", clusters=(f"mp-c{idx}",))
        out_q.put(("ok", tok.id))
    except LL.BudgetExceeded:
        out_q.put(("budget", None))
    except Exception as exc:  # noqa: BLE001 - reported to the parent and asserted there
        out_q.put(("error", repr(exc)))


class LedgerTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        env = mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(self.tmp / "lab_data")})
        env.start()
        self.addCleanup(env.stop)
        self.windows = self.tmp / "windows.json"
        write_doc(self.windows, DEFAULT_DOC, indent=2)
        self.db = self.tmp / "ledger.sqlite"
        self.clock = Clock(dt.datetime(2026, 1, 15, 12, 0, tzinfo=UTC))
        self.panel = make_panel()

    def make(self, grade: str = "pit", **kw) -> L.Ledger:
        kw.setdefault("now_fn", self.clock)
        kw.setdefault("slicer", fake_slice)
        return L.Ledger(self.db, self.windows, grade, **kw)

    def frozen(self, grade: str = "pit", markets=("us",), **kw) -> L.Ledger:
        led = self.make(grade, **kw)
        for m in markets:
            led.freeze_windows(m)
        return led

    def full_read(self, led: L.Ledger, window: str, spec: str, passed: bool, clusters=()) -> L.ReadToken:
        tok = led.authorize_read("us", window, spec, "test", clusters)
        led.window_slice(self.panel, "us", window, tok)
        led.record_result(tok, {"sharpe": 0.1}, passed, code_commit="c0ffee", snapshot_id="snap1")
        return tok

    def rows(self, sql: str, params=()) -> list:
        with closing(raw_connect(self.db)) as con:
            return con.execute(sql, params).fetchall()


# ----------------------------------------------------------------------------------------------- windows file
class TestWindowsFile(LedgerTestBase):
    def test_repo_default_file(self):
        wd = L.load_windows(REPO_WINDOWS)
        expected = copy.deepcopy(DEFAULT_DOC["markets"])
        # 2026-11-28: selection start moved to 2012-01-01 (first full calendar year with a full top-300 universe on
        # the free store; chosen from share-coverage counts only)
        expected["us"]["selection"] = ["2012-01-01", "2017-12-31"]
        # 2026-11-28 18:40 KST owner decision: crypto validation 2025-07-01..2026-11-27 (contaminated: the old system
        # searched on it; reference checks only, lab/CANDIDATES.md), sealed budget 2
        expected["crypto"] = {"selection": ["2022-01-01", "2025-06-30"], "validation": ["2025-07-01", "2026-11-27"],
                              "sealed": ["2026-12-16", "2027-12-15"],
                              "budgets": {"validation_per_quarter": 2, "validation_lifetime": 4, "sealed_lifetime": 2}}
        # 2026-12-05: FX / commodity lane windows were added to lab/windows.json (lab/MACRO.md); the golden map
        # below was missing them, so this test failed on the working branch. Values copied from the file as written.
        expected["fx"] = {"selection": ["1999-01-04", "2006-12-31"], "validation": ["2007-01-01", "2014-12-31"],
                           "sealed": ["2015-01-01", "2026-11-30"],
                           "budgets": {"validation_per_quarter": 2, "validation_lifetime": 4, "sealed_lifetime": 2}}
        self.assertEqual(wd.markets, expected)
        raw = json.loads(REPO_WINDOWS.read_text(encoding="utf-8"))
        self.assertIs(raw["frozen"], False)
        canonical = json.dumps(raw["markets"], sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        self.assertEqual(wd.canonical, canonical)
        self.assertEqual(wd.sha256, hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    def test_hash_ignores_format_order_and_notes(self):
        base = L.parse_windows(DEFAULT_DOC).sha256
        doc = copy.deepcopy(DEFAULT_DOC)
        doc["frozen"] = True
        doc["note"] = "anything"
        us = doc["markets"]["us"]
        doc["markets"]["us"] = {k: us[k] for k in reversed(list(us))}
        self.assertEqual(L.parse_windows(doc).sha256, base)

    def test_hash_changes_on_content(self):
        base = L.parse_windows(DEFAULT_DOC).sha256
        d1 = copy.deepcopy(DEFAULT_DOC)
        d1["markets"]["us"]["sealed"][1] = "2026-11-26"
        d2 = make_doc(sealed_lifetime=4)
        d3 = copy.deepcopy(DEFAULT_DOC)
        d3["markets"]["kr"] = copy.deepcopy(DEFAULT_DOC["markets"]["us"])
        for d in (d1, d2, d3):
            self.assertNotEqual(L.parse_windows(d).sha256, base)
        # per-market hashes: editing 'us' changes us's hash; adding 'kr' does not
        us_base = L.parse_windows(DEFAULT_DOC).market_sha256["us"]
        for d in (d1, d2):
            self.assertNotEqual(L.parse_windows(d).market_sha256["us"], us_base)
        self.assertEqual(L.parse_windows(d3).market_sha256["us"], us_base)
        canon_us = json.dumps(DEFAULT_DOC["markets"]["us"], sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        self.assertEqual(us_base, hashlib.sha256(canon_us.encode("utf-8")).hexdigest())

    def test_invalid_documents(self):
        def mutate(fn):
            d = copy.deepcopy(DEFAULT_DOC)
            fn(d)
            return d

        us = lambda d: d["markets"]["us"]  # noqa: E731
        bad = {
            "overlap": mutate(lambda d: us(d).__setitem__("validation", ["2017-12-31", "2020-12-31"])),
            "unordered": mutate(lambda d: us(d).__setitem__("sealed", ["2015-01-01", "2016-01-01"])),
            "start_after_end": mutate(lambda d: us(d).__setitem__("validation", ["2020-12-31", "2018-01-01"])),
            "not_iso": mutate(lambda d: us(d).__setitem__("selection", ["2010-1-1", "2017-12-31"])),
            "bad_day": mutate(lambda d: us(d).__setitem__("selection", ["2010-02-30", "2017-12-31"])),
            "datetime": mutate(lambda d: us(d).__setitem__("selection", ["2010-01-01T00:00", "2017-12-31"])),
            "three_items": mutate(lambda d: us(d).__setitem__("selection", ["2010-01-01", "2011-01-01", "x"])),
            "missing_window": mutate(lambda d: us(d).pop("sealed")),
            "extra_market_key": mutate(lambda d: us(d).__setitem__("extra", 1)),
            "budget_bool": mutate(lambda d: us(d)["budgets"].__setitem__("sealed_lifetime", True)),
            "budget_negative": mutate(lambda d: us(d)["budgets"].__setitem__("validation_lifetime", -1)),
            "budget_float": mutate(lambda d: us(d)["budgets"].__setitem__("validation_per_quarter", 2.0)),
            "budget_missing": mutate(lambda d: us(d)["budgets"].pop("sealed_lifetime")),
            "unknown_top": mutate(lambda d: d.__setitem__("budget_override", 1)),
            "frozen_not_bool": mutate(lambda d: d.__setitem__("frozen", "no")),
            "no_markets": {"frozen": False},
            "empty_markets": {"markets": {}},
            "bad_market_name": mutate(lambda d: d["markets"].__setitem__("US", d["markets"].pop("us"))),
        }
        for name, doc in bad.items():
            with self.subTest(name):
                with self.assertRaises(L.WindowsFileError):
                    L.parse_windows(doc)

    def test_duplicate_keys_and_bad_json(self):
        text = json.dumps(DEFAULT_DOC)
        dup = text.replace('"frozen": false', '"frozen": false, "frozen": false')
        self.windows.write_text(dup, encoding="utf-8")
        with self.assertRaises(L.WindowsFileError):
            L.load_windows(self.windows)
        self.windows.write_text("{not json", encoding="utf-8")
        with self.assertRaises(L.WindowsFileError):
            L.load_windows(self.windows)
        with self.assertRaises(L.WindowsFileError):
            L.load_windows(self.tmp / "missing.json")

    def test_utc_quarter(self):
        self.assertEqual(L.utc_quarter(dt.datetime(2026, 3, 31, 23, 59, 59, tzinfo=UTC)), "2026Q1")
        self.assertEqual(L.utc_quarter(dt.datetime(2026, 4, 1, 0, 0, tzinfo=UTC)), "2026Q2")
        kst = dt.timezone(dt.timedelta(hours=9))
        self.assertEqual(L.utc_quarter(dt.datetime(2026, 4, 1, 8, 59, tzinfo=kst)), "2026Q1")
        self.assertEqual(L.utc_quarter(dt.datetime(2026, 12, 31, 23, 0, tzinfo=UTC)), "2026Q4")
        with self.assertRaises(ValueError):
            L.utc_quarter(dt.datetime(2026, 1, 1))


# ------------------------------------------------------------------------------------------------- freezing
class TestFreeze(LedgerTestBase):
    def test_reads_refused_before_freeze(self):
        led = self.make()
        with self.assertRaises(L.WindowsNotFrozen):
            led.authorize_read("us", "validation", "s1", "p")
        with self.assertRaises(L.WindowsNotFrozen):
            led.authorize_read("us", "sealed", "s1", "p", clusters=("c1",))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 0)

    def test_trials_and_selection_allowed_before_freeze(self):
        # Pinned design choice: selection-window work is allowed before the windows are frozen.
        led = self.make()
        led.record_trials("us", "t1", "fam", "s1", 5)
        ws = led.window_slice(self.panel, "us", "selection")
        self.assertIsNone(ws.read_id)
        c = led.counts("us")
        self.assertFalse(c["windows_frozen"])
        self.assertEqual(c["trials"]["total_evals"], 5)
        self.assertEqual(self.rows("SELECT windows_frozen FROM trials"), [(0,)])
        led.freeze_windows("us")
        led.record_trials("us", "t1", "fam", "s1", 2)
        self.assertEqual(self.rows("SELECT windows_frozen FROM trials ORDER BY id"), [(0,), (1,)])

    def test_freeze_is_idempotent_and_one_way(self):
        led = self.make()
        h = led.freeze_windows("us")
        self.assertEqual(h, L.parse_windows(DEFAULT_DOC).market_sha256["us"])
        self.assertEqual(led.freeze_windows("us"), h)
        self.assertEqual(self.rows("SELECT value FROM meta WHERE key = 'windows_sha256:us'"), [(h,)])
        with self.assertRaises(ValueError):
            led.freeze_windows("kr")  # not in the file
        with self.assertRaises(TypeError):
            led.freeze_windows()  # the market is required
        write_doc(self.windows, make_doc(validation_lifetime=1000))
        with self.assertRaises(L.WindowsChanged):
            led.freeze_windows("us")  # no re-freeze path
        with self.assertRaises(L.WindowsChanged):
            self.make().freeze_windows("us")  # a new Ledger object on the same file is bound the same way

    def test_invalid_file_before_freeze(self):
        self.windows.write_text("{", encoding="utf-8")
        led = self.make()
        with self.assertRaises(L.WindowsFileError):
            led.freeze_windows("us")
        with self.assertRaises(L.WindowsFileError):
            led.record_trials("us", "t", "f", "s", 1)

    def test_reformat_after_freeze_is_not_a_change(self):
        led = self.frozen()
        doc = copy.deepcopy(DEFAULT_DOC)
        doc["frozen"] = True
        doc["note"] = "frozen on 2026-11-27"
        write_doc(self.windows, doc, indent=7, sort_keys=True)
        led.record_trials("us", "t", "f", "s", 1)
        led.counts("us")
        led.authorize_read("us", "validation", "s", "p")

    def _assert_every_call_raises(self, led: L.Ledger, tok_unreleased, tok_released) -> None:
        calls = {
            "freeze_windows": lambda: led.freeze_windows("us"),
            "record_trials": lambda: led.record_trials("us", "t", "f", "s", 1),
            "authorize_validation": lambda: led.authorize_read("us", "validation", "s9", "p"),
            "authorize_sealed": lambda: led.authorize_read("us", "sealed", "s9", "p", ("c9",)),
            "slice_selection": lambda: led.window_slice(self.panel, "us", "selection"),
            "slice_validation": lambda: led.window_slice(self.panel, "us", "validation", tok_unreleased),
            "record_result": lambda: led.record_result(tok_released, {}, True, code_commit="c", snapshot_id="s"),
            "sweep_unclosed": lambda: led.sweep_unclosed(1),
            "counts": lambda: led.counts("us"),
            "selection_panel": lambda: led.selection_panel(FakeEvalPanel(dates=self.panel.dates), "us"),
            "reads_for_spec": lambda: led.reads_for_spec("us", "s1"),
            "slice_validation_with_selection": lambda: led.window_slice(self.panel, "us", "validation",
                                                                        tok_unreleased, include_selection=True),
            # no market argument: these verify every frozen market
            "register_spec": lambda: led.register_spec("n", "v", "a" * 64, "body"),
            "get_spec": lambda: led.get_spec("n", "v"),
            "grant_monitor": lambda: led.grant_monitor("us", "a" * 64, "decision"),
            "monitor_slice": lambda: led.monitor_slice(self.panel, "us", "a" * 64, "watch"),
            "monitor_watches": lambda: led.monitor_watches("us", "a" * 64),
        }
        public = {n for n in dir(L.Ledger) if not n.startswith("_") and callable(getattr(L.Ledger, n))}
        covered = {"freeze_windows", "record_trials", "authorize_read", "window_slice", "record_result",
                   "sweep_unclosed", "counts", "selection_panel", "reads_for_spec", "register_spec", "get_spec",
                   "grant_monitor", "monitor_slice", "monitor_watches"}
        self.assertEqual(public, covered, "a new public method must be added to this test")
        for name, fn in calls.items():
            with self.subTest(name):
                with self.assertRaises(L.WindowsChanged):
                    fn()

    def _prepare_tokens(self):
        led = self.frozen()
        t1 = led.authorize_read("us", "validation", "s1", "p")
        t2 = led.authorize_read("us", "validation", "s2", "p")
        led.window_slice(self.panel, "us", "validation", t2)
        return led, t1, t2

    def test_edit_after_freeze_every_call_raises(self):
        edits = {
            "date": lambda d: d["markets"]["us"]["validation"].__setitem__(1, "2021-06-30") or
            d["markets"]["us"]["sealed"].__setitem__(0, "2021-07-01"),
            "budget": lambda d: d["markets"]["us"]["budgets"].__setitem__("validation_per_quarter", 21),
            # removing the frozen market (another market left in its place) is a change of that market
            "removed_market": lambda d: d["markets"].__setitem__("kr", d["markets"].pop("us")),
            # an invalid entry for any other market makes the file unloadable: fail closed
            "invalid_other_market": lambda d: d["markets"].__setitem__("kr", {"selection": 1}),
        }
        for name, edit in edits.items():
            with self.subTest(name):
                self.setUp()
                led, t1, t2 = self._prepare_tokens()
                doc = copy.deepcopy(DEFAULT_DOC)
                edit(doc)
                write_doc(self.windows, doc)
                self._assert_every_call_raises(led, t1, t2)
                write_doc(self.windows, DEFAULT_DOC)  # restoring the exact content restores service
                led.counts("us")

    def test_missing_or_corrupt_file_after_freeze(self):
        led, t1, t2 = self._prepare_tokens()
        self.windows.unlink()
        self._assert_every_call_raises(led, t1, t2)
        self.windows.write_text("{broken", encoding="utf-8")
        self._assert_every_call_raises(led, t1, t2)


# ---------------------------------------------------------------------------------------------- trials
class TestTrials(LedgerTestBase):
    def test_counts_by_track_family(self):
        led = self.frozen()
        led.record_trials("us", "momentum", "xs", "a", 10)
        led.record_trials("us", "momentum", "xs", "b", 5, note="grid")
        led.record_trials("us", "momentum", "ts", "c", 1)
        led.record_trials("us", "value", "xs", "d", 7)
        c = led.counts("us")["trials"]
        self.assertEqual(c["total_evals"], 23)
        self.assertEqual(c["rows"], 4)
        self.assertEqual(c["by_track_family"], {"momentum": {"ts": 1, "xs": 15}, "value": {"xs": 7}})

    def test_argument_errors(self):
        led = self.frozen()
        for n in (0, -1, True, 1.5, "3", None):
            with self.subTest(n_evals=n):
                with self.assertRaises(ValueError):
                    led.record_trials("us", "t", "f", "s", n)
        for w in ("validation", "sealed", "x"):
            with self.subTest(window=w):
                with self.assertRaises(ValueError):
                    led.record_trials("us", "t", "f", "s", 1, window=w)
        with self.assertRaises(ValueError):
            led.record_trials("kr", "t", "f", "s", 1)
        for bad in ("", " x", None):
            with self.assertRaises(ValueError):
                led.record_trials("us", bad, "f", "s", 1)
            with self.assertRaises(ValueError):
                led.record_trials("us", "t", "f", bad, 1)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM trials")[0][0], 0)


# ---------------------------------------------------------------------------------------- authorize / budgets
class TestAuthorize(LedgerTestBase):
    def test_argument_errors(self):
        led = self.frozen()
        with self.assertRaises(ValueError):
            led.authorize_read("us", "selection", "s", "p")
        with self.assertRaises(ValueError):
            led.authorize_read("us", "holdout", "s", "p")
        with self.assertRaises(ValueError):
            led.authorize_read("kr", "validation", "s", "p")
        with self.assertRaises(ValueError):
            led.authorize_read("us", "validation", "", "p")
        with self.assertRaises(ValueError):
            led.authorize_read("us", "validation", "s", "")
        with self.assertRaises(TypeError):
            led.authorize_read("us", "sealed", "s", "p", clusters="c1")  # a bare string is not a cluster list
        with self.assertRaises(ValueError):
            led.authorize_read("us", "sealed", "s", "p", clusters=("c1", ""))
        with self.assertRaises(ValueError):
            led.authorize_read("us", "sealed", "s", "p", clusters=())
        with self.assertRaises(ValueError):
            led.authorize_read("us", "sealed", "s", "p")
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 0)

    def test_naive_clock_rejected_without_charge(self):
        self.frozen()
        led = self.make(now_fn=lambda: dt.datetime(2026, 1, 1))
        with self.assertRaises(ValueError):
            led.authorize_read("us", "validation", "s", "p")
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 0)

    def test_validation_budget_across_quarters(self):
        led = self.frozen()
        self.clock.t = dt.datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        for i in range(20):
            led.authorize_read("us", "validation", f"q1-{i}", "p")
        self.clock.t = dt.datetime(2026, 3, 31, 23, 59, 59, 999999, tzinfo=UTC)
        with self.assertRaises(L.BudgetExceeded):
            led.authorize_read("us", "validation", "q1-x", "p")
        kst = dt.timezone(dt.timedelta(hours=9))
        self.clock.t = dt.datetime(2026, 4, 1, 8, 59, tzinfo=kst)  # still Q1 in UTC
        with self.assertRaises(L.BudgetExceeded):
            led.authorize_read("us", "validation", "q1-y", "p")
        self.clock.t = dt.datetime(2026, 4, 1, 0, 0, tzinfo=UTC)
        c = led.counts("us")
        self.assertEqual(c["quarter"], "2026Q2")
        self.assertEqual(c["remaining"], {"validation_this_quarter": 20, "validation_lifetime": 40,
                                          "sealed_lifetime": 3})
        for i in range(20):
            led.authorize_read("us", "validation", f"q2-{i}", "p")
        with self.assertRaises(L.BudgetExceeded):
            led.authorize_read("us", "validation", "q2-x", "p")
        self.clock.t = dt.datetime(2026, 8, 15, tzinfo=UTC)
        for i in range(20):
            led.authorize_read("us", "validation", f"q3-{i}", "p")
        self.clock.t = dt.datetime(2026, 10, 1, tzinfo=UTC)  # fresh quarter, but lifetime 60 is spent
        c = led.counts("us")
        self.assertEqual(c["reads"]["validation"]["this_quarter"], 0)
        self.assertEqual(c["remaining"]["validation_lifetime"], 0)
        self.assertEqual(c["remaining"]["validation_this_quarter"], 0)
        with self.assertRaises(L.BudgetExceeded):
            led.authorize_read("us", "validation", "q4-0", "p")
        self.assertEqual(self.rows("SELECT quarter, COUNT(*) FROM reads GROUP BY quarter ORDER BY quarter"),
                         [("2026Q1", 20), ("2026Q2", 20), ("2026Q3", 20)])

    def test_zero_budget_refuses(self):
        write_doc(self.windows, make_doc(validation_per_quarter=0))
        led = self.frozen()
        with self.assertRaises(L.BudgetExceeded):
            led.authorize_read("us", "validation", "s", "p")

    def test_crash_still_costs_a_read(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "s1", "p")
        del tok, led  # the process "crashes": nothing is released or recorded
        led2 = self.make()
        c = led2.counts("us")
        self.assertEqual(c["reads"]["validation"]["total"], 1)
        self.assertEqual(c["reads"]["validation"]["unclosed"], 1)
        self.assertEqual(c["reads"]["validation"]["released"], 0)
        self.assertEqual(c["remaining"]["validation_lifetime"], 59)
        self.assertEqual(c["remaining"]["validation_this_quarter"], 19)

    def test_sealed_needs_pit(self):
        led = self.frozen(grade="survivors_only")
        with self.assertRaises(L.DataGradeError):
            led.authorize_read("us", "sealed", "s1", "p", ("c1",))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 0)
        # validation reads are allowed on survivors-only data, and the grade is recorded with the read
        led.authorize_read("us", "validation", "s1", "p")
        self.assertEqual(self.rows("SELECT data_grade FROM reads"), [("survivors_only",)])
        with self.assertRaises(ValueError):
            L.Ledger(self.db, self.windows, "pitt")

    def test_sealed_crash_cannot_retry(self):
        led = self.frozen()
        led.authorize_read("us", "sealed", "bundle", "p", ("c1", "c2"))
        led2 = self.make()  # crashed; a new process retries the same spec with the same clusters
        with self.assertRaises(L.AlreadyRead):  # AlreadyRead takes precedence over the held-cluster block
            led2.authorize_read("us", "sealed", "bundle", "p", ("c1", "c2"))
        with self.assertRaises(L.AlreadyRead):
            led2.authorize_read("us", "sealed", "bundle", "p", ("other",))
        with self.assertRaises(L.DataGradeError):  # grade check comes first of all
            self.make("survivors_only").authorize_read("us", "sealed", "bundle", "p", ("c1",))

    def test_sealed_already_read_after_pass(self):
        led = self.frozen()
        self.full_read(led, "sealed", "bundle", True, ("c1",))
        with self.assertRaises(L.AlreadyRead):
            led.authorize_read("us", "sealed", "bundle", "p", ("c9",))
        # a passed bundle does not ban its clusters
        led.authorize_read("us", "sealed", "bundle2", "p", ("c1",))

    def test_cluster_banned_after_failure(self):
        led = self.frozen()
        self.full_read(led, "sealed", "b1", False, ("c1", "c2"))
        with self.assertRaises(L.ClusterBanned):
            led.authorize_read("us", "sealed", "b2", "p", ("c3", "c2"))
        led.authorize_read("us", "sealed", "b3", "p", ("c3",))
        c = led.counts("us")
        self.assertEqual(c["banned_clusters"], 2)
        self.assertEqual(c["banned_cluster_ids"], ["c1", "c2"])

    def test_cluster_held_by_open_sealed_read(self):
        led = self.frozen()
        tok = led.authorize_read("us", "sealed", "b1", "p", ("c1",))
        led.window_slice(self.panel, "us", "sealed", tok)  # saw the data, never closes
        with self.assertRaises(L.ClusterBanned):
            led.authorize_read("us", "sealed", "b2", "p", ("c1",))
        self.assertEqual(self.rows('SELECT COUNT(*) FROM reads WHERE "window" = \'sealed\'')[0][0], 1)

    def test_sealed_lifetime_budget(self):
        led = self.frozen()
        self.full_read(led, "sealed", "b1", True, ("c1",))
        self.full_read(led, "sealed", "b2", True, ("c2",))
        led.authorize_read("us", "sealed", "b3", "p", ("c3",))  # third one left open
        with self.assertRaises(L.BudgetExceeded):
            led.authorize_read("us", "sealed", "b4", "p", ("c4",))
        self.clock.advance(days=400)
        with self.assertRaises(L.BudgetExceeded):
            self.make().authorize_read("us", "sealed", "b5", "p", ("c5",))
        self.assertEqual(led.counts("us")["remaining"]["sealed_lifetime"], 0)


# ------------------------------------------------------------------------------------- tokens and slicing
class TestSliceAndTokens(LedgerTestBase):
    def test_selection_slice(self):
        led = self.make()
        ws = led.window_slice(self.panel, "us", "selection")
        self.assertIsInstance(ws, L.WindowSlice)
        self.assertEqual(ws.eval_start, np.datetime64("2010-01-01"))
        self.assertEqual(ws.eval_end, np.datetime64("2017-12-31"))
        self.assertEqual(ws.warmup_start, np.datetime64("2010-01-01") - np.timedelta64(400, "D"))
        d = ws.panel.dates
        self.assertGreaterEqual(d.min(), ws.warmup_start)
        self.assertLess(d.min(), ws.eval_start)  # warm-up history present
        self.assertLessEqual(d.max(), ws.eval_end)
        self.assertTrue(ws.eval_mask[-1])
        self.assertFalse(ws.eval_mask[0])
        self.assertTrue(np.all(d[ws.eval_mask] >= ws.eval_start))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 0)  # selection is not a counted read
        with self.assertRaises(ValueError):
            led.window_slice(self.panel, "us", "selection", L.ReadToken(1, "us", "selection", "s", "t", "n"))

    def test_validation_slice_and_single_use(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "s1", "p")
        ws = led.window_slice(self.panel, "us", "validation", tok)
        self.assertEqual(ws.read_id, tok.id)
        self.assertEqual((ws.eval_start, ws.eval_end), (np.datetime64("2018-01-01"), np.datetime64("2020-12-31")))
        self.assertLessEqual(ws.panel.dates.max(), np.datetime64("2020-12-31"))
        self.assertGreaterEqual(ws.panel.dates.min(), np.datetime64("2018-01-01") - np.timedelta64(400, "D"))
        self.assertTrue(np.any(ws.panel.dates < ws.eval_start))
        with self.assertRaises(L.TokenError):
            led.window_slice(self.panel, "us", "validation", tok)  # second release
        with self.assertRaises(L.TokenError):
            self.make().window_slice(self.panel, "us", "validation", tok)  # also from another Ledger
        led.record_result(tok, {"x": 1}, True, code_commit="c", snapshot_id="s")
        with self.assertRaises(L.TokenError):
            led.record_result(tok, {"x": 2}, False, code_commit="c", snapshot_id="s")
        with self.assertRaises(L.TokenError):
            led.window_slice(self.panel, "us", "validation", tok)
        self.assertEqual(self.rows("SELECT passed, result_json FROM reads"), [(1, '{"x": 1}')])

    def test_sealed_slice(self):
        led = self.frozen()
        tok = led.authorize_read("us", "sealed", "b", "p", ("c",))
        ws = led.window_slice(self.panel, "us", "sealed", tok, warmup_days=0)
        self.assertEqual(ws.panel.dates.min(), np.datetime64("2021-01-01"))
        self.assertLessEqual(ws.panel.dates.max(), np.datetime64("2026-11-27"))
        self.assertTrue(ws.eval_mask.all())

    def test_token_required_and_checked(self):
        led = self.frozen()
        with self.assertRaises(L.TokenError):
            led.window_slice(self.panel, "us", "validation")
        with self.assertRaises(L.TokenError):
            led.window_slice(self.panel, "us", "sealed", None)
        tok = led.authorize_read("us", "validation", "s1", "p")
        with self.assertRaises(L.TokenError):
            led.window_slice(self.panel, "us", "sealed", tok)  # wrong window
        doc = copy.deepcopy(DEFAULT_DOC)
        with self.assertRaises(L.TokenError):  # wrong market (checked before the market lookup can matter)
            led.window_slice(self.panel, "us", "validation", dataclasses.replace(tok, market="kr"))
        forged = [
            dataclasses.replace(tok, nonce="0" * 32),
            dataclasses.replace(tok, spec_hash="other"),
            dataclasses.replace(tok, issued_ts="2026-01-01T00:00:00.000000+00:00"),
            dataclasses.replace(tok, id=tok.id + 100),
            L.ReadToken(tok.id, "us", "validation", "s1", tok.issued_ts, ""),
        ]
        for f in forged:
            with self.subTest(f=repr(f)):
                with self.assertRaises(L.TokenError):
                    led.window_slice(self.panel, "us", "validation", f)
                with self.assertRaises(L.TokenError):
                    led.record_result(f, {}, True, code_commit="c", snapshot_id="s")
        with self.assertRaises(L.TokenError):
            led.window_slice(self.panel, "us", "validation", {"id": tok.id})
        self.assertNotIn(tok.nonce, repr(tok))
        led.window_slice(self.panel, "us", "validation", tok)  # the genuine token still works once
        del doc

    def test_eval_range_set_on_panels_that_declare_it(self):
        led = self.frozen(slicer=eval_panel_slice)
        p = FakeEvalPanel(dates=self.panel.dates)
        tok = led.authorize_read("us", "validation", "s1", "p")
        ws = led.window_slice(p, "us", "validation", tok)
        self.assertEqual(ws.panel.eval_start, np.datetime64("2018-01-01"))
        self.assertEqual(ws.panel.eval_end, np.datetime64("2020-12-31"))
        sel = led.window_slice(p, "us", "selection")
        self.assertEqual((sel.panel.eval_start, sel.panel.eval_end),
                         (np.datetime64("2010-01-01"), np.datetime64("2017-12-31")))
        self.assertFalse(hasattr(self.make().window_slice(self.panel, "us", "selection").panel, "eval_start"))

    def test_wrong_market_token(self):
        doc = copy.deepcopy(DEFAULT_DOC)
        doc["markets"]["kr"] = copy.deepcopy(doc["markets"]["us"])
        write_doc(self.windows, doc)
        led = self.frozen(markets=("us", "kr"))
        tok = led.authorize_read("kr", "validation", "s1", "p")
        with self.assertRaises(L.TokenError):
            led.window_slice(self.panel, "us", "validation", tok)
        led.window_slice(self.panel, "kr", "validation", tok)

    def test_record_before_release_refused(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "s1", "p")
        with self.assertRaises(L.TokenError):
            led.record_result(tok, {}, True, code_commit="c", snapshot_id="s")

    def test_bad_slices_do_not_consume_token(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "s1", "p")
        with self.assertRaises(L.LedgerError):
            self.make(slicer=leaky_slice).window_slice(self.panel, "us", "validation", tok)
        with self.assertRaises(L.LedgerError):
            self.make(slicer=end_exclusive_slice).window_slice(self.panel, "us", "validation", tok)
        short = make_panel("2008-01-01", "2016-12-31")
        with self.assertRaises(L.LedgerError):
            led.window_slice(short, "us", "validation", tok)
        with self.assertRaises(TypeError):
            led.window_slice(object(), "us", "validation", tok)
        for w in (-1, 801, True, 3.0):
            with self.assertRaises(ValueError):
                led.window_slice(self.panel, "us", "validation", tok, warmup_days=w)
        self.assertEqual(self.rows("SELECT released_ts FROM reads"), [(None,)])
        led.window_slice(self.panel, "us", "validation", tok)
        self.assertIsNotNone(self.rows("SELECT released_ts FROM reads")[0][0])

    def test_forged_raw_row_outside_budget_is_not_released(self):
        write_doc(self.windows, make_doc(validation_lifetime=1))
        led = self.frozen()
        legit = led.authorize_read("us", "validation", "s1", "p")
        with closing(raw_connect(self.db)) as con:  # a caller bypasses authorize_read with raw SQL
            cur = con.execute('INSERT INTO reads (ts, quarter, market, "window", spec_hash, purpose, clusters_json, '
                              "nonce, data_grade, windows_hash) VALUES (?, ?, 'us', 'validation', 'evil', 'p', '[]', "
                              "'n0', 'pit', 'h')", (legit.issued_ts, "2026Q1"))
            fid = cur.lastrowid
        forged = L.ReadToken(fid, "us", "validation", "evil", legit.issued_ts, "n0")
        with self.assertRaises(L.BudgetExceeded):
            led.window_slice(self.panel, "us", "validation", forged)
        led.window_slice(self.panel, "us", "validation", legit)
        # a raw duplicate sealed row for an already-read spec is refused at release too
        led2 = self.frozen()
        st = led2.authorize_read("us", "sealed", "b", "p", ("c",))
        led2.window_slice(self.panel, "us", "sealed", st)
        with closing(raw_connect(self.db)) as con:
            fid2 = con.execute('INSERT INTO reads (ts, quarter, market, "window", spec_hash, purpose, '
                               "clusters_json, nonce, data_grade, windows_hash) VALUES (?, '2026Q1', 'us', "
                               "'sealed', 'b', 'p', '[\"z\"]', 'n1', 'pit', 'h')", (st.issued_ts,)).lastrowid
        with self.assertRaises(L.AlreadyRead):
            led2.window_slice(self.panel, "us", "sealed", L.ReadToken(fid2, "us", "sealed", "b", st.issued_ts, "n1"))


# ------------------------------------------------------------------------------------------- record_result
class TestRecordResult(LedgerTestBase):
    def test_stores_result_commit_snapshot(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "s1", "p")
        led.window_slice(self.panel, "us", "validation", tok)
        res = {"sharpe": np.float64(0.42), "n": np.int64(3), "curve": np.array([1.0, 2.0]),
               "nan": float("nan"), "day": dt.date(2020, 1, 2)}
        self.assertEqual(led.record_result(tok, res, np.bool_(False), code_commit="abc123", snapshot_id="snapX"),
                         tok.id)
        (rj, passed, commit, snap, closed) = self.rows(
            "SELECT result_json, passed, code_commit, snapshot_id, closed_ts FROM reads")[0]
        got = json.loads(rj)
        self.assertEqual(got["sharpe"], 0.42)
        self.assertEqual(got["curve"], [1.0, 2.0])
        self.assertEqual(got["day"], "2020-01-02")
        self.assertEqual((passed, commit, snap), (0, "abc123", "snapX"))
        self.assertIsNotNone(closed)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM sealed_failed_clusters")[0][0], 0)  # validation: no ban
        c = led.counts("us")["reads"]["validation"]
        self.assertEqual((c["closed"], c["failed"], c["passed"], c["unclosed"]), (1, 1, 0, 0))

    def test_argument_errors_do_not_close(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "s1", "p")
        led.window_slice(self.panel, "us", "validation", tok)
        with self.assertRaises(TypeError):
            led.record_result(tok, {}, 1, code_commit="c", snapshot_id="s")
        with self.assertRaises(TypeError):
            led.record_result(tok, {}, "yes", code_commit="c", snapshot_id="s")
        with self.assertRaises(TypeError):
            led.record_result(tok, [("a", 1)], True, code_commit="c", snapshot_id="s")
        with self.assertRaises(TypeError):
            led.record_result(tok, {"o": object()}, True, code_commit="c", snapshot_id="s")
        with self.assertRaises(ValueError):
            led.record_result(tok, {}, True, code_commit="", snapshot_id="s")
        with self.assertRaises(ValueError):
            led.record_result(tok, {}, True, code_commit="c", snapshot_id=" ")
        with self.assertRaises(TypeError):
            led.record_result(tok, {}, True)  # code_commit/snapshot_id are required
        self.assertEqual(self.rows("SELECT closed_ts FROM reads"), [(None,)])
        led.record_result(tok, {}, True, code_commit="c", snapshot_id="s")

    def test_sealed_failure_bans_declared_and_extra_clusters(self):
        led = self.frozen()
        tok = led.authorize_read("us", "sealed", "bundle", "p", ("c2", "c1", "c1"))
        led.window_slice(self.panel, "us", "sealed", tok)
        led.record_result(tok, {}, False, clusters=("c3",), code_commit="c", snapshot_id="s")
        rows = self.rows("SELECT market, cluster_id, bundle_hash, read_id, reason FROM sealed_failed_clusters "
                         "ORDER BY cluster_id")
        self.assertEqual(rows, [("us", c, "bundle", tok.id, "failed") for c in ("c1", "c2", "c3")])
        self.assertEqual(json.loads(self.rows("SELECT clusters_json FROM reads")[0][0]), ["c1", "c2"])

    def test_later_ban_does_not_strand_an_authorized_read(self):
        led = self.frozen()
        a = led.authorize_read("us", "sealed", "A", "p", ("c1",))
        b = led.authorize_read("us", "sealed", "B", "p", ("c2",))
        led.window_slice(self.panel, "us", "sealed", b)
        led.record_result(b, {}, False, clusters=("c1",), code_commit="c", snapshot_id="s")  # names A's cluster
        led.window_slice(self.panel, "us", "sealed", a)  # A's budget is spent; its data is still released
        led.record_result(a, {}, True, code_commit="c", snapshot_id="s")
        self.assertEqual(led.counts("us")["banned_cluster_ids"], ["c1", "c2"])  # the ban stays

    def test_sealed_pass_bans_nothing(self):
        led = self.frozen()
        self.full_read(led, "sealed", "bundle", True, ("c1",))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM sealed_failed_clusters")[0][0], 0)


# ---------------------------------------------------------------------------------------------------- sweep
class TestSweep(LedgerTestBase):
    def test_sweep_is_append_only(self):
        led = self.frozen()
        old = led.authorize_read("us", "sealed", "old", "p", ("c1", "c2"))
        self.clock.advance(hours=30)
        led.authorize_read("us", "sealed", "young", "p", ("c3",))
        self.clock.advance(hours=1)
        before = self.rows("SELECT * FROM reads ORDER BY id")
        self.assertEqual(led.sweep_unclosed(24), 2)
        self.assertEqual(self.rows("SELECT * FROM reads ORDER BY id"), before)  # reads untouched
        self.assertEqual(self.rows("SELECT cluster_id, reason, read_id FROM sealed_failed_clusters ORDER BY id"),
                         [("c1", "unclosed", old.id), ("c2", "unclosed", old.id)])
        self.assertEqual(led.sweep_unclosed(24), 0)  # idempotent: nothing new
        with self.assertRaises(L.ClusterBanned):
            led.authorize_read("us", "sealed", "other", "p", ("c2",))
        # closing the swept read later (even as passed) does not lift the ban
        led.window_slice(self.panel, "us", "sealed", old)
        led.record_result(old, {}, True, code_commit="c", snapshot_id="s")
        self.assertEqual(led.counts("us")["banned_cluster_ids"], ["c1", "c2"])
        self.clock.advance(hours=48)
        self.assertEqual(led.sweep_unclosed(24), 1)  # now "young" is old enough
        self.assertEqual(led.counts("us")["banned_cluster_ids"], ["c1", "c2", "c3"])

    def test_sweep_ignores_validation_and_closed(self):
        led = self.frozen()
        led.authorize_read("us", "validation", "v", "p", ("cv",))
        self.full_read(led, "sealed", "b", True, ("c1",))
        self.clock.advance(days=10)
        self.assertEqual(led.sweep_unclosed(1), 0)

    def test_sweep_arguments(self):
        led = self.frozen()
        for bad in (0, -1, True, float("nan"), float("inf"), "24"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    led.sweep_unclosed(bad)
        with self.assertRaises(ValueError):
            led.sweep_unclosed(1, market="US")


# ------------------------------------------------------------------------------------- no destructive path
class TestImmutability(LedgerTestBase):
    def _populate(self) -> L.Ledger:
        led = self.frozen()
        led.record_trials("us", "t", "f", "s", 3)
        self.full_read(led, "validation", "v1", True)
        self.full_read(led, "sealed", "b1", False, ("c1",))
        led.authorize_read("us", "validation", "open", "p")
        t = led.authorize_read("us", "validation", "released", "p")
        led.window_slice(self.panel, "us", "validation", t)
        led.register_spec("n", "v", "a" * 64, "body")
        return led

    def assert_aborts(self, sql: str, params=()) -> None:
        with closing(raw_connect(self.db)) as con:
            with self.assertRaises(sqlite3.DatabaseError) as cm:
                con.execute(sql, params)
        self.assertIn("lab.ledger", str(cm.exception))

    def test_raw_delete_update_replace_abort(self):
        led = self._populate()
        snapshot = {t: self.rows(f"SELECT * FROM {t} ORDER BY 1") for t in L._LEDGER_TABLES}
        closed_id = self.rows("SELECT id FROM reads WHERE closed_ts IS NOT NULL ORDER BY id LIMIT 1")[0][0]
        open_id = self.rows("SELECT id FROM reads WHERE released_ts IS NULL")[0][0]
        rel_id = self.rows("SELECT id FROM reads WHERE released_ts IS NOT NULL AND closed_ts IS NULL")[0][0]
        stmts = [
            "DELETE FROM reads", "DELETE FROM trials", "DELETE FROM sealed_failed_clusters", "DELETE FROM meta",
            "DELETE FROM meta WHERE key = 'windows_sha256:us'", f"DELETE FROM reads WHERE id = {open_id}",
            "DELETE FROM specs", "UPDATE specs SET body = 'x'", "UPDATE specs SET sha256 = 'x'",
            "INSERT OR REPLACE INTO specs (name, version, sha256, body, ts) VALUES ('n', 'v', 'x', 'y', 't')",
            "REPLACE INTO specs (name, version, sha256, body, ts) VALUES ('n', 'v', 'x', 'y', 't')",
            "INSERT INTO specs (name, version, sha256, body, ts) VALUES ('n', 'v', 'x', 'y', 't')",
            "UPDATE trials SET n_evals = 1", "UPDATE trials SET note = 'x'",
            "UPDATE sealed_failed_clusters SET cluster_id = 'zz'", "UPDATE sealed_failed_clusters SET market = 'kr'",
            "UPDATE meta SET value = 'x' WHERE key = 'windows_sha256:us'",
            "UPDATE meta SET value = 'x' WHERE key = 'windows_canonical:us'",
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('windows_sha256:us', 'x')",
            "REPLACE INTO meta (key, value) VALUES ('schema_sha256', 'x')",
            f"REPLACE INTO trials (id, ts, market, track, family, spec_hash, \"window\", n_evals, note, "
            f"windows_hash, windows_frozen) VALUES (1, 't', 'us', 't', 'f', 's', 'selection', 1, '', 'h', 1)",
            f"REPLACE INTO reads (id, ts, quarter, market, \"window\", spec_hash, purpose, clusters_json, nonce, "
            f"data_grade, windows_hash) VALUES ({open_id}, 't', 'q', 'us', 'validation', 's', 'p', '[]', 'n', 'pit', "
            f"'h')",
            "INSERT OR REPLACE INTO sealed_failed_clusters (id, market, cluster_id, ts, bundle_hash, read_id, reason)"
            " VALUES (1, 'us', 'x', 't', 'b', 1, 'failed')",
            "INSERT INTO reads (ts, quarter, market, \"window\", spec_hash, purpose, clusters_json, nonce, "
            "data_grade, windows_hash, closed_ts, released_ts, passed) VALUES ('t', 'q', 'us', 'validation', 's', "
            "'p', '[]', 'n', 'pit', 'h', 't', 't', 1)",
        ]
        for col, val in (("id", 999), ("ts", "'t'"), ("quarter", "'1999Q1'"), ("market", "'kr'"),
                         ('"window"', "'sealed'"), ("spec_hash", "'x'"), ("purpose", "'x'"),
                         ("clusters_json", "'[\"zz\"]'"), ("nonce", "'x'"), ("data_grade", "'survivors_only'"),
                         ("windows_hash", "'x'")):
            stmts.append(f"UPDATE reads SET {col} = {val} WHERE id = {open_id}")
        stmts += [
            f"UPDATE reads SET passed = 0 WHERE id = {closed_id}",
            f"UPDATE reads SET closed_ts = NULL WHERE id = {closed_id}",
            f"UPDATE reads SET result_json = '{{}}' WHERE id = {closed_id}",
            f"UPDATE reads SET released_ts = 'later' WHERE id = {rel_id}",
            f"UPDATE reads SET released_ts = NULL WHERE id = {rel_id}",
            f"UPDATE reads SET passed = 1 WHERE id = {rel_id}",  # result field without closing
            f"UPDATE reads SET closed_ts = 't', passed = 1 WHERE id = {open_id}",  # close without release
            f"UPDATE reads SET released_range = '{{}}' WHERE id = {rel_id}",  # range is written once
            f"UPDATE reads SET released_range = NULL WHERE id = {rel_id}",
            f"UPDATE reads SET released_range = '{{}}' WHERE id = {open_id}",  # range without release
            f"UPDATE reads SET released_ts = 't' WHERE id = {open_id}",  # release without range
            "INSERT INTO reads (ts, quarter, market, \"window\", spec_hash, purpose, clusters_json, nonce, "
            "data_grade, windows_hash, released_range) VALUES ('t', 'q', 'us', 'validation', 's', 'p', '[]', 'n', "
            "'pit', 'h', '{}')",
        ]
        for sql in stmts:
            with self.subTest(sql=sql):
                self.assert_aborts(sql)
        self.assertEqual({t: self.rows(f"SELECT * FROM {t} ORDER BY 1") for t in L._LEDGER_TABLES}, snapshot)
        self.assertEqual(led.counts("us")["audit"]["id_gaps"],
                         {"trials": 0, "reads": 0, "sealed_failed_clusters": 0})

    def test_dropped_trigger_is_detected(self):
        led = self._populate()
        with closing(raw_connect(self.db)) as con:
            con.execute("DROP TRIGGER reads_no_delete")
            con.execute("DELETE FROM reads WHERE id = 1")
        for fn in (lambda: led.counts("us"), lambda: led.authorize_read("us", "validation", "x", "p"),
                   lambda: self.make().record_trials("us", "t", "f", "s", 1)):
            with self.assertRaises(L.LedgerTampered):
                fn()

    def test_disabled_triggers_delete_shows_in_audit(self):
        # Residual, pinned: a connection can disable triggers without changing the schema. Deletion is then
        # possible but visible as an id gap (from sqlite_sequence), even when every row is gone.
        led = self._populate()
        n = self.rows("SELECT COUNT(*) FROM reads")[0][0]
        with closing(raw_connect(self.db)) as con:
            if not hasattr(con, "setconfig"):
                self.skipTest("sqlite3.Connection.setconfig unavailable")
            con.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER, False)
            con.execute("DELETE FROM reads")
        self.assertEqual(led.counts("us")["audit"]["id_gaps"]["reads"], n)

    def test_replaced_trigger_is_detected(self):
        led = self._populate()
        with closing(raw_connect(self.db)) as con:
            con.execute("DROP TRIGGER reads_no_delete")
            con.execute("CREATE TRIGGER reads_no_delete BEFORE DELETE ON reads WHEN 0 BEGIN SELECT 1; END")
        with self.assertRaises(L.LedgerTampered):
            led.counts("us")

    def test_foreign_tables_without_version_detected(self):
        with closing(raw_connect(self.db)) as con:
            con.execute("CREATE TABLE reads (id INTEGER)")
        with self.assertRaises(L.LedgerTampered):
            self.make().counts("us")

    def test_no_destructive_public_names(self):
        objs = [L, L.Ledger, L.ReadToken, L.WindowSlice, L.WindowsDef]
        for obj in objs:
            for name in dir(obj):
                if name.startswith("_"):
                    continue
                for w in FORBIDDEN_WORDS:
                    with self.subTest(obj=getattr(obj, "__name__", obj), name=name):
                        self.assertNotIn(w, name.lower())
                member = getattr(obj, name)
                if callable(member):
                    try:
                        params = inspect.signature(member).parameters
                    except (TypeError, ValueError):
                        continue
                    for p in params:
                        for w in FORBIDDEN_WORDS:
                            self.assertNotIn(w, p.lower(), f"{name}({p})")


# -------------------------------------------------------------------------------------------- concurrency
class TestConcurrency(LedgerTestBase):
    def test_two_connections_share_budget(self):
        write_doc(self.windows, make_doc(validation_lifetime=2))
        a = self.frozen()
        b = self.make()
        a.authorize_read("us", "validation", "a1", "p")
        b.authorize_read("us", "validation", "b1", "p")
        with self.assertRaises(L.BudgetExceeded):
            a.authorize_read("us", "validation", "a2", "p")
        with self.assertRaises(L.BudgetExceeded):
            b.authorize_read("us", "validation", "b2", "p")

    def test_budget_check_waits_for_writer_lock(self):
        led = self.frozen(busy_timeout_s=0.2)
        with closing(raw_connect(self.db)) as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                with self.assertRaises(sqlite3.OperationalError):
                    led.authorize_read("us", "validation", "s", "p")
            finally:
                con.execute("ROLLBACK")
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 0)

    def test_threads_race_for_last_unit(self):
        write_doc(self.windows, make_doc(validation_lifetime=3))
        led = self.frozen()
        led.authorize_read("us", "validation", "pre1", "p")
        led.authorize_read("us", "validation", "pre2", "p")
        n = 8
        barrier = threading.Barrier(n)
        results: list[str] = []
        lock = threading.Lock()

        def worker(i: int) -> None:
            own = self.make()  # separate Ledger, separate connection
            barrier.wait()
            try:
                own.authorize_read("us", "validation", f"t{i}", "p")
                r = "ok"
            except L.BudgetExceeded:
                r = "budget"
            except Exception as exc:  # noqa: BLE001
                r = repr(exc)
            with lock:
                results.append(r)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(sorted(results), ["budget"] * (n - 1) + ["ok"])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 3)

    def test_threads_race_to_release_one_token(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "s", "p")
        n = 6
        barrier = threading.Barrier(n)
        results: list[str] = []
        lock = threading.Lock()

        def worker() -> None:
            own = self.make()
            barrier.wait()
            try:
                own.window_slice(self.panel, "us", "validation", tok)
                r = "ok"
            except L.TokenError:
                r = "token"
            except Exception as exc:  # noqa: BLE001
                r = repr(exc)
            with lock:
                results.append(r)

        threads = [threading.Thread(target=worker) for _ in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(sorted(results), ["ok"] + ["token"] * (n - 1))

    def _mp_race(self, window: str, n_proc: int = 4) -> list:
        ctx = mp.get_context("spawn")
        start_evt = ctx.Event()
        out_q = ctx.Queue()
        procs = [ctx.Process(target=_mp_race_worker, args=(str(self.db), str(self.windows), window, i, start_evt,
                                                          out_q)) for i in range(n_proc)]
        for p in procs:
            p.start()
        start_evt.set()
        results = [out_q.get(timeout=120) for _ in procs]
        for p in procs:
            p.join(60)
            self.assertEqual(p.exitcode, 0)
        return results

    def test_processes_race_for_last_validation_unit(self):
        # Lifetime budget (not per-quarter): child processes use the real clock, the parent an injected one.
        write_doc(self.windows, make_doc(validation_lifetime=1))
        self.frozen()
        results = self._mp_race("validation")
        self.assertEqual(sorted(r[0] for r in results), ["budget", "budget", "budget", "ok"], results)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 1)

    def test_processes_race_for_last_sealed_unit(self):
        write_doc(self.windows, make_doc(sealed_lifetime=3))
        led = self.frozen()
        self.full_read(led, "sealed", "b1", True, ("x1",))
        self.full_read(led, "sealed", "b2", True, ("x2",))
        results = self._mp_race("sealed")
        self.assertEqual(sorted(r[0] for r in results), ["budget", "budget", "budget", "ok"], results)
        self.assertEqual(self.rows('SELECT COUNT(*) FROM reads WHERE "window" = \'sealed\'')[0][0], 3)

    def test_concurrent_schema_creation(self):
        n = 6
        barrier = threading.Barrier(n)
        errors: list[str] = []

        def worker() -> None:
            barrier.wait()
            try:
                self.make().counts("us")
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

        threads = [threading.Thread(target=worker) for _ in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(errors, [])
        self.assertEqual(self.rows("SELECT value FROM meta WHERE key = 'schema_version'"), [(L.SCHEMA_VERSION,)])


# --------------------------------------------------------------------------------------- per-market freezing
def doc_with_kr() -> dict:
    doc = copy.deepcopy(DEFAULT_DOC)
    doc["markets"]["kr"] = copy.deepcopy(doc["markets"]["us"])
    doc["markets"]["kr"]["budgets"]["validation_lifetime"] = 7
    return doc


def eval_slice_any(panel, start, end):
    """Slices every (T,...) ndarray field of a dataclass panel (FakePanel or FakeEvalPanel)."""
    m = (panel.dates >= start) & (panel.dates <= end)
    kw = {f.name: getattr(panel, f.name)[m] for f in dataclasses.fields(panel)
          if isinstance(getattr(panel, f.name), np.ndarray)}
    return dataclasses.replace(panel, **kw)


class TestPerMarket(LedgerTestBase):
    def _us_calls_work(self, led: L.Ledger) -> None:
        led.record_trials("us", "t", "f", "s", 1)
        tok = led.authorize_read("us", "validation", f"s-{self.id()}-{len(self.rows('SELECT id FROM reads'))}", "p")
        led.window_slice(self.panel, "us", "validation", tok)
        led.record_result(tok, {}, True, code_commit="c", snapshot_id="s")
        led.counts("us")
        led.sweep_unclosed(1)
        led.selection_panel(FakeEvalPanel(dates=self.panel.dates), "us")

    def test_add_market_after_freeze(self):
        led = self.frozen(slicer=eval_slice_any)
        h_us = self.rows("SELECT value FROM meta WHERE key = 'windows_sha256:us'")[0][0]
        self._us_calls_work(led)
        write_doc(self.windows, doc_with_kr())  # adding a market is allowed
        self._us_calls_work(led)
        self.assertEqual(led.counts("us")["windows_hash"], h_us)
        # kr: free work allowed, reads refused until kr is frozen
        led.record_trials("kr", "t", "f", "s", 1)
        self.assertFalse(led.counts("kr")["windows_frozen"])
        with self.assertRaises(L.WindowsNotFrozen):
            led.authorize_read("kr", "validation", "k1", "p")
        with self.assertRaises(L.WindowsNotFrozen):
            led.authorize_read("kr", "sealed", "k1", "p", ("c",))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads WHERE market = 'kr'")[0][0], 0)
        h_kr = led.freeze_windows("kr")
        self.assertNotEqual(h_kr, h_us)
        led.authorize_read("kr", "validation", "k1", "p")
        self.assertEqual(led.counts("kr")["remaining"]["validation_lifetime"], 6)
        # trial rows carry their own market's hash
        self.assertEqual({r[0] for r in self.rows("SELECT windows_hash FROM trials WHERE market = 'us'")}, {h_us})

    def test_edit_frozen_market_raises_only_for_it(self):
        write_doc(self.windows, doc_with_kr())
        led = self.frozen()  # only us frozen
        doc = doc_with_kr()
        doc["markets"]["kr"]["budgets"]["validation_lifetime"] = 99  # editing an unfrozen market is allowed
        write_doc(self.windows, doc)
        led.authorize_read("us", "validation", "u1", "p")
        led.freeze_windows("kr")
        doc["markets"]["us"]["budgets"]["validation_per_quarter"] = 21  # edit the frozen us
        write_doc(self.windows, doc)
        for fn in (lambda: led.record_trials("us", "t", "f", "s", 1),
                   lambda: led.authorize_read("us", "validation", "u2", "p"),
                   lambda: led.counts("us"), lambda: led.freeze_windows("us"),
                   lambda: led.sweep_unclosed(1), lambda: led.get_spec("n", "v")):
            with self.assertRaises(L.WindowsChanged):
                fn()
        # kr is untouched and still works (per-market check)
        led.authorize_read("kr", "validation", "k1", "p")
        led.sweep_unclosed(1, "kr")
        doc["markets"]["kr"]["budgets"]["validation_lifetime"] = 100  # now kr is frozen too: an edit raises
        write_doc(self.windows, doc)
        with self.assertRaises(L.WindowsChanged):
            led.counts("kr")

    def test_meta_without_canonical_is_tampering(self):
        led = self.frozen()
        with closing(raw_connect(self.db)) as con:
            con.execute("INSERT INTO meta (key, value) VALUES ('windows_sha256:zz', ?)", ("0" * 64,))
        with self.assertRaises(L.LedgerTampered):
            led.counts("us")


# ------------------------------------------------------------------------------------------- spec registry
class TestSpecs(LedgerTestBase):
    def test_register_get_conflict(self):
        led = self.make()
        self.assertIsNone(led.get_spec("track_a_us", "V0"))
        h = hashlib.sha256(b"x").hexdigest()
        self.assertIsNone(led.register_spec("track_a_us", "V0", h, '{"a": 1}'))
        led.register_spec("track_a_us", "V0", h, '{"a": 1}')  # identical: no-op
        self.assertEqual(self.rows("SELECT COUNT(*) FROM specs")[0][0], 1)
        with self.assertRaises(L.SpecConflict):
            led.register_spec("track_a_us", "V0", hashlib.sha256(b"y").hexdigest(), '{"a": 1}')
        with self.assertRaises(L.SpecConflict):
            led.register_spec("track_a_us", "V0", h, '{"a": 2}')
        led.register_spec("track_a_us", "V1", h, '{"a": 2}')  # a new version is a new row
        got = self.make().get_spec("track_a_us", "V0")
        self.assertEqual((got["name"], got["version"], got["sha256"], got["body"]), ("track_a_us", "V0", h,
                                                                                     '{"a": 1}'))
        self.assertTrue(got["ts"].startswith("2026-01-15"))
        self.assertEqual(self.rows("SELECT body FROM specs WHERE version = 'V0'"), [('{"a": 1}',)])

    def test_argument_errors(self):
        led = self.make()
        good = "a" * 64
        for args in (("", "V0", good, "b"), ("n", " V0", good, "b"), ("n", "V0", "A" * 64, "b"),
                     ("n", "V0", "a" * 63, "b"), ("n", "V0", good, ""), ("n", "V0", good, 3),
                     ("n", "V0", None, "b")):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    led.register_spec(*args)
        self.assertIsNone(led.get_spec("n", "V0"))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM specs")[0][0], 0)


# ------------------------------------------------------------------------------- selection+validation slice
class TestSelectionSlices(LedgerTestBase):
    def test_include_selection_slice(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "list1", "p")
        ws = led.window_slice(self.panel, "us", "validation", tok, include_selection=True)
        self.assertTrue(ws.include_selection)
        self.assertEqual(ws.panel.dates[0], self.panel.dates[0])  # full history for warm-up
        self.assertEqual(ws.warmup_start, self.panel.dates[0])
        self.assertEqual((ws.eval_start, ws.eval_end), (np.datetime64("2010-01-01"), np.datetime64("2020-12-31")))
        self.assertLessEqual(ws.panel.dates.max(), np.datetime64("2020-12-31"))
        exp = self.panel.dates[self.panel.dates <= np.datetime64("2020-12-31")]
        np.testing.assert_array_equal(ws.panel.dates, exp)
        self.assertEqual(ws.eval_mask.sum(), np.sum((exp >= np.datetime64("2010-01-01"))))
        self.assertEqual(self.rows('SELECT COUNT(*) FROM reads WHERE "window" = \'validation\'')[0][0], 1)
        rng = json.loads(self.rows("SELECT released_range FROM reads")[0][0])
        self.assertEqual(rng, {"warmup_start": str(self.panel.dates[0]), "eval_start": "2010-01-01",
                               "eval_end": "2020-12-31", "include_selection": True})
        rows = led.reads_for_spec("us", "list1")
        self.assertEqual(len(rows), 1)
        self.assertNotIn("nonce", rows[0])
        self.assertEqual(rows[0]["released_range"]["include_selection"], True)
        self.assertIsNone(rows[0]["closed_ts"])
        led.record_result(tok, {"k": [1, 2]}, False, code_commit="c", snapshot_id="s")
        rows = led.reads_for_spec("us", "list1", "validation")
        self.assertEqual((rows[0]["passed"], rows[0]["result"]), (False, {"k": [1, 2]}))
        self.assertEqual(led.reads_for_spec("us", "list1", "sealed"), [])
        self.assertEqual(led.reads_for_spec("us", "other"), [])

    def test_without_flag_unchanged_and_range_recorded(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "s1", "p")
        ws = led.window_slice(self.panel, "us", "validation", tok)
        self.assertFalse(ws.include_selection)
        self.assertEqual(ws.eval_start, np.datetime64("2018-01-01"))
        self.assertEqual(ws.warmup_start, np.datetime64("2018-01-01") - np.timedelta64(400, "D"))
        self.assertGreaterEqual(ws.panel.dates.min(), ws.warmup_start)
        rng = json.loads(self.rows("SELECT released_range FROM reads")[0][0])
        self.assertFalse(rng["include_selection"])

    def test_include_selection_eval_range_on_panel(self):
        led = self.frozen(slicer=eval_panel_slice)
        tok = led.authorize_read("us", "validation", "s1", "p")
        ws = led.window_slice(FakeEvalPanel(dates=self.panel.dates), "us", "validation", tok, include_selection=True)
        self.assertEqual((ws.panel.eval_start, ws.panel.eval_end),
                         (np.datetime64("2010-01-01"), np.datetime64("2020-12-31")))

    def test_include_selection_argument_errors_and_leaks(self):
        led = self.frozen()
        tok = led.authorize_read("us", "validation", "s1", "p")
        with self.assertRaises(ValueError):
            led.window_slice(self.panel, "us", "selection", include_selection=True)
        st = led.authorize_read("us", "sealed", "b", "p", ("c",))
        with self.assertRaises(ValueError):
            led.window_slice(self.panel, "us", "sealed", st, include_selection=True)
        with self.assertRaises(ValueError):
            led.window_slice(self.panel, "us", "validation", tok, include_selection=True, warmup_days=10)
        with self.assertRaises(ValueError):
            led.window_slice(self.panel, "us", "validation", tok, include_selection=1)
        for bad in (leaky_slice, end_exclusive_slice):
            with self.assertRaises(L.LedgerError):
                self.make(slicer=bad).window_slice(self.panel, "us", "validation", tok, include_selection=True)
        self.assertEqual(self.rows("SELECT released_ts FROM reads WHERE id = ?", (tok.id,)), [(None,)])
        ws = led.window_slice(self.panel, "us", "validation", tok, include_selection=True)
        self.assertLessEqual(ws.panel.dates.max(), np.datetime64("2020-12-31"))

    def test_selection_panel(self):
        led = self.make(slicer=eval_panel_slice)  # no freeze, no token: selection is free
        p = FakeEvalPanel(dates=self.panel.dates)
        sp = led.selection_panel(p, "us")
        self.assertEqual(sp.dates[0], p.dates[0])
        self.assertLessEqual(sp.dates.max(), np.datetime64("2017-12-31"))
        np.testing.assert_array_equal(sp.dates, p.dates[p.dates <= np.datetime64("2017-12-31")])
        self.assertEqual((sp.eval_start, sp.eval_end), (np.datetime64("2010-01-01"), np.datetime64("2017-12-31")))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 0)
        with self.assertRaises(TypeError):
            led.selection_panel(self.panel, "us")  # FakePanel declares no eval fields
        one_more = lambda q, s, e: FakeEvalPanel(dates=q.dates[(q.dates >= s) & (q.dates <= e + 3)])  # noqa: E731
        for bad in (lambda q, s, e: q, one_more):
            with self.assertRaises(L.LedgerError):
                self.make(slicer=bad).selection_panel(p, "us")
        with self.assertRaises(L.LedgerError):
            led.selection_panel(FakeEvalPanel(dates=make_panel("2019-01-01", "2020-01-01").dates), "us")


# ------------------------------------------------------------------------------------------------- counts
class TestCounts(LedgerTestBase):
    def test_counts_structure(self):
        led = self.frozen()
        led.record_trials("us", "t", "f", "s", 4)
        self.full_read(led, "validation", "v1", True)
        self.full_read(led, "validation", "v2", False)
        led.authorize_read("us", "validation", "v3", "p")
        self.full_read(led, "sealed", "b1", False, ("c1", "c2"))
        c = led.counts("us")
        self.assertEqual(c["market"], "us")
        self.assertEqual(c["data_grade"], "pit")
        self.assertEqual(c["windows_hash"], L.parse_windows(DEFAULT_DOC).market_sha256["us"])
        self.assertTrue(c["windows_frozen"])
        self.assertEqual(c["quarter"], "2026Q1")
        self.assertEqual(c["reads"]["validation"], {"total": 3, "this_quarter": 3, "closed": 2, "unclosed": 1,
                                                    "released": 2, "passed": 1, "failed": 1})
        self.assertEqual(c["reads"]["sealed"], {"total": 1, "this_quarter": 1, "closed": 1, "unclosed": 0,
                                                "released": 1, "passed": 0, "failed": 1})
        self.assertEqual(c["remaining"], {"validation_this_quarter": 17, "validation_lifetime": 57,
                                          "sealed_lifetime": 2})
        self.assertEqual(c["banned_clusters"], 2)
        self.assertEqual(c["trials"]["total_evals"], 4)
        with self.assertRaises(ValueError):
            led.counts("kr")


class TestModuleWrappers(LedgerTestBase):
    def test_wrappers_use_labcfg_defaults(self):
        try:
            from lab import labcfg
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"lab.labcfg not importable: {exc!r}")
        self.assertEqual(Path(labcfg.ledger_path()).parent, self.tmp / "lab_data")
        L.record_trials("us", "t", "f", "s", 2)
        c = L.counts("us")
        self.assertEqual(c["trials"]["total_evals"], 2)
        self.assertEqual(c["data_grade"], "survivors_only")
        self.assertFalse(c["windows_frozen"])
        with self.assertRaises(L.WindowsNotFrozen):
            L.authorize_read("us", "validation", "s", "p")
        self.assertTrue((self.tmp / "lab_data" / "lab_ledger.sqlite").exists())
        for fn in (L.freeze_windows, L.record_trials, L.authorize_read, L.window_slice, L.record_result,
                   L.sweep_unclosed, L.counts, L.selection_panel, L.register_spec, L.get_spec, L.reads_for_spec):
            params = set(inspect.signature(fn).parameters)
            self.assertFalse(params & {"ledger_path", "windows_path", "data_grade", "now_fn", "slicer"}, fn)


if __name__ == "__main__":
    unittest.main()


# ------------------------------------------------------------------------- market without validation (2026-11-28)
NOVAL = {"selection": ["2022-01-01", "2025-06-30"], "validation": None, "sealed": ["2026-12-16", "2027-12-15"],
         "budgets": {"validation_per_quarter": 0, "validation_lifetime": 0, "sealed_lifetime": 1}}


class TestNoValidationMarket(LedgerTestBase):
    def setUp(self) -> None:
        super().setUp()
        doc = copy.deepcopy(DEFAULT_DOC)
        doc["markets"]["cx"] = copy.deepcopy(NOVAL)
        write_doc(self.windows, doc, indent=2)

    def test_parse_and_us_hash_unchanged(self):
        wd = L.load_windows(self.windows)
        base = L.parse_windows(copy.deepcopy(DEFAULT_DOC))
        self.assertEqual(wd.market_sha256["us"], base.market_sha256["us"])
        self.assertIsNone(wd.market("cx")["validation"])
        with self.assertRaises(L.NoValidationWindow):
            L.window_bounds(wd, "cx", "validation")

    def test_nonzero_validation_budget_rejected(self):
        doc = copy.deepcopy(DEFAULT_DOC)
        doc["markets"]["cx"] = copy.deepcopy(NOVAL)
        doc["markets"]["cx"]["budgets"]["validation_lifetime"] = 1
        with self.assertRaises(L.WindowsFileError):
            L.parse_windows(doc)

    def test_order_still_checked(self):
        doc = copy.deepcopy(DEFAULT_DOC)
        doc["markets"]["cx"] = copy.deepcopy(NOVAL)
        doc["markets"]["cx"]["sealed"] = ["2025-01-01", "2027-12-15"]
        with self.assertRaises(L.WindowsFileError):
            L.parse_windows(doc)

    def test_validation_read_refused_and_not_charged(self):
        led = self.frozen(markets=("us", "cx"))
        with self.assertRaises(L.NoValidationWindow):
            led.authorize_read("cx", "validation", "spec", "test")
        self.assertEqual(self.rows("SELECT COUNT(*) FROM reads")[0][0], 0)
        led.record_trials("cx", "B", "G3", "h" * 64, 10)
        sl = led.window_slice(make_panel("2021-01-01", "2027-12-31"), "cx", "selection")
        self.assertEqual(sl.eval_end, np.datetime64("2025-06-30"))
        tok = led.authorize_read("cx", "sealed", "spec", "forward", clusters=("c1",))
        self.assertEqual(tok.window, "sealed")
        with self.assertRaises(L.BudgetExceeded):
            led.authorize_read("cx", "sealed", "spec2", "forward", clusters=("c2",))


# ------------------------------------------------------------------------------------- monitoring (no budget)
class TestMonitor(LedgerTestBase):
    SPEC = "a" * 64

    def test_refused_without_grant(self):
        led = self.frozen()
        with self.assertRaises(L.LedgerError):
            led.monitor_slice(self.panel, "us", self.SPEC, "watch")

    def test_watch_recorded_budget_untouched_and_gap(self):
        led = self.frozen()
        led.grant_monitor("us", self.SPEC, "owner decision 2026-11-28: weekly watch")
        before = led.counts("us")["remaining"]
        ws = led.monitor_slice(self.panel, "us", self.SPEC, "watch 1")
        self.assertEqual(ws.eval_start, np.datetime64("2021-01-01"))
        self.assertLessEqual(ws.panel.dates.max(), np.datetime64("2026-11-27"))
        self.assertIsNone(ws.read_id)
        self.assertEqual(led.counts("us")["remaining"], before)            # no read charged
        self.assertEqual(len(led.monitor_watches("us", self.SPEC)), 1)
        self.clock.advance(days=3)
        with self.assertRaises(L.LedgerError):                               # weekly at most
            led.monitor_slice(self.panel, "us", self.SPEC, "watch 2")
        self.clock.advance(days=4)
        led.monitor_slice(self.panel, "us", self.SPEC, "watch 2")
        self.assertEqual(len(led.monitor_watches("us", self.SPEC)), 2)
        tok = led.authorize_read("us", "sealed", self.SPEC, "judgment", clusters=("c1",))   # judgment unaffected
        self.assertEqual(tok.window, "sealed")

    def test_panel_before_sealed_refused_and_grant_idempotent(self):
        led = self.frozen()
        led.grant_monitor("us", self.SPEC, "x")
        led.grant_monitor("us", self.SPEC, "x")
        with self.assertRaises(L.SpecConflict):
            led.grant_monitor("us", self.SPEC, "different text")
        with self.assertRaises(L.LedgerError):
            led.monitor_slice(make_panel(end="2020-06-30"), "us", self.SPEC, "watch")
        self.assertEqual(led.monitor_watches("us", self.SPEC), [])

    def test_watch_never_returns_rows_after_sealed_end(self):
        led = self.frozen()
        led.grant_monitor("us", self.SPEC, "x")
        ws = led.monitor_slice(make_panel(end="2027-06-30"), "us", self.SPEC, "watch")
        self.assertEqual(ws.panel.dates.max(), np.datetime64("2026-11-27"))
