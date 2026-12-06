"""Tests for lab.labcfg and lab.store (no network; temp data dir via LAB_DATA_DIR)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lab import labcfg, store
from lab.store import StoreError


def make_bars(n: int = 6, start: str = "2020-01-02", base: float = 10.0) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n)
    c = base + np.arange(n) * 0.1
    return pd.DataFrame({
        "date": dates, "open": c - 0.05, "high": c + 0.3, "low": c - 0.3, "close": c,
        "volume": np.full(n, 1000.0), "source": "test", "fetched_at": pd.Timestamp("2020-06-01", tz="UTC"),
    })


def make_identity(sids=("US:1:COM", "US:2:COM")) -> pd.DataFrame:
    rows = []
    for i, sid in enumerate(sids):
        rows.append({"sid": sid, "name": f"Co {i}", "first_date": pd.Timestamp("2010-01-04"),
                     "last_date": pd.Timestamp("2020-12-31"), "delisted": sid == "US:2:COM",
                     "delist_date": pd.Timestamp("2021-01-04") if sid == "US:2:COM" else pd.NaT,
                     "delist_reason": "acquired" if sid == "US:2:COM" else "", "source": "test"})
    return pd.DataFrame(rows)


def make_tickers() -> pd.DataFrame:
    return pd.DataFrame({
        "sid": ["US:1:COM", "US:1:COM"], "ticker": ["OLD", "NEW"], "exchange": ["NYSE", "NYSE"],
        "from_date": pd.to_datetime(["2010-01-04", "2015-01-02"]),
        "to_date": pd.to_datetime(["2014-12-31", None]),
    })


def make_events() -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(["2020-01-06", "2020-01-06", "2020-02-03"]),
                         "kind": ["dividend", "split", "dividend"], "value": [0.25, 4.0, 0.3]})


def make_shares() -> pd.DataFrame:
    return pd.DataFrame({"asof": pd.to_datetime(["2020-02-20", "2020-05-05"]),
                         "period_end": pd.to_datetime(["2019-12-31", "2020-03-31"]),
                         "shares": [1.0e6, 1.1e6], "source": "sec"})


class StoreTestCase(unittest.TestCase):
    """Base: every test gets a fresh LAB_DATA_DIR."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "lab_data"
        patcher = mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def all_files(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())


class TestLabcfg(StoreTestCase):
    def test_data_dir_env_override_at_call_time(self) -> None:
        self.assertEqual(labcfg.data_dir(), Path(os.path.abspath(self.root)))
        other = Path(self._tmp.name) / "other"
        with mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(other)}):
            self.assertEqual(labcfg.data_dir(), Path(os.path.abspath(other)))
            self.assertEqual(labcfg.DATA_DIR, Path(os.path.abspath(other)))
        self.assertEqual(labcfg.data_dir(), Path(os.path.abspath(self.root)))

    def test_default_data_dir(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "LAB_DATA_DIR"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(labcfg.data_dir(), labcfg.REPO_ROOT / "lab_data")
        with mock.patch.dict(os.environ, {"LAB_DATA_DIR": "  "}):
            self.assertEqual(labcfg.data_dir(), labcfg.REPO_ROOT / "lab_data")

    def test_paths_and_constants(self) -> None:
        self.assertEqual(labcfg.ledger_path(), labcfg.data_dir() / "lab_ledger.sqlite")
        self.assertEqual(labcfg.WINDOWS_PATH, labcfg.REPO_ROOT / "lab" / "windows.json")
        self.assertEqual(labcfg.DELIST_RET_PERF, -0.30)
        self.assertEqual(labcfg.DATA_GRADE_FILE, labcfg.data_dir() / "DATA_GRADE")
        with self.assertRaises(AttributeError):
            labcfg.NOPE  # noqa: B018

    def test_data_grade_default_roundtrip_and_validation(self) -> None:
        self.assertEqual(labcfg.read_data_grade(), "survivors_only")
        labcfg.write_data_grade("pit")
        self.assertEqual(labcfg.read_data_grade(), "pit")
        labcfg.write_data_grade("survivors_only")
        self.assertEqual(labcfg.read_data_grade(), "survivors_only")
        with self.assertRaises(labcfg.ConfigError):
            labcfg.write_data_grade("whatever")
        self.assertEqual(labcfg.read_data_grade(), "survivors_only")
        labcfg.data_grade_file().write_text("garbage", encoding="utf-8")
        with self.assertRaises(labcfg.ConfigError):
            labcfg.read_data_grade()


class TestRoundTrip(StoreTestCase):
    def test_identity(self) -> None:
        src = make_identity(("US:2:COM", "US:1:COM"))
        store.write_identity(src)
        out = store.read_identity()
        self.assertEqual(list(out.columns), list(store.IDENTITY_COLUMNS))
        self.assertEqual(out["sid"].tolist(), ["US:1:COM", "US:2:COM"])  # canonical order
        self.assertEqual(out["first_date"].dtype, np.dtype("datetime64[ns]"))
        self.assertEqual(out["delist_date"].dtype, np.dtype("datetime64[ns]"))
        self.assertTrue(pd.isna(out.loc[0, "delist_date"]))
        self.assertEqual(out.loc[1, "delist_date"], pd.Timestamp("2021-01-04"))
        self.assertEqual(out["delisted"].tolist(), [False, True])
        self.assertEqual(out["delisted"].dtype, np.dtype(bool))
        self.assertEqual(out.loc[1, "delist_reason"], "acquired")

    def test_on_disk_dates_are_date32(self) -> None:
        store.write_identity(make_identity())
        store.write_bars("US:1:COM", make_bars())
        store.write_shares("US:1:COM", make_shares())
        self.assertEqual(pq.read_schema(store.identity_path()).field("first_date").type, pa.date32())
        sch = pq.read_schema(store.bars_path("US:1:COM"))
        self.assertEqual(sch.field("date").type, pa.date32())
        self.assertEqual(sch.field("fetched_at").type, pa.timestamp("us", tz="UTC"))
        self.assertEqual(pq.read_schema(store.shares_path("US:1:COM")).field("asof").type, pa.date32())

    def test_tickers(self) -> None:
        store.write_tickers(make_tickers())
        out = store.read_tickers()
        self.assertEqual(out["ticker"].tolist(), ["OLD", "NEW"])
        self.assertTrue(pd.isna(out.loc[1, "to_date"]))
        self.assertEqual(out["to_date"].dtype, np.dtype("datetime64[ns]"))
        self.assertEqual(out.loc[0, "to_date"], pd.Timestamp("2014-12-31"))

    def test_bars(self) -> None:
        src = make_bars()
        store.write_bars("US:1:COM", src)
        out = store.read_bars("US:1:COM")
        self.assertEqual(list(out.columns), list(store.BARS_COLUMNS))
        self.assertEqual(out["date"].dtype, np.dtype("datetime64[ns]"))
        self.assertTrue((out["date"] == out["date"].dt.normalize()).all())
        pd.testing.assert_series_equal(out["date"], src["date"].astype("datetime64[ns]"), check_freq=False)
        np.testing.assert_allclose(out[["open", "high", "low", "close", "volume"]].to_numpy(),
                                   src[["open", "high", "low", "close", "volume"]].to_numpy())
        self.assertEqual(str(out["fetched_at"].dtype), "datetime64[ns, UTC]")
        self.assertEqual(out["source"].tolist(), ["test"] * 6)

    def test_bars_accepts_python_dates_ints_and_naive_fetched_at(self) -> None:
        df = make_bars(3)
        df["date"] = [d.date() for d in df["date"]]
        df["volume"] = [10, 20, 30]
        df["fetched_at"] = pd.Timestamp("2020-06-01 12:00:00")  # naive -> UTC
        store.write_bars("A", df)
        out = store.read_bars("A")
        self.assertEqual(out["volume"].tolist(), [10.0, 20.0, 30.0])
        self.assertEqual(out["fetched_at"].iloc[0], pd.Timestamp("2020-06-01 12:00:00", tz="UTC"))

    def test_events(self) -> None:
        store.write_events("US:1:COM", make_events())
        out = store.read_events("US:1:COM")
        self.assertEqual(out["kind"].tolist(), ["dividend", "split", "dividend"])
        self.assertEqual(out["value"].tolist(), [0.25, 4.0, 0.3])
        self.assertEqual(out["date"].dtype, np.dtype("datetime64[ns]"))

    def test_shares(self) -> None:
        store.write_shares("US:1:COM", make_shares())
        out = store.read_shares("US:1:COM")
        self.assertEqual(out["shares"].tolist(), [1.0e6, 1.1e6])
        self.assertEqual(out["asof"].dtype, np.dtype("datetime64[ns]"))
        self.assertEqual(out["period_end"].iloc[1], pd.Timestamp("2020-03-31"))

    def test_missing_events_and_shares_are_typed_empty_frames(self) -> None:
        ev = store.read_events("NOPE")
        self.assertEqual(len(ev), 0)
        self.assertEqual(list(ev.columns), list(store.EVENTS_COLUMNS))
        self.assertEqual(ev["date"].dtype, np.dtype("datetime64[ns]"))
        self.assertEqual(ev["value"].dtype, np.dtype("float64"))
        sh = store.read_shares("NOPE")
        self.assertEqual(len(sh), 0)
        self.assertEqual(list(sh.columns), list(store.SHARES_COLUMNS))

    def test_empty_events_and_shares_can_be_written(self) -> None:
        store.write_events("A", pd.DataFrame({"date": [], "kind": [], "value": []}))
        store.write_shares("A", pd.DataFrame({"asof": [], "period_end": [], "shares": [], "source": []}))
        self.assertEqual(len(store.read_events("A")), 0)
        self.assertEqual(len(store.read_shares("A")), 0)
        self.assertEqual(store.list_sids("events"), ["A"])

    def test_missing_required_files_raise(self) -> None:
        for fn in (store.read_identity, store.read_tickers, lambda: store.read_bars("NOPE"),
                   store.read_manifest, store.verify_manifest, store.write_manifest, store.compute_snapshot_id,
                   store.list_sids):
            with self.subTest(fn=getattr(fn, "__name__", "bars")):
                with self.assertRaises(StoreError):
                    fn()

    def test_corrupt_file_raises_store_error(self) -> None:
        store.bars_path("A").parent.mkdir(parents=True)
        store.bars_path("A").write_bytes(b"not parquet")
        with self.assertRaises(StoreError):
            store.read_bars("A")

    def test_wrong_schema_on_disk_raises(self) -> None:
        store.bars_path("A").parent.mkdir(parents=True)
        pq.write_table(pa.table({"date": [1], "close": [2.0]}), store.bars_path("A"))
        with self.assertRaises(StoreError):
            store.read_bars("A")

    def test_sid_with_special_characters(self) -> None:
        sids = ["US:0000320193:COM", "BRK.B", "A/B", "with space"]
        for s in sids:
            store.write_bars(s, make_bars(3))
        self.assertEqual(store.list_sids(), sorted(sids))
        for s in sids:
            self.assertEqual(len(store.read_bars(s)), 3)
        self.assertNotIn(":", store.bars_path("US:1:COM").name)

    def test_invalid_sid(self) -> None:
        for bad in ("", " ", " x", None, 5):
            with self.subTest(bad=bad), self.assertRaises(StoreError):
                store.write_bars(bad, make_bars(2))  # type: ignore[arg-type]

    def test_list_sids_kinds(self) -> None:
        store.write_bars("B", make_bars(2))
        store.write_bars("A", make_bars(2))
        store.write_events("A", make_events())
        self.assertEqual(store.list_sids("bars"), ["A", "B"])
        self.assertEqual(store.list_sids("events"), ["A"])
        self.assertEqual(store.list_sids("shares"), [])
        with self.assertRaises(StoreError):
            store.list_sids("tickers")


class TestValidation(StoreTestCase):
    """Each bad input must raise StoreError and write nothing."""

    def assert_rejected(self, writer, *args) -> None:
        with self.assertRaises(StoreError):
            writer(*args)
        self.assertEqual(self.all_files(), [])

    def test_bars_rules(self) -> None:
        def mod(f):
            df = make_bars()
            f(df)
            return df

        cases = {
            "empty": pd.DataFrame({c: [] for c in store.BARS_COLUMNS}),
            "unsorted": make_bars().iloc[::-1].reset_index(drop=True),
            "duplicate date": mod(lambda d: d.__setitem__("date", d["date"].where(d.index != 3, d["date"].iloc[2]))),
            "low above open": mod(lambda d: d.loc.__setitem__((2, "low"), d.loc[2, "open"] + 0.01)),
            "low above close": mod(lambda d: d.loc.__setitem__((2, "low"), d.loc[2, "close"] + 0.01)),
            "high below open": mod(lambda d: d.loc.__setitem__((2, "high"), d.loc[2, "open"] - 0.01)),
            "high below close": mod(lambda d: d.loc.__setitem__((2, "high"), d.loc[2, "close"] - 0.01)),
            "close below low (other adjustment basis)": mod(lambda d: d.loc.__setitem__((1, "close"), 5.0)),
            "zero OHL halt row": mod(lambda d: d.loc.__setitem__((1, ["open", "high", "low"]), 0.0)),
            "zero price": mod(lambda d: d.loc.__setitem__((0, "close"), 0.0)),
            "negative price": mod(lambda d: d.loc.__setitem__((0, "open"), -1.0)),
            "nan price": mod(lambda d: d.loc.__setitem__((0, "high"), np.nan)),
            "inf price": mod(lambda d: d.loc.__setitem__((0, "high"), np.inf)),
            "negative volume": mod(lambda d: d.loc.__setitem__((0, "volume"), -1.0)),
            "nan volume": mod(lambda d: d.loc.__setitem__((0, "volume"), np.nan)),
            "missing column": make_bars().drop(columns=["volume"]),
            "extra column": make_bars().assign(adj_close=1.0),
            "string price": mod(lambda d: d.__setitem__("close", d["close"].astype(str))),
            "bool volume": mod(lambda d: d.__setitem__("volume", True)),
            "time-of-day in date": mod(lambda d: d.__setitem__("date", d["date"] + pd.Timedelta(hours=9))),
            "tz-aware date": mod(lambda d: d.__setitem__("date", d["date"].dt.tz_localize("UTC"))),
            "null date": mod(lambda d: d.__setitem__("date", d["date"].where(d.index != 0, pd.NaT))),
            "null source": mod(lambda d: d.__setitem__("source", d["source"].where(d.index != 0, None))),
            "not a frame": [1, 2, 3],
        }
        for name, df in cases.items():
            with self.subTest(case=name):
                self.assert_rejected(store.write_bars, "A", df)

    def test_rejected_write_leaves_old_file_intact(self) -> None:
        store.write_bars("A", make_bars())
        before = store.bars_path("A").read_bytes()
        bad = make_bars()
        bad.loc[2, "low"] = 99.0
        with self.assertRaises(StoreError):
            store.write_bars("A", bad)
        self.assertEqual(store.bars_path("A").read_bytes(), before)
        self.assertEqual(self.all_files(), ["bars/A.parquet"])

    def test_identity_rules(self) -> None:
        def mod(f):
            df = make_identity()
            f(df)
            return df

        cases = {
            "empty": make_identity().iloc[0:0],
            "duplicate sid": pd.concat([make_identity(), make_identity().iloc[:1]], ignore_index=True),
            "null sid": mod(lambda d: d.__setitem__("sid", [None, "US:2:COM"])),
            "blank sid": mod(lambda d: d.__setitem__("sid", ["", "US:2:COM"])),
            "bad delist_reason": mod(lambda d: d.loc.__setitem__((1, "delist_reason"), "merged")),
            "last before first": mod(lambda d: d.loc.__setitem__((0, "last_date"), pd.Timestamp("2009-01-01"))),
            "non-bool delisted": mod(lambda d: d.__setitem__("delisted", ["no", "yes"])),
            "null delisted": mod(lambda d: d.__setitem__("delisted", pd.array([True, None], dtype="boolean"))),
            "null first_date": mod(lambda d: d.__setitem__("first_date", pd.NaT)),
            "missing column": make_identity().drop(columns=["source"]),
            "extra column": make_identity().assign(x=1),
        }
        for name, df in cases.items():
            with self.subTest(case=name):
                self.assert_rejected(store.write_identity, df)

    def test_tickers_rules(self) -> None:
        dup = pd.concat([make_tickers(), make_tickers().iloc[:1]], ignore_index=True)
        rev = make_tickers()
        rev.loc[0, "to_date"] = pd.Timestamp("2009-01-01")
        empty_ticker = make_tickers()
        empty_ticker.loc[0, "ticker"] = " "
        null_from = make_tickers()
        null_from["from_date"] = pd.NaT
        for name, df in {"duplicate": dup, "to before from": rev, "blank ticker": empty_ticker,
                         "null from_date": null_from, "empty": make_tickers().iloc[0:0]}.items():
            with self.subTest(case=name):
                self.assert_rejected(store.write_tickers, df)

    def test_events_rules(self) -> None:
        def mod(f):
            df = make_events()
            f(df)
            return df

        cases = {
            "bad kind": mod(lambda d: d.__setitem__("kind", ["dividend", "merger", "dividend"])),
            "zero split": mod(lambda d: d.loc.__setitem__((1, "value"), 0.0)),
            "negative dividend": mod(lambda d: d.loc.__setitem__((0, "value"), -0.1)),
            "nan value": mod(lambda d: d.loc.__setitem__((0, "value"), np.nan)),
            "duplicate (date, kind)": pd.concat([make_events(), make_events().iloc[:1]], ignore_index=True),
            "unsorted": make_events().iloc[::-1].reset_index(drop=True),
            "missing column": make_events().drop(columns=["kind"]),
        }
        for name, df in cases.items():
            with self.subTest(case=name):
                self.assert_rejected(store.write_events, "A", df)

    def test_shares_rules(self) -> None:
        def mod(f):
            df = make_shares()
            f(df)
            return df

        cases = {
            "zero shares": mod(lambda d: d.loc.__setitem__((0, "shares"), 0.0)),
            "negative shares": mod(lambda d: d.loc.__setitem__((0, "shares"), -5.0)),
            "unsorted": make_shares().iloc[::-1].reset_index(drop=True),
            "duplicate": pd.concat([make_shares(), make_shares().iloc[:1]], ignore_index=True),
            "null asof": mod(lambda d: d.__setitem__("asof", pd.NaT)),
            "missing column": make_shares().drop(columns=["source"]),
        }
        for name, df in cases.items():
            with self.subTest(case=name):
                self.assert_rejected(store.write_shares, "A", df)

    def test_shares_asof_before_period_end_is_accepted_by_writer(self) -> None:
        df = make_shares()
        df.loc[0, "asof"] = pd.Timestamp("2019-01-01")  # QA flags it, the writer does not
        store.write_shares("A", df)
        self.assertEqual(len(store.read_shares("A")), 2)


class TestAtomicWrite(StoreTestCase):
    def test_failure_during_write_keeps_old_file_and_leaves_no_temp(self) -> None:
        store.write_bars("A", make_bars(4))
        path = store.bars_path("A")
        before = path.read_bytes()

        real = pq.write_table

        def boom(table, where, *a, **kw):
            real(table, where, *a, **kw)  # temp file fully written ...
            raise RuntimeError("disk exploded")  # ... but the write 'fails' before the replace

        with mock.patch.object(store.pq, "write_table", boom):
            with self.assertRaises(RuntimeError):
                store.write_bars("A", make_bars(6))
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(len(store.read_bars("A")), 4)
        self.assertEqual(self.all_files(), ["bars/A.parquet"])

    def test_failure_in_replace_keeps_old_file_and_leaves_no_temp(self) -> None:
        store.write_bars("A", make_bars(4))
        before = store.bars_path("A").read_bytes()
        with mock.patch.object(store.os, "replace", side_effect=PermissionError("locked")):
            with self.assertRaises(StoreError):
                store.write_bars("A", make_bars(6))
        self.assertEqual(store.bars_path("A").read_bytes(), before)
        self.assertEqual(self.all_files(), ["bars/A.parquet"])

    def test_first_write_failure_leaves_nothing(self) -> None:
        with mock.patch.object(store.pq, "write_table", side_effect=RuntimeError("x")):
            with self.assertRaises(RuntimeError):
                store.write_identity(make_identity())
        self.assertEqual(self.all_files(), [])

    def test_overwrite_replaces(self) -> None:
        store.write_bars("A", make_bars(4))
        store.write_bars("A", make_bars(6))
        self.assertEqual(len(store.read_bars("A")), 6)
        self.assertEqual(self.all_files(), ["bars/A.parquet"])

    def test_identical_input_gives_identical_bytes(self) -> None:
        store.write_bars("A", make_bars(5))
        first = store.bars_path("A").read_bytes()
        store.write_bars("A", make_bars(5))
        self.assertEqual(store.bars_path("A").read_bytes(), first)


class TestManifest(StoreTestCase):
    def populate(self) -> None:
        store.write_identity(make_identity())
        store.write_tickers(make_tickers())
        store.write_bars("US:1:COM", make_bars(5))
        store.write_bars("US:2:COM", make_bars(7, base=20.0))
        store.write_events("US:1:COM", make_events())
        store.write_shares("US:1:COM", make_shares())

    def test_write_and_read_manifest(self) -> None:
        self.populate()
        sid = store.write_manifest()
        self.assertRegex(sid, r"^[0-9a-f]{64}$")
        doc = store.read_manifest()
        self.assertEqual(doc["snapshot_id"], sid)
        self.assertEqual(doc["data_grade"], "survivors_only")
        self.assertEqual(sorted(doc["files"]), [
            "bars/US%3A1%3ACOM.parquet", "bars/US%3A2%3ACOM.parquet", "events/US%3A1%3ACOM.parquet",
            "identity.parquet", "shares/US%3A1%3ACOM.parquet", "tickers.parquet"])
        e = doc["files"]["bars/US%3A2%3ACOM.parquet"]
        self.assertEqual(e["rows"], 7)
        self.assertEqual(e["size"], store.bars_path("US:2:COM").stat().st_size)
        self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(store.verify_manifest(), [])

    def test_data_grade_recorded(self) -> None:
        self.populate()
        labcfg.write_data_grade("pit")
        store.write_manifest()
        self.assertEqual(store.read_manifest()["data_grade"], "pit")

    def test_snapshot_id_stable_across_recomputation(self) -> None:
        self.populate()
        a = store.write_manifest()
        b = store.write_manifest()
        self.assertEqual(a, b)
        self.assertEqual(store.compute_snapshot_id(), a)
        # rewriting the same content (same bytes) keeps the id
        store.write_bars("US:1:COM", make_bars(5))
        self.assertEqual(store.compute_snapshot_id(), a)

    def test_snapshot_id_matches_documented_formula(self) -> None:
        self.populate()
        doc = store.read_manifest() if store.manifest_path().exists() else None
        self.assertIsNone(doc)
        sid = store.write_manifest()
        files = store.read_manifest()["files"]
        self.assertEqual(sid, store.snapshot_id_from_hashes({k: v["sha256"] for k, v in files.items()}))

    def test_changed_file_detected_and_id_changes(self) -> None:
        self.populate()
        sid = store.write_manifest()
        store.write_bars("US:2:COM", make_bars(7, base=21.0))
        self.assertEqual(store.verify_manifest(), ["bars/US%3A2%3ACOM.parquet"])
        self.assertEqual(store.verify_manifest_detail()["changed"], ["bars/US%3A2%3ACOM.parquet"])
        self.assertNotEqual(store.compute_snapshot_id(), sid)
        self.assertNotEqual(store.write_manifest(), sid)
        self.assertEqual(store.verify_manifest(), [])

    def test_added_file_detected(self) -> None:
        self.populate()
        sid = store.write_manifest()
        store.write_bars("US:3:COM", make_bars(3))
        self.assertEqual(store.verify_manifest(), ["bars/US%3A3%3ACOM.parquet"])
        self.assertEqual(store.verify_manifest_detail()["added"], ["bars/US%3A3%3ACOM.parquet"])
        self.assertNotEqual(store.compute_snapshot_id(), sid)

    def test_removed_file_detected(self) -> None:
        self.populate()
        sid = store.write_manifest()
        store.events_path("US:1:COM").unlink()
        self.assertEqual(store.verify_manifest(), ["events/US%3A1%3ACOM.parquet"])
        self.assertEqual(store.verify_manifest_detail()["removed"], ["events/US%3A1%3ACOM.parquet"])
        self.assertNotEqual(store.compute_snapshot_id(), sid)

    def test_corrupted_bytes_detected(self) -> None:
        self.populate()
        store.write_manifest()
        p = store.identity_path()
        p.write_bytes(p.read_bytes() + b"x")
        self.assertEqual(store.verify_manifest(), ["identity.parquet"])

    def test_temp_files_and_non_parquet_ignored(self) -> None:
        self.populate()
        sid = store.write_manifest()
        (self.root / "bars" / ".A.parquet.1.abc.tmp").write_bytes(b"junk")
        (self.root / "DATA_GRADE").write_text("pit\n", encoding="utf-8")
        (self.root / "lab_ledger.sqlite").write_bytes(b"sqlite")
        self.assertEqual(store.verify_manifest(), [])
        self.assertEqual(store.compute_snapshot_id(), sid)

    def test_malformed_manifest_raises(self) -> None:
        self.populate()
        store.manifest_path().write_text("{not json", encoding="utf-8")
        with self.assertRaises(StoreError):
            store.read_manifest()
        store.manifest_path().write_text('{"x": 1}', encoding="utf-8")
        with self.assertRaises(StoreError):
            store.read_manifest()

    def test_manifest_write_is_atomic(self) -> None:
        self.populate()
        store.write_manifest()
        before = store.manifest_path().read_bytes()
        with mock.patch.object(store.os, "replace", side_effect=PermissionError("locked")):
            with self.assertRaises(PermissionError):
                store.write_manifest()
        self.assertEqual(store.manifest_path().read_bytes(), before)
        self.assertFalse([f for f in self.all_files() if f.endswith(".tmp")])


if __name__ == "__main__":
    unittest.main()
