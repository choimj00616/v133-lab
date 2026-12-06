"""Tests for lab.collectors.fundamentals and the fundamentals/sic store kinds (no network; temp LAB_DATA_DIR)."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from lab import store
from lab.collectors import fundamentals as F
from lab.store import StoreError


def ent(end, val, accn, filed, form="10-Q", fp="Q2", start=None, unit="USD"):
    e = {"end": end, "val": val, "accn": accn, "fy": 2020, "fp": fp, "form": form, "filed": filed}
    if start is not None:
        e["start"] = start
    return e


def doc(tags: dict[str, list[dict]], unit_of: dict[str, str] | None = None) -> dict:
    gaap = {}
    for tag, entries in tags.items():
        by_unit: dict[str, list] = {}
        for e in entries:
            u = e.pop("_unit", (unit_of or {}).get(tag, "USD"))
            by_unit.setdefault(u, []).append(e)
        gaap[tag] = {"label": tag, "units": by_unit}
    return {"cik": 1, "entityName": "Test Co", "facts": {"us-gaap": gaap}}


# A calendar-year company. 10-K FY2019 filed 2020-02-20, 10-Q Q2 2020 filed 2020-08-05.
K19, Q220 = "0000000001-20-000001", "0000000001-20-000002"


def base_doc() -> dict:
    return doc({
        "Assets": [ent("2019-12-31", 1000, K19, "2020-02-20", "10-K", "FY"),
                   ent("2018-12-31", 900, K19, "2020-02-20", "10-K", "FY"),
                   ent("2020-06-30", 1100, Q220, "2020-08-05"),
                   ent("2019-12-31", 1000, Q220, "2020-08-05")],
        "Revenues": [ent("2019-12-31", 400, K19, "2020-02-20", "10-K", "FY", start="2019-01-01"),
                     ent("2018-12-31", 350, K19, "2020-02-20", "10-K", "FY", start="2018-01-01"),
                     ent("2019-12-31", 110, K19, "2020-02-20", "10-K", "FY", start="2019-10-01"),
                     ent("2020-06-30", 120, Q220, "2020-08-05", start="2020-04-01"),
                     ent("2020-06-30", 230, Q220, "2020-08-05", start="2020-01-01"),
                     ent("2019-06-30", 100, Q220, "2020-08-05", start="2019-04-01"),
                     ent("2019-06-30", 190, Q220, "2020-08-05", start="2019-01-01")],
        "NetIncomeLoss": [ent("2019-12-31", -50, K19, "2020-02-20", "10-K", "FY", start="2019-01-01"),
                          ent("2020-06-30", 7, Q220, "2020-08-05", start="2020-04-01")],
        "NetCashProvidedByUsedInOperatingActivities": [
            ent("2020-06-30", 33, Q220, "2020-08-05", start="2020-01-01")],
    })


def rows_df(d: dict) -> pd.DataFrame:
    df, _ = F.build_frame(d)
    return df


def pick(df, **kw) -> pd.DataFrame:
    m = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        m &= (df[k] == (pd.Timestamp(v) if k in ("asof", "period_end", "period_start") else v)).to_numpy()
    return df[m]


class TempDataDir(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self._env = mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(self.dir / "lab_data")})
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()
        self._tmp.cleanup()


class TestFiscalLabels(unittest.TestCase):
    def test_quarter_and_ytd_same_end_in_one_10q(self) -> None:
        df = rows_df(base_doc())
        q = pick(df, concept="revenue", accn=Q220)
        got = {(str(r.period_end.date()), r.fiscal_period): r.value for r in q.itertuples()}
        self.assertEqual(got, {("2020-06-30", "Q2"): 120.0, ("2020-06-30", "6M"): 230.0,
                               ("2019-06-30", "Q2"): 100.0, ("2019-06-30", "6M"): 190.0})
        a = pick(df, concept="total_assets", accn=Q220)
        self.assertEqual(dict(zip(a["period_end"].dt.strftime("%Y-%m-%d"), a["fiscal_period"])),
                         {"2020-06-30": "Q2", "2019-12-31": "FY"})
        self.assertTrue(a["period_start"].isna().all())
        cf = pick(df, concept="operating_cash_flow")
        self.assertEqual(cf["fiscal_period"].tolist(), ["6M"])

    def test_quarter_value_inside_10k(self) -> None:
        df = rows_df(base_doc())
        k = pick(df, concept="revenue", accn=K19)
        got = {(str(r.period_end.date()), r.fiscal_period): r.value for r in k.itertuples()}
        self.assertEqual(got, {("2019-12-31", "FY"): 400.0, ("2018-12-31", "FY"): 350.0,
                               ("2019-12-31", "Q4"): 110.0})
        self.assertTrue((k["form"] == "10-K").all())
        self.assertTrue((k["asof"] == pd.Timestamp("2020-02-20")).all())

    def test_non_calendar_52_53_week_year(self) -> None:
        # fiscal year ends on the last Saturday of September (Apple-like); Q1 ends 2018-12-29
        a = "0000000002-19-000001"
        d = doc({"Revenues": [ent("2018-12-29", 84, a, "2019-01-30", fp="Q1", start="2018-09-30"),
                              ent("2017-12-30", 88, a, "2019-01-30", fp="Q1", start="2017-10-01")],
                 "Assets": [ent("2018-12-29", 373, a, "2019-01-30", fp="Q1"),
                            ent("2018-09-29", 365, a, "2019-01-30", fp="Q1")]})
        df = rows_df(d)
        self.assertEqual(pick(df, concept="revenue")["fiscal_period"].tolist(), ["Q1", "Q1"])
        self.assertEqual(dict(zip(pick(df, concept="total_assets")["period_end"].dt.strftime("%m-%d"),
                                  pick(df, concept="total_assets")["fiscal_period"])),
                         {"12-29": "Q1", "09-29": "FY"})

    def test_filing_fp_is_not_copied(self) -> None:
        # the 10-K says fp=FY for every entry; a mis-tagged fp=Q3 10-Q is labelled from its own durations
        a = "0000000003-20-000001"
        d = doc({"Revenues": [ent("2020-06-30", 5, a, "2020-08-01", fp="Q3", start="2020-04-01"),
                              ent("2020-06-30", 9, a, "2020-08-01", fp="Q3", start="2020-01-01")]})
        df, st = F.build_frame(d)
        self.assertEqual(sorted(df["fiscal_period"]), ["6M", "Q2"])
        self.assertEqual(st["filing_fp_disagrees"], 1)

    def test_drops_ttm_and_subsequent_events(self) -> None:
        a = "0000000004-20-000001"
        d = doc({"Revenues": [ent("2020-06-30", 5, a, "2020-08-01", start="2020-04-01"),
                              ent("2020-06-30", 9, a, "2020-08-01", start="2020-01-01"),
                              ent("2020-06-30", 19, a, "2020-08-01", start="2019-07-01")],   # TTM ending Q2
                 "Assets": [ent("2020-06-30", 50, a, "2020-08-01"), ent("2020-06-30", 50, a, "2020-08-01"),
                            ent("2020-06-30", 50, a, "2020-08-01"), ent("2020-06-30", 50, a, "2020-08-01"),
                            ent("2019-12-31", 40, a, "2020-08-01")],
                 "LongTermDebt": [ent("2020-07-20", 3, a, "2020-08-01")]})                   # after period end
        df, st = F.build_frame(d)
        self.assertEqual(sorted(pick(df, concept="revenue")["fiscal_period"]), ["6M", "Q2"])
        self.assertEqual(st["dropped_unlabelled_duration"], 1)
        self.assertEqual(st["dropped_after_doc_end"], 1)
        self.assertTrue(pick(df, concept="debt_long_term_total").empty)


class TestTagsAndPIT(unittest.TestCase):
    def test_tag_alternative_chosen_per_filing(self) -> None:
        f1, f2 = "0000000005-17-000001", "0000000005-19-000001"
        d = doc({
            "SalesRevenueNet": [ent("2016-12-31", 10, f1, "2017-02-01", "10-K", "FY", start="2016-01-01")],
            "Revenues": [ent("2018-12-31", 13, f2, "2019-02-01", "10-K", "FY", start="2018-01-01")],
            "RevenueFromContractWithCustomerExcludingAssessedTax": [
                ent("2018-12-31", 12, f2, "2019-02-01", "10-K", "FY", start="2018-01-01"),
                ent("2017-12-31", 11, f2, "2019-02-01", "10-K", "FY", start="2017-01-01")],
        })
        df = pick(rows_df(d), concept="revenue")
        got = {(str(r.period_end.date()), r.accn): (r.value, r.source) for r in df.itertuples()}
        self.assertEqual(got, {
            ("2016-12-31", f1): (10.0, "us-gaap:SalesRevenueNet"),
            ("2018-12-31", f2): (13.0, "us-gaap:Revenues"),                     # higher priority wins
            ("2017-12-31", f2): (11.0, "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"),
        })

    def test_component_tag_blocked(self) -> None:
        a, b = "0000000006-17-000001", "0000000006-18-000001"
        d = doc({"CostOfGoodsSold": [ent("2016-12-31", 6, a, "2017-02-01", "10-K", "FY", start="2016-01-01"),
                                     ent("2017-12-31", 7, b, "2018-02-01", "10-K", "FY", start="2017-01-01")],
                 "CostOfServices": [ent("2017-12-31", 2, b, "2018-02-01", "10-K", "FY", start="2017-01-01")]})
        df, st = F.build_frame(d)
        c = pick(df, concept="cost_of_revenue")
        self.assertEqual(c["accn"].tolist(), [a])          # goods-only part not used when services exist
        self.assertEqual(st["blocked_alternative"], 1)

    def test_restatement_is_a_new_row(self) -> None:
        k, ka, k2 = "0000000007-20-000001", "0000000007-20-000009", "0000000007-21-000001"
        d = doc({"NetIncomeLoss": [
            ent("2019-12-31", 100, k, "2020-02-20", "10-K", "FY", start="2019-01-01"),
            ent("2019-12-31", 90, ka, "2020-06-15", "10-K/A", "FY", start="2019-01-01"),
            ent("2019-12-31", 90, k2, "2021-02-20", "10-K", "FY", start="2019-01-01"),
            ent("2020-12-31", 120, k2, "2021-02-20", "10-K", "FY", start="2020-01-01")]})
        df = rows_df(d)
        fy19 = pick(df, concept="net_income", period_end="2019-12-31")
        self.assertEqual(fy19["value"].tolist(), [100.0, 90.0, 90.0])
        self.assertEqual(fy19["form"].tolist(), ["10-K", "10-K/A", "10-K"])

        def at(t):
            v = F.known_at(df, t)
            return pick(v, concept="net_income", period_end="2019-12-31")["value"].tolist()
        self.assertEqual(at("2020-02-19"), [])
        self.assertEqual(at("2020-02-20"), [100.0])
        self.assertEqual(at("2020-06-14"), [100.0])
        self.assertEqual(at("2020-06-15"), [90.0])
        self.assertEqual(len(pick(F.known_at(df, "2021-03-01"), concept="net_income")), 2)

    def test_prefix_invariance(self) -> None:
        d = base_doc()
        full = rows_df(json.loads(json.dumps(d)))
        for cut in ("2020-02-19", "2020-02-20", "2020-08-04", "2020-08-05"):
            sub = json.loads(json.dumps(d))
            for node in sub["facts"]["us-gaap"].values():
                for u in node["units"]:
                    node["units"][u] = [e for e in node["units"][u] if e["filed"] <= cut]
            got = rows_df(sub)
            exp = full[full["asof"] <= pd.Timestamp(cut)].reset_index(drop=True)
            pd.testing.assert_frame_equal(got.reset_index(drop=True), exp, check_dtype=False)

    def test_entry_filters(self) -> None:
        a = "0000000008-20-000001"
        d = doc({"Assets": [ent("2020-06-30", 5, a, "2020-08-01"),
                            ent("2020-06-30", 5, "0000000008-20-000002", "2020-08-01", form="8-K"),
                            ent("2020-09-30", 5, "0000000008-20-000003", "2020-08-01"),
                            {"end": "2020-06-30", "val": "x", "accn": a, "form": "10-Q", "filed": "2020-08-01"},
                            ent("2020-06-30", 5, a, "2020-08-01", start="2020-04-01")],
                 "Revenues": [dict(ent("2020-06-30", 5, a, "2020-08-01", start="2020-04-01"), _unit="shares")]})
        df, st = F.build_frame(d)
        self.assertEqual(len(df), 1)
        self.assertEqual(st["form_skipped"], 1)
        self.assertEqual(st["filed_before_end"], 1)
        self.assertEqual(st["malformed"], 1)
        self.assertEqual(st["kind_mismatch"], 1)
        self.assertEqual(st["non_currency_unit"], 1)

    def test_mapping_matches_store_vocabulary(self) -> None:
        self.assertEqual(set(F.CONCEPT_MAP), set(store.FUND_CONCEPTS))
        self.assertEqual(len(F.TAG_TO_CONCEPT), sum(len(v) for v in F.CONCEPT_MAP.values()))


class TestStoreFundamentals(TempDataDir):
    def test_roundtrip_negative_values_and_listing(self) -> None:
        df = rows_df(base_doc())
        self.assertIn(-50.0, df["value"].tolist())
        store.write_fundamentals("US:0000000001:AAA", df)
        back = store.read_fundamentals("US:0000000001:AAA")
        exp = df[list(store.FUND_COLUMNS)].reset_index(drop=True)
        for fr in (back, exp):                     # same unit for dates (pandas 3 keeps s/us resolutions)
            for c in fr.columns:
                if pd.api.types.is_datetime64_any_dtype(fr[c]):
                    fr[c] = fr[c].astype("datetime64[ns]")
        pd.testing.assert_frame_equal(back, exp, check_dtype=False)
        self.assertEqual(store.list_sids("fundamentals"), ["US:0000000001:AAA"])
        self.assertEqual(len(store.read_fundamentals("US:0000000009:ZZZ")), 0)
        self.assertEqual(list(store.read_fundamentals("US:0000000009:ZZZ").columns), list(store.FUND_COLUMNS))

    def test_writer_rejects(self) -> None:
        good = rows_df(base_doc())
        sid = "US:0000000001:AAA"
        bad = good.copy(); bad.loc[0, "concept"] = "ebitda"
        with self.assertRaises(StoreError):
            store.write_fundamentals(sid, bad)
        bad = good.copy(); bad.loc[0, "asof"] = bad.loc[0, "period_end"] - pd.Timedelta(days=1)
        with self.assertRaises(StoreError):
            store.write_fundamentals(sid, bad.sort_values(list(store.FUND_KEY)).reset_index(drop=True))
        bad = good.copy(); i = int(np.flatnonzero(bad["concept"] == "total_assets")[0])
        bad.loc[i, "period_start"] = bad.loc[i, "period_end"]
        with self.assertRaises(StoreError):
            store.write_fundamentals(sid, bad)
        bad = good.copy(); bad.loc[0, "value"] = np.nan
        with self.assertRaises(StoreError):
            store.write_fundamentals(sid, bad)
        with self.assertRaises(StoreError):
            store.write_fundamentals(sid, good.iloc[::-1].reset_index(drop=True))
        with self.assertRaises(StoreError):
            store.write_fundamentals(sid, pd.concat([good, good.iloc[:1]]).sort_values(
                list(store.FUND_KEY), kind="stable").reset_index(drop=True))
        bad = good.copy(); i = int(np.flatnonzero(bad["concept"] == "revenue")[0])
        bad.loc[i, "fiscal_period"] = "Q7"
        with self.assertRaises(StoreError):
            store.write_fundamentals(sid, bad)
        self.assertFalse(store.fundamentals_path(sid).exists())

    def test_sic_roundtrip_and_validation(self) -> None:
        df = pd.DataFrame({"sid": ["US:0000000002:BBB", "US:0000000001:AAA"], "cik": ["0000000002", "0000000001"],
                           "sic": ["6022", ""], "sic_description": ["State Commercial Banks", ""],
                           "source": ["t", "t"], "fetched_at": pd.Timestamp("2026-08-04", tz="UTC")})
        store.write_sic(df)
        back = store.read_sic()
        self.assertEqual(back["sid"].tolist(), ["US:0000000001:AAA", "US:0000000002:BBB"])
        self.assertEqual(back["sic"].tolist(), ["", "6022"])
        for col, val in (("sic", "60"), ("cik", "12")):
            bad = df.copy(); bad.loc[0, col] = val
            with self.assertRaises(StoreError):
                store.write_sic(bad)


class TestRun(TempDataDir):
    def test_end_to_end_with_cache(self) -> None:
        tdir = self.dir / "terminal"
        tdir.mkdir()
        con = sqlite3.connect(tdir / "cache.sqlite")
        con.execute("CREATE TABLE cache ( key TEXT PRIMARY KEY, value BLOB NOT NULL, expires_at INTEGER)")
        con.execute("INSERT INTO cache VALUES (?, ?, NULL)",
                    ("edgar::companyfacts::0000000001", json.dumps(base_doc()).encode()))
        con.execute("INSERT INTO cache VALUES (?, ?, NULL)", ("edgar::companyfacts::0000000003",
                                                             json.dumps({"facts": {"ifrs-full": {}}}).encode()))
        con.commit(); con.close()
        sids = ["US:0000000001:AAA", "US:0000000001:AAB", "US:0000000002:BBB", "US:0000000003:CCC",
                "US:0000000004:DDD"]
        pd.DataFrame({"sid": sids}).to_parquet(self.dir / "identity.parquet")
        pd.DataFrame({"sid": ["US:0000000004:DDD"], "ticker": ["DDD"]}).to_csv(self.dir / "excl.csv", index=False)
        rep = F.run(self.dir / "identity.parquet", self.dir / "excl.csv", tdir)
        c = rep["counts"]
        self.assertEqual((c["sids_kept"], c["sids_excluded"], c["ciks"], c["files_written"]), (4, 1, 3, 2))
        self.assertEqual(c["ciks_ifrs_full_only"], 1)
        self.assertEqual(store.list_sids("fundamentals"), ["US:0000000001:AAA", "US:0000000001:AAB"])
        pd.testing.assert_frame_equal(store.read_fundamentals("US:0000000001:AAA"),
                                      store.read_fundamentals("US:0000000001:AAB"))
        why = {r["cik"]: r["why"] for r in rep["ciks_without_rows"]}
        self.assertEqual(why, {2: "companyfacts_missing", 3: "ifrs_full_only"})
        self.assertTrue(Path(rep["report_path"]).is_file())
        cov = F.coverage(sids[:4], years=[2020])
        self.assertEqual(cov["sids_with_file"], 2)
        self.assertEqual(cov["sids_by_year"]["revenue"][2020], 2)
        self.assertEqual(cov["median_first_lag_days"]["net_income"], (51 + 36) / 2)  # 2020-02-20 and 2020-08-05


if __name__ == "__main__":
    unittest.main()


class TestSic(TempDataDir):
    def test_build_table_cache_then_sec_and_refusal(self) -> None:
        from lab.collectors import sic as S
        cache = {1: {"sic": "6022", "sicDescription": "Banks"}, 2: {"sic": "0000"}, 3: None}
        calls = []

        def fetch(cik):
            calls.append(cik)
            if cik == 2:
                return {"sic": "3571", "sicDescription": "Computers"}, pd.Timestamp("2026-11-28", tz="UTC")
            raise S.SecRefused("HTTP 403")

        sids = ["US:0000000001:A", "US:0000000002:B", "US:0000000003:C", "US:0000000004:D"]
        df, info = S.build_table(sids, cache.get, pd.Timestamp("2026-08-04", tz="UTC"), fetch)
        self.assertEqual(df["sic"].tolist(), ["6022", "3571", "", ""])
        self.assertEqual(df["source"].tolist(), [S.SRC_CACHE, S.SRC_SEC, "unknown", "unknown"])
        self.assertEqual(calls, [2, 3])            # nothing requested after the refusal
        self.assertEqual((info["unknown"], info["sec_refused"]), (2, "HTTP 403"))
        store.write_sic(df)
        self.assertEqual(len(store.read_sic()), 4)
