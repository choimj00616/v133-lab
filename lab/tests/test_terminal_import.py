"""Unit tests for lab.collectors.terminal_import (synthetic data only; no network, no real terminal folder)."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from lab import labcfg, store
from lab.collectors import terminal_import as ti


def fact(filed: str, end: str, val, start: str | None = None, accn: str = "a-1") -> dict:
    e = {"end": end, "val": val, "accn": accn, "fy": 2020, "fp": "Q1", "form": "10-Q", "filed": filed}
    if start:
        e["start"] = start
    return e


def doc(dei=None, cso=None, wa=None, name="Test Co") -> dict:
    facts: dict = {}
    if dei is not None:
        facts["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": dei}}}
    us: dict = {}
    if cso is not None:
        us["CommonStockSharesOutstanding"] = {"units": {"shares": cso}}
    if wa is not None:
        us["WeightedAverageNumberOfSharesOutstandingBasic"] = {"units": {"shares": wa}}
    if us:
        facts["us-gaap"] = us
    return {"cik": 1, "entityName": name, "facts": facts}


class ParseTests(unittest.TestCase):
    def test_drops_and_counts(self):
        d = doc(dei=[fact("2020-05-01", "2020-04-20", 100),
                     fact("2020-05-01", "2020-04-20", 0),            # non-positive
                     fact("2020-05-01", "2020-04-20", -5),           # non-positive
                     fact("2020-03-01", "2020-04-20", 100),          # asof < period_end
                     fact("bad", "2020-04-20", 100),                 # malformed
                     fact("2020-05-01", "2020-04-20", "x")])         # malformed
        obs, st = ti.parse_companyfacts(d)
        self.assertEqual(len(obs), 1)
        self.assertEqual(st["non_positive"], 2)
        self.assertEqual(st["asof_before_period_end"], 1)
        self.assertEqual(st["malformed"], 2)

    def test_non_shares_unit_ignored(self):
        d = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"USD": [fact("2020-05-01", "2020-04-20", 5)]}}}}}
        obs, st = ti.parse_companyfacts(d)
        self.assertEqual(obs, [])
        self.assertEqual(st["non_shares_unit_entries"], 1)

    def test_no_facts(self):
        obs, st = ti.parse_companyfacts({"cik": 1})
        self.assertEqual(obs, [])
        self.assertEqual(st["no_facts"], 1)


class SelectTests(unittest.TestCase):
    def test_asof_before_period_end_dropped_in_pipeline(self):
        res = ti.build_company_series(doc(dei=[fact("2020-03-01", "2020-04-20", 100)]))
        self.assertEqual(res.rows, [])
        self.assertEqual(res.stats["asof_before_period_end"], 1)

    def test_concept_priority_on_same_key(self):
        d = doc(dei=[fact("2020-05-01", "2020-03-31", 1000)],
                cso=[fact("2020-05-01", "2020-03-31", 990)],
                wa=[fact("2020-05-01", "2020-03-31", 900, start="2020-01-01")])
        res = ti.build_company_series(d)
        self.assertEqual(len(res.rows), 1)
        self.assertEqual(res.rows[0]["shares"], 1000)
        self.assertEqual(res.rows[0]["source"], "dei:EntityCommonStockSharesOutstanding")
        self.assertEqual(res.stats["conflict_keys"], 1)
        self.assertEqual(res.stats["conflict_cross_concept"], 1)
        self.assertEqual(res.stats["conflict_rows_dropped"], 2)

    def test_fallback_when_preferred_absent(self):
        d = doc(cso=[fact("2020-05-01", "2020-03-31", 990)],
                wa=[fact("2020-05-01", "2020-03-31", 900, start="2020-01-01"),
                    fact("2020-08-01", "2020-06-30", 905, start="2020-04-01")])
        res = ti.build_company_series(d)
        self.assertEqual([r["source"] for r in res.rows],
                         ["us-gaap:CommonStockSharesOutstanding",
                          "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic"])

    def test_different_period_ends_both_kept(self):
        d = doc(dei=[fact("2020-05-01", "2020-04-20", 100)], cso=[fact("2020-05-01", "2020-03-31", 99)])
        res = ti.build_company_series(d)
        self.assertEqual(len(res.rows), 2)
        self.assertEqual([r["period_end"] for r in res.rows], [date(2020, 3, 31), date(2020, 4, 20)])

    def test_exact_repeat_dedupe_not_a_conflict(self):
        d = doc(dei=[fact("2020-05-01", "2020-04-20", 100, accn="a-1"),
                     fact("2020-05-01", "2020-04-20", 100, accn="a-2")])
        res = ti.build_company_series(d)
        self.assertEqual(len(res.rows), 1)
        self.assertEqual(res.stats["merged_same_value"], 1)
        self.assertEqual(res.stats["conflict_keys"], 0)

    def test_same_concept_conflict_prefers_later_accession_then_counts(self):
        d = doc(dei=[fact("2020-05-01", "2020-04-20", 100, accn="0001-20-000001"),
                     fact("2020-05-01", "2020-04-20", 400, accn="0001-20-000002")])
        res = ti.build_company_series(d)
        self.assertEqual(res.rows[0]["shares"], 400)
        self.assertEqual(res.stats["conflict_same_concept"], 1)

    def test_weighted_average_duration_conflict_prefers_shortest(self):
        d = doc(wa=[fact("2020-08-01", "2020-06-30", 950, start="2020-01-01"),   # YTD
                    fact("2020-08-01", "2020-06-30", 900, start="2020-04-01")])  # quarter
        res = ti.build_company_series(d)
        self.assertEqual(res.rows[0]["shares"], 900)
        self.assertEqual(res.stats["conflict_duration"], 1)

    def test_rows_sorted_and_unique(self):
        d = doc(dei=[fact("2021-05-01", "2021-04-20", 120), fact("2020-05-01", "2020-04-20", 100),
                     fact("2020-05-01", "2020-04-20", 100)])
        df = ti.build_company_series(d).frame()
        self.assertTrue(df["asof"].is_monotonic_increasing)
        self.assertFalse(df.duplicated(["asof", "period_end"]).any())
        # accepted by the store schema
        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get(labcfg.ENV_DATA_DIR)
            os.environ[labcfg.ENV_DATA_DIR] = tmp
            try:
                store.write_shares("US:0000000001:T", df)
                back = store.read_shares("US:0000000001:T")
            finally:
                _restore(old)
        self.assertEqual(len(back), 2)


def _restore(old):
    if old is None:
        os.environ.pop(labcfg.ENV_DATA_DIR, None)
    else:
        os.environ[labcfg.ENV_DATA_DIR] = old


def rows_of(vals):
    out = []
    for i, v in enumerate(vals):
        out.append({"asof": date(2020 + i // 4, 1 + 3 * (i % 4), 15), "period_end": date(2020 + i // 4, 1 + 3 * (i % 4), 1),
                    "shares": float(v), "source": "dei:EntityCommonStockSharesOutstanding"})
    return out


class SanityTests(unittest.TestCase):
    def test_rescale_thousand_when_both_neighbours_agree(self):
        new, info = ti.sanity_scan(rows_of([14_700_000_000, 14_681_140, 14_594_000_000]))
        self.assertEqual(len(info["rescaled"]), 1)
        self.assertAlmostEqual(new[1]["shares"], 14_681_140_000.0)
        self.assertTrue(new[1]["source"].endswith("|rescaledx1000"))
        self.assertEqual(info["jumps"], [])

    def test_rescale_million(self):
        new, info = ti.sanity_scan(rows_of([5_000_000_000, 5_100, 5_050_000_000]))
        self.assertEqual(info["rescaled"][0]["factor"], 1_000_000.0)
        self.assertAlmostEqual(new[1]["shares"], 5_100_000_000.0)

    def test_no_rescale_when_only_one_neighbour(self):
        new, info = ti.sanity_scan(rows_of([14_700_000_000, 14_681_140]))
        self.assertEqual(info["rescaled"], [])
        self.assertEqual(len(info["jumps"]), 1)           # flagged, not fixed
        self.assertEqual(new[1]["shares"], 14_681_140.0)

    def test_no_rescale_when_neighbours_disagree(self):
        new, info = ti.sanity_scan(rows_of([1_000_000_000, 10_000, 3_000_000]))
        self.assertEqual(info["rescaled"], [])

    def test_spike_flagged_not_fixed(self):
        new, info = ti.sanity_scan(rows_of([100, 100_000_000, 100]))   # 1e6x spike: factor mismatch w/ tol? still scans
        # 1e8 / 100 = 1e6 larger (not smaller) => no rescale; two jumps, one spike
        self.assertEqual(info["rescaled"], [])
        self.assertEqual(info["n_spikes"], 1)
        self.assertEqual(len(info["jumps"]), 2)
        self.assertEqual(new[1]["shares"], 100_000_000.0)

    def test_level_shift_flagged(self):
        new, info = ti.sanity_scan(rows_of([100, 110, 20_000, 21_000]))
        self.assertEqual(info["n_level_shifts"], 1)
        self.assertEqual(info["n_spikes"], 0)

    def test_small_changes_not_flagged(self):
        _, info = ti.sanity_scan(rows_of([100, 200, 150, 4000 / 20]))
        self.assertEqual(info["jumps"], [])

    def test_stale_rows_counted(self):
        rows = [
            {"asof": date(2020, 5, 1), "period_end": date(2020, 3, 31), "shares": 1.0, "source": "x"},
            {"asof": date(2020, 8, 1), "period_end": date(2020, 6, 30), "shares": 1.0, "source": "x"},
            {"asof": date(2020, 9, 1), "period_end": date(2020, 3, 31), "shares": 1.0, "source": "x"},   # old period, later asof
        ]
        self.assertEqual(ti.stale_rows(rows), 1)


class ListingTests(unittest.TestCase):
    def setUp(self):
        self.ledger = pd.DataFrame({
            "cik": [320193, 1652044, 1652044, 1652044, 5, 6, 6],
            "ticker": ["AAPL", "GOOGL", "GOOG", "GOOGM", "X", "", "Y"],
            "exchange": ["Nasdaq", "Nasdaq", "Nasdaq", "OTC", "NYSE", "Nasdaq", "Nasdaq"]})
        self.snap = pd.DataFrame({"cik": [320193, 1652044, 5, 6], "ticker": ["AAPL", "GOOGL", "X", "Y"],
                                  "exchange": ["NASDAQ", "NASDAQ", "NYSE", "NASDAQ"], "close": [1.0] * 4,
                                  "shares": [1.0] * 4, "mcap": [1.0] * 4})

    def test_multi_class_gets_one_sid_per_ticker_sharing_cik(self):
        lst = ti.build_listing(self.ledger, self.snap, "NASDAQ")
        sids = [ti.make_sid(r.cik, r.ticker) for r in lst.itertuples()]
        self.assertIn("US:0001652044:GOOGL", sids)
        self.assertIn("US:0001652044:GOOG", sids)
        self.assertNotIn("US:0001652044:GOOGM", sids)       # OTC
        self.assertEqual(len(sids), 4)                       # empty ticker dropped, NYSE excluded
        g = lst[lst["cik"] == 1652044]
        self.assertEqual(list(g["is_primary"]), [False, True])     # GOOG, GOOGL
        self.assertTrue((g["n_tickers_sel"] == 2).all())
        self.assertTrue((g["n_tickers_all"] == 3).all())

    def test_exchange_none_means_nasdaq_and_nyse(self):
        lst = ti.build_listing(self.ledger, self.snap, None)
        self.assertIn(5, set(lst["cik"]))

    def test_identity_tables_valid_for_store_and_placeholder(self):
        lst = ti.build_listing(self.ledger, self.snap, "NASDAQ")
        cov = {320193: (date(2016, 1, 4), date(2026, 7, 31), 100), 1652044: (date(2016, 1, 4), date(2026, 7, 31), 100)}
        ident, tick = ti.build_identity_tables(lst, {320193: "Apple Inc."}, cov)
        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get(labcfg.ENV_DATA_DIR)
            os.environ[labcfg.ENV_DATA_DIR] = tmp
            try:
                store.write_identity(ident)
                store.write_tickers(tick)
                ri = store.read_identity().set_index("sid")
                rt = store.read_tickers()
            finally:
                _restore(old)
        self.assertEqual(ri.loc["US:0000320193:AAPL", "first_date"], pd.Timestamp("2016-01-04"))
        self.assertEqual(ri.loc["US:0000320193:AAPL", "name"], "Apple Inc.")
        # secondary ticker of GOOGL's CIK: no bars known -> placeholder
        self.assertEqual(ri.loc["US:0001652044:GOOG", "first_date"], pd.Timestamp(ti.PLACEHOLDER_DATE))
        self.assertEqual(ri.loc["US:0000000006:Y", "name"], "Y")          # fallback to ticker
        self.assertFalse(ri["delisted"].any())
        self.assertEqual(set(ri["source"]), {ti.SOURCE_TAG})
        self.assertTrue(rt["to_date"].isna().all())
        self.assertEqual(set(rt["exchange"]), {"NASDAQ"})


class McapTests(unittest.TestCase):
    def test_deviation(self):
        self.assertAlmostEqual(ti.mcap_deviation(10.0, 5.0, 100.0), -0.5)
        self.assertIsNone(ti.mcap_deviation(float("nan"), 5.0, 100.0))
        self.assertIsNone(ti.mcap_deviation(10.0, 5.0, 0.0))


class EndToEndTests(unittest.TestCase):
    """Whole run on a tiny fake terminal folder, writing into a temporary lab data dir."""

    def test_run_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "terminal"
            tdir.mkdir()
            pd.DataFrame({"cik": [10, 20, 20, 30], "ticker": ["AAA", "BBB", "BBC", "CCC"],
                          "listed_date": [None] * 4, "delisted_date": [None] * 4,
                          "exchange": ["Nasdaq", "Nasdaq", "Nasdaq", "Nasdaq"], "source": ["s"] * 4}
                         ).to_parquet(tdir / "ledger.parquet")
            pd.DataFrame({"cik": [10, 20, 30], "ticker": ["AAA", "BBB", "CCC"], "exchange": ["NASDAQ"] * 3,
                          "close": [10.0, 20.0, 5.0], "price_asof": ["2026-07-31"] * 3,
                          "shares": [1000.0, 100.0, 50.0], "shares_filed": ["2026-07-01"] * 3,
                          "mcap": [10000.0, 2000.0, 250.0]}).to_parquet(tdir / "live_snapshot.parquet")
            con = sqlite3.connect(tdir / "cache.sqlite")
            con.execute("CREATE TABLE cache (key TEXT PRIMARY KEY, value BLOB NOT NULL, expires_at INTEGER)")
            d10 = doc(dei=[fact("2025-05-01", "2025-04-20", 1000), fact("2026-05-01", "2026-04-20", 1000)],
                      name="Alpha Inc")
            # CIK 20: implied mcap 20 * 400 = 8000 vs snapshot 2000 -> deviating
            d20 = doc(cso=[fact("2026-05-01", "2026-03-31", 400)], name="Beta Corp")
            for cik, dd in ((10, d10), (20, d20)):
                con.execute("INSERT INTO cache VALUES (?,?,NULL)",
                            (f"edgar::companyfacts::{cik:010d}", json.dumps(dd).encode(), ))
            con.execute("INSERT INTO cache VALUES (?,?,NULL)",
                        ("edgar::companyfacts::0000000030", ti.NOT_FOUND_SENTINEL))
            con.commit()
            con.close()

            lab = Path(tmp) / "lab"
            old = os.environ.get(labcfg.ENV_DATA_DIR)
            os.environ[labcfg.ENV_DATA_DIR] = str(lab)
            try:
                dry = ti.run_import(tdir, "NASDAQ", None, dry_run=True)
                self.assertFalse((lab / "identity.parquet").exists())
                self.assertTrue((lab / ti.DRYRUN_REPORT_NAME).exists())
                rep = ti.run_import(tdir, "NASDAQ", None, dry_run=False)
                ident = store.read_identity()
                sh_b = store.read_shares("US:0000000020:BBB")
                sh_c = store.read_shares("US:0000000020:BBC")
                sh_30 = store.read_shares("US:0000000030:CCC")
                chk = ti.shares_selfcheck()
            finally:
                _restore(old)
            self.assertEqual(dry["counts"]["sids"], 4)
            self.assertEqual(len(ident), 4)
            self.assertEqual(rep["counts"]["sids_with_shares"], 3)       # AAA + BBB + BBC
            self.assertEqual(rep["counts"]["ciks_companyfacts_status"]["not_found_sentinel"], 1)
            self.assertEqual(len(sh_b), 1)
            self.assertTrue(sh_b.equals(sh_c))                           # company-level duplicate
            self.assertEqual(len(sh_30), 0)
            self.assertEqual([m["cik"] for m in rep["multi_ticker_ciks"]], [20])
            self.assertTrue(rep["multi_ticker_ciks"][0]["company_level"])
            self.assertEqual([d["cik"] for d in rep["deviating_mcap_ciks"]], [20])
            self.assertEqual(rep["top20_by_implied_mcap"][0]["ticker"], "AAA")
            self.assertEqual(chk["findings"], [])
            self.assertEqual(chk["files"], 3)

    def test_missing_source_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ti.ImportErrorLab):
                ti.run_import(Path(tmp), "NASDAQ", None, True)


if __name__ == "__main__":
    unittest.main()
