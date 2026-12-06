"""Crypto lane: store, resampling, funding accrual, panel, costs, universe causality, backtest adapter, ledger slicing,
importer. Synthetic data only (no network, no real data)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lab import backtest_crypto as BC
from lab import costs_crypto as CC
from lab import labcfg
from lab import ledger as L
from lab import panel_crypto as PC
from lab import store_crypto as S
from lab import universe_crypto as UC
from lab.store import StoreError
from lab.universe import hedge_returns

H = 3_600_000
T0 = 1_704_067_200_000          # 2024-01-01 00:00 UTC in ms


def utc(ms):
    return pd.to_datetime(pd.Series(ms, dtype="int64"), unit="ms", utc=True)


def hourly(start_ms, n, *, price=100.0, skip=(), turnover=1000.0, step_ret=0.0):
    """n hourly bars from start_ms (store schema), omitting offsets in ``skip``; close grows by step_ret per hour."""
    rows = []
    p = price
    for i in range(n):
        o = p
        p = p * (1.0 + step_ret)
        if i in skip:
            continue
        hi, lo = max(o, p) * 1.001, min(o, p) * 0.999
        rows.append((start_ms + i * H, o, hi, lo, p, 10.0, turnover))
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
    df["ts"] = utc(df["ts"])
    df["n_sub"] = np.ones(len(df), dtype=np.int64)
    df["complete"] = True
    df["source"] = "synthetic"
    return df


def bars(start_ms, closes, hours, *, complete=None, turnover=None, volume=None):
    """Bars at ``hours`` length with given closes (open = previous close)."""
    n = len(closes)
    c = np.asarray(closes, dtype=float)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"ts": utc([start_ms + i * hours * H for i in range(n)]), "open": o,
                       "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                       "volume": np.full(n, 5.0) if volume is None else np.asarray(volume, float),
                       "turnover": np.full(n, 1000.0) if turnover is None else np.asarray(turnover, float)})
    comp = np.ones(n, bool) if complete is None else np.asarray(complete, bool)
    df["n_sub"] = np.where(comp, hours, 1).astype(np.int64)
    df["complete"] = comp
    df["source"] = "synthetic"
    return df


def funding(ms_list, rates):
    return pd.DataFrame({"ts": utc(ms_list), "rate": np.asarray(rates, float), "source": "synthetic"})


def ident(sids, delisted=()):
    return pd.DataFrame({"sid": sids, "delisted": [s in delisted for s in sids]})


def dense_funding(start_ms, end_ms, rate=0.0, every_h=8):
    ts = list(range(start_ms, end_ms + 1, every_h * H))
    return funding(ts, [rate] * len(ts))


class TmpDirs(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old = {k: os.environ.get(k) for k in (labcfg.ENV_DATA_DIR, labcfg.ENV_CRYPTO_DATA_DIR)}
        os.environ[labcfg.ENV_DATA_DIR] = str(self.root / "us")
        os.environ[labcfg.ENV_CRYPTO_DATA_DIR] = str(self.root / "crypto")

    def tearDown(self):
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()


# ======================================================================================================== store
class TestStore(TmpDirs):
    SID = "CRYPTO:BYBIT:BTCUSDT"

    def test_sid(self):
        self.assertEqual(S.make_sid("bybit", "btcusdt"), self.SID)
        self.assertEqual(S.parse_sid(self.SID), ("BYBIT", "BTCUSDT"))
        for bad in ("US:0000320193:COM", "CRYPTO:BYBIT:", "CRYPTO:bybit:BTC", "CRYPTO:BYBIT:BTC-USDT", 5):
            with self.assertRaises(StoreError):
                S.parse_sid(bad)

    def test_roots_are_separate(self):
        self.assertNotEqual(labcfg.crypto_data_dir(), labcfg.data_dir())
        self.assertFalse(str(labcfg.crypto_data_dir()).startswith(str(labcfg.data_dir()) + os.sep))
        S.write_bars(self.SID, "4h", bars(T0, [1, 2, 3], 4))
        self.assertFalse((self.root / "us").exists())        # nothing lands in the US store

    def test_bars_roundtrip(self):
        b = bars(T0, [100, 101, 102], 4, complete=[True, False, True])
        S.write_bars(self.SID, "4h", b)
        r = S.read_bars(self.SID, "4h")
        self.assertEqual(list(r.columns), list(S.BARS_COLUMNS))
        self.assertEqual(str(r["ts"].dtype), "datetime64[ns, UTC]")
        self.assertEqual(r["ts"].iloc[1], pd.Timestamp("2024-01-01 04:00", tz="UTC"))
        self.assertEqual(r["n_sub"].tolist(), [4, 1, 4])
        self.assertEqual(r["complete"].tolist(), [True, False, True])
        self.assertEqual(S.list_sids("bars_4h"), [self.SID])
        with self.assertRaises(StoreError):
            S.list_sids("bars_1d")                          # missing directory is loud

    def test_bar_rules(self):
        good = bars(T0, [100, 101], 4)
        cases = {}
        b = good.copy(); b["ts"] = utc([T0 + H, T0 + 5 * H]); cases["misaligned"] = b
        b = good.copy(); b["ts"] = b["ts"].dt.tz_localize(None); cases["naive"] = b
        b = good.copy(); b.loc[0, "high"] = 50.0; cases["ohlc"] = b
        b = good.copy(); b.loc[0, "close"] = 0.0; cases["price"] = b
        b = good.copy(); b.loc[0, "turnover"] = -1.0; cases["turnover"] = b
        b = good.copy(); b.loc[0, "n_sub"] = 3; cases["complete_flag"] = b
        b = good.copy(); b.loc[0, "n_sub"] = 5; b.loc[0, "complete"] = False; cases["n_sub"] = b
        b = good.iloc[::-1].reset_index(drop=True); cases["unsorted"] = b
        b = good.drop(columns=["source"]); cases["columns"] = b
        for name, df in cases.items():
            with self.subTest(name), self.assertRaises(StoreError):
                S.write_bars(self.SID, "4h", df)
        self.assertFalse(S.bars_path(self.SID, "4h").exists())   # nothing written
        with self.assertRaises(StoreError):
            S.write_bars(self.SID, "4h", good.iloc[:0])          # no silent empties

    def test_daily_alignment(self):
        S.write_bars(self.SID, "1d", bars(T0, [1, 2], 24))
        b = bars(T0 + 4 * H, [1, 2], 24)
        with self.assertRaises(StoreError):
            S.write_bars(self.SID, "1d", b)

    def test_ms_unit_guard(self):
        with self.assertRaises(StoreError):
            S.ms_to_utc(np.array([T0 // 1000]))               # seconds by mistake
        with self.assertRaises(StoreError):
            S.ms_to_utc(np.array([T0 * 1000]))                # microseconds by mistake
        self.assertEqual(S.ms_to_utc(np.array([T0]))[0], pd.Timestamp("2024-01-01", tz="UTC"))

    def test_funding(self):
        S.write_funding(self.SID, funding([T0, T0 + 8 * H], [0.0001, -0.0002]))
        f = S.read_funding(self.SID)
        self.assertEqual(f["rate"].tolist(), [0.0001, -0.0002])
        with self.assertRaises(StoreError):
            S.write_funding(self.SID, funding([T0], [0.06]))          # 6 % per settlement: unit error
        with self.assertRaises(StoreError):
            S.write_funding(self.SID, funding([T0, T0], [0.0, 0.0]))  # duplicate
        with self.assertRaises(StoreError):
            S.read_funding("CRYPTO:BYBIT:ETHUSDT")                     # missing -> loud, not zero funding

    def test_identity(self):
        df = pd.DataFrame({"sid": [self.SID], "exchange": ["BYBIT"], "symbol": ["BTCUSDT"], "symbol_type": [""],
                           "launch_ts": utc([T0]), "delisted": [False],
                           "delist_ts": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]"), "source": ["x"]})
        S.write_identity(df)
        r = S.read_identity()
        self.assertEqual(r["sid"].tolist(), [self.SID])
        self.assertTrue(r["delist_ts"].isna().all())
        bad = df.copy(); bad["symbol"] = ["ETHUSDT"]
        with self.assertRaises(StoreError):
            S.write_identity(bad)
        bad = df.copy(); bad["delist_ts"] = utc([T0])
        with self.assertRaises(StoreError):
            S.write_identity(bad)

    def test_manifest(self):
        S.write_bars(self.SID, "4h", bars(T0, [1, 2], 4))
        snap = S.write_manifest()
        self.assertEqual(S.read_manifest()["snapshot_id"], snap)
        self.assertEqual(S.verify_manifest(), [])
        S.write_bars(self.SID, "4h", bars(T0, [1, 3], 4))
        self.assertEqual(S.verify_manifest(), ["bars_4h/CRYPTO%3ABYBIT%3ABTCUSDT.parquet"])
        self.assertEqual(S.read_manifest()["data_grade"], "survivors_only")


# ===================================================================================================== resample
class TestResample(unittest.TestCase):
    def test_complete_buckets(self):
        h = hourly(T0, 8, step_ret=0.01)
        r = S.resample_hourly(h, "4h")
        self.assertEqual(len(r), 2)
        self.assertEqual(r["ts"].tolist(), [pd.Timestamp("2024-01-01 00:00", tz="UTC"),
                                           pd.Timestamp("2024-01-01 04:00", tz="UTC")])
        self.assertTrue(r["complete"].all())
        self.assertEqual(r["n_sub"].tolist(), [4, 4])
        self.assertAlmostEqual(r["open"][0], h["open"][0])
        self.assertAlmostEqual(r["close"][0], h["close"][3])
        self.assertAlmostEqual(r["high"][1], h["high"][4:8].max())
        self.assertAlmostEqual(r["low"][1], h["low"][4:8].min())
        self.assertAlmostEqual(r["volume"][0], 40.0)
        self.assertAlmostEqual(r["turnover"][1], 4000.0)

    def test_missing_middle_hour(self):
        r = S.resample_hourly(hourly(T0, 8, skip={5}), "4h")
        self.assertEqual(r["n_sub"].tolist(), [4, 3])
        self.assertEqual(r["complete"].tolist(), [True, False])
        self.assertAlmostEqual(r["turnover"][1], 3000.0)

    def test_listing_mid_bucket_and_trailing_partial(self):
        h = hourly(T0 + 2 * H, 7)          # 02:00 .. 08:00
        r = S.resample_hourly(h, "4h")
        self.assertEqual(r["ts"].dt.hour.tolist(), [0, 4, 8])
        self.assertEqual(r["n_sub"].tolist(), [2, 4, 1])
        self.assertEqual(r["complete"].tolist(), [False, True, False])
        self.assertAlmostEqual(r["open"][0], h["open"][0])     # first present hour, not invented

    def test_alignment_is_utc_epoch(self):
        h = hourly(T0 + 21 * H, 8)         # 21:00 day 1 .. 04:00 day 2
        r = S.resample_hourly(h, "4h")
        self.assertEqual(r["ts"].dt.hour.tolist(), [20, 0, 4])
        self.assertEqual(r["n_sub"].tolist(), [3, 4, 1])

    def test_daily(self):
        h = hourly(T0, 48, skip={30})
        r = S.resample_hourly(h, "1d")
        self.assertEqual(r["ts"].tolist(), [pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-01-02", tz="UTC")])
        self.assertEqual(r["n_sub"].tolist(), [24, 23])
        self.assertEqual(r["complete"].tolist(), [True, False])

    def test_resampled_bars_pass_store_validation(self):
        with tempfile.TemporaryDirectory() as d:
            old = os.environ.get(labcfg.ENV_CRYPTO_DATA_DIR)
            os.environ[labcfg.ENV_CRYPTO_DATA_DIR] = d
            try:
                S.write_bars("CRYPTO:BYBIT:X", "4h", S.resample_hourly(hourly(T0 + 2 * H, 20, skip={9}), "4h"))
                S.write_bars("CRYPTO:BYBIT:X", "1d", S.resample_hourly(hourly(T0, 50), "1d"))
            finally:
                if old is None:
                    os.environ.pop(labcfg.ENV_CRYPTO_DATA_DIR, None)
                else:
                    os.environ[labcfg.ENV_CRYPTO_DATA_DIR] = old

    def test_bad_input(self):
        h = hourly(T0, 4)
        h2 = h.copy(); h2["ts"] = h2["ts"] + pd.Timedelta(minutes=30)
        with self.assertRaises(StoreError):
            S.resample_hourly(h2, "4h")
        with self.assertRaises(StoreError):
            S.resample_hourly(h.iloc[::-1].reset_index(drop=True), "4h")
        with self.assertRaises(StoreError):
            S.resample_hourly(h, "2h")

    def test_clean_hourly(self):
        h = hourly(T0, 8)
        h.loc[2, "open"] = 0.0             # BCHUSDT-2020-12-14 style bad bar
        h.loc[6, "low"] = h.loc[6, "close"] * 2
        c, counts = S.clean_hourly(h)
        self.assertEqual(len(c), 6)
        self.assertEqual(counts["n_dropped"], 2)
        self.assertEqual(counts["n_bad_price"], 1)
        self.assertEqual(counts["n_bad_ohlc"], 1)
        r = S.resample_hourly(c, "4h")
        self.assertEqual(r["complete"].tolist(), [False, False])   # a dropped hour makes its bucket incomplete


# ======================================================================================================= panel
class TestPanelFunding(unittest.TestCase):
    A = "CRYPTO:BYBIT:AAAUSDT"

    def build(self, b, f, interval="4h", delisted=(), **kw):
        return PC.panel_from_frames(ident(sorted(b), delisted), b, f, interval, "snap", **kw)

    def test_settlement_hits_bar_closing_at_it(self):
        # 4h bars at 00:00 (close 100) and 04:00 (close 110); settlement at 08:00 belongs to the 04:00 bar
        b = {self.A: bars(T0, [100.0, 110.0, 110.0], 4)}
        f = {self.A: funding([T0 + 8 * H, T0 + 16 * H], [0.001, 0.0])}
        p = self.build(b, f)
        self.assertEqual(p.dates[0], np.datetime64("2024-01-01T00:00"))
        self.assertEqual(p.funding[:, 0].tolist(), [0.0, 0.001, 0.0])
        self.assertAlmostEqual(p.price_ret[1, 0], 0.1)
        self.assertAlmostEqual(p.funding_ret[1, 0], -0.001 * 1.1)
        self.assertAlmostEqual(p.ret[1, 0], 110.0 * (1 - 0.001) / 100.0 - 1.0)
        self.assertTrue(np.isnan(p.ret[0, 0]))
        self.assertAlmostEqual(p.ret[2, 0], 0.0)

    def test_negative_funding_pays_longs(self):
        p = self.build({self.A: bars(T0, [100.0, 100.0], 4)}, {self.A: funding([T0 + 8 * H], [-0.0005])})
        self.assertAlmostEqual(p.ret[1, 0], 0.0005)

    def test_daily_midnight_settlement(self):
        # the 00:00 settlement of day 2 belongs to day 1's daily bar; 08:00 and 16:00 of day 1 too
        b = {self.A: bars(T0, [100.0, 100.0, 100.0], 24)}
        f = {self.A: funding([T0 + k * H for k in (32, 40, 48, 56, 64, 72)], [0.001, 0.002, 0.003, 0.004, 0.0, 0.0])}
        p = self.build(b, f, "1d")
        self.assertAlmostEqual(p.funding[1, 0], 0.001 + 0.002 + 0.003)
        self.assertAlmostEqual(p.funding[2, 0], 0.004)
        self.assertAlmostEqual(p.ret[1, 0], -0.006)

    def test_funding_on_first_bar_unused(self):
        p = self.build({self.A: bars(T0, [100.0, 100.0], 4)}, {self.A: funding([T0 + 4 * H, T0 + 8 * H], [0.01, 0.0])})
        self.assertEqual(p.meta["n_funding_unused"], 1)
        self.assertEqual(p.funding[0, 0], 0.0)

    def test_gap_and_incomplete_bar_carry_return_and_funding(self):
        # rows 00,04,08,12: the 04:00 bar is incomplete -> dropped; its 08:00 settlement and price move go to 08:00
        b = {self.A: bars(T0, [100.0, 105.0, 120.0, 120.0], 4, complete=[True, False, True, True])}
        f = {self.A: funding([T0 + 8 * H, T0 + 16 * H], [0.002, 0.0])}
        p = self.build(b, f)
        self.assertTrue(np.isnan(p.close[1, 0]))
        self.assertFalse(p.tradable[1, 0])
        self.assertEqual(p.meta["n_incomplete_dropped"], 1)
        self.assertAlmostEqual(p.price_ret[2, 0], 0.2)
        self.assertAlmostEqual(p.funding[2, 0], 0.002)
        self.assertAlmostEqual(p.ret[2, 0], 120 * (1 - 0.002) / 100 - 1)
        q = self.build(b, f, allow_incomplete=True)
        self.assertAlmostEqual(q.close[1, 0], 105.0)
        self.assertAlmostEqual(q.funding[1, 0], 0.002)

    def test_bars_beyond_funding_coverage_dropped(self):
        b = {self.A: bars(T0, [100.0] * 6, 4)}
        f = {self.A: funding([T0 + 8 * H], [0.0])}            # funding file ends at 08:00
        p = self.build(b, f)
        self.assertEqual(p.T, 2)                                # bars closing after 08:00 dropped
        self.assertEqual(p.meta["n_bars_outside_funding"], 4)

    def test_no_funding_raises(self):
        with self.assertRaises(PC.PanelError):
            self.build({self.A: bars(T0, [1.0, 2.0], 4)}, {})
        p = self.build({self.A: bars(T0, [1.0, 2.0], 4)}, {self.A: None}, require_funding=False)
        self.assertEqual(p.meta["n_sids_without_funding"], 1)

    def test_delisted_row_and_ended_symbol(self):
        B = "CRYPTO:BYBIT:BBBUSDT"
        b = {self.A: bars(T0, [100.0] * 6, 4), B: bars(T0, [50.0, 50.0, 40.0], 4)}
        f = {s: dense_funding(T0, T0 + 24 * H) for s in b}
        p = self.build(b, f, delisted=(B,))
        j = p.sids.index(B)
        self.assertAlmostEqual(p.ret[3, j], 0.0)                # settlement at last close
        self.assertTrue(np.isnan(p.close[3, j]))
        self.assertTrue(np.isnan(p.ret[4:, j]).all())
        self.assertEqual(p.meta["n_delist_rows"], 1)
        q = self.build(b, f)                                    # not delisted: plain NaN after the last bar
        self.assertTrue(np.isnan(q.ret[3:, j]).all())

    def test_regular_grid_and_first_ts(self):
        B = "CRYPTO:BYBIT:BBBUSDT"
        b = {self.A: bars(T0, [1.0] * 6, 4), B: bars(T0 + 12 * H, [1.0, 1.0], 4)}
        f = {s: dense_funding(T0, T0 + 24 * H) for s in b}
        p = self.build(b, f)
        self.assertTrue(np.all(np.diff(p.dates) == np.timedelta64(240, "m")))
        self.assertEqual(p.first_ts[p.sids.index(B)], np.datetime64("2024-01-01T12:00"))
        self.assertEqual(p.bars_per_day, 6)

    def test_slice_whole_days_and_save_load(self):
        b = {self.A: bars(T0, [100.0 + i for i in range(18)], 4)}        # 3 days of 4h bars
        p = self.build(b, {self.A: dense_funding(T0, T0 + 80 * H, 0.0001)})
        s = PC.slice_panel(p, "2024-01-02", "2024-01-02")
        self.assertEqual(s.T, 6)
        self.assertEqual(s.dates[-1], np.datetime64("2024-01-02T20:00"))
        with tempfile.TemporaryDirectory() as d:
            PC.save_panel(s, Path(d) / "p.npz")
            r = PC.load_panel(Path(d) / "p.npz")
        np.testing.assert_array_equal(r.ret, s.ret)
        self.assertEqual(r.interval, "4h")


# ======================================================================================================= costs
class TestCosts(unittest.TestCase):
    def test_defaults_and_floor(self):
        c = CC.DEFAULT_CRYPTO_COSTS
        self.assertEqual(c.side_bps, 6.5)
        self.assertGreaterEqual(c.side_bps, labcfg.CRYPTO_MIN_COST_BPS_SIDE)
        with self.assertRaises(CC.CryptoCostError):
            CC.CryptoCostModel(taker_fee_bps=2.0, slippage_bps=1.0)
        with self.assertRaises(CC.CryptoCostError):
            c.stressed(0.5)
        self.assertEqual(c.stressed().side_bps, 13.0)
        m = c.as_backtest_model()
        self.assertEqual(m.sec_fee_bps, 0.0)
        self.assertEqual(m.borrow_rate_annual, 0.0)
        self.assertEqual(m.max_bps, 6.5)
        self.assertEqual(m.hedge_bps, 6.5)


# =================================================================================================== backtest
def flat_panel(n_rows=12, rates=None, closes=None, delisted=(), interval="4h"):
    """Two sids A, B with constant prices (or given closes) and per-sid constant funding every bar close."""
    hrs = labcfg.CRYPTO_INTERVAL_HOURS[interval]
    sids = ["CRYPTO:BYBIT:AAAUSDT", "CRYPTO:BYBIT:BBBUSDT"]
    rates = rates or {s: 0.0 for s in sids}
    closes = closes or {s: [100.0] * n_rows for s in sids}
    b = {s: bars(T0, closes[s], hrs) for s in sids}
    f = {s: funding([T0 + (i + 1) * hrs * H for i in range(len(closes[s]))], [rates[s]] * len(closes[s])) for s in sids}
    return PC.panel_from_frames(ident(sids, delisted), b, f, interval, "snap")


class TestBacktestCrypto(unittest.TestCase):
    def test_trading_cost_and_stress(self):
        p = flat_panel()
        sig = np.tile([1.0, 0.0], (p.T, 1))
        uni = np.ones((p.T, p.N), bool)
        r = BC.run_backtest_crypto(p, sig, uni, q=0.5, rebalance=100).result
        self.assertAlmostEqual(r.turnover[1], 2.0)
        self.assertAlmostEqual(r.cost[1], 2.0 * 6.5e-4)        # no SEC fee, no borrow
        self.assertAlmostEqual(float(r.cost.sum()), 2.0 * 6.5e-4)
        self.assertEqual(r.meta["costs"]["side_bps"], 6.5)
        r2 = BC.run_backtest_crypto(p, sig, uni, q=0.5, rebalance=100, cost_mult=2.0).result
        self.assertAlmostEqual(float(r2.cost.sum()), 2 * 2.0 * 6.5e-4)
        r3 = BC.run_backtest_crypto(p, sig, uni, q=0.5, rebalance=100, costs=CC.DEFAULT_CRYPTO_COSTS.stressed(2.0)).result
        self.assertAlmostEqual(float(r3.cost.sum()), 2 * 2.0 * 6.5e-4)
        with self.assertRaises(BC.CryptoBacktestError):
            BC.run_backtest_crypto(p, sig, uni, cost_mult=0.5)

    def test_funding_sign_both_legs_no_double_count(self):
        # long A (pays +0.001 per bar), short B (receives +0.002 per bar); prices flat
        A, B = "CRYPTO:BYBIT:AAAUSDT", "CRYPTO:BYBIT:BBBUSDT"
        p = flat_panel(rates={A: 0.001, B: 0.002})
        sig = np.tile([1.0, 0.0], (p.T, 1))
        uni = np.ones((p.T, p.N), bool)
        out = BC.run_backtest_crypto(p, sig, uni, q=0.5, rebalance=100)
        r = out.result
        # decision row 0, executed at close of row 1, first funding earned on row 2
        self.assertAlmostEqual(r.gross[1], 0.0)
        self.assertAlmostEqual(r.long_ret[2], -0.001, places=12)
        self.assertAlmostEqual(r.short_ret[2], +0.002, places=12)
        self.assertTrue((r.long_ret[2:] < 0).all() and (r.short_ret[2:] > 0).all())
        np.testing.assert_allclose(out.funding, r.gross, atol=1e-12)          # all gross is funding here
        np.testing.assert_allclose(r.net, r.gross - r.cost, atol=1e-15)
        self.assertAlmostEqual(float(r.cost.sum()), 2.0 * 6.5e-4)             # funding not in costs
        self.assertAlmostEqual(out.meta["funding_total"], float(out.funding.sum()))

    def test_delisted_holder_cashed_out(self):
        A, B = "CRYPTO:BYBIT:AAAUSDT", "CRYPTO:BYBIT:BBBUSDT"
        closes = {A: [100.0] * 10, B: [100.0] * 5}
        sig = None
        for delisted, stale in (((B,), 0), ((), 1)):
            p = flat_panel(closes=closes, delisted=delisted)
            sig = np.tile([0.0, 1.0], (p.T, 1))
            uni = np.ones((p.T, p.N), bool)
            r = BC.run_backtest_crypto(p, sig, uni, q=0.5, rebalance=100, return_weights=True).result
            with self.subTest(delisted=delisted):
                self.assertEqual(r.meta["n_stale_positions_end"], stale)
                if delisted:
                    self.assertEqual(r.weights[5, 1], 0.0)
                    self.assertEqual(r.meta["n_delist_cashouts"], 1)

    def test_trim_keeps_last_bar_of_end_day(self):
        p = flat_panel(n_rows=18)
        p = PC.dataclasses.replace(p, eval_start=np.datetime64("2024-01-02"), eval_end=np.datetime64("2024-01-02"))
        sig = np.tile([1.0, 0.0], (p.T, 1))
        out = BC.run_backtest_crypto(p, sig, np.ones((p.T, p.N), bool), q=0.5)
        self.assertEqual(out.dates.size, 6)
        self.assertEqual(out.dates[-1], np.datetime64("2024-01-02T20:00"))
        self.assertEqual(out.funding.size, 6)

    def test_rejects_us_costs(self):
        from lab.costs_us import DEFAULT_COSTS
        p = flat_panel()
        with self.assertRaises(BC.CryptoBacktestError):
            BC.run_backtest_crypto(p, np.zeros((p.T, p.N)), np.ones((p.T, p.N), bool), costs=DEFAULT_COSTS)

    def test_lh_mode_with_btc_hedge(self):
        A, B = "CRYPTO:BYBIT:AAAUSDT", "CRYPTO:BYBIT:BBBUSDT"
        p = flat_panel(rates={A: 0.0, B: 0.001})
        h = hedge_returns(p, B)
        self.assertAlmostEqual(h[3], -0.001)                    # hedge return includes funding
        uni = np.ones((p.T, p.N), bool)
        sig = np.tile([1.0, 0.0], (p.T, 1))
        r = BC.run_backtest_crypto(p, sig, uni, mode="lh", q=0.5, rebalance=100, hedge_ret=h, beta_window=3,
                                   beta_min_obs=2).result
        self.assertEqual(r.meta["n_beta_fallback"], 1)          # flat prices: beta not estimable -> 1.0
        self.assertAlmostEqual(r.short_ret[2], 0.001, places=12)       # short hedge (beta 1) receives funding
        self.assertTrue((r.short_ret[2:] > 0).all())


# =============================================================================================== shift tests
def random_panel(n_sids=6, n_days=40, seed=1, interval="4h"):
    rng = np.random.default_rng(seed)
    hrs = labcfg.CRYPTO_INTERVAL_HOURS[interval]
    nb = n_days * 24 // hrs
    b, f, sids = {}, {}, []
    for k in range(n_sids):
        s = f"CRYPTO:BYBIT:S{k}USDT"
        sids.append(s)
        start = k * 2 * 24 // hrs           # staggered listings, 2 days apart
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, nb - start)))
        tv = rng.uniform(100, 1000, nb - start) * (k + 1)
        b[s] = bars(T0 + start * hrs * H, c, hrs, turnover=tv)
        fts = list(range(T0 + (start + 1) * hrs * H, T0 + (nb + 1) * hrs * H, 8 * H))
        f[s] = funding(fts, rng.normal(0.0001, 0.0002, len(fts)))
    return PC.panel_from_frames(ident(sids), b, f, interval, "snap")


class TestShiftAndUniverse(unittest.TestCase):
    def test_momentum_signal_passes(self):
        p = random_panel()

        def mom(pp):
            r = np.where(np.isfinite(pp.ret), pp.ret, 0.0)
            return np.cumsum(r, axis=0) - np.vstack([np.zeros((6, pp.N)), np.cumsum(r, axis=0)[:-6]])
        BC.assert_no_lookahead_crypto(mom, p)

    def test_leaky_funding_signal_fails(self):
        p = random_panel()

        def leak(pp):
            out = np.full((pp.T, pp.N), np.nan)
            out[:-1] = pp.funding[1:]                 # next bar's funding: look-ahead
            return out
        with self.assertRaises(AssertionError):
            BC.assert_no_lookahead_crypto(leak, p)

    def test_leaky_turnover_signal_fails(self):
        p = random_panel()

        def leak(pp):
            out = np.full((pp.T, pp.N), np.nan)
            out[:-1] = pp.turnover[1:]
            return out
        with self.assertRaises(AssertionError):
            BC.assert_no_lookahead_crypto(leak, p)

    def test_universe_uses_rows_before_t(self):
        p = random_panel()
        BC.assert_no_lookahead_crypto(lambda pp: UC.build_universe(pp, n=3, lookback_days=5, min_listing_age_days=3,
                                                                    min_history_days=3, refresh=1), p,
                                      strict_prior=True, n_trials=30)

    def test_full_chain_weights_causal(self):
        p = random_panel()

        def chain(pp):
            uni = UC.build_universe(pp, n=4, lookback_days=5, min_listing_age_days=3, min_history_days=3)
            r = np.where(np.isfinite(pp.ret), pp.ret, 0.0)
            sig = np.cumsum(r, axis=0)
            # row-local clipping keeps garbage rows from wiping out the book (the backtest would raise there);
            # it does not move information across rows
            ret = np.where(np.isnan(pp.ret), np.nan, np.clip(np.nan_to_num(pp.ret, posinf=0.05, neginf=-0.05), -0.05, 0.05))
            pp = PC.dataclasses.replace(pp, ret=ret)
            return BC.run_backtest_crypto(pp, sig, uni, q=0.25, rebalance=3, return_weights=True).result.weights
        BC.assert_no_lookahead_crypto(chain, p, n_trials=12)

    def test_universe_hand_case(self):
        p = random_panel(n_sids=4, n_days=20)
        u = UC.build_universe(p, n=2, lookback_days=5, min_listing_age_days=4, min_history_days=5)
        bpd = p.bars_per_day
        self.assertFalse(u[: 5 * bpd].any())          # first 5 complete days needed
        r = 9 * bpd                                     # refresh at the start of day 9 (00:00)
        _, dqv = UC.daily_quote_volume(p)
        med = np.median(dqv[4:9], axis=0)
        age_ok = p.first_ts <= p.days[r] - np.timedelta64(4, "D")
        expect = [p.sids[i] for i in np.argsort(-np.where(age_ok, med, -1))[:2]]
        self.assertEqual(sorted(np.array(p.sids)[u[r]]), sorted(expect))
        self.assertTrue((u[r:r + bpd] == u[r]).all())  # held for the day
        # S3 listed on day 6 -> not eligible before day 10 (age 4)
        j3 = p.sids.index("CRYPTO:BYBIT:S3USDT")
        self.assertFalse(u[: 10 * bpd, j3].any())

    def test_4h_and_1d_universes_agree(self):
        p4 = random_panel(n_days=30, interval="4h", seed=3)
        # build the daily panel from the same hourly path: aggregate the 4h bars per day
        b, f = {}, {}
        for j, s in enumerate(p4.sids):
            c = p4.close[:, j]
            ok = np.isfinite(c)
            days = p4.days[ok]
            tv = p4.turnover[ok, j]
            dfd = pd.DataFrame({"d": days, "c": c[ok], "tv": tv}).groupby("d").agg(c=("c", "last"), tv=("tv", "sum"))
            d0 = int(pd.Timestamp(dfd.index[0]).value // 10**6)
            b[s] = bars(d0, dfd["c"].to_numpy(), 24, turnover=dfd["tv"].to_numpy())
            f[s] = funding([d0 + (i + 1) * 24 * H for i in range(len(dfd))], [0.0] * len(dfd))
        p1 = PC.panel_from_frames(ident(p4.sids), b, f, "1d", "snap")
        kw = dict(n=3, lookback_days=5, min_listing_age_days=4, min_history_days=5)
        u4 = UC.build_universe(p4, **kw)
        u1 = UC.build_universe(p1, **kw)
        for i, d in enumerate(p1.dates):
            r4 = int(np.flatnonzero(p4.dates == d)[0])
            np.testing.assert_array_equal(u4[r4], u1[i])


# ====================================================================================================== ledger
class TestLedgerSlicing(TmpDirs):
    def test_selection_and_validation_slices_include_whole_end_day(self):
        windows = {"markets": {"crypto": {"selection": ["2024-01-01", "2024-01-10"],
                                          "validation": ["2024-01-11", "2024-01-15"],
                                          "sealed": ["2024-01-16", "2024-01-20"],
                                          "budgets": {"validation_per_quarter": 2, "validation_lifetime": 4,
                                                      "sealed_lifetime": 1}}}}
        wpath = self.root / "windows.json"
        wpath.write_text(json.dumps(windows), encoding="utf-8")
        led = L.Ledger(self.root / "ledger.sqlite", wpath, "survivors_only", slicer=PC.slice_panel)
        p = random_panel(n_sids=2, n_days=25)
        sel = led.selection_panel(p, labcfg.CRYPTO_MARKET)
        self.assertEqual(sel.dates[-1], np.datetime64("2024-01-10T20:00"))
        self.assertEqual(sel.eval_end, np.datetime64("2024-01-10"))
        led.freeze_windows("crypto")
        tok = led.authorize_read("crypto", "validation", "spec1", "test")
        ws = led.window_slice(p, "crypto", "validation", tok, warmup_days=3)
        self.assertEqual(ws.panel.dates[-1], np.datetime64("2024-01-15T20:00"))
        self.assertEqual(ws.panel.dates[0], np.datetime64("2024-01-08T00:00"))
        out = BC.run_backtest_crypto(ws.panel, np.zeros((ws.panel.T, ws.panel.N)) + np.arange(ws.panel.N),
                                     np.ones((ws.panel.T, ws.panel.N), bool), q=0.5)
        self.assertEqual(out.dates[0], np.datetime64("2024-01-11T00:00"))
        self.assertEqual(out.dates[-1], np.datetime64("2024-01-15T20:00"))
        with self.assertRaises(L.DataGradeError):
            led.authorize_read("crypto", "sealed", "spec1", "test", clusters=("c1",))


# ==================================================================================================== importer
class TestImporter(TmpDirs):
    def _raw(self):
        raw = self.root / "raw"
        (raw / "kline_60").mkdir(parents=True)
        (raw / "funding").mkdir()
        ins = pd.DataFrame({"symbol": ["BTCUSDT", "AAPLUSDT", "NOFUNDUSDT"], "launch_ms": [T0, T0, T0],
                            "funding_interval_min": [480, 480, 480], "turnover24h": [1e9, 1e6, 1e5],
                            "status": ["Trading"] * 3, "symbol_type": ["", "stock", "innovation"]})
        pq.write_table(pa.Table.from_pandas(ins, preserve_index=False), raw / "instruments.parquet")
        for sym in ("BTCUSDT", "AAPLUSDT", "NOFUNDUSDT", "GONEUSDT"):
            h = hourly(T0, 30, skip={5})
            h["ts"] = S._ts_ms(h["ts"]).astype("int64")   # unit-safe under pandas 3
            pq.write_table(pa.Table.from_pandas(h[["ts", "open", "high", "low", "close", "volume", "turnover"]],
                                                preserve_index=False), raw / "kline_60" / f"{sym}.parquet")
        for sym in ("BTCUSDT", "AAPLUSDT", "GONEUSDT"):
            fr = pd.DataFrame({"ts": np.array([T0 + 8 * H, T0 + 16 * H, T0 + 24 * H], dtype=np.int64),
                               "rate": [0.0001, 0.0, -0.0001]})
            pq.write_table(pa.Table.from_pandas(fr, preserve_index=False), raw / "funding" / f"{sym}.parquet")
        return raw

    def test_import(self):
        from lab.collectors import import_crypto as IC
        st = IC.run_import(self._raw())
        self.assertEqual(st["n_imported"], 1)
        self.assertEqual(st["skipped_type"], {"stock": 1})
        self.assertEqual(st["skipped_unlisted"], ["GONEUSDT"])
        self.assertIn("NOFUNDUSDT", st["failed"])
        self.assertEqual(st["exit_code"], 1)
        sid = "CRYPTO:BYBIT:BTCUSDT"
        b4 = S.read_bars(sid, "4h")
        self.assertEqual(b4["complete"].tolist(), [True, False] + [True] * 5 + [False])
        self.assertEqual(st["symbols"]["BTCUSDT"]["n_4h_incomplete"], 2)
        self.assertEqual(len(S.read_bars(sid, "1d")), 2)
        idn = S.read_identity()
        self.assertEqual(idn["sid"].tolist(), [sid])
        self.assertFalse(idn["delisted"].any())
        self.assertEqual(labcfg.read_crypto_data_grade(), "survivors_only")
        self.assertFalse((self.root / "us").exists())
        S.write_manifest()
        p = PC.build_panel("4h")
        self.assertEqual(p.sids, [sid])
        self.assertTrue(np.isnan(p.close[1, 0]))                  # incomplete 04:00 bar dropped

    def test_dry_run_validates(self):
        from lab.collectors import import_crypto as IC
        raw = self._raw()
        fr = pd.DataFrame({"ts": np.array([T0 + 8 * H, T0 + 16 * H], dtype=np.int64), "rate": [0.06, 0.0]})
        pq.write_table(pa.Table.from_pandas(fr, preserve_index=False), raw / "funding" / "BTCUSDT.parquet")
        st = IC.run_import(raw, dry_run=True, include_unlisted=True)
        self.assertIn("BTCUSDT", st["failed"])                 # 6 % per settlement refused in a dry run too
        self.assertEqual(st["n_imported"], 1)                    # GONEUSDT
        self.assertFalse((self.root / "crypto").exists())

    def test_include_unlisted_and_dry_run(self):
        from lab.collectors import import_crypto as IC
        st = IC.run_import(self._raw(), include_unlisted=True, dry_run=True)
        self.assertEqual(st["n_imported"], 2)
        self.assertFalse((self.root / "crypto").exists())


if __name__ == "__main__":
    unittest.main()
