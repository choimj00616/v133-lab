"""Tests for lab.candidates (track C): phase alignment, period shares, slice-invariant c_age, signals on decision
rows, list hashing / refusal. Synthetic data only."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lab import candidates as C


class TestPhase(unittest.TestCase):
    def test_trim_aligns_rebalance_and_refresh(self):
        for g0 in range(0, 300, 7):
            for rb, ref in ((21, 21), (5, 21), (42, 6), (6, 6)):
                k = C.phase_trim(g0, rb, ref)
                self.assertEqual((g0 + k) % rb, 0)
                self.assertEqual((g0 + k) % ref, 0)
                self.assertLess(k, np.lcm(rb, ref))

    def test_zero_offset_no_trim(self):
        self.assertEqual(C.phase_trim(0, 21, 21), 0)
        self.assertEqual(C.phase_trim(0, 42, 6), 0)


class TestPeriods(unittest.TestCase):
    def test_quarters_and_min_days(self):
        days = np.arange(np.datetime64("2025-07-01"), np.datetime64("2026-01-10"))
        net = np.where(days < np.datetime64("2025-10-01"), 0.001, -0.001)
        n_pos, n, rows = C.period_share(days, net, "quarter", 20)
        self.assertEqual([r["period"] for r in rows], ["2025Q3", "2025Q4"])   # 2026Q1 has 9 days: dropped
        self.assertEqual((n_pos, n), (1, 2))

    def test_years(self):
        days = np.arange(np.datetime64("2018-01-01"), np.datetime64("2021-01-01"))
        net = np.full(days.size, 0.0005)
        n_pos, n, _ = C.period_share(days, net, "year", 20)
        self.assertEqual((n_pos, n), (3, 3))


class TestCAge(unittest.TestCase):
    def test_equals_f3_on_full_history_and_is_slice_invariant(self):
        from lab.search import features_crypto as F3
        T, N = 300, 3
        dates = np.datetime64("2021-01-01T00:00") + np.arange(T) * np.timedelta64(4, "h")
        close = np.full((T, N), 1.0)
        close[:50, 1] = np.nan
        close[:200, 2] = np.nan
        first = np.array([dates[0], dates[50], dates[200]])
        p = SimpleNamespace(T=T, close=close, dates=dates, first_ts=first)
        cols = np.arange(N)
        ref = F3.f_age(p, cols)
        np.testing.assert_allclose(C.c_age(p, cols), ref, equal_nan=True)
        q = SimpleNamespace(T=T - 100, close=close[100:], dates=dates[100:], first_ts=first)
        np.testing.assert_allclose(C.c_age(q, cols), ref[100:], equal_nan=True)


class TestSignal(unittest.TestCase):
    def test_gp_leaf_is_member_rank_on_decision_rows(self):
        T, N = 30, 4
        rng = np.random.default_rng(0)
        x = rng.normal(size=(T, N))
        uni = np.ones((T, N), dtype=bool)
        uni[:, 3] = False
        panel = SimpleNamespace(T=T, N=N)
        e = {"id": "x", "kind": "gp", "key": "f:a|rb5|q0.2|ls", "universe": "crypto_top50"}
        pe = C._parse_entry(e)
        sig = C.entry_signal(e, pe, panel, uni, {"a": x}, np.arange(N))
        dec = np.arange(0, T, 5)
        off = np.setdiff1d(np.arange(T), dec)
        self.assertTrue(np.isnan(sig[off]).all())
        self.assertTrue(np.isnan(sig[:, 3]).all())
        for t in dec:
            r = np.argsort(np.argsort(x[t, :3])) + 1
            np.testing.assert_allclose(sig[t, :3], r / 3.0)

    def test_grammar_conditional(self):
        T, N = 10, 4
        a = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (T, 1))
        b = np.tile(np.array([4.0, 3.0, 2.0, 1.0]), (T, 1))
        uni = np.ones((T, N), dtype=bool)
        e = {"id": "g", "kind": "grammar", "key": "C|a|-|b|lo|rb5|q0.2|lh", "universe": "us_pit_top300"}
        pe = C._parse_entry(e)
        self.assertEqual(pe["leaves"], ["a", "b"])
        sig = C.entry_signal(e, pe, SimpleNamespace(T=T, N=N), uni, {"a": a, "b": b}, np.arange(N))
        # b ranks <= 1/2 for columns 2, 3 -> signal = -rank(a) there, NaN elsewhere
        np.testing.assert_allclose(sig[0], [np.nan, np.nan, -0.75, -1.0])

    def test_grammar_leaves_x(self):
        e = {"id": "g", "kind": "grammar", "key": "X|a|b|+|rb5|q0.1|ls", "universe": "us_pit_top300"}
        self.assertEqual(C._parse_entry(e)["leaves"], ["a", "b"])


class TestListHash(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "lab").mkdir()
        self.doc = {"list": "CR_C9", "market": "crypto", "anchor": "2021-01-01T00:00",
                    "entries": [{"id": "CR_C9-01", "kind": "gp", "key": "f:c_rho_180|rb42|q0.2|ls",
                                 "universe": "crypto_top100", "gate_t": 1.0, "gate_days": ["2024-05-01", "2025-06-30"]}]}
        self.path = self.root / "lab" / "CANDIDATES_CR_C9.json"
        self.path.write_text(json.dumps(self.doc))
        self.led = mock.Mock()
        self.led.counts.return_value = {"windows_frozen": True, "windows_hash": "w" * 64}
        self.reg = {}
        self.led.get_spec.side_effect = lambda n, v: self.reg.get((n, v))

    def tearDown(self):
        self.tmp.cleanup()

    def test_hash_threshold_and_change_refused(self):
        with mock.patch.object(C, "REPO_ROOT", self.root):
            fl = C.compute_list(self.led, "CR_C9")
            self.assertEqual((fl.K, fl.K_total), (1, 1))
            self.assertAlmostEqual(fl.t_threshold, 1.6449, places=3)
            self.reg[("track_c_crypto", "CR_C9")] = {"sha256": fl.list_hash, "body": fl.body}
            self.assertEqual(C.verified_list(self.led, "CR_C9").list_hash, fl.list_hash)
            self.doc["entries"][0]["key"] = "neg(f:c_rho_180)|rb42|q0.2|ls"
            self.path.write_text(json.dumps(self.doc))
            with self.assertRaises(C.Refusal):
                C.verified_list(self.led, "CR_C9")

    def test_windows_not_frozen_refused(self):
        self.led.counts.return_value = {"windows_frozen": False, "windows_hash": "w"}
        with mock.patch.object(C, "REPO_ROOT", self.root), self.assertRaises(C.Refusal):
            C.compute_list(self.led, "CR_C9")

    def test_us_k_total_includes_prior_lists(self):
        doc = dict(self.doc, list="US_C9", market="us")
        doc["entries"] = [dict(self.doc["entries"][0], id="US_C9-01", universe="us_pit_top300",
                               key="f:beta_63|rb21|q0.2|lh")]
        (self.root / "lab" / "CANDIDATES_US_C9.json").write_text(json.dumps(doc))
        with mock.patch.object(C, "REPO_ROOT", self.root):
            fl = C.compute_list(self.led, "US_C9")
        self.assertEqual(fl.K_total, 33)


if __name__ == "__main__":
    unittest.main()


class TestForwardChain(unittest.TestCase):
    def test_append_skips_seen_and_detects_tampering(self):
        from lab.ops import forward_record as FR
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "decisions.jsonl"
            r1 = {"entry": "A", "decision_ts": "2026-12-18T00:00", "weights": {"x": 0.5}}
            r2 = {"entry": "A", "decision_ts": "2026-12-25T00:00", "weights": {"x": -0.5}}
            h1 = FR.append(p, [r1])
            h2 = FR.append(p, [r1, r2])                  # r1 already recorded: skipped
            self.assertNotEqual(h1, h2)
            self.assertEqual(len(p.read_text().splitlines()), 2)
            head, seen = FR.chain_head(p)
            self.assertEqual(head, h2)
            self.assertEqual(seen, {("A", "2026-12-18T00:00"), ("A", "2026-12-25T00:00")})
            lines = p.read_text().splitlines()
            p.write_text(lines[0].replace("0.5", "0.6") + "\n" + lines[1] + "\n")
            with self.assertRaises(RuntimeError):
                FR.chain_head(p)


class TestWipeOut(unittest.TestCase):
    def test_wiped_entry_fails_alone(self):
        T, N = 60, 4
        dates = np.datetime64("2021-01-01T00:00") + np.arange(T) * np.timedelta64(4, "h")
        panel = SimpleNamespace(T=T, N=N, dates=dates)
        ents = [{"id": "A", "kind": "gp", "key": "f:a|rb6|q0.2|ls", "universe": "crypto_top50"},
                {"id": "B", "kind": "gp", "key": "neg(f:a)|rb6|q0.2|ls", "universe": "crypto_top50"}]
        fl = C.FrozenList("CR_C9", "crypto", {}, ents, {}, "h", "", 2, 2, 1.96)
        days = np.arange(np.datetime64("2021-01-01"), np.datetime64("2021-02-11"))

        def bt(market, p, sig, uni, hedge, pe, cm):
            if pe["expr"] == "f:a":
                raise RuntimeError("portfolio wiped out or non-finite on row 30 (gross=-2)")
            z = np.full(days.size, 0.001)
            return days, z, z, np.zeros(days.size), np.zeros(days.size)

        with mock.patch.object(C, "build_universe", lambda n, p, m: np.ones((T, N), bool)), \
                mock.patch.object(C, "hedge_returns", lambda p, m: np.zeros(T)), \
                mock.patch.object(C, "features_for", lambda *a: {"a": np.random.default_rng(1).normal(size=(T, N))}), \
                mock.patch.object(C, "backtest_daily", bt):
            out = C.evaluate(fl, panel, 0, {"stat": ("2021-01-01", "2021-02-10")})
        self.assertFalse(out["A"]["verdict"]["passed"])
        self.assertEqual(out["A"]["wiped_out"]["1.0"]["row"], 30)
        self.assertIn("stat", out["B"])
        self.assertIsNotNone(out["B"]["stat"])

    def test_other_errors_still_raise(self):
        T, N = 60, 4
        panel = SimpleNamespace(T=T, N=N, dates=np.datetime64("2021-01-01T00:00") + np.arange(T) * np.timedelta64(4, "h"))
        fl = C.FrozenList("CR_C9", "crypto", {}, [{"id": "A", "kind": "gp", "key": "f:a|rb6|q0.2|ls",
                                                     "universe": "crypto_top50"}], {}, "h", "", 1, 1, 1.64)
        with mock.patch.object(C, "build_universe", lambda n, p, m: np.ones((T, N), bool)), \
                mock.patch.object(C, "hedge_returns", lambda p, m: np.zeros(T)), \
                mock.patch.object(C, "features_for", lambda *a: {"a": np.ones((T, N))}), \
                mock.patch.object(C, "backtest_daily", mock.Mock(side_effect=ValueError("bug"))), \
                self.assertRaises(ValueError):
            C.evaluate(fl, panel, 0, {"stat": ("2021-01-01", "2021-01-10")})


class TestEvaluatorV2(unittest.TestCase):
    def test_v2_is_independent_and_requires_declaration(self):
        from lab import candidates2 as C2
        self.assertNotIn("crypto_top200", C.CONSTANTS["crypto"]["universes"])     # v1 untouched (frozen lists)
        self.assertIn("crypto_top200", C2.CONSTANTS["crypto"]["universes"])
        self.assertIn("us_dv_top1000", C2.CONSTANTS["us"]["universes"])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "lab").mkdir()
            doc = {"list": "CR_C9", "market": "crypto", "anchor": "2021-01-01T00:00",
                   "K_prior_lists": {"lists": ["x"], "K": 8},
                   "entries": [{"id": "CR_C9-01", "kind": "gp", "key": "f:c_rho_180|rb42|q0.2|ls",
                                "universe": "crypto_top200", "gate_t": 1.0, "gate_days": ["2024-05-01", "2025-06-30"]}]}
            p = root / "lab" / "CANDIDATES_CR_C9.json"
            p.write_text(json.dumps(doc))
            led = mock.Mock()
            led.counts.return_value = {"windows_frozen": True, "windows_hash": "w" * 64}
            with mock.patch.object(C2, "REPO_ROOT", root), self.assertRaises(C2.Refusal):
                C2.compute_list(led, "CR_C9")                                       # no evaluator declaration
            doc["evaluator"] = "lab.candidates2"
            p.write_text(json.dumps(doc))
            with mock.patch.object(C2, "REPO_ROOT", root):
                fl = C2.compute_list(led, "CR_C9")
            self.assertEqual(fl.K_total, 9)
            self.assertTrue(fl.components["spec"].startswith("track_c2_crypto/"))


class TestDelistZero(unittest.TestCase):
    def test_only_delisting_rows_change(self):
        from lab import candidates2 as C2
        from lab.panel import Panel
        d = np.arange(np.datetime64("2018-01-01"), np.datetime64("2018-01-11"))
        d = d[np.is_busday(d)]
        T, N = d.size, 2
        close = np.full((T, N), 10.0)
        ret = np.full((T, N), 0.01)
        close[4:, 1] = np.nan
        ret[4, 1] = -0.30                    # delisting row
        ret[5:, 1] = np.nan
        p = Panel(dates=d, sids=["US:1:A", "US:2:B"], close=close, open=close.copy(), high=close.copy(),
                  low=close.copy(), volume=np.ones((T, N)), ret=ret, mcap=np.ones((T, N)),
                  tradable=np.ones((T, N), bool), snapshot_id="x")
        q = C2.delist_zero(p)
        self.assertEqual(q.ret[4, 1], 0.0)
        np.testing.assert_array_equal(np.delete(q.ret.ravel(), 4 * N + 1), np.delete(p.ret.ravel(), 4 * N + 1))
        self.assertEqual(q.meta["delist_variant"]["rows_set_to_zero"], 1)
        self.assertEqual(p.ret[4, 1], -0.30)  # original untouched
