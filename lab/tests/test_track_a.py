"""Tests for lab.track_a (pre-registered Track A runner).

Everything runs on a synthetic ``lab.panel.Panel`` (40 stocks + the hedge, business days 2008-01-01..2021-06-30)
with stand-in universe/hedge/signal functions injected through ``track_a.Deps``; the real ``lab.universe`` and
``lab.signals`` are never imported. Temp dirs only (``LAB_DATA_DIR`` and explicit ledger/windows paths); no network.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable
from unittest import mock

import numpy as np

from lab import ledger as L
from lab import track_a as T
from lab.backtest import garbage_like
from lab.panel import Panel

HEDGE = "US:HEDGE:QQQ"
SNAP = "ab12cd34" + "0" * 56
CUTOFF = np.datetime64("2020-12-31", "D")
WINDOWS_DOC = {
    "frozen": False,
    "markets": {"us": {
        "selection": ["2010-01-01", "2017-12-31"],
        "validation": ["2018-01-01", "2020-12-31"],
        "sealed": ["2021-01-01", "2026-11-27"],
        "budgets": {"validation_per_quarter": 20, "validation_lifetime": 60, "sealed_lifetime": 3},
    }},
}
RUN_PRELIM = ["run", "--stage", "prelim", "--market", "us", "--list", "US_V0"]
RUN_CONFIRM = ["run", "--stage", "confirm", "--market", "us", "--list", "US_V0"]
FREEZE = ["freeze", "--market", "us", "--list", "US_V0", "--freeze-windows"]


# --------------------------------------------------------------------------------------------- synthetic data
def make_full_panel(seed: int = 11, n: int = 40, bomb: bool = False) -> Panel:
    """Stocks with persistent per-stock drift (so a trailing-mean signal predicts later returns) + a hedge column.
    ``bomb=True`` replaces every row after 2020-12-31 with garbage (NaN, +-inf, 1e12, negatives)."""
    d = np.arange(np.datetime64("2008-01-01", "D"), np.datetime64("2021-06-30", "D") + 1)
    d = d[np.is_busday(d)]
    t_n = d.size
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0.0003, 0.010, t_n)
    beta = rng.uniform(0.7, 1.3, n)
    mu = rng.normal(0.0, 0.0008, n)
    r = beta[None, :] * mkt[:, None] + mu[None, :] + rng.normal(0.0, 0.012, (t_n, n))
    ret = np.column_stack([r, mkt])                       # last column = hedge
    ret[0] = np.nan
    close = 50.0 * np.cumprod(1.0 + np.nan_to_num(ret), axis=0)
    sids = [f"US:{i:010d}:COM" for i in range(n)] + [HEDGE]
    vol = np.full(close.shape, 1e6)
    mcap = np.full(close.shape, np.nan)
    mcap[1:] = close[:-1] * 1e7
    arrs = {"close": close, "open": close.copy(), "high": close.copy(), "low": close.copy(), "volume": vol,
            "ret": ret, "mcap": mcap, "tradable": np.ones(close.shape, dtype=bool)}
    if bomb:
        g = np.random.default_rng(99)
        after = d > CUTOFF
        for k, a in arrs.items():
            a[after] = garbage_like(a[after], g)
    return Panel(dates=d, sids=sids, snapshot_id=SNAP, meta={"delist_ret_perf": -0.3, "n_delist_returns": 0},
                 **arrs)


@dataclasses.dataclass(frozen=True)
class StandInSpec:
    id: str
    name: str
    sign: int
    speed: str
    fn: Callable[[Panel, np.ndarray], np.ndarray]


def planted(panel: Panel, mkt: np.ndarray) -> np.ndarray:
    """Trailing 126-row mean of returns (rows <= t): picks the persistent-drift winners."""
    r = np.nan_to_num(panel.ret, nan=0.0, posinf=0.0, neginf=0.0)
    c = np.cumsum(r, axis=0)
    out = np.full(r.shape, np.nan)
    out[126:] = (c[126:] - c[:-126]) / 126.0
    return out


def make_noise(seed: int) -> Callable[[Panel, np.ndarray], np.ndarray]:
    def noise(panel: Panel, mkt: np.ndarray) -> np.ndarray:
        rows = (panel.dates - np.datetime64("2000-01-01", "D")).astype(np.int64)  # depends on the date only
        out = np.empty((panel.T, panel.N))
        for i, k in enumerate(rows):
            out[i] = np.random.default_rng([seed, int(k)]).normal(size=panel.N)
        return out
    return noise


def make_registry(with_planted: bool = True) -> dict:
    specs = [StandInSpec("H01", "planted_drift", +1, "slow", planted)] if with_planted else []
    for i, (sign, speed) in enumerate([(+1, "slow"), (-1, "fast"), (+1, "fast"), (-1, "slow"), (+1, "slow")]):
        hid = f"H{i + 2:02d}"
        specs.append(StandInSpec(hid, f"noise_{i}", sign, speed, make_noise(1000 + i)))
    return {s.id: s for s in specs}


def hypotheses_md(registry: dict) -> str:
    rows = "\n".join(f"| {s.id} | {s.name} | stand-in | {'+' if s.sign > 0 else '−'} | {s.speed} | test |"
                     for s in registry.values())
    return ("# stand-in list\n\n| ID | Name | Definition | Sign | Speed | Source |\n|---|---|---|---|---|---|\n"
            + rows + "\n")


class Recorder:
    """Stand-in universe/hedge/compute that record every date they were shown."""

    def __init__(self, registry: dict) -> None:
        self.registry = registry
        self.max_seen: dict[str, np.datetime64] = {}
        self.calls: dict[str, int] = {"compute": 0, "universe": 0, "hedge": 0}
        self.fail_compute = False

    def _see(self, what: str, panel: Panel) -> None:
        self.calls[what] += 1
        m = np.asarray(panel.dates).max()
        self.max_seen[what] = max(self.max_seen.get(what, m), m)

    def universe(self, panel: Panel, *, n: int, refresh: int, min_history: int, exclude_sids=(),
                 **screen) -> np.ndarray:
        self._see("universe", panel)
        hist = np.cumsum(np.isfinite(panel.close), axis=0)
        u = np.isfinite(panel.close) & (hist >= min_history)
        for s in exclude_sids:
            if s in panel.sids:
                u[:, panel.sids.index(s)] = False
        return u

    def hedge(self, panel: Panel) -> np.ndarray:
        self._see("hedge", panel)
        h = panel.ret[:, panel.sids.index(HEDGE)].astype(float)
        out = np.where(np.isnan(h), 0.0, h)
        return out

    def compute(self, panel: Panel, spec_id: str, mkt_ret: np.ndarray) -> np.ndarray:
        self._see("compute", panel)
        if self.fail_compute:
            raise RuntimeError("planted failure after authorisation")
        assert mkt_ret.shape == (panel.T,)
        spec = self.registry[spec_id]
        out = spec.sign * np.asarray(spec.fn(panel, mkt_ret), dtype=float)
        out[:, panel.sids.index(HEDGE)] = np.nan
        out[~np.isfinite(out)] = np.nan
        return out


class Env:
    """One isolated lab: temp data dir, windows file, ledger, stand-in hypotheses file and dependencies."""

    def __init__(self, root: Path, *, panel: Panel, grade: str = "survivors_only", registry: dict | None = None
                 ) -> None:
        self.root = root
        self.registry = registry if registry is not None else make_registry()
        self.windows = root / "windows.json"
        self.windows.write_text(json.dumps(WINDOWS_DOC), encoding="utf-8")
        self.db = root / "lab_data" / "lab_ledger.sqlite"
        self.ledger = L.Ledger(self.db, self.windows, grade)
        self.hyp_dir = root / "hyp"
        self.hyp_dir.mkdir()
        self.hyp_file = self.hyp_dir / "HYPOTHESES_US_V0.md"
        self.hyp_file.write_bytes(hypotheses_md(self.registry).encode("utf-8"))
        self.fingerprint = "fp-standin-1"
        self.rec = Recorder(self.registry)
        self.panel = panel
        self.manifest_changed: list[str] = []
        self.grade = grade
        self.deps = T.Deps(
            ledger=self.ledger, build_panel=lambda: self.panel, verify_manifest=lambda: list(self.manifest_changed),
            read_manifest=lambda: {"snapshot_id": SNAP, "data_grade": self.grade},
            universe_fn=self.rec.universe, hedge_fn=self.rec.hedge,
            universe_meta_fn=lambda p, u: {"members_mean": float(u.sum(axis=1).mean()), "n_rows": int(p.T)},
            hedge_sid=HEDGE, registry=self.registry, rebalance={"slow": 21, "fast": 5},
            compute_fn=self.rec.compute, fingerprint_fn=lambda: self.fingerprint,
            code_version_fn=lambda: {"code_commit": "c" * 40, "code_dirty_lab": True},
            hypotheses_dir=self.hyp_dir, report_dir=root / "lab_data" / "reports")

    def cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"LAB_DATA_DIR": str(self.root / "lab_data")}), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = T.run_command(argv, self.deps)
        return code, out.getvalue(), err.getvalue()

    def counts(self) -> dict:
        return self.ledger.counts("us")


class TempTest(unittest.TestCase):
    def new_env(self, **kw) -> Env:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        kw.setdefault("panel", make_full_panel())
        return Env(Path(td.name), **kw)


# --------------------------------------------------------------------------------------------- end to end
class TestPrelimEndToEnd(unittest.TestCase):
    """One clean and one bombed full run (run once; the backtest loop is pure Python)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tds = [tempfile.TemporaryDirectory() for _ in range(2)]
        cls.clean = Env(Path(cls._tds[0].name), panel=make_full_panel())
        cls.bombed = Env(Path(cls._tds[1].name), panel=make_full_panel(bomb=True))
        cls.out = {}
        for name, env in (("clean", cls.clean), ("bombed", cls.bombed)):
            f = env.cli(FREEZE)
            r = env.cli(RUN_PRELIM)
            cls.out[name] = (f, r)
        cls.list_hash = cls.clean.ledger.get_spec("track_a_us", "V0")["sha256"]
        paths = sorted((cls.clean.root / "lab_data" / "reports").glob("*.json"))
        cls.report = json.loads(paths[0].read_text(encoding="utf-8")) if paths else None
        cls.report_paths = paths

    @classmethod
    def tearDownClass(cls) -> None:
        for td in cls._tds:
            td.cleanup()

    def test_runs_succeeded(self):
        for name, ((fc, fo, fe), (rc, ro, re_)) in self.out.items():
            with self.subTest(name):
                self.assertEqual(fc, 0, fe)
                self.assertIn(self.list_hash, fo)
                self.assertEqual(rc, 0, re_)
        self.assertEqual(len(self.report_paths), 1)
        self.assertEqual(self.report_paths[0].name, f"track_a_us_V0_prelim_{SNAP[:8]}.json")
        self.assertTrue((self.clean.root / "lab_data" / "reports" / f"track_a_us_V0_prelim_{SNAP[:8]}.md").exists())

    def test_planted_passes_noise_fails(self):
        h = self.report["hypotheses"]
        self.assertTrue(h["H01"]["verdict"]["passed"], h["H01"]["lh"])
        self.assertGreater(h["H01"]["lh"]["t"], self.report["t_threshold"])
        for hid in ("H02", "H03", "H04", "H05", "H06"):
            with self.subTest(hid):
                self.assertFalse(h[hid]["verdict"]["passed"], h[hid]["lh"])
        self.assertEqual(self.report["passed_ids"], ["H01"])
        self.assertEqual(self.report["K"], 6)
        self.assertAlmostEqual(self.report["t_threshold"], 2.394, places=3)

    def test_exactly_one_validation_read(self):
        for env in (self.clean, self.bombed):
            r = env.counts()["reads"]
            self.assertEqual(r["validation"]["total"], 1)
            self.assertEqual(r["validation"]["closed"], 1)
            self.assertEqual(r["validation"]["passed"], 1)
            self.assertEqual(r["sealed"]["total"], 0)
        rows = self.clean.ledger.reads_for_spec("us", self.list_hash)
        self.assertEqual([(x["window"], x["purpose"]) for x in rows], [("validation", "track_a_prelim")])
        self.assertEqual(rows[0]["released_range"]["include_selection"], True)
        self.assertEqual(rows[0]["code_commit"], "c" * 40)
        self.assertEqual(rows[0]["snapshot_id"], SNAP)
        self.assertEqual(rows[0]["result"]["passed_ids"], ["H01"])

    def test_no_row_after_cutoff_reached_research_code(self):
        for env in (self.clean, self.bombed):
            for what in ("compute", "universe", "hedge"):
                with self.subTest(what=what):
                    self.assertGreater(env.rec.calls[what], 0)
                    self.assertLessEqual(env.rec.max_seen[what], CUTOFF)

    def test_bombs_after_cutoff_do_not_change_results(self):
        rep_b = json.loads(sorted((self.bombed.root / "lab_data" / "reports").glob("*.json"))[0]
                           .read_text(encoding="utf-8"))
        self.assertEqual(rep_b["hypotheses"], self.report["hypotheses"])
        self.assertEqual(rep_b["passed_ids"], self.report["passed_ids"])
        self.assertEqual(rep_b["list_hash"], self.report["list_hash"])
        self.assertTrue(np.isnan(self.bombed.panel.close[-1]).any() or np.isinf(self.bombed.panel.ret[-1]).any()
                        or np.abs(self.bombed.panel.ret[-50:]).max() > 1)  # the bombs really are there

    def test_results_trimmed_to_evaluation_period(self):
        self.assertEqual((self.report["eval_start"], self.report["eval_end"]), ("2010-01-01", "2020-12-31"))
        self.assertEqual(self.report["window"], "validation")
        self.assertTrue(self.report["include_selection"])
        for hid, h in self.report["hypotheses"].items():
            for mode in ("lh", "ls"):
                with self.subTest(hid=hid, mode=mode):
                    self.assertGreaterEqual(h[mode]["first_date"], "2010-01-01")
                    self.assertLessEqual(h[mode]["last_date"], "2020-12-31")
                    self.assertEqual([y["year"] for y in h[mode]["yearly"]], list(range(2010, 2021)))
        with np.load(self.report_paths[0].with_name(self.report_paths[0].stem + "_daily.npz")) as z:
            dates = z["dates"].astype("datetime64[D]")
            self.assertEqual(dates.min(), np.datetime64("2010-01-01"))
            self.assertEqual(dates.max(), CUTOFF)
            self.assertEqual(z["H01__lh__x1__net"].shape, dates.shape)

    def test_report_contents(self):
        r = self.report
        self.assertEqual(r["snapshot_id"], SNAP)
        self.assertEqual(r["list_hash"], self.list_hash)
        self.assertEqual(r["code_commit"], "c" * 40)
        self.assertTrue(r["code_dirty_lab"])
        self.assertEqual(r["data_grade"], "survivors_only")
        self.assertEqual(r["parameters"]["universe"]["n"], 300)
        self.assertEqual(r["parameters"]["cost_stress_mult"], 2.0)
        self.assertIn("remaining", r["ledger_counts"])
        self.assertIn("universe_meta", r)
        self.assertNotIn("n_delist_returns", r["panel"])  # full-history counts are withheld
        for k in ("sharpe", "t", "sharpe_ci95", "positive_year_share", "turnover_mean", "n_long_mean",
                  "sharpe_cost_stress", "sharpe_from_sub_start", "t_from_sub_start"):
            self.assertIn(k, r["hypotheses"]["H01"]["lh"])
            self.assertIn(k, r["hypotheses"]["H01"]["ls"])
        ci = r["hypotheses"]["H01"]["lh"]["sharpe_ci95"]
        self.assertLess(ci[0], r["hypotheses"]["H01"]["lh"]["sharpe"])
        md = self.report_paths[0].with_suffix(".md").read_text(encoding="utf-8")
        self.assertIn(T.SURVIVORS_BANNER, md)
        self.assertIn("2010-01-01 ~ 2020-12-31", md)
        self.assertIn("| H01 | planted_drift |", md)
        self.assertIn("t값", md)
        self.assertIn("통과 (확인 필요)", md)
        self.assertIn("탈락", md)

    def test_trials_recorded_per_hypothesis_and_mode(self):
        c = self.clean.counts()
        self.assertEqual(c["trials"]["by_track_family"], {"A": {h: 2 for h in ("H01", "H02", "H03", "H04", "H05",
                                                                             "H06")}})

    def test_zz_second_run_and_confirm_refusal(self):
        env = self.clean
        n_compute = env.rec.calls["compute"]
        code, out, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, 0, err)
        self.assertIn("already ran", out)
        self.assertEqual(env.rec.calls["compute"], n_compute)           # not recomputed
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 1)  # no read charged
        # a deleted report is regenerated from the ledger record, still without a read
        md = self.report_paths[0].with_suffix(".md")
        md.unlink()
        code, out, _ = env.cli(RUN_PRELIM)
        self.assertEqual(code, 0)
        self.assertTrue(md.exists())
        self.assertIn(T.SURVIVORS_BANNER, md.read_text(encoding="utf-8"))
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 1)
        # confirm is disabled for this list (separate protocol later): refused, no sealed budget spent
        code, out, err = env.cli(RUN_CONFIRM)
        self.assertEqual(code, T.EXIT_REFUSED, out + err)
        self.assertIn("confirm stage is disabled", err + out)
        self.assertEqual(env.counts()["reads"]["sealed"]["total"], 0)
        self.assertEqual(env.counts()["remaining"]["sealed_lifetime"], 3)
        self.assertEqual(env.rec.calls["compute"], n_compute)
        code, out, err = env.cli(["status", "--market", "us", "--list", "US_V0"])
        self.assertEqual(code, 0, err)
        self.assertIn("current files match", out)
        self.assertIn("stage prelim: read", out)
        self.assertIn("stage confirm: not run", out)


# ------------------------------------------------------------------------------------------------ refusals
class TestRefusals(TempTest):
    def test_run_before_freeze_refused(self):
        env = self.new_env()
        code, out, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("not frozen", err)
        env.ledger.freeze_windows("us")  # windows frozen but list not frozen: still refused
        code, out, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("freeze --market us --list US_V0", err)
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 0)
        self.assertEqual(env.rec.calls["compute"], 0)

    def test_freeze_needs_frozen_windows(self):
        env = self.new_env()
        code, _, err = env.cli(["freeze", "--market", "us", "--list", "US_V0"])
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("--freeze-windows", err)
        self.assertIsNone(env.ledger.get_spec("track_a_us", "V0"))
        self.assertFalse(env.counts()["windows_frozen"])
        code, out, _ = env.cli(FREEZE)
        self.assertEqual(code, 0)
        h = env.ledger.get_spec("track_a_us", "V0")["sha256"]
        self.assertEqual(out.strip().splitlines()[-1], h)
        code, out, _ = env.cli(FREEZE)  # unchanged: no-op
        self.assertEqual(code, 0)
        self.assertIn("already frozen", out)
        body = json.loads(env.ledger.get_spec("track_a_us", "V0")["body"])
        self.assertEqual(set(body["components"]), {"hash_version", "list", "spec", "hypotheses_file_sha256",
                                                   "registry_fingerprint", "portfolio_sha256", "windows_sha256"})
        env.fingerprint = "fp-standin-2"
        code, _, err = env.cli(FREEZE)  # a changed list cannot be re-frozen under the same version
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("registry_fingerprint", err)

    def test_changed_hypotheses_file_refused(self):
        env = self.new_env()
        self.assertEqual(env.cli(FREEZE)[0], 0)
        env.hyp_file.write_bytes(env.hyp_file.read_bytes() + b"\nedited after freezing\n")
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("hypotheses_file_sha256", err)
        self.assertNotIn("registry_fingerprint", err)
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 0)
        self.assertEqual(env.rec.calls["compute"], 0)

    def test_changed_registry_fingerprint_refused(self):
        env = self.new_env()
        self.assertEqual(env.cli(FREEZE)[0], 0)
        env.fingerprint = "fp-standin-2"
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("registry_fingerprint", err)
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 0)

    def test_changed_portfolio_constants_refused(self):
        env = self.new_env()
        self.assertEqual(env.cli(FREEZE)[0], 0)
        orig = T.portfolio_constants
        with mock.patch.object(T, "portfolio_constants", lambda rb, hs: {**orig(rb, hs), "q": 0.25}):
            code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("portfolio_sha256", err)

    def test_registry_and_table_must_agree(self):
        env = self.new_env()
        env.hyp_file.write_bytes(env.hyp_file.read_bytes().replace(b"| H02 | noise_0 | stand-in | + | slow |",
                                                                   b"| H02 | noise_0 | stand-in | + | fast |"))
        code, _, err = env.cli(FREEZE)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("H02", err)
        self.assertIsNone(env.ledger.get_spec("track_a_us", "V0"))

    def test_manifest_mismatch_refused_before_read(self):
        env = self.new_env()
        self.assertEqual(env.cli(FREEZE)[0], 0)
        env.manifest_changed = ["bars/US%3A0000000001%3ACOM.parquet"]
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("manifest", err)
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 0)
        env.manifest_changed = []
        env.grade = "pit"  # manifest grade disagrees with the ledger's grade
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("data grade", err)
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 0)

    def test_missing_store_refused_before_read(self):
        from lab.panel import PanelError
        from lab.store import StoreError
        env = self.new_env()
        self.assertEqual(env.cli(FREEZE)[0], 0)

        def no_manifest():
            raise StoreError("manifest not found")
        env.deps.verify_manifest = no_manifest
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("manifest cannot be verified", err)
        env.deps.verify_manifest = lambda: []

        def bad_build():
            raise PanelError("no securities")
        env.deps.build_panel = bad_build
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("cannot build the panel", err)
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 0)

    def test_report_failure_after_close_is_recoverable(self):
        env = self.new_env()
        self.assertEqual(env.cli(FREEZE)[0], 0)
        with mock.patch.object(T, "_write_reports", side_effect=OSError("disk full")):
            code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_ERROR)
        self.assertIn("was closed with its result", err)
        r = env.counts()["reads"]["validation"]
        self.assertEqual((r["total"], r["closed"]), (1, 1))
        code, out, err = env.cli(RUN_PRELIM)  # regenerates json/md from the ledger, no read
        self.assertEqual(code, 0, err)
        self.assertIn("regenerated", out)
        stem = f"track_a_us_V0_prelim_{SNAP[:8]}"
        rep = json.loads((env.root / "lab_data" / "reports" / f"{stem}.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["passed_ids"], ["H01"])
        self.assertTrue(rep["regenerated_from_ledger"])
        self.assertIn(T.SURVIVORS_BANNER, (env.root / "lab_data" / "reports" / f"{stem}.md").read_text(
            encoding="utf-8"))
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 1)

    def test_hedge_gap_refused_before_read(self):
        p = make_full_panel()
        ret = p.ret.copy()
        ret[600:610, p.sids.index(HEDGE)] = np.nan
        env = self.new_env(panel=dataclasses.replace(p, ret=ret))
        env.deps.hedge_fn = lambda panel: panel.ret[:, panel.sids.index(HEDGE)].astype(float)  # no NaN fill
        self.assertEqual(env.cli(FREEZE)[0], 0)
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("hedge return is missing", err)
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 0)

    def test_snapshot_mismatch_refused_before_read(self):
        env = self.new_env(panel=dataclasses.replace(make_full_panel(), snapshot_id="other"))
        self.assertEqual(env.cli(FREEZE)[0], 0)
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("snapshot", err)
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 0)

    def test_crash_after_authorisation_keeps_the_read(self):
        env = self.new_env()
        self.assertEqual(env.cli(FREEZE)[0], 0)
        env.rec.fail_compute = True
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, T.EXIT_ERROR)
        self.assertIn("stays recorded", err)
        self.assertIn("planted failure", err)
        r = env.counts()["reads"]["validation"]
        self.assertEqual((r["total"], r["released"], r["unclosed"]), (1, 1, 1))
        env.rec.fail_compute = False
        code, _, err = env.cli(RUN_PRELIM)  # once per stage: refused, no second read
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("never closed", err)
        self.assertEqual(env.counts()["reads"]["validation"]["total"], 1)

    def test_confirm_refused_without_prelim_or_without_pass(self):
        with mock.patch.object(T, "portfolio_constants", confirm_enabled_constants):
            self._confirm_refused_without_prelim_or_without_pass()

    def test_confirm_refused_on_survivors_data_when_enabled(self):
        with mock.patch.object(T, "portfolio_constants", confirm_enabled_constants):
            env = self.new_env()
            self.assertEqual(env.cli(FREEZE)[0], 0)
            self.assertEqual(env.cli(RUN_PRELIM)[0], 0)
            code, out, err = env.cli(RUN_CONFIRM)
            self.assertEqual(code, T.EXIT_DATA_GRADE, out + err)
            self.assertIn("DataGradeError", err + out)
            self.assertEqual(env.counts()["reads"]["sealed"]["total"], 0)

    def _confirm_refused_without_prelim_or_without_pass(self):
        env = self.new_env(registry={k: v for k, v in make_registry().items() if k != "H01"})
        self.assertEqual(env.cli(FREEZE)[0], 0)
        code, _, err = env.cli(RUN_CONFIRM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("run --stage prelim first", err)
        self.assertEqual(env.cli(RUN_PRELIM)[0], 0)
        code, _, err = env.cli(RUN_CONFIRM)
        self.assertEqual(code, T.EXIT_REFUSED)
        self.assertIn("no hypothesis passed", err)
        self.assertEqual(env.counts()["reads"]["sealed"]["total"], 0)


def confirm_enabled_constants(rb, hs):
    """The real constants with the confirm stage switched on (exercises the sealed code path in tests)."""
    c = _ORIG_PORTFOLIO_CONSTANTS(rb, hs)
    ev = dict(c["evaluation"], confirm_enabled=True, confirm_warmup_days=L.MAX_WARMUP_DAYS)
    return {**c, "evaluation": ev}


_ORIG_PORTFOLIO_CONSTANTS = T.portfolio_constants


class TestConfirmOnPit(TempTest):
    def test_confirm_runs_on_pit_data(self):
        with mock.patch.object(T, "portfolio_constants", confirm_enabled_constants):
            self._confirm_runs_on_pit_data()

    def test_confirm_disabled_by_default_on_pit(self):
        env = self.new_env(grade="pit")
        self.assertEqual(env.cli(FREEZE)[0], 0)
        self.assertEqual(env.cli(RUN_PRELIM)[0], 0)
        code, out, err = env.cli(RUN_CONFIRM)
        self.assertEqual(code, T.EXIT_REFUSED, out + err)
        self.assertEqual(env.counts()["reads"]["sealed"]["total"], 0)

    def _confirm_runs_on_pit_data(self):
        # Exercises the sealed path (never reachable on survivors-only data): one sealed read, clusters = passed ids.
        env = self.new_env(grade="pit")
        self.assertEqual(env.cli(FREEZE)[0], 0)
        code, _, err = env.cli(RUN_PRELIM)
        self.assertEqual(code, 0, err)
        self.assertLessEqual(env.rec.max_seen["compute"], CUTOFF)  # prelim never sees sealed rows, even on pit
        code, out, err = env.cli(RUN_CONFIRM)
        self.assertEqual(code, 0, err)
        c = env.counts()
        self.assertEqual(c["reads"]["sealed"]["total"], 1)
        self.assertEqual(c["reads"]["sealed"]["closed"], 1)
        rows = env.ledger.reads_for_spec("us", env.ledger.get_spec("track_a_us", "V0")["sha256"], "sealed")
        self.assertEqual(rows[0]["clusters"], ["H01"])
        rep = json.loads(Path(rows[0]["result"]["report_paths"]["json"]).read_text(encoding="utf-8"))
        self.assertEqual((rep["stage"], rep["eval_start"], rep["eval_end"]), ("confirm", "2021-01-01", "2026-11-27"))
        self.assertEqual(rep["hypothesis_ids_evaluated"], ["H01"])
        self.assertGreaterEqual(rep["hypotheses"]["H01"]["lh"]["first_date"], "2021-01-01")
        self.assertEqual(c["banned_clusters"], 0 if rows[0]["passed"] else 1)
        self.assertEqual(env.cli(RUN_CONFIRM)[0], 0)  # second confirm: shows the stored result, no read
        self.assertEqual(env.counts()["reads"]["sealed"]["total"], 1)


# ------------------------------------------------------------------------------------------------- units
class TestUnits(unittest.TestCase):
    def test_verdict_nan_fails(self):
        p = T.portfolio_constants({"slow": 21, "fast": 5}, HEDGE)
        good = {"t": 3.0, "sharpe_cost_stress": 0.5, "positive_year_share": 0.7}
        self.assertTrue(T.verdict(good, 2.81, p)["passed"])
        for k, bad in (("t", float("nan")), ("t", None), ("t", 2.8), ("sharpe_cost_stress", 0.0),
                       ("positive_year_share", 0.59), ("positive_year_share", float("nan"))):
            with self.subTest(k=k, bad=bad):
                self.assertFalse(T.verdict({**good, k: bad}, 2.81, p)["passed"])

    def test_list_id_and_table_parse(self):
        self.assertEqual(T.parse_list_id("us", "US_V0"), ("US_V0", "track_a_us", "V0"))
        for bad in ("KR_V0", "US-V0", "US_V", "us_V0"):
            with self.assertRaises(T.Refusal):
                T.parse_list_id("us", bad)
        real = (Path(T.__file__).resolve().parent / "HYPOTHESES_US_V0.md").read_text(encoding="utf-8")
        table = T.parse_hypothesis_table(real)
        self.assertEqual(sorted(table), [f"H{i:02d}" for i in range(1, 21)])
        self.assertEqual(table["H07"], {"name": "rev_5", "sign": -1, "speed": "fast"})
        self.assertEqual(table["H01"], {"name": "mom_12_1", "sign": 1, "speed": "slow"})

    def test_clean_json(self):
        out = T._clean_json({"a": np.float64("nan"), "b": (np.int64(2), np.bool_(True)), "c": np.array([1.5]),
                             "d": np.datetime64("2020-01-02")})
        self.assertEqual(out, {"a": None, "b": [2, True], "c": [1.5], "d": "2020-01-02"})
        json.dumps(out, allow_nan=False)

    def test_git_code_version(self):
        try:
            v = T.git_code_version()
        except T.Refusal as exc:
            self.skipTest(f"git not available: {exc}")
        self.assertRegex(v["code_commit"], r"^[0-9a-f]{40,64}$")
        self.assertIsInstance(v["code_dirty_lab"], bool)

    def test_cli_exposes_no_seams(self):
        import inspect
        self.assertEqual(list(inspect.signature(T.main).parameters), ["argv"])


if __name__ == "__main__":
    unittest.main()
