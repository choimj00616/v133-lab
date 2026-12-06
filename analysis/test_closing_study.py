#!/usr/bin/env python3
"""Synthetic tests for analysis/closing_study.py (no network, no server data).

Every path is a temp dir outside the repository; the run snapshots the repository tree before and
after and fails if any file in it was created, changed or deleted.

run (from the repo):  python -B analysis/test_closing_study.py      (~20-40 s, compact summary)
"""
import contextlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
import warnings

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
warnings.simplefilter("ignore", RuntimeWarning)          # nan-mean of empty slices inside feats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import closing_study as cs  # noqa: E402


def repo_snapshot():
    out = {}
    for dp, dn, fns in os.walk(cs.REPO):
        dn[:] = [d for d in dn if d != ".git"]
        for fn in fns:
            fp = os.path.join(dp, fn)
            try:
                st = os.stat(fp)
                out[fp] = (st.st_size, st.st_mtime_ns)
            except OSError:
                pass
    return out


REPO_BEFORE = repo_snapshot()
ROOT = tempfile.mkdtemp(prefix="closing_study_test_")
PATHS = cs.resolve_paths(ROOT)
M = cs.setup(PATHS, "4h")                       # imports mh with EVO_BASE etc. under ROOT
C, B, FL, PN, V = M.C, M.B, M.FL, M.PN, M.V
H = 3_600_000
DAY = cs.DAY_MS
START_MS = 1735689600000                         # 2025-01-01 00:00 UTC
END_MS = 1797465600000                           # 2026-12-17 00:00 UTC (H2 = 31 days)
NOW_FINAL = END_MS + 2 * H                       # a "now" after 2026-12-15 with fresh data
REPORT = {}


def real_spec(review=True):
    with open(cs.SPEC_PATH, encoding="utf-8") as f:
        s = json.load(f)
    if review:
        s["owner_review"] = {"name": "test", "date": "2026-11-22"}
    return s


def small_spec():
    """B1 + its four components only."""
    s = real_spec()
    s["candidates"] = [c for c in s["candidates"] if c["group"] != "legacy"]
    s["multiplicity"]["m"] = len(s["candidates"])
    return s


def lane_spec(lane="4h"):
    s = real_spec()
    s["candidates"] = [c for c in s["candidates"] if c["lane"] == lane]
    s["multiplicity"]["m"] = len(s["candidates"])
    return s


def synth_panel(seed=0, N=40, carry_edge=0.0, T_end=END_MS):
    """Calendar 4h panel 2025-01-01 .. T_end (crosses H2).  ``carry_edge``: per-name persistent
    funding level sd (per bar); 0 = no edge anywhere (pure noise)."""
    rng = np.random.default_rng(seed)
    ts = np.arange(START_MS + C.BAR_MS, T_end + 1, C.BAR_MS, dtype=np.int64)
    T = len(ts)
    mkt = rng.normal(0, 0.008, T)
    r = 0.6 * mkt[:, None] + rng.normal(0, 0.012, (T, N))
    close = np.exp(np.cumsum(r, 0) + rng.normal(0, 1, N)[None, :]).astype(np.float32)
    xret = np.full((T, N), np.nan, np.float32)
    xret[1:] = close[1:] / close[:-1] - 1
    if carry_edge > 0:
        lvl = np.zeros((T, N))
        lvl[0] = rng.normal(0, carry_edge, N)
        for t in range(1, T):
            lvl[t] = 0.998 * lvl[t - 1] + math.sqrt(1 - 0.998 ** 2) * rng.normal(0, carry_edge, N)
        fund = lvl.astype(np.float32)
    else:
        fund = rng.normal(0, 1e-5, (T, N)).astype(np.float32)
    a = {"close": close, "high": close * 1.01, "low": close * 0.99,
         "turnover": rng.uniform(5e7, 2e8, (T, N)).astype(np.float32),
         "rv": np.full((T, N), 1e-4, np.float32), "xpx": close.copy(), "xret": xret, "fund": fund,
         "fund_last": fund.copy(), "fund_sig": fund.copy(),
         "oi": np.exp(rng.normal(15, 0.2, (T, N))).astype(np.float32),
         "prem": rng.normal(0, 5e-4, (T, N)).astype(np.float32), "spx": close * np.float32(1.0002)}
    rank = np.tile(np.arange(N, dtype=np.int32), (T, 1))
    age = np.tile(np.arange(T, dtype=np.int32)[:, None] + 10_000, (1, N))
    syms = ["BTCUSDT"] + [f"S{i:02d}USDT" for i in range(1, N)]
    return PN.Panel(ts, syms, a, rank, age, spot_first_ms=np.full(N, START_MS - 400 * DAY, np.int64),
                    info={"univ": int(C.UNIVERSE_TOP)})


def perturb_after_h2(p, seed=99):
    """A copy of ``p`` with absurd values in every row whose execution is after H2."""
    q = PN.Panel(p.ts.copy(), list(p.symbols), {k: np.array(v, copy=True) for k, v in p.a.items()},
                 p.liq_rank.copy(), p.age_bars.copy(), spot_first_ms=p.spot_first_ms.copy(),
                 info=dict(p.info))
    rng = np.random.default_rng(seed)
    bad = np.asarray(q.ts, np.int64) + C.EXEC_MS > cs.H2_START_MS
    n = int(bad.sum())
    assert n > 30
    for k in ("close", "xpx", "high", "low"):
        q.a[k][bad] = rng.uniform(1, 1e4, (n, q.N)).astype(np.float32)
    q.a["xret"][bad] = rng.normal(0, 0.5, (n, q.N)).astype(np.float32)
    for k in ("fund", "fund_last", "fund_sig", "prem"):
        q.a[k][bad] = rng.normal(0, 0.01, (n, q.N)).astype(np.float32)
    q.a["oi"][bad] = rng.uniform(1, 1e9, (n, q.N)).astype(np.float32)
    q.a["turnover"][bad] = rng.uniform(0, 1e9, (n, q.N)).astype(np.float32)
    q.liq_rank[bad] = rng.permutation(np.tile(np.arange(q.N, dtype=np.int32), (n, 1)).T).T
    q.gone_ms = np.full(q.N, cs.H2_START_MS + 3 * DAY, np.int64)
    return q


def run_quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **k)


def frozen_root(prefix, spec, check_sources=True):
    """A study root under ROOT with ``spec`` frozen (+ its history-dir marker)."""
    root = tempfile.mkdtemp(prefix=prefix, dir=ROOT)
    paths = cs.resolve_paths(root)
    f = os.path.join(root, "spec.json")
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(spec, fh)
    if check_sources:
        cs.freeze(paths, f, apply=True, M=M)
    else:                                   # a reduced spec does not match the generator
        orig = cs.validate_spec
        cs.validate_spec = lambda s, M=None, check_sources=True: orig(s, M=M, check_sources=False)
        try:
            cs.freeze(paths, f, apply=True, M=M)
        finally:
            cs.validate_spec = orig
    return root, paths


# ------------------------------------------------------------------ raw history (parquet) helpers
def write_hist(hist, seed=0, n_live=33, h2_scale=None, end_ms=END_MS):
    """Hourly kline_60 / funding / oi_60 / premium_60 parquet like mh.histfetch writes, 2025-01-01 ..
    end_ms, plus one symbol delisted long before H2 (klines end 2025-09-01, only in instruments_hist).
    ``h2_scale``: change every raw row at/after H2 (prices, turnover, funding, OI, premium), close
    L05USDT inside H2 (klines stop, status Closed, gone from today's list) and list a new symbol
    LATEUSDT inside H2 - the data before H2 is byte-identical in both variants."""
    rng = np.random.default_rng(seed)
    prng = np.random.default_rng(seed + 1000)      # separate stream: perturbing never shifts the base data
    for sub in ("kline_60", "funding", "oi_60", "premium_60"):
        os.makedirs(os.path.join(hist, sub), exist_ok=True)
    ts_open = np.arange(START_MS, end_ms, H, dtype=np.int64)
    K = len(ts_open)
    syms = ["BTCUSDT"] + [f"L{i:02d}USDT" for i in range(1, n_live)] + ["DEADUSDT", "LATEUSDT"]
    mkt = rng.normal(0, 0.003, K)
    h2_close_l05 = cs.H2_START_MS + 5 * DAY
    for j, s in enumerate(syms):
        # every random draw has full length whatever the variant, so the streams never shift
        c = 100 * np.exp(np.cumsum(0.6 * mkt + rng.normal(0, 0.005, K)))
        turn = rng.uniform(1e6, 5e6, K) * (1 + j % 7)
        oi = np.exp(rng.normal(15, 0.2, K))
        pr = rng.normal(0, 5e-4, K)
        fmask = (ts_open % (8 * H)) == 0
        rate_all = rng.normal(1e-4, 2e-4, K)
        pert = [prng.uniform(0.2, 5.0, K), prng.uniform(0.01, 100, K), prng.uniform(0.01, 100, K),
                prng.normal(0, 0.05, K), prng.uniform(-50, 50, K)]
        keep = np.ones(K, bool)
        if s == "DEADUSDT":
            keep = ts_open < 1756684800000           # 2025-09-01
        if s == "LATEUSDT":
            if h2_scale is None:
                continue                              # does not exist in the unperturbed variant
            keep = ts_open >= cs.H2_START_MS + 2 * DAY
        if s == "L05USDT" and h2_scale is not None:
            keep = ts_open < h2_close_l05
        if h2_scale is not None:
            hm = (ts_open + H) >= cs.H2_START_MS          # every hour closing at/after H2
            c = np.where(hm, c * pert[0], c)
            turn = np.where(hm, turn * pert[1], turn)
            oi = np.where(hm, oi * pert[2], oi)
            pr = np.where(hm, pr + pert[3], pr)
            rate_all = np.where(ts_open + 8 * H >= cs.H2_START_MS, rate_all * pert[4], rate_all)
        fk = keep & fmask
        fts, rate = ts_open[fk] + 8 * H, rate_all[fk]
        tso, c, turn, oi, pr = ts_open[keep], c[keep], turn[keep], oi[keep], pr[keep]
        pd.DataFrame({"ts": tso, "open": c, "high": c * 1.002, "low": c * 0.998, "close": c,
                      "volume": np.ones(len(c)), "turnover": turn}).to_parquet(
            os.path.join(hist, "kline_60", f"{s}.parquet"), index=False)
        pd.DataFrame({"ts": fts, "rate": rate}).to_parquet(os.path.join(hist, "funding", f"{s}.parquet"), index=False)
        pd.DataFrame({"ts": tso, "oi": oi}).to_parquet(os.path.join(hist, "oi_60", f"{s}.parquet"), index=False)
        pd.DataFrame({"ts": tso, "open": pr, "high": pr, "low": pr, "close": pr}).to_parquet(
            os.path.join(hist, "premium_60", f"{s}.parquet"), index=False)
    closed = ["DEADUSDT"] + (["L05USDT"] if h2_scale is not None else [])
    live = [s for s in syms if s not in closed and (h2_scale is not None or s != "LATEUSDT")]
    pd.DataFrame({"symbol": live, "launch_ms": [START_MS - 400 * DAY] * len(live), "symbol_type": [""] * len(live),
                  "status": ["Trading"] * len(live), "turnover24h": np.arange(len(live), 0, -1) * 1.0,
                  "funding_interval_min": [480] * len(live)}).to_parquet(os.path.join(hist, "instruments.parquet"),
                                                                       index=False)
    pd.DataFrame({"symbol": closed, "launch_ms": [START_MS - 400 * DAY] * len(closed),
                  "funding_interval_min": [480] * len(closed), "status": ["Closed"] * len(closed),
                  "symbol_type": [""] * len(closed), "delivery_ms": [0] * len(closed),
                  "first_seen_ms": [end_ms] * len(closed), "last_seen_ms": [0] * len(closed),
                  "gone_ms": [end_ms] * len(closed)}).to_parquet(
        os.path.join(hist, "instruments_hist.parquet"), index=False)


def reset_hist():
    """Empty the history dir of this process (keeps nothing, not even study markers)."""
    shutil.rmtree(PATHS["hist"], ignore_errors=True)


def strip_volatile(out):
    out = json.loads(json.dumps(cs._clean(out), default=str))
    out.pop("generated_utc", None)
    out.pop("panel_file", None)
    return out


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = synth_panel(seed=1)
        cls.sealed = cs.seal_panel(M, cls.full)


# ================================================================== paths
class TestPaths(Base):
    def test_paths_never_in_repo(self):
        for k, v in PATHS.items():
            self.assertFalse(cs.inside(v, cs.REPO), (k, v))
        for what in ("HIST_DIR", "STATE_DIR", "LOG_DIR", "DB_PATH", "PANEL_CACHE", "BASE", "REPORT_DIR"):
            v = getattr(C, what)
            self.assertFalse(cs.inside(v, cs.REPO), (what, v))
            self.assertTrue(cs.inside(v, ROOT), (what, v))
        self.assertTrue(cs.inside(PN.SPOT_META, ROOT))
        self.assertFalse(cs.inside(cs.default_root(), cs.REPO))
        self.assertEqual(os.path.normcase(os.path.dirname(cs.default_root())),
                         os.path.normcase(os.path.dirname(cs.REPO)))         # <repo>/../closing_study
        for k, v in cs.study_env(PATHS, "4h").items():
            if k in ("EVO_BASE", "MH_STATE_DIR", "MH_DB", "MH_PANEL"):
                self.assertFalse(cs.inside(v, cs.REPO), k)
        self.assertEqual(int(cs.study_env(PATHS, "1h")["MH_CELL_BUDGET"]), cs.CELL_BUDGET_1H)
        for m in (cs.hist_marks(PATHS),) + cs.hist_marks(PATHS, "4h"):
            self.assertTrue(cs.inside(m, PATHS["hist"]))
        plan = cs.fetch_plan(PATHS, spec=real_spec(), M=M)
        self.assertNotIn("Set-Location \"" + cs.REPO, "\n".join(plan["commands"]))

    def test_root_inside_repo_or_server_refused(self):
        with self.assertRaises(cs.StudyError):
            cs.resolve_paths(os.path.join(cs.REPO, "closing_study"))
        with self.assertRaises(cs.StudyError):
            cs._atomic_write(os.path.join(cs.REPO, "reports", "x.json"), b"{}")
        with self.assertRaises(cs.StudyError):
            cs._write_once(os.path.join(cs.REPO, "x.claim"), b"{}")
        with self.assertRaises(cs.StudyError):
            cs.check_outside_repo("/opt/v133_evo/state")
        old = os.environ.get("CLOSING_STUDY_EVO_BASE")
        os.environ["CLOSING_STUDY_EVO_BASE"] = os.path.join(cs.REPO, "data")
        try:
            with self.assertRaises(cs.StudyError):
                cs.resolve_paths(tempfile.mkdtemp(dir=ROOT))
        finally:
            if old is None:
                os.environ.pop("CLOSING_STUDY_EVO_BASE")
            else:
                os.environ["CLOSING_STUDY_EVO_BASE"] = old

    def test_second_lane_in_same_process_refused(self):
        with self.assertRaises(cs.StudyError):
            cs.setup(PATHS, "1h")


# ================================================================== spec / freeze
class TestFreeze(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="cs_freeze_", dir=ROOT)
        self.paths = cs.resolve_paths(self.root)
        self.spec_file = os.path.join(self.root, "spec.json")

    def _write(self, s):
        with open(self.spec_file, "w", encoding="utf-8") as f:
            json.dump(s, f)

    def test_repo_spec_matches_generator(self):
        s = real_spec(review=False)
        g = cs.build_draft_spec()
        same = cs.canonical_bytes(s) == cs.canonical_bytes(g)
        if not same:
            diff = sorted(k for k in set(s) | set(g) if s.get(k) != g.get(k))
            self.fail(f"docs/prereg/CLOSING_STUDY_SPEC.json differs from build_draft_spec() in {diff}")
        cs.validate_spec(s, M=M)
        self.assertEqual(s["multiplicity"]["m"], len(s["candidates"]))
        self.assertTrue(s["h2_rule"]["descriptive_only"])
        REPORT["candidates"] = len(s["candidates"])

    def test_freeze_needs_review_and_is_dry_by_default(self):
        self._write(real_spec(review=False))
        with self.assertRaises(cs.StudyError):
            cs.freeze(self.paths, self.spec_file, M=M)
        with self.assertRaises(cs.StudyError):
            cs.freeze(self.paths, self.spec_file, M=M, owner="x")          # date missing
        r = cs.freeze(self.paths, self.spec_file, M=M, owner="coordinator", owner_date="2026-11-23")
        self.assertFalse(r["apply"])
        self.assertFalse(os.path.exists(cs.frozen_paths(self.paths)[0]))
        self.assertFalse(os.path.exists(cs.hist_marks(self.paths)))
        with self.assertRaises(cs.StudyError):
            cs.load_frozen(self.paths)
        self._write(real_spec())                                          # file says "test"
        with self.assertRaises(cs.StudyError):
            cs.freeze(self.paths, self.spec_file, M=M, owner="someone else", owner_date="2026-11-22")

    def test_freeze_hash_idempotent_and_refuses_edit(self):
        self._write(real_spec())
        r1 = cs.freeze(self.paths, self.spec_file, apply=True, M=M)
        spec, h = cs.load_frozen(self.paths)
        self.assertEqual(h, r1["spec_hash"])
        self.assertEqual(h, cs.sha256_hex(cs.canonical_bytes(spec)))
        self.assertFalse(spec["draft"])
        self.assertEqual(cs._read_mark(cs.hist_marks(self.paths)), h)
        r2 = cs.freeze(self.paths, self.spec_file, apply=True, M=M)
        self.assertTrue(r2["already_frozen"])
        s = real_spec()
        s["kill_rules"]["selection_sharpe_min"] = 1.2          # stricter but different
        self._write(s)
        with self.assertRaises(cs.IntegrityError):
            cs.freeze(self.paths, self.spec_file, apply=True, M=M)
        # a second root on the SAME history dir cannot freeze another spec
        other = tempfile.mkdtemp(prefix="cs_freeze2_", dir=ROOT)
        old = os.environ.get("CLOSING_STUDY_EVO_BASE")
        os.environ["CLOSING_STUDY_EVO_BASE"] = self.paths["evo_base"]
        try:
            p2 = cs.resolve_paths(other)
            self.assertEqual(p2["hist"], self.paths["hist"])
            with self.assertRaises(cs.IntegrityError):
                cs.freeze(p2, self.spec_file, apply=True, M=M)
        finally:
            if old is None:
                os.environ.pop("CLOSING_STUDY_EVO_BASE")
            else:
                os.environ["CLOSING_STUDY_EVO_BASE"] = old
        jp, _hp = cs.frozen_paths(self.paths)
        with open(jp, "rb") as f:
            body = f.read()
        with open(jp, "wb") as f:
            f.write(body.replace(b'"selection_sharpe_min":1.0', b'"selection_sharpe_min":0.5'))
        with self.assertRaises(cs.IntegrityError):
            cs.load_frozen(self.paths)

    def test_weaker_rules_or_changed_candidates_refused(self):
        muts = {
            "sharpe 0.5": lambda s: s["kill_rules"].__setitem__("selection_sharpe_min", 0.5),
            "folds 3": lambda s: s["kill_rules"].__setitem__("min_positive_folds", 3),
            "btc 0.5": lambda s: s["kill_rules"].__setitem__("btc_corr_max_abs", 0.5),
            "illiq 0.6": lambda s: s["kill_rules"].__setitem__("illiquid_share_max", 0.6),
            "stress 1.2": lambda s: s["kill_rules"].__setitem__("stress_kill_mult", 1.2),
            "h1 -2": lambda s: s["kill_rules"].__setitem__("h1_t_kill", -2.0),
            "cost x0.8": lambda s: s["cost"]["stress_mults"].append(0.8),
            "no x2": lambda s: s["cost"].__setitem__("stress_mults", [1.5]),
            "alpha 0.1": lambda s: s["multiplicity"].__setitem__("alpha", 0.1),
            "go legacy": lambda s: s["go_rule"]["supporting"].append("legacy_1h_3eb4e4a5"),
            "h2 lever": lambda s: s["h2_rule"].__setitem__("changes_decision", True),
            "h2 days": lambda s: s["h2_rule"].__setitem__("min_days", 10),
            "drop cand": lambda s: s["candidates"].pop(),
            "edit B1 comp": lambda s: s["candidates"][1]["genome"]["book"].__setitem__("q", 0.3),
            "final early": lambda s: s["windows"]["h2"].__setitem__("final_not_before_ms", cs.H2_START_MS),
            "sel end": lambda s: s["windows"]["selection"].__setitem__("end_ms_exclusive", cs.H2_START_MS),
        }
        for name, mut in muts.items():
            s = real_spec()
            mut(s)
            with self.assertRaises(cs.StudyError, msg=name):
                cs.validate_spec(s, M=M)

    def test_legacy_selection_rule(self):
        leg = cs.legacy_candidates()
        keys = [c["key"] for c in leg]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertIn("3eb4e4a577c581e0", keys)                     # the only promoted genome
        self.assertTrue(all(isinstance(c["genome"], dict) for c in leg))
        bad = [c["id"] for c in leg if not cs.expressible(M, c)[0]]
        self.assertEqual(bad, [])
        REPORT["legacy"] = {"n": len(leg), "by_lane": {ln: sum(c["lane"] == ln for c in leg) for ln in cs.LANES}}


# ================================================================== H2 seal
class TestH2Seal(Base):
    def test_sealed_panel_ends_before_h2(self):
        p = self.sealed
        self.assertLessEqual(int(p.ts[-1]) + C.EXEC_MS, cs.H2_START_MS)
        self.assertEqual(p.T, V.h2_index(self.full))
        self.assertGreater(self.full.T, p.T)

    def test_every_exploratory_entry_refuses_h2(self):
        spec = small_spec()
        with self.assertRaises(cs.H2SealError):
            cs.evaluate_lane(M, spec, self.full)
        with self.assertRaises(cs.H2SealError):
            cs.assert_sealed(M, self.full)
        for bad in ("gone", "last_src", "delisted"):
            q = cs.seal_panel(M, self.full)
            if bad == "gone":
                q.gone_ms = np.full(q.N, cs.H2_START_MS, np.int64)
            elif bad == "last_src":
                q.last_src_ms = np.full(q.N, cs.H2_START_MS + 1, np.int64)
            else:                                  # a name trading at the seal flagged delisted
                q.last_src_ms = np.full(q.N, cs.H2_START_MS - H, np.int64)
                q.delisted = np.ones(q.N, bool)
            with self.assertRaises(cs.H2SealError, msg=bad):
                cs.assert_sealed(M, q)
        root, paths = frozen_root("cs_h2_", real_spec())
        with self.assertRaises(cs.H2SealError):
            cs.explore(paths, "4h", panel=self.full, M=M)
        os.makedirs(paths["cache"], exist_ok=True)
        PN.save(self.full, cs.sealed_cache_path(paths, "4h"))      # an unsealed panel in the cache slot
        with self.assertRaises(cs.H2SealError):
            cs.load_sealed(M, paths)
        q = cs.seal_panel(M, self.full)                            # sealed rows but no seal stamp
        q.info = {k: v for k, v in q.info.items() if k != "closing_study_sealed_ms"}
        PN.save(q, cs.sealed_cache_path(paths, "4h"))
        with self.assertRaises(cs.H2SealError):
            cs.load_sealed(M, paths)

    def test_only_two_panel_builds_in_the_code(self):
        """Static: the module builds a panel in exactly two places - build_sealed with end_ms =
        H2_START_MS and _final_panel (reached only from final after the date check)."""
        with open(cs.__file__, encoding="utf-8") as f:
            src = f.read()
        calls = re.findall(r"PN\.build\(([^)]*)\)", src)
        self.assertEqual(len(calls), 2, calls)
        self.assertIn("end_ms=H2_START_MS", calls[0])
        fp = src[src.index("def _final_panel"):]
        self.assertIn("FINAL_NOT_BEFORE_MS", fp[:fp.index("PN.build")])
        self.assertEqual(len(re.findall(r"_final_panel\(", src)), 2)         # definition + the call in final

    def test_explore_output_invariant_to_h2_data(self):
        spec = small_spec()
        a = cs.evaluate_lane(M, spec, cs.seal_panel(M, self.full))
        b = cs.evaluate_lane(M, spec, cs.seal_panel(M, perturb_after_h2(self.full)))
        self.assertEqual(cs.canonical_bytes(cs._clean(a)), cs.canonical_bytes(cs._clean(b)))
        for cid, e in a["candidates"].items():
            self.assertTrue(e["evaluable"], (cid, e.get("why_not")))
            self.assertLessEqual(e["h1"]["last_day"], "2026-11-15")

    def test_build_from_raw_history_is_sealed_and_invariant(self):
        """End to end through PN.build on parquet files: changing every raw row at/after H2 (prices,
        funding, OI, premium), closing a name inside H2 and listing a new one inside H2 changes
        nothing in the explore output (labels, metrics and panel fingerprint); every PN.build call of
        the exploratory path has end_ms = H2 and explore itself builds nothing."""
        outs, calls = [], []
        orig = PN.build

        def spy(*a, **k):
            calls.append(k.get("end_ms"))
            return orig(*a, **k)
        hist = PATHS["hist"]                            # mhconfig.HIST_DIR of this process
        spec = lane_spec("4h")                          # B1, a-d and the three legacy 4h genomes
        PN.build = spy
        try:
            for scale in (None, True):
                reset_hist()
                write_hist(hist, seed=3, h2_scale=scale)
                root, paths = frozen_root("cs_raw_", real_spec())
                # explore reads the cache of THIS process's history: build into the new root's cache
                run_quiet(cs.build_sealed, M, paths, apply=True, verbose=False)
                n_build = len(calls)
                p = cs.load_sealed(M, paths)
                self.assertLessEqual(int(p.ts[-1]) + C.EXEC_MS, cs.H2_START_MS)
                self.assertIn("DEADUSDT", p.symbols)               # delisted name kept
                self.assertNotIn("LATEUSDT", p.symbols)            # listed inside H2: invisible
                self.assertEqual(int(np.sum(p.delisted)), 1)       # L05 (dies in H2) is not flagged
                ex = cs.explore(paths, "4h", M=M)
                self.assertEqual(len(calls), n_build)              # explore builds nothing
                outs.append(cs.canonical_bytes(strip_volatile(ex)))
        finally:
            PN.build = orig
            reset_hist()
        self.assertEqual(outs[0], outs[1])
        self.assertTrue(calls and all(c == cs.H2_START_MS for c in calls), calls)


# ================================================================== final (one shot)
class TestFinal(Base):
    def setUp(self):
        self.root, self.paths = frozen_root("cs_final_", small_spec(), check_sources=False)

    def test_refuses_before_date_without_any_override(self):
        with self.assertRaises(cs.H2SealError):
            cs.final(self.paths, "4h", apply=True, now_ms=cs.FINAL_NOT_BEFORE_MS - 1, panel=self.full, M=M)
        claim, resp, _s = cs.final_paths(self.paths, "4h")
        hclaim = cs.hist_marks(self.paths, "4h")[1]
        self.assertFalse(any(os.path.exists(x) for x in (claim, resp, hclaim)))
        with self.assertRaises(cs.H2SealError):
            cs._final_panel(M, cs.FINAL_NOT_BEFORE_MS - 1)
        for flag in ("--force", "--i-know-this-spends-h2", "--now", "--override", "--date"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cs.main(["--root", self.root, "final", "--lane", "4h", "--apply", flag])
        for env in ("CLOSING_STUDY_NOW_MS", "FINAL_NOW", "CLOSING_STUDY_FORCE"):
            os.environ[env] = str(cs.FINAL_NOT_BEFORE_MS + DAY)
        try:
            if int(time.time() * 1000) < cs.FINAL_NOT_BEFORE_MS:      # real clock: refused, env ignored
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(cs.main(["--root", self.root, "final", "--lane", "4h", "--apply"]), 2)
                self.assertFalse(os.path.exists(claim) or os.path.exists(hclaim))
        finally:
            for env in ("CLOSING_STUDY_NOW_MS", "FINAL_NOW", "CLOSING_STUDY_FORCE"):
                os.environ.pop(env, None)

    def test_one_shot_and_stored(self):
        now = NOW_FINAL
        dry = cs.final(self.paths, "4h", apply=False, now_ms=now, M=M)
        self.assertTrue(dry["dry_run"])
        self.assertFalse(os.path.exists(cs.final_paths(self.paths, "4h")[0]))
        r1 = cs.final(self.paths, "4h", apply=True, now_ms=now, panel=self.full, M=M)
        self.assertFalse(r1["stored"])
        self.assertTrue(r1["descriptive_only"])
        e = r1["candidates"]["B1"]
        self.assertEqual(e["first_day"], "2026-11-16")
        self.assertGreaterEqual(e["n_days"], 29)
        self.assertIn("stress", e)
        self.assertTrue(os.path.exists(cs.hist_marks(self.paths, "4h")[1]))
        r2 = cs.final(self.paths, "4h", apply=True, now_ms=now + 5 * DAY, panel=perturb_after_h2(self.full), M=M)
        self.assertTrue(r2["stored"])
        r1.pop("stored")
        r2.pop("stored")
        self.assertEqual(cs.canonical_bytes(r1), cs.canonical_bytes(r2))
        # tampering with the stored result fails closed
        resp = cs.final_paths(self.paths, "4h")[1]
        with open(resp, "ab") as f:
            f.write(b" ")
        with self.assertRaises(cs.IntegrityError):
            cs.final(self.paths, "4h", apply=True, now_ms=now, panel=self.full, M=M)
        REPORT["final_B1_h2_days"] = e["n_days"]

    def test_claim_without_result_fails_closed(self):
        claim, _resp, _s = cs.final_paths(self.paths, "4h")
        os.makedirs(os.path.dirname(claim), exist_ok=True)
        with open(claim, "w") as f:
            f.write("{}")
        with self.assertRaises(cs.IntegrityError):
            cs.final(self.paths, "4h", apply=True, now_ms=NOW_FINAL, panel=self.full, M=M)

    def test_second_root_on_same_history_refused(self):
        cs.final(self.paths, "4h", apply=True, now_ms=NOW_FINAL, panel=self.full, M=M)
        other = tempfile.mkdtemp(prefix="cs_final2_", dir=ROOT)
        old = os.environ.get("CLOSING_STUDY_EVO_BASE")
        os.environ["CLOSING_STUDY_EVO_BASE"] = self.paths["evo_base"]
        try:
            p2 = cs.resolve_paths(other)
            with self.assertRaises(cs.IntegrityError):
                cs.final(p2, "4h", apply=True, now_ms=NOW_FINAL, panel=self.full, M=M)
        finally:
            if old is None:
                os.environ.pop("CLOSING_STUDY_EVO_BASE")
            else:
                os.environ["CLOSING_STUDY_EVO_BASE"] = old

    def test_stale_or_short_h2_refused_before_claim(self):
        claim = cs.final_paths(self.paths, "4h")[0]
        short = synth_panel(seed=1, T_end=cs.H2_START_MS + 10 * DAY)            # 10 H2 days
        with self.assertRaises(cs.StudyError):
            cs.final(self.paths, "4h", apply=True, now_ms=NOW_FINAL, panel=short, M=M)
        with self.assertRaises(cs.StudyError):                                    # 3 days old
            cs.final(self.paths, "4h", apply=True, now_ms=NOW_FINAL + 3 * DAY, panel=self.full, M=M)
        stale = synth_panel(seed=1)
        stale.last_src_ms = np.full(stale.N, cs.H2_START_MS, np.int64)            # downloads not refreshed
        stale.last_src_ms[0] = END_MS
        with self.assertRaises(cs.StudyError):
            cs.final(self.paths, "4h", apply=True, now_ms=NOW_FINAL, panel=stale, M=M)
        self.assertFalse(os.path.exists(claim) or os.path.exists(cs.hist_marks(self.paths, "4h")[1]))

    def test_dry_run_failure_refused_before_claim(self):
        orig = cs.candidate_series

        def boom(*a, **k):
            raise MemoryError("synthetic")
        cs.candidate_series = boom
        try:
            with self.assertRaises(cs.StudyError):
                cs.final(self.paths, "4h", apply=True, now_ms=NOW_FINAL, panel=self.full, M=M)
        finally:
            cs.candidate_series = orig
        self.assertFalse(os.path.exists(cs.final_paths(self.paths, "4h")[0]))
        # a deterministic per-candidate error is NOT a refusal (it would block the lane forever):
        # the read happens, that candidate (and the bundle) is stored as not evaluable
        mom = [c for c in small_spec()["candidates"] if c["id"] == "xs_momentum_2w"][0]["genome"]

        def bad_one(M_, g, p):
            if g == mom:
                raise ValueError("synthetic deterministic failure")
            return orig(M_, g, p)
        cs.candidate_series = bad_one
        try:
            r = cs.final(self.paths, "4h", apply=True, now_ms=NOW_FINAL, panel=self.full, M=M)
        finally:
            cs.candidate_series = orig
        self.assertFalse(r["candidates"]["xs_momentum_2w"]["evaluable"])
        self.assertFalse(r["candidates"]["B1"]["evaluable"])
        self.assertTrue(r["candidates"]["xs_funding_carry"]["evaluable"])
        self.assertIn("xs_momentum_2w", r["precheck"]["dry_run_errors"])
        self.assertTrue(r["test_hooks"]["now_ms_injected"] and r["test_hooks"]["panel_injected"])
        self.assertIn("analysis/closing_study.py", r["code_sha256"])


# ================================================================== returns / costs
class TestParity(Base):
    def test_window_net_equals_backtest_run(self):
        p = self.sealed
        cs.rank_cost_only(M)
        for cid in ("xs_momentum_2w", "xs_funding_carry", "legacy_4h_270a1f5b"):
            g = [c for c in real_spec()["candidates"] if c["id"] == cid][0]["genome"]
            ser = cs.candidate_series(M, g, p)
            s, _w = B.run(g, p, ml_start=0)
            for k in ("net", "gross", "fund", "cost"):
                np.testing.assert_array_equal(ser[k], np.asarray(s[k], np.float64), err_msg=(cid, k))
            lo, hi = cs.windows(M, p)["selection"]
            dd = cs.daily(M, ser, p.ts, lo, hi)
            d = FL.bar_day(p.ts[lo:hi])
            full = np.isin(d, dd["day"])
            self.assertAlmostEqual(float(dd["net"].sum()), float(np.asarray(s["net"])[lo:hi][full].sum()), places=12)
            err = float(np.nansum(np.abs(ser["gross_check"] - ser["gross"])))
            self.assertLessEqual(err, 1e-5 * float(np.sum(np.abs(ser["gross"]))) + 1e-12)   # float32 vs float64
            # the flat 6.5 bps part is never more than the booked cost: the study never books cheaper
            self.assertTrue(np.all(np.nan_to_num(ser["cost"]) <= np.nan_to_num(ser["flat_cost"]) + 1e-12))

    def test_daily_equals_forward_lane_after_entry_day(self):
        p = self.sealed
        cs.rank_cost_only(M)
        spec = small_spec()
        b1 = cs.b1_from_draft()
        freeze_ms = 1772323200000                           # 2026-03-01
        comps = {c["id"]: c for c in spec["candidates"] if c["group"] != "bundle"}
        series = {k: cs.candidate_series(M, v["genome"], p) for k, v in comps.items()}
        series["B1"] = cs.combine(series, [c for c in spec["candidates"] if c["id"] == "B1"][0]["weights"])
        recs, _btc, _info = FL.compute_run({"freeze_ms": freeze_ms, "hypotheses": [b1]}, p,
                                           now_ms=cs.H2_START_MS)
        d0 = FL.first_day(freeze_ms)
        lo = int(np.searchsorted(p.ts, (d0 - 1) * DAY))
        dd = {k: cs.daily(M, series[k], p.ts, lo, p.T) for k in series}
        n_cmp = 0
        for cid, days in recs["B1"].items():
            key = "B1" if cid == FL.BUNDLE else cid
            mine = dict(zip(dd[key]["day"].tolist(), dd[key]["net"].tolist()))
            for d, e in days.items():
                if d > d0 and d in mine:          # d0 carries forward_lane's one-off entry cost
                    self.assertAlmostEqual(mine[d], e["net"], places=12, msg=(cid, d))
                    n_cmp += 1
        self.assertGreater(n_cmp, 5 * 100)
        REPORT["forward_lane_parity_days"] = n_cmp

    def test_cost_stress_is_exact_and_never_cheaper(self):
        p = self.sealed
        cs.rank_cost_only(M)
        g = small_spec()["candidates"][1]["genome"]
        s, w = B.run(g, p, ml_start=0)
        for m in (1.5, 2.0):
            mine = np.asarray(s["net"]) + (m - 1) * np.asarray(s["cost"])
            base_only = B.pnl(w, p, perp_cost=B.PERP * m)["net"]       # scales only the 6.5 bps base
            self.assertTrue(np.all(mine <= np.asarray(base_only) + 1e-12))
            self.assertTrue(np.all(mine <= np.asarray(s["net"]) + 1e-15))
        with self.assertRaises(cs.StudyError):
            cs.window_metrics(M, {"net": np.ones(10) * 1e-3, "cost": -np.ones(10) * 1e-4}, (0.8,))
        # the study's cost basis is backtest's own rank cost (no L2 data on this PC: identical)
        B.set_fill_state(None)
        st = B.fill_state(p)
        self.assertFalse(st.get("usable"))
        self.assertFalse(cs.inside(B._fill_cache_path(), cs.REPO))
        s0, _ = B.run(g, p, ml_start=0)
        cs.rank_cost_only(M)
        s1, _ = B.run(g, p, ml_start=0)
        np.testing.assert_array_equal(np.asarray(s0["cost"]), np.asarray(s1["cost"]))

    def test_hac_se_is_widest(self):
        rng = np.random.default_rng(0)
        e = rng.normal(0, 1, 2000)
        x = np.zeros(2000)
        for t in range(1, 2000):
            x[t] = 0.4 * x[t - 1] + e[t]
        for xx in (x - 0.1, x + 0.1, rng.normal(0, 1, 500) - 0.2):
            h = cs.hac(M, xx)
            se_iid = xx.std(ddof=1) / math.sqrt(len(xx))
            self.assertGreaterEqual(h["se"], se_iid * (1 - 1e-9))
            ses = [abs(xx.mean() / h[k]) for k in ("t_iid", "t_nw", "t_pw")]
            self.assertAlmostEqual(h["se"], max(ses), places=10)
            self.assertAlmostEqual(h["t"], float(FL.tstats(xx[None, :])["t"][0]), places=12)


# ================================================================== kill rules
class TestKill(Base):
    RULES = cs.kill_rules_default()

    def _sim(self, n_paths, n_days, sr_true, seed):
        rng = np.random.default_rng(seed)
        surv = 0
        for _ in range(n_paths):
            cost = -np.full(n_days, 2e-4)
            x = rng.normal(0, 0.01, n_days) + sr_true * 0.01 / math.sqrt(365) - cost   # gross of costs
            net = x + cost
            dd = {"net": net, "cost": cost, "gross": x, "fund": np.zeros(n_days),
                  "btc": rng.normal(0, 0.03, n_days)}
            sel = cs.window_metrics(M, dd)
            folds = np.array_split(net, 6)
            pos = sum(1 for f in folds if f.mean() > 0)
            lab, _ = cs.kill_decision(self.RULES, sel, pos, 6, "external")
            surv += lab == "SURVIVES-HISTORY"
        return surv / n_paths

    def test_noise_killed_at_expected_rate_and_edge_survives(self):
        from scipy.stats import norm
        n_days, P = 1900, 1500
        rate = self._sim(P, n_days, 0.0, 1)
        bound = 1 - norm.cdf(1.0 * math.sqrt(n_days / 365.0))        # P(SR_obs >= 1 | SR 0), iid
        se = math.sqrt(bound * (1 - bound) / P)
        REPORT["noise_survival_daily_sim"] = {"paths": P, "days": n_days, "survived": round(rate, 4),
                                              "analytic_K1_only": round(bound, 4)}
        self.assertLessEqual(rate, bound + 3 * se + 1e-9)
        edge = self._sim(300, n_days, 3.0, 2)
        REPORT["edge_sr3_survival_daily_sim"] = edge
        self.assertGreaterEqual(edge, 0.95)

    def test_each_rule_fires(self):
        good = {"n_days": 1500, "sr_ann": 2.0, "stress": {"1.5": {"sr_ann": 1.5}}, "btc_corr": 0.05,
                "illiquid_share": 0.1}
        self.assertEqual(cs.kill_decision(self.RULES, good, 5, 6, "external")[0], "SURVIVES-HISTORY")
        cases = [({"sr_ann": 0.99}, 5, "K1"), ({}, 3, "K2"), ({"stress": {"1.5": {"sr_ann": 0.0}}}, 5, "K3"),
                 ({"stress": {}}, 5, "K3"), ({"btc_corr": -0.31}, 5, "K4"), ({"btc_corr": None}, 5, "K4"),
                 ({"illiquid_share": 0.51}, 5, "K5")]
        for mod, pos, tag in cases:
            s = dict(good, **mod)
            lab, why = cs.kill_decision(self.RULES, s, pos, 6, "external")
            self.assertEqual(lab, "KILLED", (tag, mod))
            self.assertTrue(any(w.startswith(tag) for w in why), (tag, why))
        self.assertEqual(cs.kill_decision(self.RULES, dict(good, sr_ann=1.0), 4, 6, "external")[0],
                         "SURVIVES-HISTORY")                              # boundaries: 1.0 and 4/6 pass
        self.assertEqual(cs.kill_decision(self.RULES, dict(good, btc_corr=0.30, illiquid_share=0.5), 4, 6,
                                          "external")[0], "SURVIVES-HISTORY")
        lab, why = cs.kill_decision(self.RULES, good, 5, 6, "external", h1={"n_days": 120, "t": -1.2})
        self.assertTrue(lab == "KILLED" and why[0].startswith("K6"))
        lab, _ = cs.kill_decision(self.RULES, good, 5, 6, "legacy", h1={"n_days": 120, "t": -1.2})
        self.assertEqual(lab, "SURVIVES-HISTORY")                       # H1 burned for legacy
        self.assertEqual(cs.kill_decision(self.RULES, dict(good, n_days=200), 5, 6, "external")[0], "NOT-EVALUATED")

    def test_pipeline_planted_carry_survives_noise_momentum_killed(self):
        p = cs.seal_panel(M, synth_panel(seed=5, carry_edge=4e-4))
        out = cs.evaluate_lane(M, small_spec(), p)
        c = out["candidates"]
        REPORT["planted_carry_panel"] = {k: (v["label"], round(v["selection"]["sr_ann"], 2)) for k, v in c.items()}
        self.assertEqual(c["xs_funding_carry"]["label"], "SURVIVES-HISTORY", c["xs_funding_carry"])
        self.assertEqual(c["xs_momentum_2w"]["label"], "KILLED")
        self.assertIn("component_corr", c["B1"])
        self.assertGreater(c["xs_funding_carry"]["selection"]["fund_share"], 0.5)

    def test_missing_funding_is_not_evaluated_even_without_funding_signal(self):
        q = synth_panel(seed=2)
        q.a["fund_last"][:] = np.nan                  # what a panel without funding files looks like
        q.a["fund"][:] = 0
        q.a["fund_sig"][:] = 0
        out = cs.evaluate_lane(M, small_spec(), cs.seal_panel(M, q))
        for cid in ("xs_momentum_2w", "size_illiq_1d_lineage", "xs_funding_carry", "B1"):
            self.assertEqual(out["candidates"][cid]["label"], "NOT-EVALUATED", cid)
        self.assertIn("funding", out["candidates"]["xs_momentum_2w"]["reasons"][0])

    def test_pure_noise_panels_killed(self):
        """Pure-noise panels through the whole explore path: B1 and its four components."""
        n, surv = 0, 0
        for seed in range(20, 28):
            out = cs.evaluate_lane(M, small_spec(), cs.seal_panel(M, synth_panel(seed=seed, N=36)))
            for cid, e in out["candidates"].items():
                self.assertNotEqual(e["label"], "NOT-EVALUATED", (seed, cid, e.get("reasons")))
                n += 1
                surv += e["label"] == "SURVIVES-HISTORY"
        REPORT["noise_survival_panel"] = {"candidate_evals": n, "survived": surv}
        self.assertLessEqual(surv, 1)


# ================================================================== multiplicity / decision / report
class TestDecision(unittest.TestCase):
    def test_holm(self):
        r = cs.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005, "e": None}, 0.05)
        self.assertEqual(r, {"a": True, "b": False, "c": False, "d": True, "e": False})
        self.assertEqual(cs.holm({"a": 0.06}), {"a": False})
        self.assertEqual(cs.holm({"a": 0.01, "b": 0.012}), {"a": True, "b": True})
        self.assertEqual(cs.holm({"a": 0.026, "b": 0.03}), {"a": False, "b": False})   # 0.026 > 0.05/2
        self.assertEqual(cs.holm({k: 0.003 for k in "abcdefghijklmno"}), {k: True for k in "abcdefghijklmno"})
        p15 = {f"c{i}": 0.05 / 15 + 1e-6 for i in range(15)}
        self.assertFalse(any(cs.holm(p15).values()))

    def test_go_rule_and_h2_is_descriptive(self):
        spec = real_spec()
        K, S, N = "KILLED", "SURVIVES-HISTORY", "NOT-EVALUATED"
        self.assertEqual(cs.go_decision(spec, {"B1": K, "xs_funding_carry": K, "xs_momentum_2w": K})[0], "NO-GO")
        self.assertEqual(cs.go_decision(spec, {"B1": K, "xs_funding_carry": S, "xs_momentum_2w": K})[0], "GO")
        self.assertEqual(cs.go_decision(spec, {"B1": S, "xs_funding_carry": K, "xs_momentum_2w": K})[0], "GO")
        self.assertEqual(cs.go_decision(spec, {"B1": K, "xs_funding_carry": K, "xs_momentum_2w": N})[0], "UNDETERMINED")
        # legacy / lineage survivors never make a GO
        self.assertEqual(cs.go_decision(spec, {"B1": K, "xs_funding_carry": K, "xs_momentum_2w": K,
                                               "legacy_1h_3eb4e4a5": S, "funding_rank_lineage": S})[0], "NO-GO")
        lab = {"B1": S, "xs_funding_carry": K, "xs_momentum_2w": K}
        d, why = cs.go_decision(spec, lab, {"B1": {"t": -2.5}})
        self.assertEqual(d, "GO")                                         # H2 never changes the decision
        self.assertIn("H2 CONTRADICTS", why)
        d, why = cs.go_decision(spec, lab, {"B1": {"t": -1.9}})
        self.assertEqual(d, "GO")
        self.assertNotIn("CONTRADICTS", why)
        lab2 = {"B1": K, "xs_funding_carry": K, "xs_momentum_2w": K}
        self.assertEqual(cs.go_decision(spec, lab2, {"B1": {"t": 9.0}})[0], "NO-GO")   # H2 never raises


class TestReportAndCli(Base):
    def test_report_written_only_to_out(self):
        root, paths = frozen_root("cs_rep_", real_spec())
        out = cs.explore(paths, "4h", apply=True, panel=self.sealed, M=M)
        self.assertTrue(out["h2_sealed"])
        a, md = cs.report(paths, apply=True)
        self.assertIn("권고", md)
        self.assertIn("기술(記述)용", md)
        self.assertIn("22~30일", md)
        self.assertIn("미실행: 1d, 1h", md)
        self.assertIn(a["decision"], ("GO", "NO-GO", "UNDETERMINED"))
        self.assertEqual(a["m"], len(real_spec()["candidates"]))
        written = []
        for dp, _dn, fns in os.walk(root):
            written += [os.path.join(dp, x) for x in fns]
        self.assertTrue(all(cs.inside(w, root) for w in written))
        self.assertTrue(os.path.exists(os.path.join(paths["out"], "CLOSING_REPORT.md")))
        REPORT["synthetic_decision"] = a["decision"]

    def test_fetch_plan_prints_only(self):
        res = cs.fetch_plan(PATHS, spec=real_spec(), M=M)
        txt = "\n".join(res["commands"])
        self.assertIn("python -B -m mh.histfetch --kinds kline,funding --workers 4", txt)
        self.assertIn("--kinds premium,oi --workers 4 --no-refresh", txt)
        for bad in ("--pit-union", "--symbols", "--intervals", "spot"):
            self.assertNotIn(bad, txt)
        self.assertIn("MH_RL_PER_SEC", res["powershell_env"])
        self.assertIn('PYTHONPATH="' + cs.SRC, res["powershell_env"])
        self.assertIn("funding", res["kinds_per_candidate"]["xs_funding_carry"])
        self.assertEqual(res["kinds_per_candidate"]["xs_momentum_2w"], ["kline"])
        self.assertTrue(all(c["lane"] in ("1h", "1d") for c in real_spec()["candidates"]
                            if c["id"] in res["pass2_users"]))
        self.assertFalse(res["spot_needed"])
        REPORT["kinds_needed"] = res["kinds_needed"]
        REPORT["pass2_users"] = res["pass2_users"]

    def test_terminal_kinds_probe(self):
        self.assertEqual(cs.terminal_kinds(M, "ret_84"), ["kline"])
        self.assertEqual(cs.terminal_kinds(M, "fund_42"), ["funding", "kline"])
        self.assertIn("premium", cs.terminal_kinds(M, "prem"))
        oi = [t for t in M.F.TERMINALS if t.startswith("oi_chg_")][0]
        self.assertIn("oi", cs.terminal_kinds(M, oi))


class TestZEndToEndCli(unittest.TestCase):
    """Whole study on synthetic raw history in the temp root, through the CLI where the CLI can be
    used (freeze -> build -> explore -> report -> final refused by the real clock), then final via
    the API clock hook and a second report.  Runs last (class name)."""

    def test_end_to_end(self):
        reset_hist()
        try:
            write_hist(PATHS["hist"], seed=7)
            q = run_quiet
            self.assertEqual(q(cs.main, ["--root", ROOT, "explore", "--lane", "4h"]), 2)      # not frozen
            self.assertEqual(q(cs.main, ["--root", ROOT, "freeze", "--owner", "e2e", "--owner-date", "2026-11-22"]), 0)
            self.assertFalse(os.path.exists(cs.frozen_paths(PATHS)[0]))                     # dry run
            self.assertEqual(q(cs.main, ["--root", ROOT, "freeze", "--owner", "e2e", "--owner-date",
                                         "2026-11-22", "--apply"]), 0)
            self.assertEqual(q(cs.main, ["--root", ROOT, "fetch-plan"]), 0)
            self.assertEqual(q(cs.main, ["--root", ROOT, "build", "--lane", "4h", "--apply"]), 0)
            self.assertEqual(q(cs.main, ["--root", ROOT, "explore", "--lane", "4h", "--apply"]), 0)
            self.assertEqual(q(cs.main, ["--root", ROOT, "report", "--apply"]), 0)
            if int(time.time() * 1000) < cs.FINAL_NOT_BEFORE_MS:
                self.assertEqual(q(cs.main, ["--root", ROOT, "final", "--lane", "4h", "--apply"]), 2)
            # a funding refresh that stopped at H2: refused before the claim, nothing spent
            fdir = os.path.join(PATHS["hist"], "funding")
            keep = os.path.join(ROOT, "_funding_keep")
            shutil.copytree(fdir, keep)
            for fn in os.listdir(fdir):
                df = pd.read_parquet(os.path.join(fdir, fn))
                df[df.ts < cs.H2_START_MS].to_parquet(os.path.join(fdir, fn), index=False)
            with self.assertRaises(cs.StudyError):
                q(cs.final, PATHS, "4h", apply=True, now_ms=NOW_FINAL, M=M)
            self.assertFalse(os.path.exists(cs.final_paths(PATHS, "4h")[0]))
            shutil.rmtree(fdir)
            shutil.copytree(keep, fdir)
            r = q(cs.final, PATHS, "4h", apply=True, now_ms=NOW_FINAL, M=M)                  # unsealed build
            self.assertFalse(r["stored"])
            self.assertGreaterEqual(r["precheck"]["h2_complete_days"], 29)
            a, md = q(cs.report, PATHS, apply=True)
            self.assertEqual(a["lanes_final"], ["4h"])
            self.assertIn("## H2", md)
            self.assertIn("final_4h.json sha256", md)
            self.assertIn("시험용 훅", md)                     # the injected clock is flagged loudly
            self.assertGreaterEqual(r["precheck"]["funding_fresh_share_univ"], 0.9)
            for fn in ("explore_4h.json", "explore_4h.md", "CLOSING_REPORT.md", "CLOSING_REPORT.json"):
                self.assertTrue(os.path.exists(os.path.join(PATHS["out"], fn)), fn)
            REPORT["e2e_decision"] = a["decision"]
            REPORT["e2e_labels_4h"] = {k: v for k, v in a["labels"].items() if k in a["candidates"]}
        finally:
            reset_hist()


class TestZOtherLanesSubprocess(unittest.TestCase):
    """The 1h and 1d lanes through the real CLI, one process per lane (mhconfig binds the lane at
    import): build -> explore on synthetic raw history with OI and premium; the 7 legacy 1h / 1d
    genomes must load and be evaluated (not NOT-EVALUATED), the 1h process gets MH_CELL_BUDGET."""

    def test_1h_and_1d_build_explore(self):
        import subprocess
        root = tempfile.mkdtemp(prefix="cs_lanes_", dir=ROOT)
        paths = cs.resolve_paths(root)
        write_hist(paths["hist"], seed=11)
        run_quiet(cs.freeze, paths, cs.SPEC_PATH, apply=True, M=M, owner="t", owner_date="2026-11-22")
        env = {k: v for k, v in os.environ.items()
               if not (k.startswith("MH_") or k in ("EVO_BASE", "CLOSING_STUDY_ROOT", "CLOSING_STUDY_EVO_BASE"))}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        times = {}
        for lane in ("1d", "1h"):
            for cmd in ("build", "explore"):
                t0 = time.time()
                r = subprocess.run([sys.executable, "-B", cs.__file__, "--root", root, cmd, "--lane", lane, "--apply"],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                                   cwd=root, timeout=900)
                times[f"{cmd}_{lane}"] = round(time.time() - t0, 1)
                self.assertEqual(r.returncode, 0, f"{cmd} {lane}: {r.stderr[-2000:]}")
            with open(os.path.join(paths["out"], f"explore_{lane}.json"), encoding="utf-8") as f:
                ex = json.load(f)
            self.assertEqual(ex["lane"], lane)
            self.assertTrue(ex["h2_sealed"])
            self.assertLessEqual(ex["window_utc"]["h1"][1], "2026-11-16 00:00")
            for cid, e in ex["candidates"].items():
                self.assertIn(e["label"], ("KILLED", "SURVIVES-HISTORY"), (lane, cid, e.get("reasons")))
                self.assertEqual(e["n_folds"], 6)
        a, _md = run_quiet(cs.report, paths, apply=True)
        self.assertEqual(a["lanes_explored"], ["1d", "1h"])
        REPORT["subprocess_lane_seconds"] = times


if __name__ == "__main__":
    t0 = time.time()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    buf = io.StringIO()
    res = unittest.TextTestRunner(stream=buf, verbosity=1).run(suite)
    changed = sorted(set(repo_snapshot().items()) ^ set(REPO_BEFORE.items()))
    shutil.rmtree(ROOT, ignore_errors=True)
    bad = res.failures + res.errors
    for test, tb in bad:
        print(f"--- {'FAIL' if (test, tb) in res.failures else 'ERROR'}: {test.id()}\n{tb.strip()[-3000:]}")
    for k, v in REPORT.items():
        print(f"  {k}: {json.dumps(v, default=str)}")
    if changed:
        print(f"REPO CHANGED during the run ({len(changed)} entries), e.g. {[c[0] for c in changed[:5]]}")
    ok = res.wasSuccessful() and not changed
    print(f"closing_study tests: {res.testsRun} run, {len(res.failures)} failed, {len(res.errors)} errors, "
          f"repo untouched: {not changed} - {'OK' if ok else 'FAILED'} in {time.time() - t0:.1f}s")
    sys.exit(0 if ok else 1)
