"""WP-F upgrade tests (2026-11-21 audit A3/A4/G1-G16/I12/I16) — synthetic data, no network.

  cd src && python -m mh.test_upg_f          (exit 0 = pass, one summary line)

Every behaviour fix has a test that fails on the 987fa95 code; where the old module is needed
for the comparison it is loaded from ``git show 987fa95:src/mh/validate.py`` (skipped without
git).  Synthetic panels carry real 2024-2027 timestamps so the gate runs its real holdout path
(the locked 2026-07-18 start and the 2026-11-16 seal), not the short-panel length fallback.
"""
import importlib.util
import json
import multiprocessing
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="mh_upgf_")
os.environ["MH_DB"] = os.path.join(TMP, "mh.sqlite")
os.environ["MH_PANEL"] = os.path.join(TMP, "panel.npz")
os.environ["MH_STATE_DIR"] = os.path.join(TMP, "state")
os.environ.pop("MH_GATE_V3", None)
os.environ.pop("MH_SHARED_DB", None)
os.makedirs(os.environ["MH_STATE_DIR"], exist_ok=True)

from mh import backtest as B  # noqa: E402
from mh import db as D  # noqa: E402
from mh import genome as G  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as PN  # noqa: E402
from mh import validate as V  # noqa: E402

BAR = int(C.BAR_MS)
DAY = 86_400_000
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE_COMMIT = "987fa95"
SKIPS = []


def skip(msg):
    SKIPS.append(msg)


# ------------------------------------------------------------------ fixtures
def synth(T=5000, N=30, edge=0.0, seed=1, end_ms=1795737600000, fund=0.0, raw=False):
    """Random-walk panel whose bars END at ``end_ms`` (default 2026-11-21 00:00 UTC).  With
    ``edge`` > 0 next-bar returns load on 42-bar momentum (the planted effect).

    Lane-agnostic (review): ``T`` is given in **4h-equivalent bars** and converted to the same
    number of DAYS on the running lane (``C.bars_days(T / 6)``), so a fixture covers the same
    calendar span (and the real holdout dates) on 4h, 1h and 1d.  ``raw=True`` takes ``T`` as bars
    of the running lane."""
    if not raw:
        T = int(C.bars_days(T / 6.0))
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0, 0.01, T)
    r = 0.6 * mkt[:, None] + rng.normal(0, 0.015, (T, N))
    lp = np.zeros((T, N))
    lp[0] = rng.normal(0, 1, N)
    for t in range(1, T):
        if edge and t > 43:
            mom = lp[t - 1] - lp[t - 43]
            mom = (mom - mom.mean()) / (mom.std() + 1e-9)
            r[t] += edge * mom
        lp[t] = lp[t - 1] + r[t]
    close = np.exp(lp).astype(np.float32)
    xret = np.full((T, N), np.nan, np.float32)
    xret[1:] = close[1:] / close[:-1] - 1
    a = {"close": close, "high": close * 1.01, "low": close * 0.99,
         "turnover": np.full((T, N), 1e7, np.float32), "rv": np.full((T, N), 1e-4, np.float32),
         "xpx": close, "xret": xret, "fund": np.full((T, N), fund, np.float32),
         "fund_last": np.full((T, N), 1e-4, np.float32), "oi": np.full((T, N), 1e6, np.float32),
         "prem": np.zeros((T, N), np.float32)}
    end = int(end_ms) // BAR * BAR
    ts = end - (T - 1 - np.arange(T, dtype=np.int64)) * BAR
    rank = np.tile(np.arange(N, dtype=np.int32), (T, 1))
    age = np.tile(np.arange(T, dtype=np.int32)[:, None] + 1000, (1, N))
    syms = ["BTCUSDT"] + [f"S{i}USDT" for i in range(1, N)]
    sf = np.full(N, int(ts[0]) - 30 * DAY, np.int64)
    return PN.Panel(ts, syms, a, rank, age, spot_first_ms=sf)


def mom_genome(sign=1, rebal=6):
    e = ["f", "ret_42"] if sign > 0 else ["neg", ["f", "ret_42"]]
    return {"kind": "gp", "expr": e, "book": {"rebal": rebal, "q": 0.3, "wmode": "rank", "neutral": "dollar",
                                            "invvol": False, "smooth": 0.0, "univ": 150, "vt": False,
                                            "gate": None, "gate_q": 0.75, "phase": 0}}


def fresh_db(name="mh.sqlite"):
    d = tempfile.mkdtemp(prefix="upgf_db_", dir=TMP)
    return D.connect(os.path.join(d, name)), d


def old_validate():
    """The 987fa95 ``mh/validate.py`` as module ``mh_validate_old`` (None without git)."""
    try:
        src = subprocess.run(["git", "show", BASE_COMMIT + ":src/mh/validate.py"], cwd=REPO,
                             capture_output=True, text=True, timeout=30)
    except Exception:  # noqa: BLE001
        return None
    if src.returncode != 0 or "def gate(" not in src.stdout:
        return None
    path = os.path.join(TMP, "validate_old.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src.stdout)
    spec = importlib.util.spec_from_file_location("mh_validate_old", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _legacy_epoch:
    """Context: validate on the legacy epoch, whatever a previous test installed."""
    def __enter__(self):
        V.set_epoch(None)
        return self

    def __exit__(self, *a):
        V.set_epoch(None)
        return False


# ------------------------------------------------------------------ A3/A4/G1/G3 epochs
def test_default_epoch_reproduces_constants():
    """Epoch 0 = today's constants: regions / holdout_index / h2_index are bit identical to the
    987fa95 code, with and without the DB's legacy epoch installed, and the legacy row in the
    shared store carries exactly HOLDOUT_START_MS / H2_START_MS."""
    old = old_validate()
    p = synth()
    con, _d = fresh_db()
    ep = D.active_epoch(con)
    assert ep["legacy"] and ep["epoch_id"] == C.LEGACY_EPOCH_ID, ep
    assert ep["sel_end_ms"] == C.HOLDOUT_START_MS == ep["ho_start_ms"] and ep["ho_end_ms"] == C.H2_START_MS, ep
    for installed in (None, ep):
        V.set_epoch(installed)
        try:
            got = (V.regions(p), V.holdout_index(p), V.h2_index(p))
            if old is not None:
                want = (old.regions(p), old.holdout_index(p), old.h2_index(p))
                assert got == want, (got, want)
            # the real path, not the length fallback
            assert got[1] == int(np.searchsorted(p.ts, C.HOLDOUT_START_MS)) and got[0][1] == got[1], got
            assert got[2] < p.T, got
        finally:
            V.set_epoch(None)
    if old is None:
        skip("old validate unavailable (git): bit-identity part skipped")
    # monkeypatched constants are still followed at call time on the legacy epoch
    keep = C.H2_START_MS
    try:
        C.H2_START_MS = int(p.ts[-100])
        V.set_epoch(ep)
        assert V.h2_index(p) == int(np.searchsorted(p.ts, C.H2_START_MS - C.EXEC_MS, side="right"))
    finally:
        C.H2_START_MS = keep
        V.set_epoch(None)
    con.close()


def test_epoch_open_rules_dry_run_and_apply():
    con, d = fresh_db()
    D.active_epoch(con)                                   # attach + legacy epoch row
    h2 = C.H2_START_MS
    early = D.epoch_plan(con, C.HOLDOUT_START_MS, ack_h2=True, reconstruction=True)   # before the legacy seal
    assert not early["ok"] and any("before an earlier seal" in e for e in early["errors"]), early
    short = D.epoch_plan(con, h2, days=60, ack_h2=True, reconstruction=True)
    assert not short["ok"] and any("minimum" in e for e in short["errors"]), short
    noack = D.epoch_plan(con, h2, reconstruction=True)
    assert not noack["ok"] and any("H2" in e for e in noack["errors"]), noack
    past = D.epoch_plan(con, h2, ack_h2=True)                          # minor 11: past start, no flag
    assert not past["ok"] and any("re-read of seen data" in e for e in past["errors"]), past
    ok = D.epoch_plan(con, h2, ack_h2=True, reconstruction=True)
    assert ok["ok"] and ok["epoch"]["epoch_id"] == 1 and ok["epoch"]["sel_end_ms"] == h2, ok
    assert ok["epoch"]["reconstruction"] is True and ok["epoch"]["read_budget"] == C.EPOCH_READ_BUDGET == 10
    assert ok["epoch"]["ho_end_ms"] - h2 == C.EPOCH_MIN_HOLDOUT_DAYS * DAY
    # CLI dry run writes nothing
    old_env = os.environ.get("MH_DB")
    try:
        os.environ["MH_SHARED_DB"] = D.shared_path(con)
        rc = _run_cli(con, ["epoch-open", "--explicit", "--ho-start", "2026-11-16", "--ack-h2",
                            "--legacy-reconstruction"])
        assert rc == 0
        assert D.active_epoch(con)["epoch_id"] == 0, "dry run must not open the epoch"
    finally:
        os.environ.pop("MH_SHARED_DB", None)
        if old_env is not None:
            os.environ["MH_DB"] = old_env
    D.epoch_open(con, ok)
    ep = D.active_epoch(con)
    assert ep["epoch_id"] == 1 and not ep["legacy"] and ep["read_budget"] == 10, ep
    # epoch 2 must start at or after epoch 1's seal (epoch 1's holdout becomes selection data)
    nxt = D.epoch_plan(con, ok["epoch"]["ho_end_ms"] - DAY, ack_h2=True, reconstruction=True)
    assert not nxt["ok"], nxt
    nxt = D.epoch_plan(con, ok["epoch"]["ho_end_ms"], ack_h2=True, reconstruction=True)
    assert nxt["ok"] and nxt["epoch"]["sel_end_ms"] == ok["epoch"]["ho_end_ms"], nxt
    con.close()


def _run_cli(con, argv):
    """``python -m mh.db`` main() against ``con``'s DB file."""
    keep = D.connect.__defaults__
    try:
        D.connect.__defaults__ = (D.db_file(con), False)
        return D.main(argv)
    finally:
        D.connect.__defaults__ = keep


def test_explicit_epoch_regions_immature_and_one_shot():
    """Under epoch 1 selection ends at the epoch's sel_end (old holdout = selection data), an
    immature holdout is never read, and the budget B = 10 grants exactly B reads across DBs and
    lanes, each lane at most its EPOCH_READ_ALLOC share (WP-J J4)."""
    con, d = fresh_db()
    D.active_epoch(con)
    plan = D.epoch_plan_forward(con, now_ms=C.H2_START_MS, panel_last_ms=C.H2_START_MS - DAY)
    D.epoch_open(con, plan)
    ep = D.active_epoch(con)
    p_now = synth(T=5000)                              # ends 2026-11-21: holdout immature
    p_late = synth(T=6000, end_ms=ep["ho_end_ms"] + 20 * DAY, edge=0.004, seed=3)
    try:
        V.set_epoch(ep)
        s0, sel, T = V.regions(p_now)
        assert sel == int(np.searchsorted(p_now.ts, ep["sel_end_ms"])), (sel,)
        assert sel > int(np.searchsorted(p_now.ts, C.HOLDOUT_START_MS)), "old holdout must be selection"
        r = V.gate(mom_genome(), p_now, 100, 0.002 ** 2, read={"granted": True, "reads_before": 0})
        assert r["holdout_read"] is False and r["not_read_reason"] == "holdout_immature", r
        r = V.gate(mom_genome(), p_late, 100, 0.002 ** 2)                 # no claim -> no read
        assert r["holdout_read"] is False and r["not_read_reason"] == "no_read_claim", r
        g1, b1 = D.claim_reads(con, V.current_epoch(), 1)
        assert (g1, b1) == (1, 0), (g1, b1)
        r = V.gate(mom_genome(), p_late, 100, 0.002 ** 2, read={"granted": True, "reads_before": b1})
        assert r["holdout_read"] and r["one_shot"] is True and r["epoch_id"] == 1, r
        lo_ms, hi_ms = r["ho_bounds_ms"]
        assert lo_ms >= ep["ho_start_ms"] and hi_ms + C.EXEC_MS <= ep["ho_end_ms"], r["ho_bounds_ms"]
        # a second DB in the same folder shares the counter.  WP-J J4 (EPOCH_READ_ALLOC): the
        # running lane gets only the rest of ITS share (was: 9 more = the rest of B), then both
        # DBs are refused; the other lanes still get exactly their shares and the epoch total
        # stays B = 10, after which every lane is refused (was: (9, 1), (0, 10), (0, 10))
        share = D.read_alloc(C.LANE)
        assert share >= 1 and sum(C.EPOCH_READ_ALLOC.values()) == C.EPOCH_READ_BUDGET == 10, C.EPOCH_READ_ALLOC
        con2 = D.connect(os.path.join(d, "mh_v2.sqlite"))
        assert D.claim_reads(con2, V.current_epoch(), 12) == (share - 1, 1)
        assert D.claim_reads(con2, V.current_epoch(), 1) == (0, share)
        assert D.claim_reads(con, V.current_epoch(), 1) == (0, share)
        tot = share
        for ln in sorted(set(C.EPOCH_READ_ALLOC) - {C.LANE}):
            assert D.claim_reads(con2, V.current_epoch(), 12, lane=ln) == (C.EPOCH_READ_ALLOC[ln], tot), ln
            tot += C.EPOCH_READ_ALLOC[ln]
        assert tot == C.EPOCH_READ_BUDGET and D.epoch_reads(con, ep["epoch_id"]) == 10
        for ln in sorted(set(C.EPOCH_READ_ALLOC) | {C.LANE, "15m"}):
            assert D.claim_reads(con2, V.current_epoch(), 1, lane=ln) == (0, 10), ln
        assert D.claim_reads(con, V.current_epoch(), 1) == (0, 10)
        con2.close()
        # wave 2 ("V3 stays"): V3 runs under an epoch whose holdout is >= HO_DAYS, with the
        # long-run DSR binding; a shorter holdout would fail closed (v3_epoch_ok)
        r = V.gate(mom_genome(), p_late, 100, 0.002 ** 2, n_eff=1000.0,
                   read={"granted": True, "reads_before": 0})
        assert r["holdout_read"] and "dsr_lr" in r["v3"], r
        short = dict(V.current_epoch(), ho_end_ms=V.current_epoch()["ho_start_ms"] + 60 * DAY)
        assert V.v3_epoch_ok(short) is False and V.v3_epoch_ok(V.current_epoch()) is True
    finally:
        V.set_epoch(None)
    con.close()


def test_legacy_reads_counted_and_labelled_reread():
    con, _d = fresh_db()
    D.log_gate(con, key="a", ts=1, stage="cycle", verdict="gated_out", ho_sr=1.0,
               holdout_start_ms=C.HOLDOUT_START_MS)
    D.log_gate(con, key="b", ts=1, stage="cycle", verdict="skipped_dup", ho_sr=None,
               holdout_start_ms=C.HOLDOUT_START_MS)
    con.commit()
    ep = D.active_epoch(con)
    assert ep["reads"] == 1, ep                         # seeded from gate_log rows that read it
    g, b = D.claim_reads(con, ep, 2)
    assert (g, b) == (2, 1)
    D.refund_reads(con, ep, 1)
    assert D.epoch_reads(con, 0) == 2
    with _legacy_epoch():
        r = V.gate(mom_genome(), synth(edge=0.004), 100, 0.002 ** 2, read={"granted": True, "reads_before": 2})
    assert r["holdout_read"] and r["one_shot"] is False and r["epoch_legacy"] is True, r
    con.close()


# ------------------------------------------------------------------ G5 / G11
def test_unread_attempt_is_not_stamped():
    """G5: var_sr missing -> the holdout is not read and nothing is stamped.  987fa95 returned a
    normal-looking result (dsr 0.0, passed False) that run_cycle stamped with gated_ts."""
    p = synth()
    with _legacy_epoch():
        r = V.gate(mom_genome(), p, 100, None)
    assert r["holdout_read"] is False and r["not_read_reason"] == "var_sr_missing", r
    old = old_validate()
    if old is not None:
        r0 = old.gate(mom_genome(), p, 100, None)
        assert "holdout_read" not in r0 and r0["dsr"] == 0.0        # nothing told the caller
    from mh import evolve as E
    con, _d = fresh_db()
    D.insert(con, {"key": "k1", "island": "free", "kind": "gp", "genome": json.dumps(mom_genome()),
                   "gen": 1, "created_ts": D.now(), "fidelity": 2, "fitness": 1.0, "sr_bar": 0.1,
                   "pos_folds": 6, "status": "elite", "lane": C.LANE})
    con.commit()
    with _legacy_epoch():
        n, st, errs = E.apply_gate_results(con, [("k1", r, None)], {"k1": {"granted": True}}, 100, None)
    row = con.execute("SELECT gated_ts, dsr FROM genomes WHERE key='k1'").fetchone()
    assert row[0] is None and row[1] is None, tuple(row)
    gl = con.execute("SELECT verdict, holdout_read, epoch_id, ho_sr FROM gate_log WHERE key='k1'").fetchone()
    assert tuple(gl) == ("not_read", 0, 0, None), tuple(gl)
    assert st["not_read"] == 1 and st["refunded"] == 1, st
    assert [x["key"] for x in E.gate_todo(con, limit=3)] == ["k1"]          # re-queued
    assert E.gate_block_reason(con, None, None) == "var_sr_missing"
    con.close()


def test_gate_errors_park_after_n():
    from mh import evolve as E
    con, _d = fresh_db()
    for k, f in (("bad", 3.0), ("good", 1.0)):
        D.insert(con, {"key": k, "island": "free", "kind": "gp", "genome": json.dumps(mom_genome()),
                       "gen": 1, "created_ts": D.now(), "fidelity": 2, "fitness": f, "sr_bar": 0.1,
                       "pos_folds": 6, "status": "elite", "lane": C.LANE})
    con.commit()
    with _legacy_epoch():
        for i in range(C.GATE_MAX_ERRORS - 1):
            E.apply_gate_results(con, [("bad", None, "ValueError: x")], {}, 100, 1e-4)
            E.apply_gate_results(con, [("bad", None, "expired")], {}, 100, 1e-4)   # not an error
        assert [x["key"] for x in E.gate_todo(con, limit=1)] == ["bad"]
        _n, st, _e = E.apply_gate_results(con, [("bad", None, "ValueError: x")], {}, 100, 1e-4)
    assert st["parked_now"] == 1, st
    stat = {}
    assert [x["key"] for x in E.gate_todo(con, limit=1, dedup_stat=stat)] == ["good"]
    assert stat["parked"] == 1, stat
    assert con.execute("SELECT gated_ts FROM genomes WHERE key='bad'").fetchone()[0] is None
    assert D.unpark(con, key="bad") == 1 and not D.parked_keys(con)
    # review minor 8: an error text shared by two keys only DELAYS parking (to max x delay);
    # it can never keep a failing key in the queue forever
    sysmsg = "RuntimeError: panel has no has_spot mask"
    lim = C.GATE_MAX_ERRORS * C.GATE_SYSTEMIC_DELAY
    with _legacy_epoch():
        for i in range(lim - 1):
            E.apply_gate_results(con, [("bad", None, sysmsg)], {}, 100, 1e-4)
            E.apply_gate_results(con, [("good", None, sysmsg)], {}, 100, 1e-4)
        assert not D.parked_keys(con), D.parked_keys(con)              # delayed past GATE_MAX_ERRORS
        E.apply_gate_results(con, [("bad", None, sysmsg)], {}, 100, 1e-4)
        E.apply_gate_results(con, [("good", None, sysmsg)], {}, 100, 1e-4)
    assert D.parked_keys(con) == {"bad", "good"}, D.parked_keys(con)
    con.close()


# ------------------------------------------------------------------ G12 / G13
def _poison_after(p, idx):
    q = synth()
    q.a = {k: v.copy() for k, v in p.a.items()}
    q._cache.clear()
    q.a["xret"][idx:] = 0.05                  # a sealed region that would make any reader rich
    q.a["fund"][idx:] = -0.01
    return q


def test_v2_fails_closed_on_bad_h2_bound():
    p = synth(edge=0.004, seed=5)
    keep = C.H2_START_MS
    try:
        C.H2_START_MS = C.HOLDOUT_START_MS - 10 * DAY          # seal before the holdout start
        with _legacy_epoch():
            r = V.gate(mom_genome(), p, 100, 0.002 ** 2)
        assert r["holdout_read"] is False and "bound" in r["not_read_reason"], r
        old = old_validate()
        if old is not None:
            r0 = old.gate(mom_genome(), p, 100, 0.002 ** 2)
            assert r0["h2_bars"] == 0 and r0["ho_sr"] != 0.0     # 987fa95 read to the panel end
    finally:
        C.H2_START_MS = keep


def test_v3_unbounded_seal_is_not_read():
    """V3 needs h2 < T (prereg 6).  987fa95 returned a fail-closed V3 result that run_cycle
    stamped as gated; now the holdout is not read and the book stays queued."""
    p = synth(edge=0.004, seed=7, end_ms=C.H2_START_MS - 3 * DAY)        # panel ends before the seal
    with _legacy_epoch():
        assert V.h2_index(p) == p.T
        r = V.gate(mom_genome(), p, 1000, 0.002 ** 2, n_eff=1000.0)
        assert r["holdout_read"] is False and r["v3"]["fail_closed"], r
        r2 = V.gate(mom_genome(), p, 1000, 0.002 ** 2)                   # V2: reads [sel_end, T)
        assert r2["holdout_read"] is True and r2["h2_bars"] == 0
    old = old_validate()
    if old is not None:
        r0 = old.gate(mom_genome(), p, 1000, 0.002 ** 2, n_eff=1000.0)
        assert r0["v3"]["fail_closed"] and "holdout_read" not in r0


def test_dry_run_never_gates_a_budgeted_epoch():
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    with _legacy_epoch():
        # legacy dry run is not blocked for being a dry run (wave 2: it then needs calibration)
        assert E.gate_block_reason(con, None, 1e-4, p=synth(), dry_run=True) == "not_calibrated"
    # the documented default forward epoch (WP-J J3: 365-day holdout); the panel ends 20 days
    # after its real seal so the epoch is mature and only the dry-run rule can block it
    D.epoch_open(con, D.epoch_plan_forward(con, now_ms=C.H2_START_MS, panel_last_ms=C.H2_START_MS))
    try:
        V.set_epoch(D.active_epoch(con))
        ho_end = V.current_epoch()["ho_end_ms"]
        assert ho_end - C.H2_START_MS == C.EPOCH_FORWARD_HOLDOUT_DAYS * DAY
        late = synth(T=6000 + 6 * (C.EPOCH_FORWARD_HOLDOUT_DAYS - 121), end_ms=ho_end + 20 * DAY)
        assert V.h2_index(late) < late.T, "fixture must cover the whole holdout (mature epoch)"
        assert E.gate_block_reason(con, None, 1e-4, p=late, dry_run=True) == "dry_run_on_budgeted_epoch"
        assert E.gate_block_reason(con, None, 1e-4, p=late) == "not_calibrated"     # D3d
        # WP-J J4: B = 10 is spent only when every lane has spent its EPOCH_READ_ALLOC share; the
        # running lane's share alone already blocks this lane (was one claim of B on one lane)
        assert D.claim_reads(con, V.current_epoch(), C.EPOCH_READ_BUDGET)[0] == D.read_alloc(C.LANE)
        assert E.gate_block_reason(con, None, 1e-4, p=late) == "holdout_read_alloc_exhausted"
        assert E.gate_block_reason(con, None, 1e-4, p=late, dry_run=True) == "dry_run_on_budgeted_epoch"
        for ln in sorted(set(C.EPOCH_READ_ALLOC) - {C.LANE}):
            D.claim_reads(con, V.current_epoch(), C.EPOCH_READ_BUDGET, lane=ln)
        assert D.epoch_reads(con, V.current_epoch()["epoch_id"]) == C.EPOCH_READ_BUDGET
        assert E.gate_block_reason(con, None, 1e-4, p=late) == "holdout_read_budget_exhausted"
    finally:
        V.set_epoch(None)
    con.close()


def test_analysis_scripts_never_read_past_the_seal():
    sys.path.insert(0, os.path.join(REPO, "analysis"))
    import carry_check as CC
    import dsr_rereview as DR
    p = synth(edge=0.004, seed=6)
    with _legacy_epoch():
        h2 = V.h2_index(p)
        q = _poison_after(p, h2)
        a = DR.judge(mom_genome(), p, (100, 100), 0.002 ** 2)
        b = DR.judge(mom_genome(), q, (100, 100), 0.002 ** 2)
        assert a["holdout_read"] and a["ho_hi"] == h2
        assert (a["ho_sr"], a["ho_ret"]) == (b["ho_sr"], b["ho_ret"]), (a["ho_sr"], b["ho_sr"])
        g = {"kind": "carry", "expr": ["f", "fund_last"],
             "carry": {"k": 5, "min_apr": 0.0, "hold": 18, "univ": 150, "rebal": 6, "phase": 0}}
        rng = np.random.default_rng(1)
        p.a["fund"][:] = np.abs(rng.normal(3e-4, 2e-4, p.a["fund"].shape)).astype(np.float32)
        p.a["fund_last"][:] = p.a["fund"]
        p._cache.clear()
        q = _poison_after(p, h2)
        x = CC.probe(g, p)["holdout"]
        y = CC.probe(g, q)["holdout"]
        assert x is not None and x["net"] == y["net"] and x["fund"] == y["fund"], (x["net"], y["net"])
        assert CC.probe(g, p, read_ok=False)["holdout"] is None
        # unbounded seal -> not read at all
        keep = C.H2_START_MS
        try:
            C.H2_START_MS = C.HOLDOUT_START_MS - DAY
            assert DR.judge(mom_genome(), p, (100, 100), 0.002 ** 2)["holdout_read"] is False
            assert CC.probe(g, p)["holdout"] is None
        finally:
            C.H2_START_MS = keep


# ------------------------------------------------------------------ G9
def _ref_same_window(w, p, lo, hi, n, seed):
    """Reference: every shifted book is a full weight matrix booked by B.pnl (the accounting of
    B.run: cost matrix, drift, delisting), compared with the actual book on the same rows."""
    rng = np.random.default_rng(seed)
    beat = done = 0
    for _ in range(n):
        k = int(rng.integers(C.SHIFT_LO, C.SHIFT_HI))
        a = max(lo, k + 1)
        if hi - a < C.SHIFT_MIN:
            continue
        srs = []
        for j in (0, k):
            wj = np.zeros_like(w)
            wj[j:] = w[:len(w) - j]
            y = B.ret_unit(np.asarray(B.pnl(wj, p)["net"], float)[a:hi])
            srs.append(y.mean() / y.std(ddof=1))
        beat += srs[1] >= srs[0]
        done += 1
    return (1 + beat) / (1 + done), done


def test_shift_null_same_window_seeded_fail_closed():
    p = synth(T=4500, N=20, edge=0.002, seed=8)
    g = mom_genome()
    with _legacy_epoch():
        r, s, w, (lo, hi) = V.evaluate(g, p)
        # "same accounting": the unshifted book booked by B.pnl is exactly the evaluated book
        assert np.allclose(np.asarray(B.pnl(np.asarray(w, np.float32), p)["net"]), s["net"], atol=1e-12)
        got = V.shift_null_p2(w, p, lo, hi, n=30, seed=7)
        ref, done = _ref_same_window(w, p, lo, hi, 30, 7)
        assert done >= 15, done                          # not the fail-closed branch
        assert abs(got - ref) < 1e-9, (got, ref)
        # per-genome seed: deterministic and different for different genomes
        assert V.genome_seed(g) == V.genome_seed(json.loads(json.dumps(g)))
        assert V.genome_seed(g) != V.genome_seed(mom_genome(rebal=2))
        # fail closed on EVERY lane (4 h too) when too few shifts are admissible
        short = synth(T=C.SHIFT_LO + C.SHIFT_MIN + 40, seed=9, raw=True)
        ww = np.zeros((short.T, short.N), np.float32)
        ww[::6, 1] = 0.5
        ww[::6, 2] = -0.5
        assert V.shift_null_p2(ww, short, 1, short.T, n=100, seed=1) == 1.0
        old = old_validate()
        if old is not None and C.LANE == "4h":
            assert old.shift_null_p(ww, short, 1, short.T, 0.0) < 1.0     # 4 h was exempt
        # the gate takes the max of the legacy and the same-window null
        rg = V.gate(g, p, 100, 0.002 ** 2)
        assert rg["null_p_raw"] == max(rg["null_p_legacy"], rg["null_p_same_window"]), rg
        # D3c (wave 2): the decision uses the epoch-attempt corrected value
        assert rg["null_p"] == min(1.0, rg["null_p_raw"] * rg["null_mult"]["factor"]), rg


# ------------------------------------------------------------------ G4
def test_carry_gets_lag2_and_stress():
    p = synth(T=3000, N=30, seed=17)
    rng = np.random.default_rng(4)
    p.a["fund"][:] = np.abs(rng.normal(2e-4, 2e-4, p.a["fund"].shape)).astype(np.float32)
    p.a["fund_last"][:] = p.a["fund"]
    g = {"kind": "carry", "expr": ["f", "fund_last"],
         "carry": {"k": 5, "min_apr": 0.0, "hold": 6, "univ": 150, "rebal": 6, "phase": 0}}
    with _legacy_epoch():
        r = V.gate(g, p, 500, 0.002 ** 2)
        assert r["sr_lag2"] is not None and r["carry_stress"] is not None, r
        if hasattr(B, "proxy_share"):
            assert r["proxy_share"] is not None and 0.0 <= r["proxy_share"] <= 1.0, r["proxy_share"]
        old = old_validate()
        if old is not None:
            assert old.gate(g, p, 500, 0.002 ** 2)["sr_lag2"] is None          # 987fa95 skipped it
        s, w = B.run(g, p)
        lagged = V.carry_lag_series(w, p, 1)
        assert np.allclose(lagged["net"][2:], B._carry_series(np.vstack([np.zeros((1, p.N), w.dtype), w[:-1]]), p)["net"][2:])
        lo, hi = p.T // 6, (2 * p.T) // 3                   # lane-relative window
        st = V.carry_stress(s, w, p, lo, hi)
        base = B.metrics(s, lo, hi)["sr"]
        assert st["sr_cost_x"] < base and st["sr_both"] <= st["sr_cost_x"] + 1e-12, (st, base)
        # a book whose whole profit is the first settlement after entry fails the stress
        p2 = synth(T=1200, N=12, seed=2)
        w2 = np.zeros((p2.T, p2.N), np.float32)
        w2[100::12, 1] = 1.0                                   # enter, hold one bar, exit
        p2.a["fund"][:] = 0.0
        rr = np.random.default_rng(12)
        p2.a["fund"][101::12, 1] = rr.uniform(3e-3, 7e-3, len(p2.a["fund"][101::12, 1]))   # paid on the entry bar
        s2 = B._carry_series(w2, p2)
        assert B.metrics(s2, 100, 1100)["sr"] > 0
        assert V.carry_stress(s2, w2, p2, 100, 1100)["ok"] is False


# ------------------------------------------------------------------ G15 + G16 end to end
def _noise_population(M=16, seed=20261121):
    rng = __import__("random").Random(seed)
    out = []
    while len(out) < M:
        g = G.rand_genome(rng, "free")
        if g["kind"] == "gp":
            out.append(g)
    return out + [mom_genome(+1), mom_genome(-1)]


def test_e2e_noise_never_passes_planted_effect_can():
    """G16: the whole gate on a synthetic panel with the real holdout dates.  The trial count and
    variance come from the population itself (as the ledger would).  Fixed population and seeds
    (no hunting): pure noise must produce 0 passes; the planted momentum effect passes."""
    noise = synth(seed=101)
    pop = _noise_population()
    with _legacy_epoch():
        srs = []
        for g in pop:
            try:
                srs.append(V.evaluate(g, noise)[0]["sr_bar"])
            except Exception:  # noqa: BLE001
                pass
        var_sr = float(np.var(srs, ddof=1))
        n_trials = 1000
        passed = []
        for g in pop:
            try:
                r = V.gate(g, noise, n_trials, var_sr)
            except Exception:  # noqa: BLE001
                continue
            assert r["holdout_read"] is True
            passed.append(r["passed"])
        assert len(passed) >= len(pop) - 4 and not any(passed), passed
        planted = synth(edge=0.004, seed=102)
        r = V.gate(mom_genome(), planted, n_trials, var_sr)
        assert r["passed"] is True, {k: r[k] for k in ("dsr", "null_p", "ho_sr", "pos_folds", "btc_corr",
                                                      "ho_btc_corr", "lag2_ok")}
        # G15: the same book fails when its holdout returns are BTC beta
        orig = V.btc_corr
        try:
            V.btc_corr = lambda s, p_, lo, hi: 0.0 if hi <= V.holdout_index(p_) else 0.9
            r2 = V.gate(mom_genome(), planted, n_trials, var_sr)
        finally:
            V.btc_corr = orig
        assert r2["passed"] is False and r2["btc_ho_ok"] is False, r2


def test_new_gate_never_passes_what_the_old_gate_failed():
    old = old_validate()
    if old is None:
        return skip("old validate unavailable (git)")
    cases = [(synth(edge=0.004, seed=102), mom_genome()), (synth(edge=0.002, seed=103), mom_genome(rebal=1)),
             (synth(seed=104), mom_genome())]
    p = synth(T=3000, N=30, seed=17)
    rng = np.random.default_rng(4)
    p.a["fund"][:] = np.abs(rng.normal(3e-4, 2e-4, p.a["fund"].shape)).astype(np.float32)
    p.a["fund_last"][:] = p.a["fund"]
    cases.append((p, {"kind": "carry", "expr": ["f", "fund_last"],
                      "carry": {"k": 5, "min_apr": 0.0, "hold": 18, "univ": 150, "rebal": 6, "phase": 0}}))
    old_pass = 0
    with _legacy_epoch():
        for pp, g in cases:
            for var, n_eff in ((0.002 ** 2, None), (0.02 ** 2, None), (0.002 ** 2, 1000.0), (None, 50_000.0)):
                a = V.gate(g, pp, 1000, var, n_eff=n_eff)
                b = old.gate(g, pp, 1000, var, n_eff=n_eff)
                old_pass += int(bool(b["passed"]))
                assert (not a["passed"]) or b["passed"], (g, n_eff, a["passed"], b["passed"])
                assert a["dsr"] == b["dsr"] and a["ho_sr"] == b["ho_sr"], (a["dsr"], b["dsr"])
                if n_eff is not None:                       # the V3 branch itself ran, unchanged
                    assert a["holdout_read"] and a["v3"]["fail_closed"] == b["v3"]["fail_closed"], (a["v3"], b["v3"])
                    if not b["v3"]["fail_closed"]:
                        assert a["v3"]["dsr"] == b["v3"]["dsr"] and a["v3"]["ho_t"] == b["v3"]["ho_t"]
                        assert "shadow" in a["v3"] and "shadow" not in b["v3"]
    assert old_pass > 0, "the comparison must include books the old gate passes (non-vacuous)"


# ------------------------------------------------------------------ G6 / G7
def test_union_ledger_counts_forked_prefix_once():
    d = tempfile.mkdtemp(prefix="upgf_union_", dir=TMP)
    a = D.connect(os.path.join(d, "mh.sqlite"))
    a.execute("INSERT INTO trial_ledger (lane, gen, ts, n1, n2, n_trials, n_rows, sum_sr, sum_sr2, sr_n) "
              "VALUES ('4h', 1, 1000, 500, 100, 500, 500, 0, 0, 500)")
    a.commit()
    a.close()
    shutil.copy2(os.path.join(d, "mh.sqlite"), os.path.join(d, "mh_v2.sqlite"))   # fork by copy
    a = D.connect(os.path.join(d, "mh.sqlite"))
    b = D.connect(os.path.join(d, "mh_v2.sqlite"))
    D.ledger_add(a, "4h", 2, 300, 50, [0.01] * 300)
    D.ledger_add(b, "4h", 2, 200, 50, [0.01] * 200)
    c = D.connect(os.path.join(d, "mh_v3_ind.sqlite"))
    D.ledger_add(c, "1h", 1, 70, 10, [0.01] * 70)
    na, _ = D.trial_stats(a, lane="4h", union="required")
    nb, _ = D.trial_stats(b, lane="4h", union="required")
    assert na == nb == 500 + 300 + 200 + 70, (na, nb)
    assert D.trial_stats(a, lane="4h", union="off")[0] == 800                  # the old local N
    # re-sync is idempotent
    D.sync_union(a)
    D.sync_union(b)
    assert D.trial_stats(a, lane="4h", union="required")[0] == na
    for x in (a, b, c):
        x.close()


def test_v3ind_screen_trials_enter_n_once():
    from mh import evolve as E
    con, d = fresh_db()
    n0 = D.trial_stats(con, union="required")[0]
    reg = os.path.join(d, "registered.json")
    with open(reg, "w") as f:
        json.dump({"names": ["a", "b"], "screen_trials": 42, "symbols_sha1": "x"}, f)
    assert E._record_screen_trials(con, reg)["added_now"] is True
    assert E._record_screen_trials(con, reg)["added_now"] is False          # same selection: once
    assert D.trial_stats(con, union="required")[0] == n0 + 42
    assert D.local_trials(con) == n0 + 42
    con.close()


def test_legacy_key_blocks_the_normal_form_twin():
    from mh import evolve as E
    g = {"kind": "gp", "expr": ["rank", ["f", "ret_42"]], "book": mom_genome()["book"]}
    k = G.key(g)
    if not hasattr(G, "legacy_key") or G.legacy_key(g) == k:
        return skip("genome.legacy_key equals key for this genome")
    known = {G.legacy_key(g)}
    assert k not in known                                       # the old check alone missed it
    assert E.is_known(g, k, known) is True
    assert E.is_known(mom_genome(rebal=2), G.key(mom_genome(rebal=2)), known) is False


def test_subset_cols_keeps_panel_v2_fields():
    from mh import evolve as E
    p = synth(T=300, N=12)
    if not hasattr(p, "last_src_ms"):
        return skip("Panel has no PANEL_VERSION 2 fields")
    p.liq_rank = p.liq_rank.copy()
    p.liq_rank[:, 5:8] = 10_000                                  # never in the universe
    p.last_src_ms = np.arange(12, dtype=np.int64) + 1
    p.gone_ms = np.arange(12, dtype=np.int64) * 10
    p.delisted = np.arange(12) % 2 == 0
    q = E._subset_cols(p)
    keep = [i for i in range(12) if i not in (5, 6, 7)]
    assert q.N == 9 and list(q.last_src_ms) == [i + 1 for i in keep], q.last_src_ms
    assert list(q.gone_ms) == [i * 10 for i in keep] and list(q.delisted) == [i % 2 == 0 for i in keep]
    assert q.version == p.version


def test_screened_and_stage2_recorded_without_touching_var_sr():
    con, _d = fresh_db()
    rng = np.random.default_rng(3)
    s1 = (0.05 + 0.02 * rng.standard_normal(200)).tolist()
    D.ledger_add(con, C.LANE, 1, 200, 70, s1)
    n0, v0 = D.trial_stats(con, lane=C.LANE)
    con2, _d2 = fresh_db()
    D.ledger_add(con2, C.LANE, 1, 200, 70, s1, sr_bars2=(0.2 + 0.1 * rng.standard_normal(70)).tolist(),
                 n_screened=600)
    n1, v1 = D.trial_stats(con2, lane=C.LANE)
    assert (n0, v0) == (n1, v1), ((n0, v0), (n1, v1))
    m = D.trial_measurements(con2, C.LANE)
    assert m["n_screened_by_surrogate"] == 600 and m["n_stage2"] == 70 and m["var_sr_stage2_6fold"] > 0, m
    con.close()
    con2.close()


# ------------------------------------------------------------------ G8 / G10
def test_surrogate_splits_are_time_forward_and_lineage_clean():
    from mh import evolve as E
    gens = np.repeat(np.arange(10), 50)
    groups = ["p%d" % (i // 5) for i in range(500)]                        # 5 siblings per parent
    sp = E.split_indices(gens, groups)
    tr, te = sp["time"]
    assert gens[te].min() > gens[tr].max(), (gens[te].min(), gens[tr].max())
    tr, te = sp["lineage"]
    assert not ({groups[i] for i in tr} & {groups[i] for i in te})
    assert E.split_indices(np.zeros(500), ["x"] * 500)["time"] is None


def test_streams_keyed_by_absolute_time():
    """G10: two panels whose row 0 differs by 100 bars store the same stream at different row
    indices; the absolute keys line them up, the raw row indices do not."""
    from mh import evolve as E
    con, _d = fresh_db()
    x = np.random.default_rng(0).normal(0, 0.01, 2000).astype(np.float32)
    if C.SERIES_DAILY:
        return skip("daily-stream lane: anchors are day numbers (row-shift case is a row-lane case)")
    pa = synth(T=3000, seed=1, raw=True)
    pb = synth(T=2900, seed=1, raw=True)            # same end, starts 100 bars later
    sa = (500, 2500, x)                             # rows of pa
    sb = (400, 2400, x)                             # the same bars as rows of pb
    D.put_series(con, "a", 500, 2500, x, **E._anchor(sa, pa))
    D.put_series(con, "b", 400, 2400, x, **E._anchor(sb, pb))
    D.put_series(con, "legacy", 500, 2500, x)       # no anchor (pre-upgrade row of panel pa)
    # a tool that rewrites a row positionally with another lo/hi invalidates the anchor
    D.put_series(con, "rewritten", 500, 2500, x, **E._anchor(sa, pa))
    con.execute("INSERT OR REPLACE INTO elite_returns VALUES ('rewritten', 510, 2510, ?)",
                (__import__("zlib").compress(x.tobytes()),))
    con.commit()
    rw = D.get_series_abs(con, ["rewritten"], row_offset=E._row_offset(pa), daily=False)["rewritten"]
    assert rw[0] == 510 + E._row_offset(pa), rw[0]     # legacy rule, not the stale anchor
    raw = D.get_series(con, ["a", "b"])
    assert raw["a"][0] != raw["b"][0]               # historical lo/hi kept as they were
    ab = D.get_series_abs(con, ["a", "b", "legacy"], row_offset=E._row_offset(pa), daily=False)
    assert ab["a"][0] == ab["b"][0] == ab["legacy"][0], {k: v[0] for k, v in ab.items()}
    assert E._overlap_corr(ab["a"][0], ab["a"][2], ab["b"][0], ab["b"][2], 1000) > 0.999
    assert E._abs_stream(sb, pb)[0] == ab["a"][0]
    con.close()


# ------------------------------------------------------------------ G14 / I12
def test_roundrobin_report_inside_slot_and_skip_recorded():
    from mh import roundrobin as R
    clock = [0.0]

    def runner(lane, cap, hard):
        assert hard >= cap, (cap, hard)                     # the kill never cuts the cycle's own budget
        clock[0] += hard                                    # worst case: killed at the hard cut
        return 0, hard

    def ovl(name):
        clock[0] += C.OVERLAYS[name]["time_s"] + 120
        return 0, 1.0

    rep = []

    def report(timeout_s):
        rep.append(timeout_s)
        clock[0] += timeout_s                               # worst case: report uses all of it
        return 0

    st = {"pos": 0, "cycles": 0, "per_lane": {}}
    out = R.run_slot(1680, clock=lambda: clock[0], runner=runner, overlay_runner=ovl,
                     report_runner=report, st=st, save=False)
    assert out["cycles"] >= 1 and out["overrun_s"] == 0 and clock[0] <= 1680, (out, clock[0])
    # 987fa95 arithmetic for the same slot: cap min(1620, 1680-45) = 1620, kill at cap+120 = 1740 s,
    # then a report of up to 300 s -> up to 360 s into the next slot (the overrun this fixes)
    assert min(C.LANES["4h"]["time_s"], 1680 - 45) + 120 > 1680
    assert rep and rep[0] <= R.REPORT_MAX_S, rep
    # skip recorded in its own file and a non-zero exit
    keep = (R.SKIPS, R._try_lock, R.LOCK)
    try:
        R.SKIPS = os.path.join(TMP, "skips.json")
        R.LOCK = os.path.join(TMP, "rr.lock")
        R._try_lock = lambda f: False
        argv = sys.argv
        sys.argv = ["mh.roundrobin"]
        try:
            rc = R.main()
        finally:
            sys.argv = argv
        assert rc == R.SKIP_RC != 0
        assert json.load(open(R.SKIPS))["n_skipped"] == 1
    finally:
        R.SKIPS, R._try_lock, R.LOCK = keep


# ------------------------------------------------------------------ I16
def test_sqlite_user_version_no_migrate_on_every_connect_and_checkpoint():
    d = tempfile.mkdtemp(prefix="upgf_uv_", dir=TMP)
    path = os.path.join(d, "old.sqlite")
    raw = sqlite3.connect(path)                        # a pre-upgrade DB: old schema, version 0
    raw.executescript(D.SCHEMA.split("CREATE TABLE IF NOT EXISTS holdout_epoch")[0])
    raw.commit()
    raw.close()
    con = D.connect(path)
    assert con.execute("PRAGMA user_version").fetchone()[0] == D.SCHEMA_VERSION
    assert D._has_col(con, "gate_log", "epoch_id") and D._has_table(con, "elite_anchor")
    con.close()
    keep = D.migrate
    try:
        D.migrate = lambda c: (_ for _ in ()).throw(AssertionError("migrate ran on an up-to-date DB"))
        D.connect(path).close()
    finally:
        D.migrate = keep
    con = D.connect(path)
    D.migrate(con)                                      # still public and idempotent
    ck = D.checkpoint(con, truncate_bytes=0)
    assert "passive" in ck and "error" not in ck, ck
    con.close()


# ------------------------------------------------------------------ run_cycle end to end (serial pool)
class _It(object):
    def __init__(self, fn, jobs):
        self._g = (fn(j) for j in jobs)

    def next(self, timeout=None):
        return next(self._g)


class _Pool(object):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def imap_unordered(self, fn, jobs, chunksize=1):
        return _It(fn, list(jobs))


def test_run_cycle_stamps_epoch_everywhere():
    """run_cycle needs fork; here the pool is replaced by an in-process serial one so the whole
    cycle (ledger -> union -> epoch -> claim -> gate -> bookkeeping) runs on this box."""
    from mh import evolve as E
    p = synth(T=4200, N=30, edge=0.003, seed=11)
    PN.save(p, os.environ["MH_PANEL"])
    keep = E.mp
    E.mp = types.SimpleNamespace(get_context=lambda m: types.SimpleNamespace(Pool=lambda *a, **k: _Pool()),
                                 TimeoutError=multiprocessing.TimeoutError)
    try:
        st = E.run_cycle(budget=12, time_budget=600, workers=1, seed=1)
        st2 = E.run_cycle(budget=12, time_budget=600, workers=1, seed=2)
        con = D.connect()
        # D3d: no calibration record -> the queue is logged not_calibrated, nothing read or stamped
        assert st2["gate"]["block"] == "not_calibrated", st2["gate"]
        nc = con.execute("SELECT COUNT(*), SUM(holdout_read) FROM gate_log WHERE verdict='not_calibrated'").fetchone()
        assert nc[0] > 0 and (nc[1] or 0) == 0, tuple(nc)
        assert D.epoch_reads(con, 0) == 0
        assert con.execute("SELECT COUNT(*) FROM genomes WHERE gated_ts IS NOT NULL AND dsr IS NOT NULL").fetchone()[0] == 0
        key = E.calibration_key(PN.load(os.environ["MH_PANEL"]), con=con)
        D.calibration_record(con, key, 80, 0, n_replicates=C.CALIBRATION_MIN_REPLICATES,
                             method=C.CALIBRATION_NULL_METHOD)
        con.close()
        st3 = E.run_cycle(budget=12, time_budget=600, workers=1, seed=3)
    finally:
        E.mp = keep
        V.set_epoch(None)
    assert st["eval1"] > 0 and st["epoch"]["epoch_id"] == 0 and st2["gen"] == st["gen"] + 1, st
    assert st3["gate"]["block"] is None, st3["gate"]
    con = D.connect()
    runs = con.execute("SELECT COUNT(*), MIN(epoch_id), MAX(epoch_id) FROM runs").fetchone()
    assert tuple(runs) == (3, 0, 0), tuple(runs)
    assert con.execute("SELECT COUNT(*) FROM trial_ledger WHERE epoch_id IS NULL").fetchone()[0] == 0
    gl = con.execute("SELECT COUNT(*), SUM(epoch_id IS NULL) FROM gate_log").fetchone()
    assert (gl[1] or 0) == 0, tuple(gl)
    n_read = con.execute("SELECT COUNT(*) FROM gate_log WHERE holdout_read=1").fetchone()[0]
    assert n_read > 0, "the calibrated cycle must reach the gate"
    assert D.epoch_reads(con, 0) >= n_read, (D.epoch_reads(con, 0), n_read)
    # cycle 1 had too few trials for var_sr: the gate was blocked, nobody was stamped for it
    n1 = json.loads(con.execute("SELECT notes FROM runs ORDER BY gen LIMIT 1").fetchone()[0])["gate"]
    assert n1["block"] == "var_sr_missing" and n1["dispatched"] == 0, n1
    assert D.trial_stats(con, lane=C.LANE, union="required")[0] >= D.local_trials(con)
    notes = json.loads(con.execute("SELECT notes FROM runs ORDER BY gen DESC LIMIT 1").fetchone()[0])
    assert "epoch" in notes and "gate" in notes and "trial_measurements" in notes, list(notes)
    anchored = con.execute("SELECT COUNT(*), SUM(a.t0_ms IS NULL) FROM elite_returns e "
                           "LEFT JOIN elite_anchor a ON a.key=e.key").fetchone()
    assert anchored[0] > 0 and (anchored[1] or 0) == 0, tuple(anchored)
    assert len(con.execute("PRAGMA table_info(elite_returns)").fetchall()) == 4   # positional inserts ok
    con.close()




# ================================================================== wave 2 (D2 / D3 / D12 / WP-E)
NOW = 1795737600000           # 2026-11-21 00:00 UTC (fixed "now" for the forward-epoch tests)


def test_forward_epoch_d2():
    """D2: selection ends now, the holdout is the next EPOCH_FORWARD_HOLDOUT_DAYS = 365 days
    (WP-J J3; was 121; ``days=121`` is still accepted, below 121 is rejected) that do not exist
    yet, budget B = 10, H2 needs no acknowledgement (it is selection data), a past selection end and a budget > 1 are
    rejected, and the gate never reads the immature holdout."""
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    nopanel = D.epoch_plan_forward(con, now_ms=NOW)
    assert not nopanel["ok"] and any("panel" in e for e in nopanel["errors"]), nopanel
    stale = D.epoch_plan_forward(con, now_ms=NOW, sel_end_ms=NOW, panel_last_ms=NOW + 3 * DAY)
    assert not stale["ok"] and any("panel's last bar" in e for e in stale["errors"]), stale
    plan = D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW - 4 * 3600_000)
    assert plan["ok"], plan
    ep = plan["epoch"]
    assert ep["sel_end_ms"] == ep["ho_start_ms"] == NOW and ep["read_budget"] == 10
    assert C.EPOCH_FORWARD_HOLDOUT_DAYS == 365 and C.EPOCH_MIN_HOLDOUT_DAYS == 121
    assert ep["ho_end_ms"] - NOW == C.EPOCH_FORWARD_HOLDOUT_DAYS * DAY      # WP-J J3 (was 121 d)
    assert ep["sel_end_ms"] > C.H2_START_MS                       # H2 falls in selection
    p121 = D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW - 4 * 3600_000, days=121)
    assert p121["ok"] and p121["epoch"]["ho_end_ms"] - NOW == 121 * DAY, p121           # --days 121
    for short in (120, 60):
        bad = D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW - 4 * 3600_000, days=short)
        assert not bad["ok"] and any("minimum" in e for e in bad["errors"]), bad
    past = D.epoch_plan_forward(con, sel_end_ms=NOW - 3 * C.EPOCH_FORWARD_TOL_MS, now_ms=NOW,
                                panel_last_ms=NOW - 3 * C.EPOCH_FORWARD_TOL_MS)
    assert not past["ok"] and any("in the past" in e for e in past["errors"]), past
    for b in (1, 2, 11, 100):                                       # B is fixed at 10
        for bad in (D.epoch_plan_forward(con, now_ms=NOW, read_budget=b, panel_last_ms=NOW),
                    D.epoch_plan(con, C.H2_START_MS, ack_h2=True, read_budget=b, reconstruction=True)):
            assert not bad["ok"] and any("is fixed" in e for e in bad["errors"]), bad
    D.epoch_open(con, plan)
    act = D.active_epoch(con)
    p = synth(T=5200, end_ms=NOW + 10 * DAY, edge=0.004, seed=31)   # 10 days into the holdout
    try:
        V.set_epoch(act)
        s0, sel, T = V.regions(p)
        assert sel == int(np.searchsorted(p.ts, NOW)) and p.ts[sel - 1] > C.H2_START_MS
        assert E.gate_block_reason(con, None, 1e-4, p=p) == "holdout_immature"
        r = V.gate(mom_genome(), p, 100, 0.002 ** 2, read={"granted": True, "reads_before": 0})
        assert r["holdout_read"] is False and r["not_read_reason"] == "holdout_immature", r
        assert D.epoch_reads(con, act["epoch_id"]) == 0
    finally:
        V.set_epoch(None)
    con.close()
    # CLI (dry run, real clock, fresh DB): ``--days 121`` still yields 121 days, the default 365,
    # ``--days 120`` is rejected (exit 2)
    import contextlib
    import io
    con, d = fresh_db()
    pth = os.path.join(d, "cli_panel.npz")
    PN.save(synth(T=600, N=12, end_ms=int(time.time() * 1000) - 2 * 3600_000), pth)
    for days, rc_want, len_want in (("121", 0, 121), (None, 0, 365), ("120", 2, None)):
        buf = io.StringIO()
        argv = ["epoch-open", "--panel", pth] + (["--days", days] if days else [])
        with contextlib.redirect_stdout(buf):
            rc = _run_cli(con, argv)
        out = buf.getvalue()
        assert rc == rc_want, (days, rc, out[-1500:])
        if len_want is not None:
            js = json.loads(out[:out.rindex("}") + 1])
            ne = js["new_epoch"]
            assert js["dry_run"] and js["ok"] and ne["ho_end_ms"] - ne["ho_start_ms"] == len_want * DAY, js
        else:
            assert any("minimum" in e for e in json.loads(out[:out.rindex("}") + 1])["errors"]), out
    assert D.active_epoch(con)["epoch_id"] == 0, "dry run must not open the epoch"
    con.close()


def test_multiplicity_monotone_d3c():
    legacy = {"legacy": True, "read_budget": None}
    f = [V.attempt_multiplicity(legacy, m - 1)["factor"] for m in range(1, 60)]
    assert all(b >= a >= 1.0 for a, b in zip(f, f[1:])), f
    assert abs(sum(1.0 / x for x in [m * (m + 1) for m in range(1, 200000)]) - 1.0) < 1e-4   # FWER <= alpha
    bud = {"legacy": False, "read_budget": 10}
    assert [V.attempt_multiplicity(bud, m)["factor"] for m in range(10)] == [10.0] * 10   # full B from read 1
    assert V.null_reps(bud) == 999 and V.null_reps(legacy) == 100
    assert (1.0 / (1 + 999)) * 10 <= C.PROMOTE_NULL_P < (1.0 / (1 + 100)) * 10   # 999 makes B=10 passable
    # inside the gate: corrected p >= raw p, and it grows with the attempt index
    p = synth(edge=0.004, seed=102)
    with _legacy_epoch():
        a = V.gate(mom_genome(), p, 100, 0.002 ** 2, read={"granted": True, "reads_before": 0})
        b = V.gate(mom_genome(), p, 100, 0.002 ** 2, read={"granted": True, "reads_before": 9})
    assert a["null_p"] >= a["null_p_raw"] and b["null_p"] >= a["null_p"], (a["null_p"], b["null_p"])
    assert a["null_p_raw"] == b["null_p_raw"] and b["null_mult"]["factor"] == 110.0
    assert a["passed"] is True and b["passed"] is False            # the 10th attempt cannot pass


def test_long_run_dsr_is_binding_d3b():
    """A persistent (AR 0.95) selection stream whose V3 DSR passes but whose long-run-corrected
    DSR fails: the AND rule rejects it.  The drift is set by bisection to DSR_v3 = 0.97 (no seed
    hunting)."""
    from mh import gate_v3 as G3
    rng = np.random.default_rng(20261121)
    e = rng.normal(size=9821)
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, len(e)):
        x[i] = 0.95 * x[i - 1] + np.sqrt(1 - 0.95 ** 2) * e[i]
    x = (x - x.mean()) / x.std(ddof=1)
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if G3.dsr_v3(x + mid, 1000.0, "4h")["dsr"] < 0.97:
            lo = mid
        else:
            hi = mid
    y = x + hi
    d = G3.dsr_v3(y, 1000.0, "4h")
    lr = G3.dsr_v3_lr(y, 1000.0, "4h")
    assert d["dsr"] >= G3.DSR_MIN and lr["status"] == "ok" and lr["dsr"] < G3.DSR_MIN, (d["dsr"], lr)
    assert lr["q"] == G3.LR_Q_MULT * G3.LANE_Q["4h"]
    info = {"K": 18, "S_used": 160, "n_eff": 50000.0}
    assert G3.n_eff_at(info, 10 ** 7) == 18 / 160 * 10 ** 7
    assert G3.n_eff_at(info, 1000) == 50000.0                      # never below the snapshot


def test_calibration_required_d3d():
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    p = synth()
    M = C.CALIBRATION_NULL_METHOD
    R = C.CALIBRATION_MIN_REPLICATES
    with _legacy_epoch():
        key = E.calibration_key(p, con=con)
        assert set(key) == {"epoch_id", "lane", "lane_tag", "panel_version", "gate_hash", "gate_mode",
                            "terms", "db_id"} and key["gate_mode"] == "v2", key
        assert E.gate_block_reason(con, None, 1e-4, p=p) == "not_calibrated"
        for other in ({"gate_hash": "0" * 64}, {"panel_version": key["panel_version"] - 1},
                      {"gate_mode": "v3:abc"}, {"terms": "V2"}, {"lane_tag": "v3ind"}, {"db_id": "other.sqlite"}):
            D.calibration_record(con, dict(key, **other), 100, 0, n_replicates=R, method=M)
        assert E.gate_block_reason(con, None, 1e-4, p=p) == "not_calibrated"      # none of them is this key
        D.calibration_record(con, key, 40, 0, n_replicates=R, method=M)        # ub 7.2 % > 5 %
        assert E.gate_block_reason(con, None, 1e-4, p=p) == "not_calibrated"
        D.calibration_record(con, key, 59, 0, n_replicates=R - 1, method=M)    # too few replicates
        assert E.gate_block_reason(con, None, 1e-4, p=p) == "not_calibrated"
        D.calibration_record(con, key, 59, 0, n_replicates=R, method="xsec_perm_v1")   # iid null is not binding
        assert E.gate_block_reason(con, None, 1e-4, p=p) == "not_calibrated"
        D.calibration_record(con, key, 59, 0, n_replicates=R, method=M)
        assert V.cp_upper(0, 59) <= 0.05 < V.cp_upper(0, 58)
        assert E.gate_block_reason(con, None, 1e-4, p=p) is None
        # the LATEST record of the key counts: a good one followed by a bad one blocks again
        D.calibration_record(con, key, 59, 3, n_replicates=R, method=M)
        assert E.gate_block_reason(con, None, 1e-4, p=p) == "not_calibrated"
        # the stored bound is not trusted: recomputed from the counts
        D.calibration_record(con, key, 59, 0, n_replicates=R, method=M)
        s_ = D.shared_connect(con)
        s_.execute("UPDATE gate_calibration SET fp_ub95=0.0, n_false_units=10 WHERE id=(SELECT MAX(id) FROM gate_calibration)")
        s_.commit()
        s_.close()
        ok, rec = D.calibration_ok(con, key)
        assert ok is False and rec["fp_ub95_recomputed"] > 0.05, rec
        # PANEL_VERSION is part of the key: a new panel version (e.g. v3 -> v4) starts uncalibrated
        assert D.calibration_ok(con, dict(key, panel_version=key["panel_version"] + 1))[0] is False
        assert abs(V.cp_upper(2, 200) - 0.0311) < 2e-3
    con.close()


def _years(p, lo, hi):
    return max(1e-9, (int(p.ts[hi - 1]) - int(p.ts[lo])) / (365.0 * DAY))


def test_persistence_null_builder_review3():
    """Review MAJOR 3: circ_shift_v1 keeps every name's own autocorrelation, funding persistence
    and the BTC column's identity, never uses a shift the gate's own time-shift null can undo,
    and kills a planted effect (statistical bound, any lane)."""
    sys.path.insert(0, os.path.join(REPO, "analysis"))
    import gate_null_calibration as NC
    planted = synth(T=7600, N=20, edge=0.004, seed=41)
    rng = np.random.default_rng(3)
    f = np.zeros((planted.T, planted.N), np.float32)
    f[0] = rng.normal(3e-4, 2e-4, planted.N)
    for t in range(1, planted.T):                                   # persistent funding (AR 0.98)
        f[t] = 0.98 * f[t - 1] + 0.02 * 3e-4 + rng.normal(0, 3e-5, planted.N)
    planted.a["fund"] = f
    lo, hi = NC.shift_range(planted)
    assert lo >= C.SHIFT_HI and hi <= planted.T - C.SHIFT_HI, (lo, hi)
    ks = NC.shifts_for(planted, C.CALIBRATION_MIN_REPLICATES)
    assert len(set(ks)) == len(ks) and all(lo <= k <= hi for k in ks)
    q = NC.null_circ_shift(planted, ks[0])
    k = ks[0]

    def ac1(x):
        x = np.nan_to_num(np.asarray(x, float))
        return float(np.corrcoef(x[1:], x[:-1])[0, 1])
    n = 3
    a0 = ac1(planted.a["fund"][:, n])
    a1 = ac1(q.a["fund"][:, n])
    assert abs(a0 - a1) < 0.02 and a1 > 0.9, (a0, a1)                # funding persistence kept
    assert np.array_equal(np.nan_to_num(q.a["xret"][:, planted.btc]),
                          np.nan_to_num(np.roll(planted.a["xret"][:, planted.btc], k)))   # BTC stays BTC
    from mh import feats as F
    assert np.allclose(np.nan_to_num(np.asarray(F.fund_signal(q), float)),
                       np.nan_to_num(np.asarray(F.fund_signal(planted), float)))   # features see the real history
    with _legacy_epoch():
        r_real, _s, _w, (l0, h0) = V.evaluate(mom_genome(), planted)
        r_null = V.evaluate(mom_genome(), q)[0]
    yrs = _years(planted, l0, h0)
    assert r_real["sr"] * np.sqrt(yrs) > 6.0, r_real["sr"]           # planted: t > 6
    # null: the planted alignment is gone.  On a daily grid the planted momentum also makes each
    # name's own drift persist for years (the null keeps per-name persistence by design), so the
    # bound is relative there: |t_null| < max(4, 0.3 t_real)
    t_real = r_real["sr"] * np.sqrt(yrs)
    assert abs(r_null["sr"]) * np.sqrt(yrs) < max(4.0, 0.3 * t_real), (r_null["sr"], t_real)
    iid = NC.null_xsec_perm(planted, seed=5)
    t = planted.T // 2
    assert np.allclose(np.sort(np.nan_to_num(iid.a["xret"][t])), np.sort(np.nan_to_num(planted.a["xret"][t])))


def test_calibration_script_review3():
    """The script builds its key with the live gate's key function, gates null books through the
    same code path, counts dedup-cluster units per replicate and writes a record that cannot open
    the gate unless it meets bound AND replicate count."""
    sys.path.insert(0, os.path.join(REPO, "analysis"))
    import gate_null_calibration as NC
    from mh import evolve as E
    planted = synth(T=7600, N=16, edge=0.004, seed=41)
    keep = E.mp
    try:
        rec = NC.calibrate(C.LANE, replicates=1, cycles=1, budget=8, time_s=300, workers=1, seed=3,
                           write=True, serial=True, panel=planted, iid_replicates=0, log=lambda *a: None)
    finally:
        E.mp = keep
        V.set_epoch(None)
    con = D.connect()
    with _legacy_epoch():
        key = E.calibration_key(planted, con=con)
    assert {k: rec[k] for k in key} == key, (rec, key)
    assert rec["method"] == NC.METHOD and rec["n_units"] <= rec["n_null_books"] and rec["n_false_units"] == 0, rec
    assert rec["fp_ub95"] == V.cp_upper(rec["n_false_units"], rec["n_units"])
    assert rec["passes_threshold"] is False                     # 1 replicate < CALIBRATION_MIN_REPLICATES
    ok, best = D.calibration_ok(con, key)
    assert best is not None and best["method"] == NC.METHOD and ok is False, best
    con.close()


def test_rereview_only_under_a_newer_epoch_d3e():
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    D.insert(con, {"key": "dm", "island": "free", "kind": "gp", "genome": json.dumps(mom_genome()),
                   "gen": 1, "created_ts": D.now(), "fidelity": 2, "fitness": 2.0, "sr_bar": 0.1,
                   "pos_folds": 6, "status": "demoted", "lane": C.LANE, "gated_ts": D.now(), "dsr": 0.9})
    D.log_gate(con, key="dm", ts=1, stage="rereview_v2", verdict="demoted_by_fix", prev_status="promoted",
               new_status="demoted", ho_sr=1.0, holdout_start_ms=C.HOLDOUT_START_MS, epoch_id=0)
    con.commit()
    with _legacy_epoch():
        assert E.rereview_todo(con, 3) == []                         # same (legacy) epoch: never
    D.epoch_open(con, D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW))
    try:
        V.set_epoch(D.active_epoch(con))
        todo = E.rereview_todo(con, 3)
        assert [r["key"] for r in todo] == ["dm"] and todo[0]["prev_status"] == "demoted"
        cl = {"dm": {"granted": True, "reads_before": 0, "rereview": True, "prev_status": "demoted"}}
        fail = {"holdout_read": True, "passed": False, "dsr": 0.1, "null_p": 0.5, "ho_sr": -1.0,
                "ho_ret": -0.1, "ho_mdd": 0.1, "epoch_id": 1}
        E.apply_gate_results(con, [("dm", fail, None)], cl, 100, 1e-4)
        assert con.execute("SELECT status FROM genomes WHERE key='dm'").fetchone()[0] == "demoted"
        gl = con.execute("SELECT verdict, new_status, epoch_id FROM gate_log ORDER BY id DESC LIMIT 1").fetchone()
        assert tuple(gl) == ("rereview_failed", "demoted", 1), tuple(gl)
        assert E.rereview_todo(con, 3) == []                         # once per epoch
        # a pass under the newer epoch promotes it
        D.update(con, "dm", status="demoted")
        con.execute("DELETE FROM gate_log WHERE verdict='rereview_failed'")
        con.commit()
        ok = dict(fail, passed=True, ho_sr=2.0, ho_ret=0.2)
        E.apply_gate_results(con, [("dm", ok, None)], cl, 100, 1e-4)
        assert con.execute("SELECT status FROM genomes WHERE key='dm'").fetchone()[0] == "promoted"
    finally:
        V.set_epoch(None)
    con.close()


def test_v3ind_selection_start_split_d12():
    """v3ind only: GP folds start at the stored instant (frac of first-scorable .. sel_end), the
    instant does not drift with a longer panel, the screening window ends before it, and every
    other lane's regions are unchanged."""
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    p = synth(T=5000)
    with _legacy_epoch():
        base = V.regions(p)
        keep = C.LANE_TAG
        try:
            C.LANE_TAG = "v3ind"
            V.set_lane_selection_start(None)
            st = E.resolve_lane_start(con, p)
            plan = V.lane_selection_plan(p)
            assert st == plan["start_ms"] and plan["first_idx"] < plan["start_idx"] < plan["sel_end_idx"]
            s0, sel, _T = V.regions(p)
            assert s0 == int(np.searchsorted(p.ts, st)) and sel == base[1] and s0 > base[0]
            folds = V.folds(s0, sel)
            screen_hi = s0 - 25                                       # select.screen_bounds buffer D1+1
            assert screen_hi < folds[0][0]
            longer = synth(T=5600, end_ms=NOW + 100 * DAY)
            V.set_lane_selection_start(None)
            assert E.resolve_lane_start(con, longer) == st            # frozen: no drift
            V.set_lane_selection_start(None)
            q = synth(T=5000)
            assert D.stored_lane_start_ms("v3ind", path=D.db_file(con)) == st
            V.set_lane_selection_start(st)
            assert V.regions(q)[0] == s0
            V.set_lane_selection_start(None)
            # unresolved -> fail closed
            C.LANE_TAG = "v3ind"
            orig = D.stored_lane_start_ms
            D.stored_lane_start_ms = lambda *a, **k: 0
            try:
                V.regions(q)
                raise AssertionError("an unresolved v3ind split must fail closed")
            except V.EpochError:
                pass
            finally:
                D.stored_lane_start_ms = orig
        finally:
            C.LANE_TAG = keep
            V.set_lane_selection_start(None)
        assert V.regions(p) == base                                   # other lanes unchanged
    con.close()


def test_roundrobin_lane_failure_is_visible():
    from mh import roundrobin as R
    clock = [0.0]

    def runner(lane, cap, hard):
        clock[0] += 800
        R._LAST_ERR[lane] = "SystemExit: ... Raise CELL_BUDGET to >= 99000000 or shorten"
        return 1, 800

    st = {"pos": 0, "cycles": 0, "per_lane": {}}
    out = R.run_slot(1680, clock=lambda: clock[0], runner=runner, overlay_runner=lambda n: (0, 1.0),
                     report_runner=lambda t: 0, st=st, save=False)
    assert out["failed"], out
    lf = next(iter(st["lane_failures"].values()))
    assert lf["cell_budget"] is True and "MH_CELL_BUDGET" in lf["hint"], lf
    keep = (R.run_slot, R._try_lock, R.LOCK)
    try:
        R.run_slot = lambda *a, **k: {"failed": ["1h"]}
        R._try_lock = lambda f: True
        R.LOCK = os.path.join(TMP, "rr2.lock")
        argv, sys.argv = sys.argv, ["mh.roundrobin"]
        try:
            assert R.main() == R.FAIL_RC != 0
        finally:
            sys.argv = argv
    finally:
        R.run_slot, R._try_lock, R.LOCK = keep


def test_fill_state_installed_once_and_never_none():
    from mh import evolve as E
    if not hasattr(B, "set_fill_state"):
        return skip("backtest has no fill floor API")
    keep = B.build_fill_state
    try:
        B.build_fill_state = lambda p, **k: (_ for _ in ()).throw(RuntimeError("no L2"))
        note = E.install_fill_state(synth(T=300))
        assert note["usable"] is False and "no L2" in note["error"]
        assert B._FILL["state"] is not None and B._FILL["state"]["usable"] is False
    finally:
        B.build_fill_state = keep
        B.set_fill_state(None)


# ================================================================== review round (MAJOR 1-5, minors 6-11)
LATE = 1794787200000 + 141 * DAY      # H2 + 141 d: a panel ending here covers a 121-day forward epoch at H2


def _forward_epoch(con, days=None):
    """A budgeted (B=10) forward epoch opened at the H2 instant (clock and panel passed
    explicitly).  ``days`` None = the default length (WP-J J3: EPOCH_FORWARD_HOLDOUT_DAYS = 365);
    ``days=121`` = the pre-WP-J length, whose whole holdout a panel ending at ``LATE`` covers."""
    t = C.H2_START_MS
    D.epoch_open(con, D.epoch_plan_forward(con, now_ms=t, panel_last_ms=t, days=days))
    return D.active_epoch(con)


def test_burned_read_probe_review1():
    """The reviewer's probe_burn: a ticket whose job is cut by the deadline before it touches the
    holdout must end with 0 reads (987fa95 + wave 2 claimed before dispatch and never refunded)."""
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    ep = _forward_epoch(con)
    try:
        V.set_epoch(ep)
        run, claims, refused = E.claim_gate_reads(con, [{"key": "k1"}])
        assert len(run) == 1 and D.epoch_reads(con, ep["epoch_id"]) == 0

        class _Pool:
            def imap_unordered(self, fn, jobs, chunksize=1):
                class It:
                    def next(self, timeout=None):
                        raise E.mp.TimeoutError()
                return It()
        rg, cut = E._pmap(_Pool(), E.gate_work, [("k1", {}, 1, 1.0, None, claims["k1"])], time.time() - 1)
        n, st, errs = E.apply_gate_results(con, rg, claims, 1, 1.0)
        assert D.epoch_reads(con, ep["epoch_id"]) == 0 and st["cut_before_touch"] == 1, st
        # a job that may not start any more returns expired (reachable now)
        t2 = dict(claims["k1"], start_by=time.time() - 1)
        assert E.gate_work(("k1", mom_genome(), 1, 1.0, None, t2, time.time() + 60))[2] == "expired"
        assert E.estimate_gate_seconds(synth(T=600), reps=999) > E.estimate_gate_seconds(synth(T=600), reps=100) > 0
    finally:
        V.set_epoch(None)
    con.close()


def test_killed_after_touch_is_read_no_verdict_review1():
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    ep = _forward_epoch(con)
    try:
        V.set_epoch(ep)
        run, claims, _r = E.claim_gate_reads(con, [{"key": "k1"}, {"key": "k2"}])
        # k1's worker claimed and wrote its marker, then was killed; k2 never got that far
        E._worker_claim(claims["k1"], "k1")
        E._write_marker(claims["k1"], "k1", {"reads_before": 0})
        n, st, errs = E.apply_gate_results(con, [], claims, 1, 1.0)
        assert st["read_no_verdict"] == 1 and st["cut_before_touch"] == 1, st
        assert D.epoch_reads(con, ep["epoch_id"]) == 1                       # counted, not refunded
        gl = con.execute("SELECT key, verdict, holdout_read FROM gate_log").fetchall()
        assert [tuple(r) for r in gl] == [("k1", "read_no_verdict", 1)], [tuple(r) for r in gl]
        assert not os.path.exists(E._marker_path(claims["k1"], "k1"))         # reconciled
    finally:
        V.set_epoch(None)
    con.close()


def test_claim_at_touch_selection_exit_and_b10_review1():
    """Budgeted epoch: a book failing a selection-only test never claims a read (stamped
    gated_out_selection, dsr NULL); a planted book claims exactly one read at touch time, uses
    999-replicate nulls with the full factor B=10, and passes; a refused claim reads nothing.
    WP-J: run end to end twice, on a 121-day epoch (the pre-WP-J fixture, numbers unchanged) and
    on a default 365-day epoch (panel extended by the 244 extra days, so the selection window is
    the same length and the epoch is mature)."""
    for days in (121, C.EPOCH_FORWARD_HOLDOUT_DAYS):
        _claim_at_touch_run(days)


def _claim_at_touch_run(days):
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    ep = _forward_epoch(con, days=days)
    assert ep["ho_end_ms"] - ep["ho_start_ms"] == days * DAY, ep
    extra = int(days) - 121
    p = synth(T=6000 + 6 * extra, N=24, edge=0.004, seed=61, end_ms=LATE + extra * DAY)
    calls = []

    def claim():
        calls.append(1)
        g, b = D.claim_reads(con, V.current_epoch(), 1)
        return {"granted": g == 1, "reads_before": b}
    touched = []
    try:
        V.set_epoch(ep)
        assert V.h2_index(p) < p.T, "fixture must cover the whole holdout (mature epoch)"
        r = V.gate(mom_genome(-1), p, 100, 0.002 ** 2, claim=claim, on_touch=lambda rd: touched.append(rd))
        assert r["selection_verdict"] and not calls and not touched and r["holdout_read"] is False, r
        D.insert(con, {"key": "neg", "island": "free", "kind": "gp", "genome": json.dumps(mom_genome(-1)),
                       "gen": 1, "created_ts": D.now(), "fidelity": 2, "fitness": 1.0, "sr_bar": 0.1,
                       "pos_folds": 6, "status": "elite", "lane": C.LANE})
        con.commit()
        E.apply_gate_results(con, [("neg", r, None)], {}, 100, 0.002 ** 2)
        row = con.execute("SELECT gated_ts, dsr FROM genomes WHERE key='neg'").fetchone()
        assert row[0] is not None and row[1] is None, tuple(row)
        assert con.execute("SELECT verdict, holdout_read FROM gate_log WHERE key='neg'").fetchone()[0] == "gated_out_selection"
        assert D.epoch_reads(con, ep["epoch_id"]) == 0
        r = V.gate(mom_genome(), p, 100, 0.002 ** 2, claim=claim, on_touch=lambda rd: touched.append(rd))
        assert len(calls) == 1 and len(touched) == 1 and r["holdout_read"] is True, r
        assert D.epoch_reads(con, ep["epoch_id"]) == 1                          # exactly one read
        assert r["null_reps"] == 999 and r["null_mult"]["factor"] == 10.0, r["null_mult"]
        assert r["null_p"] == min(1.0, r["null_p_raw"] * 10) and r["null_p"] <= C.PROMOTE_NULL_P, r
        # the planted book passes; on a grid where its holdout happens to load on BTC the G15
        # holdout-beta bound is the only (legitimate) rejection
        assert r["passed"] is True or (r["btc_ho_ok"] is False and r["ho_sr"] > 0 and r["dsr"] >= 0.95), r
        print(f"  claim-at-touch {days} d: passed={r['passed']} btc_ho_ok={r.get('btc_ho_ok')} "
              f"ho_sr={r['ho_sr']!r} dsr={r['dsr']!r} null_p_raw={r['null_p_raw']!r} "
              f"ho_bounds_ms={r.get('ho_bounds_ms')}")
        # spend the rest of B = 10: WP-J J4 lets this lane take only the rest of its share, the
        # other lanes take theirs (was one claim of 9 on this lane)
        assert D.claim_reads(con, V.current_epoch(), 9)[0] == D.read_alloc(C.LANE) - 1
        for ln in sorted(set(C.EPOCH_READ_ALLOC) - {C.LANE}):
            D.claim_reads(con, V.current_epoch(), 9, lane=ln)
        assert D.epoch_reads(con, ep["epoch_id"]) == C.EPOCH_READ_BUDGET == 10
        r = V.gate(mom_genome(rebal=2), p, 100, 0.002 ** 2, claim=claim)
        assert r["holdout_read"] is False and r["not_read_reason"] == "read_budget_exhausted", r
        assert len(touched) == 1 and D.epoch_reads(con, ep["epoch_id"]) == 10       # refused: nothing read
    finally:
        V.set_epoch(None)
    con.close()


def test_long_run_dsr_binding_at_gate_level_review6():
    """Minor 6: the D3b AND inside gate() is the sole blocker of a book that otherwise passes V3."""
    from mh import gate_v3 as G3
    p = synth(edge=0.004, seed=102)
    orig = G3.dsr_v3_lr
    with _legacy_epoch():
        try:
            G3.dsr_v3_lr = lambda x, n, lane, q_mult=4: {"status": "ok", "dsr": 1.0, "q": 99}
            ok = V.gate(mom_genome(), p, 1000, 0.002 ** 2, n_eff=1000.0)
            G3.dsr_v3_lr = lambda x, n, lane, q_mult=4: {"status": "ok", "dsr": 0.5, "q": 99}
            bad = V.gate(mom_genome(), p, 1000, 0.002 ** 2, n_eff=1000.0)
        finally:
            G3.dsr_v3_lr = orig
    assert ok["passed"] is True and bad["passed"] is False, (ok["passed"], bad["passed"])
    for k in ("null_p", "ho_sr", "pos_folds", "lag2_ok", "btc_ho_ok"):
        assert ok[k] == bad[k], k                                    # nothing else differs
    assert ok["v3"]["ho_t"] == bad["v3"]["ho_t"]


def test_store_loss_is_refused_and_rebuild_raises_only_review5():
    """The reviewer's probe_store: deleting mh_shared.sqlite after epoch 1 spent a read must not
    reset epochs / counters; store-rebuild reconstructs them from the lane DB (never lower)."""
    con, d = fresh_db()
    D.active_epoch(con)
    ep1 = _forward_epoch(con)
    assert D.claim_reads(con, ep1, 1, key="k1") == (1, 0)
    con.close()
    sp = os.path.join(d, C.SHARED_DB_NAME)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(sp + suf):
            os.remove(sp + suf)
    con = D.connect(os.path.join(d, "mh.sqlite"))
    from mh import evolve as E
    ep, block = E.cycle_epoch(con)
    assert ep is None and "missing" in block, block                    # gate blocked, nothing recreated
    assert not os.path.exists(sp)
    for fn in (lambda: D.trial_stats(con, union="required"),
               lambda: D.epoch_plan(con, ep1["ho_start_ms"], sel_end_ms=ep1["sel_end_ms"], ack_h2=True)):
        try:
            fn()
            raise AssertionError("must refuse while the store is missing")
        except D.SharedStoreError:
            pass
    plan = D.store_rebuild([os.path.join(d, "mh.sqlite")], apply=False)
    assert not os.path.exists(sp) and 1 in plan["epochs"]
    assert any(r["epoch_id"] == 1 and r["min_reads"] == 1 for r in plan["reads"]), plan["reads"]
    D.store_rebuild([os.path.join(d, "mh.sqlite")], apply=True)
    ep = D.active_epoch(con)
    assert ep["epoch_id"] == 1 and D.epoch_reads(con, 1) >= 1, ep
    again = D.epoch_plan(con, ep1["ho_start_ms"], sel_end_ms=ep1["sel_end_ms"], ack_h2=True, reconstruction=True)
    assert not again["ok"] and again["epoch"]["epoch_id"] == 2, again           # same window: refused
    assert D.claim_reads(con, ep, 1) == (1, 1)                                   # counter continues
    con.close()


def test_union_accumulates_on_same_gen_review7():
    con, _d = fresh_db()
    D.ledger_add(con, C.LANE, 5, 100, 10, [0.01] * 100)
    D.ledger_add(con, C.LANE, 5, 40, 4, [0.01] * 40)                 # ON CONFLICT: same (lane, gen) row
    assert D.trial_stats(con, union="required")[0] == 140
    D.sync_union(con)
    D.sync_union(con)                                                 # idempotent
    assert D.trial_stats(con, union="required")[0] == 140
    con.close()


def test_carry_flip_hits_the_first_settlement_review9():
    p = synth(T=300, N=6, seed=2, raw=True)
    w = np.zeros((p.T, p.N), np.float32)
    w[100:104, 1] = 1.0                                               # enter at 100, hold 4 bars
    p.a["fund"][:] = 0.0
    p.a["fund"][103, 1] = 2e-3                                        # first settlement 3 bars later
    adj = V._entry_settlement_flip(w, p)
    assert adj[103] == np.float32(1.0) * np.float64(p.a["fund"][103, 1]) and adj.sum() == adj[103], adj[100:106]
    p.a["fund"][101, 1] = 1e-3                                        # an earlier settlement wins
    assert V._entry_settlement_flip(w, p)[101] > 0 and V._entry_settlement_flip(w, p)[103] == 0


def test_overlay_is_epoch_aware_review10():
    from mh import overlay as OV
    leg = {"epoch_id": 0, "legacy": True}
    ep = {"epoch_id": 1, "legacy": False, "ho_start_ms": NOW, "ho_end_ms": NOW + 121 * DAY}
    assert OV.overlay_refusal(leg, 0) is None and OV.overlay_refusal(None, 0) is None
    assert OV.overlay_refusal(ep, 0) and OV.overlay_refusal(ep, NOW + DAY)
    assert OV.overlay_refusal(ep, NOW) is None and OV.seal_ms(ep) == NOW


def test_twins_get_equal_fitness_wp_e():
    from mh import evolve as E
    a = mom_genome()
    b = {"kind": "gp", "expr": ["rank", ["f", "ret_42"]], "book": dict(a["book"])}
    if G.key(a) != G.key(b) or not hasattr(G, "canonical_nodes"):
        return skip("no normal-form twin pair on this genome module")
    p = synth(edge=0.002, seed=9)
    with _legacy_epoch():
        fa = V.evaluate(a, p, nodes_=E._nodes(a))[0]["fitness"]
        fb = V.evaluate(b, p, nodes_=E._nodes(b))[0]["fitness"]
    assert E._nodes(a) == E._nodes(b) and abs(fa - fb) < 1e-9, (E._nodes(a), E._nodes(b), fa, fb)


def test_diagnostics_never_claim_a_budgeted_read_review4():
    """MAJOR 4 (runs last: opens a forward epoch on the suite's main DB): dsr_rereview never
    claims a read of a budgeted epoch, with or without --apply."""
    sys.path.insert(0, os.path.join(REPO, "analysis"))
    import dsr_rereview as DR
    con = D.connect()
    D.insert(con, {"key": "promo", "island": "free", "kind": "gp", "genome": json.dumps(mom_genome()),
                   "gen": 1, "created_ts": D.now(), "fidelity": 2, "fitness": 9.0, "sr_bar": 0.1,
                   "pos_folds": 6, "status": "promoted", "lane": C.LANE})
    con.commit()
    panel = PN.load(os.environ["MH_PANEL"])
    last = int(panel.ts[-1]) if panel is not None else NOW
    ep = D.active_epoch(con)
    if ep["legacy"]:
        D.epoch_open(con, D.epoch_plan_forward(con, now_ms=last, panel_last_ms=last))
        ep = D.active_epoch(con)
    before = D.epoch_reads(con, ep["epoch_id"])
    orig = D.claim_reads
    D.claim_reads = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a diagnostic claimed a budgeted read"))
    argv = sys.argv
    try:
        sys.argv = ["dsr_rereview", "--out", os.path.join(TMP, "rr.json")]
        DR.main()
    except SystemExit:
        pass
    finally:
        sys.argv = argv
        D.claim_reads = orig
        V.set_epoch(None)
    assert D.epoch_reads(con, ep["epoch_id"]) == before
    assert con.execute("SELECT status FROM genomes WHERE key='promo'").fetchone()[0] == "promoted"
    con.close()


def main():
    import inspect
    if C.LANE not in ("4h", "1h", "1d"):
        # 15m / 5m carry weight 0 in the round-robin (execution overlays only, no GP search and no
        # promotion gate), have no carry / ML and no V3 lane constants: the gate suite does not apply
        print("test_upg_f: skipped on lane %s (not a gated lane)" % C.LANE)
        return 0
    fails, n = 0, 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            n += 1
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, e)
    print("test_upg_f: %d tests, %d failures, %d skips%s" % (n, fails, len(SKIPS),
                                                              (" (%s)" % "; ".join(SKIPS)) if SKIPS else ""))
    shutil.rmtree(TMP, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
