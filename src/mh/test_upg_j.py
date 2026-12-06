"""WP-J tests (2026-11-22: calibration wrapper/runtime, holdout length, read allocation, search
space, inner-validation diagnostic) — synthetic data, no network, no server files.

  cd src && python -B -m mh.test_upg_j          (exit 0 = pass, one summary line)

Where a test can show the old behaviour it states what the pre-WP-J code did (old = HEAD 71ea6bd).
The parallel-gating equality test (J2) uses fork on Linux and spawn elsewhere (Windows has no
fork); the spawn path is the same code with the panel passed to the workers explicitly.
"""
import json
import math
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# spawn workers re-import this module as __mp_main__: they must reuse the parent's temp dir / env
if os.environ.get("MH_UPGJ_TMP"):
    TMP = os.environ["MH_UPGJ_TMP"]
    _OWNER = False
else:
    TMP = tempfile.mkdtemp(prefix="mh_upgj_")
    os.environ["MH_UPGJ_TMP"] = TMP
    _OWNER = True
    os.environ["MH_DB"] = os.path.join(TMP, "mh.sqlite")
    os.environ["MH_PANEL"] = os.path.join(TMP, "panel.npz")
    os.environ["MH_STATE_DIR"] = os.path.join(TMP, "state")
    os.environ.pop("MH_GATE_V3", None)
    os.environ.pop("MH_SHARED_DB", None)
    os.makedirs(os.environ["MH_STATE_DIR"], exist_ok=True)

from mh import backtest as B  # noqa: E402
from mh import db as D  # noqa: E402
from mh import feats as F  # noqa: E402
from mh import genome as G  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import panel as PN  # noqa: E402
from mh import validate as V  # noqa: E402

BAR = int(C.BAR_MS)
DAY = 86_400_000
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANALYSIS = os.path.join(REPO, "analysis")
NOW = 1795737600000           # 2026-11-21 00:00 UTC
SKIPS = []


def skip(msg):
    SKIPS.append(msg)
    print("  skip:", msg)


# ------------------------------------------------------------------ fixtures (as test_upg_f)
def synth(T=5000, N=30, edge=0.0, seed=1, end_ms=1795737600000, fund=0.0):
    """Random-walk panel ending at ``end_ms``; ``T`` in 4h-equivalent bars (= T/6 days on any lane)."""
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


def book(rebal=None, **kw):
    b = {"rebal": C.bars(24) if rebal is None else rebal, "q": 0.3, "wmode": "rank", "neutral": "dollar",
         "invvol": False, "smooth": 0.0, "univ": 150, "vt": False, "gate": None, "gate_q": 0.75, "phase": 0}
    b.update(kw)
    return b


def mom_genome(sign=1, rebal=None):
    e = ["f", "ret_42"] if sign > 0 else ["neg", ["f", "ret_42"]]
    return {"kind": "gp", "expr": e, "book": book(rebal)}


def fresh_db(name="mh.sqlite"):
    d = tempfile.mkdtemp(prefix="upgj_db_", dir=TMP)
    return D.connect(os.path.join(d, name)), d


def nc():
    if ANALYSIS not in sys.path:
        sys.path.insert(0, ANALYSIS)
    import gate_null_calibration as NC
    return NC


def epoch_dict(days, ho_start=NOW, budget=None, eid=7):
    return {"epoch_id": eid, "legacy": False, "sel_end_ms": int(ho_start), "ho_start_ms": int(ho_start),
            "ho_end_ms": int(ho_start + days * DAY), "read_budget": budget, "label": "t"}


# ================================================================== J1 calibration wrapper
def test_j1_write_refuses_fewer_replicates_than_the_minimum():
    """Old: ``--replicates 4 --write`` ran for hours and wrote a record that can never open the
    gate (n_replicates 4 < CALIBRATION_MIN_REPLICATES 5).  New: refused before anything runs."""
    NC = nc()
    assert C.CALIBRATION_MIN_REPLICATES == 5
    called = []
    keep = NC.calibrate
    NC.calibrate = lambda *a, **k: called.append(1) or {}
    try:
        for n in ("1", "4"):
            assert NC.main(["--lane", C.LANE, "--replicates", n, "--write"]) == 2
        assert not called, "refused before calibrate() ran"
        # without --write (a diagnostic run) and with enough replicates the CLI proceeds
        NC.main(["--lane", C.LANE, "--replicates", "2"])
        NC.main(["--lane", C.LANE, "--replicates", "5", "--write"])
        assert len(called) == 2
    finally:
        NC.calibrate = keep


def _bash():
    for b in ("bash",):
        try:
            if subprocess.run([b, "-c", "echo ok"], capture_output=True, text=True, timeout=30).stdout.strip() == "ok":
                return b
        except Exception:  # noqa: BLE001
            pass
    return None


def _wrapper(args, fake_env=None, timeout=60):
    """Run ops/procedures.sh with fake systemctl / systemd-run (they only echo)."""
    bash = _bash()
    fb = os.path.join(TMP, "fakebin")
    os.makedirs(fb, exist_ok=True)
    with open(os.path.join(fb, "systemctl"), "w", newline="\n") as f:
        if fake_env is None:
            f.write("#!/bin/sh\nexit 1\n")
        else:
            f.write("#!/bin/sh\ncase \"$*\" in\n  *LoadState*) echo loaded;;\n"
                    "  *Environment*) echo '%s';;\nesac\n" % " ".join(fake_env))
    with open(os.path.join(fb, "systemd-run"), "w", newline="\n") as f:
        f.write("#!/bin/sh\necho \"FAKE-SYSTEMD-RUN $*\"\n")
    for n in ("systemctl", "systemd-run"):
        os.chmod(os.path.join(fb, n), 0o755)
    env = dict(os.environ, V133_BASE=REPO, PATH=fb + os.pathsep + os.environ.get("PATH", ""))
    script = os.path.join(REPO, "ops", "procedures.sh").replace("\\", "/")
    r = subprocess.run([bash, script] + list(args), capture_output=True, text=True, timeout=timeout, env=env)
    return r.returncode, r.stdout + r.stderr


def test_j1_wrapper_target_env_and_replicates():
    """The wrapper names the rr unit (v1 | v2), copies exactly its MH_* variables (+ MH_TF = lane
    as mh.roundrobin sets it), passes --replicates 6, and refuses --apply / --key without the
    unit's environment.  Old: no target, no MH_DB/MH_TERMS/MH_GATE_V3 -> the V1/V2-gate key only,
    and --replicates 4."""
    if _bash() is None:
        skip("bash not available: wrapper test")
        return
    with open(os.path.join(REPO, "ops", "procedures.sh"), "rb") as f:
        raw = f.read()
    assert b"\r" not in raw, "procedures.sh must stay LF"
    assert b"read budget is always 1" not in raw and b"--replicates 4" not in raw
    unit_env = ["PYTHONUNBUFFERED=1", "TZ=Asia/Seoul", "MH_TERMS=V2", "MH_DB=/opt/v133_evo/db/mh_v2.sqlite",
                "MH_STATE_DIR=/opt/v133_evo/state/mh_v2", "MH_GATE_V3=1", "MH_V3_SNAPSHOT=/opt/s.json",
                "MH_V3_SNAPSHOT_SHA256=abc123", "MH_CELL_BUDGET=777", "EVO_BASE=/opt/v133_evo"]
    rc, out = _wrapper(["gate-calibration", "4h", "v2", "--apply"], fake_env=unit_env)
    assert rc == 0, out
    line = [x for x in out.splitlines() if x.startswith("FAKE-SYSTEMD-RUN")]
    assert len(line) == 1, out
    toks = line[0].split()
    es = {toks[i + 1] for i, t in enumerate(toks) if t == "-E"}
    mh = {e for e in es if e.startswith(("MH_", "EVO_BASE="))}
    assert mh == {e for e in unit_env if e.startswith(("MH_", "EVO_BASE="))} | {"MH_TF=4h"}, mh
    assert "PYTHONUNBUFFERED=1" in es and "TZ=Asia/Seoul" in es      # set by the wrapper itself
    assert "--write" in toks and toks[toks.index("--replicates") + 1] == "6", toks
    assert "--unit=v133-evo-gatecal-4h-v2" in toks and "--pipe" not in toks, toks
    rc, out = _wrapper(["gate-calibration", "1h", "v1", "--key"], fake_env=["TZ=Asia/Seoul"])
    line = [x for x in out.splitlines() if x.startswith("FAKE-SYSTEMD-RUN")][0].split()
    assert rc == 0 and "--key-only" in line and "--write" not in line, out
    assert {t for t in line if t.startswith("MH_")} == {"MH_TF=1h"}, line
    for args in (["gate-calibration", "4h", "v2", "--apply"], ["gate-calibration", "4h", "v1", "--key"]):
        rc, out = _wrapper(args, fake_env=None)                   # unit environment unreadable
        assert rc != 0 and "refusing" in out and "FAKE-SYSTEMD-RUN" not in out, out
    rc, out = _wrapper(["gate-calibration", "4h"], fake_env=unit_env)
    assert rc != 0 and "FAKE-SYSTEMD-RUN" not in out, out          # no target -> refused
    rc, out = _wrapper(["gate-calibration", "4h", "v2"], fake_env=None)   # dry run: repo copy shown
    assert rc == 0 and "MH_GATE_V3=1" in out and "FAKE-SYSTEMD-RUN" not in out, out


def test_j1_key_depends_on_the_unit_environment():
    """Why the target matters: ``evolve.calibration_key`` differs between the two rr units'
    environments (DB identity and MH_TERMS), so a record written without the unit's environment can
    never be the live key of the other unit."""
    keys = {}
    for tag, extra in (("v1", {}), ("v2", {"MH_TERMS": "V2"})):
        d = tempfile.mkdtemp(prefix="upgj_key_", dir=TMP)
        env = dict(os.environ, MH_DB=os.path.join(d, "mh_v2.sqlite" if tag == "v2" else "mh.sqlite"),
                   MH_STATE_DIR=d, MH_UPGJ_TMP="", **extra)
        env.pop("MH_UPGJ_TMP")
        code = ("import json; from mh import db as D, evolve as E, validate as V; con=D.connect(); "
                "V.set_epoch(D.active_epoch(con)); print(json.dumps(E.calibration_key(None, con=con)))")
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=300,
                           env=env, cwd=os.path.join(REPO, "src"))
        assert r.returncode == 0, r.stderr[-2000:]
        keys[tag] = json.loads(r.stdout.strip().splitlines()[-1])
    assert keys["v1"]["terms"] == "V1" and keys["v2"]["terms"] == "V2", keys
    assert keys["v1"]["db_id"] != keys["v2"]["db_id"] and keys["v1"]["gate_mode"] == keys["v2"]["gate_mode"] == "v2"


# ================================================================== J2 parallel gating
def _gate_rows():
    gs = [mom_genome(+1), mom_genome(-1), mom_genome(+1, rebal=C.bars(72)),
          {"kind": "gp", "expr": ["neg", ["f", "vol_180"]], "book": book()},
          {"kind": "gp", "expr": ["lin", 0.5, ["f", "ret_180"], ["neg", ["f", "fund_42"]]], "book": book(q=0.2)},
          {"kind": "gp", "expr": ["f", "ret_180"], "book": book(wmode="quant", q=0.2)}]
    return [{"key": G.key(g), "genome": json.dumps(g)} for g in gs]


def test_j2_parallel_gating_equals_serial():
    """J2: the per-book gating of a replicate in a worker pool gives exactly the serial verdicts
    and statistics (per key: passed, null_p, dsr, ho_sr), in the same order.  Old: serial only."""
    NC = nc()
    from mh import evolve as E
    p = synth(T=5600, N=20, edge=0.004, seed=11)
    rows = _gate_rows()
    live = {"n_trials": 200, "var_sr": 0.002 ** 2, "n_eff": None}
    keep = E._P
    try:
        V.set_epoch(None)
        E._P = p
        E.install_fill_state(p)
        out_s, out_p = {}, {}
        ser = NC.gate_books(rows, live, 1, True, lambda *a: None, results=out_s)
        par = NC.gate_books(rows, live, 3, False, lambda *a: None, results=out_p)
    finally:
        E._P = keep
        V.set_epoch(None)
    assert len(ser) == len(rows), ser                                # every book has a verdict
    assert len({round(float(out_s[k]["null_p"]), 6) for k in ser}) > 1, out_s   # distinct books, not one value
    assert list(ser.items()) == list(par.items()), (ser, par)        # same verdicts, same order
    for k in ser:
        for f in ("passed", "null_p", "dsr", "ho_sr", "sr", "fitness", "null_p_same_window"):
            assert out_s[k].get(f) == out_p[k].get(f), (k, f, out_s[k].get(f), out_p[k].get(f))
    ctx, forked = NC._pool_context()
    print("  (pool context: %s)" % ("fork" if forked else "spawn"))


def test_j2_calibration_replicates_identical_serial_and_pool():
    """J2 end to end: a tiny calibration (1 replicate, serial search) with serial gating and with
    pooled gating writes the same units / false units / books / false books and verdicts."""
    NC = nc()
    from mh import evolve as E
    planted = synth(T=7600, N=16, edge=0.004, seed=41)
    recs = []
    keep, keep_ts = E.mp, D.trial_stats
    # a fresh DB has no var_sr yet (every book would be 'var_sr_missing', i.e. no verdict): give the
    # gate a live (N, var_sr) as the real lane DB would
    D.trial_stats = lambda con, lane=None, union="best": (200, 0.002 ** 2)
    for gs in (True, False):
        con, d = fresh_db()
        try:
            rec = NC.calibrate(C.LANE, replicates=1, cycles=1, budget=8, time_s=300, workers=2, seed=3,
                               write=False, serial=True, gate_serial=gs, panel=planted, iid_replicates=0,
                               real_db=os.path.join(d, "mh.sqlite"), log=lambda *a: None)
        finally:
            E.mp = keep
            V.set_epoch(None)
            con.close()
        recs.append(rec)
    D.trial_stats = keep_ts
    a, b = (r["detail"]["per_replicate"][0] for r in recs)
    for f in ("units", "false_units", "books", "false_books"):
        assert a[f] == b[f], (f, a, b)
    assert a["timing"]["verdicts"] == b["timing"]["verdicts"], (a["timing"], b["timing"])
    assert a["books"] > 0 and a["timing"]["n_rows"] >= a["books"], a      # non-vacuous
    print("  (replicate: %d units / %d books, %d / %d false)" % (a["units"], a["books"], a["false_units"],
                                                                a["false_books"]))
    assert a["timing"]["gate_serial"] is True and b["timing"]["gate_serial"] is False
    assert "search_s" in a["timing"] and "gate_s" in a["timing"]


# ================================================================== J3 holdout length
def test_j3_121_day_and_legacy_ho_t_bit_identical():
    """Legacy epoch 0 and any 121-day epoch: the ho_t the gate uses is bit-identical to the old
    fixed ``sqrt(121/365)`` (HEAD).  The legacy bounds really are 121 days."""
    from mh import gate_v3 as G3
    assert (C.H2_START_MS - C.HOLDOUT_START_MS) == 121 * DAY
    assert V.holdout_days({"legacy": True}) == G3.HO_DAYS == 121
    assert V.holdout_days(epoch_dict(121)) == 121.0
    if C.LANE not in G3.LANE_UPY:
        skip("not a V3 lane")
        return
    rng = np.random.default_rng(5)
    for _ in range(20):
        x = rng.normal(0.001, 0.01, 400)
        old = G3.holdout_stats(x, C.LANE)["ho_t"]                       # HEAD: fixed HO_DAYS
        for ep in ({"legacy": True}, epoch_dict(121), epoch_dict(121, ho_start=NOW + 5 * DAY)):
            new = G3.holdout_stats(x, C.LANE, V.holdout_days(ep))["ho_t"]
            assert new == old, (ep, new, old)
    # gate level on a 121-day epoch: ho_t is the old sqrt(121/365) factor, bit for bit
    ep = epoch_dict(121, ho_start=NOW - 151 * DAY)
    p = synth(T=6 * 1000, N=24, edge=0.004, seed=13, end_ms=ep["ho_end_ms"] + 20 * DAY)
    try:
        V.set_epoch(ep)
        r = V.gate(mom_genome(), p, 100, 0.002 ** 2, n_eff=50.0, read={"granted": True, "reads_before": 0})
    finally:
        V.set_epoch(None)
    assert r["holdout_read"] and r["v3"]["ho_t"] == r["v3"]["ho_sr_v3"] * math.sqrt(121 / 365.0), r.get("v3")


def test_j3_365_day_epoch_scales_by_real_length():
    """365-day epoch: ho_t = ho_sr * sqrt(365/365) at gate level (old: ho_sr * sqrt(121/365), i.e.
    an observed annual SR >= 1.74 was needed for t >= 1)."""
    if C.LANE not in ("4h", "1h", "1d"):
        skip("not a V3 lane")
        return
    for days in (365, 121):
        ep = epoch_dict(days, ho_start=NOW - (days + 30) * DAY)
        p = synth(T=6 * (days + 900), N=24, edge=0.004, seed=13, end_ms=ep["ho_end_ms"] + 20 * DAY)
        try:
            V.set_epoch(ep)
            r = V.gate(mom_genome(), p, 100, 0.002 ** 2, n_eff=50.0, read={"granted": True, "reads_before": 0})
        finally:
            V.set_epoch(None)
        assert r["holdout_read"], r
        v3 = r["v3"]
        assert v3["ho_days"] == float(days), v3
        assert v3["ho_t"] == v3["ho_sr_v3"] * math.sqrt(days / 365.0), v3
        if days == 365:
            assert v3["ho_t"] == v3["ho_sr_v3"]
            assert abs(v3["ho_t"] - v3["ho_sr_v3"] * math.sqrt(121 / 365.0)) > 1e-9    # not the old factor


def test_j3_forward_epoch_365_default_days_option_and_minimum():
    """New forward epochs: 365 days by default, ``--days N`` accepted for N >= 121, rejected below.
    Old: always 121 days."""
    con, _d = fresh_db()
    D.active_epoch(con)
    plan = D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW - 3600_000)
    assert plan["ok"], plan
    assert plan["epoch"]["ho_end_ms"] - NOW == C.EPOCH_FORWARD_HOLDOUT_DAYS * DAY == 365 * DAY
    p121 = D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW - 3600_000, days=121)
    assert p121["ok"] and p121["epoch"]["ho_end_ms"] - NOW == 121 * DAY
    bad = D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW - 3600_000, days=100)
    assert not bad["ok"] and any("minimum" in e for e in bad["errors"]), bad
    con.close()
    # CLI: --days < 121 is rejected (exit 2) in forward mode
    pth = os.path.join(TMP, "cli_panel.npz")
    PN.save(synth(T=600, N=12, end_ms=int(__import__("time").time() * 1000) - 2 * 3600_000), pth)
    d = tempfile.mkdtemp(prefix="upgj_cli_", dir=TMP)
    env = dict(os.environ, MH_DB=os.path.join(d, "mh.sqlite"), MH_STATE_DIR=d)
    env.pop("MH_UPGJ_TMP", None)
    for days, rc_want in (("100", 2), ("365", 0)):
        r = subprocess.run([sys.executable, "-B", "-m", "mh.db", "epoch-open", "--days", days, "--panel", pth],
                           capture_output=True, text=True, timeout=300, env=env, cwd=os.path.join(REPO, "src"))
        assert r.returncode == rc_want, (days, r.returncode, r.stdout[-1500:], r.stderr[-1500:])
        if rc_want == 0:
            assert "dry run" in r.stdout and '"ok": true' in r.stdout, r.stdout


def test_j3_maturity_is_judged_on_the_real_end():
    """A 365-day forward epoch is immature while the panel covers 121 days of it (old: a 121-day
    epoch would already be mature there), and mature once the panel passes its real end."""
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    D.epoch_open(con, D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW))
    ep = D.active_epoch(con)
    assert ep["ho_end_ms"] - ep["ho_start_ms"] == 365 * DAY
    p_mid = synth(T=6 * 1000, N=20, seed=3, end_ms=NOW + 150 * DAY)
    p_late = synth(T=6 * 1300, N=20, seed=3, end_ms=ep["ho_end_ms"] + 20 * DAY)
    try:
        V.set_epoch(ep)
        assert V.h2_index(p_mid) >= p_mid.T
        assert E.gate_block_reason(con, None, 1e-4, p=p_mid) == "holdout_immature"
        r = V.gate(mom_genome(), p_mid, 100, 0.002 ** 2, read={"granted": True, "reads_before": 0})
        assert r["holdout_read"] is False and r["not_read_reason"] == "holdout_immature", r
        h2 = V.h2_index(p_late)
        assert h2 < p_late.T and p_late.ts[h2 - 1] + C.EXEC_MS <= ep["ho_end_ms"] < p_late.ts[h2] + C.EXEC_MS
        assert E.gate_block_reason(con, None, 1e-4, p=p_late) != "holdout_immature"
    finally:
        V.set_epoch(None)
    con.close()


# ================================================================== J4 read allocation
def test_j4_allocation_constant():
    assert C.EPOCH_READ_ALLOC == {"1h": 4, "4h": 3, "1d": 3}
    assert sum(C.EPOCH_READ_ALLOC.values()) == C.EPOCH_READ_BUDGET == 10
    assert D.read_alloc("15m") == 0 and D.read_alloc("5m") == 0


def test_j4_lane_cannot_exceed_its_share_total_unchanged():
    """Each lane claims at most its share (shared across DBs of the lane); the epoch total stays
    10; a lane outside the table gets 0.  Old: the first lane(s) to ask took all 10."""
    con, d = fresh_db()
    D.active_epoch(con)
    D.epoch_open(con, D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW))
    ep = D.active_epoch(con)
    con2 = D.connect(os.path.join(d, "mh_v2.sqlite"))             # second DB, same shared store
    try:
        assert D.claim_reads(con, ep, 12, lane="1h") == (4, 0)       # old: (10, 0)
        assert D.claim_reads(con2, ep, 1, lane="1h") == (0, 4)       # the 1h share is shared by DBs
        assert D.claim_reads(con2, ep, 1, lane="15m") == (0, 4)
        assert D.claim_reads(con2, ep, 5, lane="4h") == (3, 4)
        assert D.claim_reads(con, ep, 2, lane="1d") == (2, 7)
        assert D.reads_left(con, ep, "1d") == 1 and D.reads_left(con2, ep, "4h") == 0
        assert D.claim_reads(con2, ep, 9, lane="1d") == (1, 9)
        assert D.epoch_reads(con, ep["epoch_id"]) == 10 == C.EPOCH_READ_BUDGET
        for ln in ("1h", "4h", "1d", "15m"):
            assert D.claim_reads(con, ep, 1, lane=ln)[0] == 0
        assert {ln: D.epoch_lane_reads(con, ep["epoch_id"], ln) for ln in ("1h", "4h", "1d")} == \
            {"1h": 4, "4h": 3, "1d": 3}
        # a refund returns the lane share with the total
        D.refund_reads(con2, ep, 1, lane="4h")
        assert D.epoch_reads(con, ep["epoch_id"]) == 9 and D.reads_left(con, ep, "4h") == 1
        assert D.reads_left(con, ep, "1h") == 0
        # local mirror carries the lane
        lanes = {r[0] for r in con.execute("SELECT lane FROM holdout_claims WHERE epoch_id=?", (ep["epoch_id"],))}
        assert lanes == {"1h", "1d"}, lanes
        # the default lane is the running lane
        assert D.read_alloc() == C.EPOCH_READ_ALLOC.get(C.LANE, 0)
    finally:
        con2.close()
        con.close()


def test_j4_legacy_epoch_unaffected():
    """Epoch 0 (legacy, no budget): everything granted as before, no lane counter written."""
    con, _d = fresh_db()
    ep = D.active_epoch(con)
    assert ep["legacy"] and ep["read_budget"] is None
    g, b = D.claim_reads(con, ep, 25, lane="15m")
    assert g == 25 and b == 0
    assert D.reads_left(con, ep, "15m") is None
    s = D.shared_connect(con)
    try:
        assert s.execute("SELECT COUNT(*) FROM holdout_lane_reads").fetchone()[0] == 0
    finally:
        s.close()
    con.close()


def test_j4_dispatch_and_block_follow_the_lane_share():
    """``claim_gate_reads`` dispatches nothing and ``gate_block_reason`` blocks the lane once its
    share is spent although the epoch still has reads left (other lanes' shares)."""
    from mh import evolve as E
    con, _d = fresh_db()
    D.active_epoch(con)
    D.epoch_open(con, D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW, days=121))
    ep = D.active_epoch(con)
    p = synth(T=6 * 900, N=20, seed=5, end_ms=ep["ho_end_ms"] + 20 * DAY)
    todo = [{"key": "k%d" % i, "genome": json.dumps(mom_genome())} for i in range(3)]
    try:
        V.set_epoch(ep)
        run, tickets, n_ref = E.claim_gate_reads(con, todo)
        assert len(run) == 3 and n_ref == 0 and all(t["lane"] == C.LANE for t in tickets.values())
        share = D.read_alloc(C.LANE)
        assert D.claim_reads(con, ep, share, lane=C.LANE)[0] == share
        assert D.epoch_reads(con, ep["epoch_id"]) < C.EPOCH_READ_BUDGET        # budget not spent
        run, tickets, n_ref = E.claim_gate_reads(con, todo)
        assert run == [] and n_ref == 3, (run, n_ref)
        assert E.gate_block_reason(con, None, 1e-4, p=p) == "holdout_read_alloc_exhausted"
        # the deferred worker claim names the lane of the ticket
        t = {"db_file": D.db_file(con), "epoch": dict(ep), "lane": C.LANE}
        assert E._worker_claim(t, "k0") == {"granted": False, "reads_before": share}
    finally:
        V.set_epoch(None)
    con.close()


def test_j4_store_rebuild_restores_lane_counters():
    """A lost shared store is rebuilt with the lane counters from the lane DB's claims (they only
    ever rise), so a lane cannot re-spend its share after a rebuild."""
    con, d = fresh_db()
    D.active_epoch(con)
    D.epoch_open(con, D.epoch_plan_forward(con, now_ms=NOW, panel_last_ms=NOW))
    ep = D.active_epoch(con)
    assert D.claim_reads(con, ep, 3, lane="4h")[0] == 3
    path = D.shared_path(con)
    dbp = D.db_file(con)
    con.close()
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(path + suf):
            os.remove(path + suf)
    out = D.store_rebuild([dbp], apply=True)
    assert any(r["lane"] == "4h" and r["min_reads"] == 3 for r in out["lane_reads"]), out
    con = D.connect(dbp)
    try:
        ep = D.active_epoch(con)
        assert D.epoch_lane_reads(con, ep["epoch_id"], "4h") == 3
        assert D.claim_reads(con, ep, 1, lane="4h")[0] == 0
    finally:
        con.close()


# ================================================================== J5 search space
def _big_tree(rng, terms, n=30):
    t = ["f", rng.choice(terms)]
    while G.nodes(t) < n:
        t = ["add", t, ["neg", ["f", rng.choice(terms)]]] if rng.random() < 0.5 else \
            ["lin", 0.5, t, ["ts_mean", F.WINDOWS[0], ["f", rng.choice(terms)]]]
    return t


def test_j5_caps_on_new_genomes_and_old_genomes_still_evaluate():
    """MAX_NODES 12 / MAX_DEPTH 4 (old 25 / 6) for every random, mutated and crossed GP child, also
    when the parents are archived trees far above the cap; such an archived tree still evaluates."""
    assert (C.MAX_NODES, C.MAX_DEPTH) == (12, 4)
    rng = random.Random(9)
    terms = F.island_terminals("free")
    big = {"kind": "gp", "expr": _big_tree(rng, terms, 30), "book": book(rebal=C.bars(4))}
    assert G.nodes(big["expr"]) >= 30
    p = synth(T=3000, N=20, seed=2)
    with V_legacy():
        res, _s, _w, _ = V.evaluate(big, p, nodes_=G.canonical_nodes(big))   # loads + evaluates
    assert np.isfinite(res["fitness"])
    n = 0
    for i in range(1500):
        isl = C.ISLANDS[i % len(C.ISLANDS)]
        for g in (G.rand_genome(rng, isl), G.mutate(big, rng, isl), G.crossover(big, big, rng, isl),
                  G.crossover(big, G.rand_genome(rng, isl), rng, isl)):
            if g["kind"] != "gp":
                continue
            n += 1
            assert G.nodes(g["expr"]) <= C.MAX_NODES and G.depth(g["expr"]) <= C.MAX_DEPTH, g["expr"]
    assert n > 3000


class V_legacy:
    def __enter__(self):
        V.set_epoch(None)

    def __exit__(self, *a):
        V.set_epoch(None)
        return False


def test_j5_rebal_space_and_children_conform():
    """BOOK_SPACE rebal = {24 h, 72 h} (old {4, 8, 24, 72} h); children of an archived 4 h / 8 h book
    land in the space (old: inherited); an archived short-rebal genome still evaluates."""
    want = tuple(sorted({C.bars(h) for h in (24, 72)}))
    assert G.BOOK_SPACE["rebal"] == want
    rng = random.Random(4)
    short = {"kind": "gp", "expr": ["f", "ret_42"], "book": book(rebal=C.bars(4), phase=min(3, C.bars(4) - 1))}
    ml = {"kind": "ml", "ml": {"feats": ["ret_6", "ret_42", "vol_42", "size", "fund_42"], "h": C.bars(24),
                               "leaves": 7, "lr": 0.05, "trees": 60, "train": C.bars(8760),
                               "retrain": C.bars(720)}, "book": book(rebal=C.bars(8))}
    for i in range(800):
        isl = C.ISLANDS[i % len(C.ISLANDS)]
        for g in (G.rand_genome(rng, isl), G.mutate(short, rng, isl), G.mutate(ml, rng, isl),
                  G.crossover(short, short, rng, isl), G.crossover(ml, ml, rng, isl)):
            b = g.get("book")
            if b is None:
                assert g["kind"] == "carry" and g["carry"]["rebal"] in want
                continue
            assert b["rebal"] in want and 0 <= b["phase"] < b["rebal"], b
    p = synth(T=3000, N=20, seed=2)
    with V_legacy():
        res = V.evaluate(short, p)[0]
    assert np.isfinite(res["fitness"]) and res["turn"] > 0


def test_n_every_seed_book_conforms_to_book_space():
    """WP-N: seeds obey the children's rule.  Every seed's book lies in ``BOOK_SPACE`` (every gene
    in its space, exactly the BOOK_SPACE genes + phase, phase in [0, rebal)), ``_conform_book`` is a
    no-op on it, carry seeds rebalance on the same {24 h, 72 h} grid, and seed keys are distinct.
    Old (pre-WP-N): the ret_6 reversal and delev_6 seeds rebalanced every 4 h and fund_chg every
    8 h (1 / 1 / 2 bars on 4h), outside BOOK_SPACE["rebal"] = (6, 18)."""
    allowed = set(G.BOOK_SPACE) | {"phase"}
    seeds = G.seeds()
    assert seeds
    keys = [G.key(g) for _i, g in seeds]
    assert len(set(keys)) == len(keys), keys
    by_expr = {}
    for isl, g in seeds:
        assert isl in C.ISLANDS, isl
        if g["kind"] == "carry":
            c = g["carry"]
            assert c["rebal"] in G.BOOK_SPACE["rebal"] and 0 <= c["phase"] < c["rebal"], c
            continue
        b = g["book"]
        assert set(b) == allowed, sorted(set(b) ^ allowed)
        for k, space in G.BOOK_SPACE.items():
            assert b[k] in space, (k, b[k], space)
        assert isinstance(b["phase"], int) and 0 <= b["phase"] < b["rebal"], b
        assert b["rebal"] * C.BAR_HOURS >= 24 - 1e-9, b
        assert G._conform_book(b) == b
        if g["kind"] == "gp":
            by_expr[json.dumps(g["expr"])] = b
    for e in (["neg", ["f", "ret_6"]], ["neg", ["f", "fund_chg"]], ["f", "delev_6"]):
        assert by_expr[json.dumps(e)]["rebal"] == C.bars(24), (e, by_expr[json.dumps(e)])


def _rand_sign_tree(rng, terms, d=3):
    if d <= 1:
        t = ["f", rng.choice(terms)]
        return ["neg", t] if rng.random() < 0.4 else t
    op = rng.choice(("add", "sub", "mul", "div", "max", "min", "neg", "ts_mean", "lin"))
    if op == "neg":
        return ["neg", _rand_sign_tree(rng, terms, d - 1)]
    if op == "ts_mean":
        return ["ts_mean", F.WINDOWS[1], _rand_sign_tree(rng, terms, d - 1)]
    if op == "lin":
        return ["lin", 0.4, _rand_sign_tree(rng, terms, d - 1), _rand_sign_tree(rng, terms, d - 1)]
    return [op, _rand_sign_tree(rng, terms, d - 1), _rand_sign_tree(rng, terms, d - 1)]


def _mirror(t):
    """Swap the arguments of every commutative node (lin with 1 - w): an equivalent expression."""
    if t[0] == "f":
        return list(t)
    if t[0] in F.UNARY:
        return [t[0], _mirror(t[1])]
    if t[0] in F.TSOPS:
        return [t[0], t[1], _mirror(t[2])]
    if t[0] == "lin":
        return ["lin", round(1 - t[1], 2), _mirror(t[3]), _mirror(t[2])]
    if t[0] in ("add", "mul", "max", "min"):
        return [t[0], _mirror(t[2]), _mirror(t[1])]
    return [t[0], _mirror(t[1]), _mirror(t[2])]


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and \
        np.array_equal(np.nan_to_num(a, nan=0.0), np.nan_to_num(b, nan=0.0))


def test_j5_sign_algebra_is_exact_property():
    """Property test on a random synthetic panel: every rewrite of rule set 2 gives a BITWISE equal
    signal and identical target weights (rank and quant books), and the rewritten / mirrored forms
    share one key.  Old (HEAD): add(a, neg b) and sub(a, b) had different keys."""
    p = synth(T=1500, N=25, seed=8)
    terms = [t for t in F.island_terminals("free") if t in ("ret_6", "ret_42", "ret_180", "vol_42", "vol_180",
                                                            "fund_42", "maxret_42", "size", "oi_chg_6")]
    rng = random.Random(17)
    b = book()
    for _ in range(60):
        t = _rand_sign_tree(rng, terms, rng.choice((2, 3, 3)))
        c = G.canon_tree(t, root=False)
        sa, sc = G.evaluate(t, p), G.evaluate(c, p)
        assert _eq(sa, sc), (t, c)
        for wm in ("rank", "quant"):
            bb = dict(b, wmode=wm)
            assert np.array_equal(B.target_weights(sa, p, bb), B.target_weights(sc, p, bb)), (t, c, wm)
        g, gm = {"kind": "gp", "expr": t, "book": b}, {"kind": "gp", "expr": _mirror(t), "book": b}
        assert G.key(g) == G.key(gm), (t, _mirror(t))
        assert G.key({"kind": "gp", "expr": c, "book": b}) == G.key(g)
    a_, b_ = ["f", "ret_42"], ["f", "vol_42"]
    pairs = [(["add", a_, ["neg", b_]], ["sub", a_, b_]), (["add", ["neg", b_], a_], ["sub", a_, b_]),
             (["sub", a_, ["neg", b_]], ["add", a_, b_]), (["sub", ["neg", a_], ["neg", b_]], ["sub", b_, a_]),
             (["mul", ["neg", a_], ["neg", b_]], ["mul", a_, b_]), (["div", ["neg", a_], ["neg", b_]], ["div", a_, b_])]
    for x, y in pairs:
        gx, gy = {"kind": "gp", "expr": x, "book": b}, {"kind": "gp", "expr": y, "book": b}
        assert G.key(gx) == G.key(gy), (x, y)
        assert G.key_v1(gx) != G.key_v1(gy), (x, y)                # old normal form kept them apart
        assert _eq(G.evaluate(x, p), G.evaluate(y, p)), (x, y)
        assert G.canonical_nodes(gx) == G.canonical_nodes(gy)
    # add(neg a, neg b) is NOT rewritten (would flip the sign of exact zeros); its commuted twin
    # still shares its key as before
    # off switch: CANON_RULES = 1 gives exactly the 11-21 normal form (key == key_v1)
    keep = G.CANON_RULES
    try:
        G.CANON_RULES = 1
        rng1 = random.Random(23)
        for _ in range(40):
            g = {"kind": "gp", "expr": _rand_sign_tree(rng1, terms, 3), "book": b}
            assert G.key(g) == G.key_v1(g)
    finally:
        G.CANON_RULES = keep
    nn = {"kind": "gp", "expr": ["add", ["neg", a_], ["neg", b_]], "book": b}
    assert G.canonical(nn)["expr"][0] == "add"
    assert G.key(nn) == G.key({"kind": "gp", "expr": ["add", ["neg", b_], ["neg", a_]], "book": b})


def test_j5_keys_unchanged_where_rules_do_not_apply_and_is_known_finds_v1_rows():
    """Backward compatibility: a genome the new rules do not touch keeps its archived key
    (key == key_v1, e.g. every seed); a row archived under the 11-21 normal form (key_v1) or the raw
    key still blocks its new-normal-form twin in ``evolve.is_known``."""
    from mh import evolve as E
    for _isl, g in G.seeds():
        assert G.key(g) == G.key_v1(g), g
    b = book()
    x = {"kind": "gp", "expr": ["add", ["f", "ret_42"], ["neg", ["f", "vol_42"]]], "book": b}
    y = {"kind": "gp", "expr": ["sub", ["f", "ret_42"], ["f", "vol_42"]], "book": b}
    assert G.key(x) == G.key(y) != G.key_v1(x)
    assert E.is_known(x, G.key(x), {G.key_v1(x)}) is True             # archived 11-21..WP-J
    assert E.is_known(x, G.key(x), {G.legacy_key(x)}) is True         # archived before 11-21
    assert E.is_known(x, G.key(x), {G.key(y)}) is True                # its new twin
    assert E.is_known(x, G.key(x), {"0123456789abcdef"}) is False


def test_j5_z_at_root_is_not_equivalent_counterexample():
    """Why ``z`` directly under the root is not stripped: cs_z maps a row whose dispersion is below
    the float floor to 0 (and clips at +-5), so the book's weights differ from the raw signal's."""
    p = synth(T=600, N=25, seed=3)
    x = np.asarray(F.terminal(p, "ret_42"), np.float64).copy()
    R = B.rebal_rows(p, C.bars(24), 0)
    r0 = int(R[len(R) // 2])
    x[r0] = 1.0 + 1e-9 * np.arange(p.N)                 # real but tiny dispersion on one rebalance row
    wx = B.target_weights(x, p, book())
    wz = B.target_weights(F.cs_z(x), p, book())
    assert not np.array_equal(wx, wz)
    assert np.abs(wx[r0]).sum() > 0 and np.abs(wz[r0]).sum() == 0
    g = {"kind": "gp", "expr": ["z", ["f", "ret_42"]], "book": book()}
    assert G.canonical(g)["expr"][0] == "z" and G.key(g) != G.key(mom_genome())


# ================================================================== J6 inner-validation diagnostic
def test_j6_fit_inner_and_last_fold_are_diagnostic_only():
    """``evaluate`` adds ``fit_inner`` (fitness formula on folds 1..k-1) and ``sr_last_fold``;
    ``fitness`` itself is unchanged (same formula on all folds)."""
    p = synth(T=4000, N=20, edge=0.002, seed=21)
    with V_legacy():
        s0, sel, _ = V.regions(p)
        fl = V.folds(s0, sel)
        res, s, _w, _ = V.evaluate(mom_genome(), p, nodes_=3)
        r1 = V.evaluate(mom_genome(), p, fl=[fl[-1]], sel_end=sel, nodes_=3)[0]
    fm = [B.metrics(s, a, b) for a, b in fl]
    assert res["fitness"] == V.fitness_from(fm, 3)[0]
    assert res["fit_inner"] == V.fitness_from(fm[:-1], 3)[0]
    assert res["sr_last_fold"] == fm[-1]["sr"]
    assert r1["fit_inner"] is None and r1["sr_last_fold"] is None        # one fold: nothing to split


def test_j6_inner_validation_spearman_per_island():
    from mh import evolve as E
    res2, isl = {}, {}
    for i in range(12):
        res2["a%d" % i] = {"fit_inner": float(i), "sr_last_fold": float(i) ** 2}          # rho +1
        isl["a%d" % i] = "free"
        res2["b%d" % i] = {"fit_inner": float(i), "sr_last_fold": -float(i)}             # rho -1
        isl["b%d" % i] = "trend"
    res2["c0"] = {"fit_inner": None, "sr_last_fold": None}
    isl["c0"] = "carry"
    out = E.inner_validation(res2, isl)
    assert out["by_island"]["free"] == {"n": 12, "rho": 1.0}
    assert out["by_island"]["trend"] == {"n": 12, "rho": -1.0}
    assert out["by_island"]["carry"] == {"n": 0, "rho": None}
    assert out["all"]["n"] == 24 and out["all"]["rho"] is not None
    from scipy.stats import spearmanr
    xs = [res2[k]["fit_inner"] for k in res2 if res2[k]["fit_inner"] is not None]
    ys = [res2[k]["sr_last_fold"] for k in res2 if res2[k]["fit_inner"] is not None]
    assert abs(out["all"]["rho"] - spearmanr(xs, ys).correlation) < 1e-4
    assert E._spearman([1, 2, 3], [3, 2, 1]) is None                  # fewer than 5 pairs


# ================================================================== runner
def main():
    import inspect
    import traceback
    if C.LANE not in ("4h", "1h", "1d"):
        print("test_upg_j: skipped on lane %s (not a gated lane)" % C.LANE)
        return 0
    fails, n = 0, 0
    only = set(sys.argv[1:])
    for name, fn in list(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn) and (not only or name in only):
            n += 1
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                traceback.print_exc()
                print("FAIL", name, e)
    print("test_upg_j: %d tests, %d failures, %d skips%s" % (n, fails, len(SKIPS),
                                                              (" (%s)" % "; ".join(SKIPS)) if SKIPS else ""))
    if _OWNER:
        shutil.rmtree(TMP, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
