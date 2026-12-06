"""Tests for the pre-registered gate V3 module (``mh.gate_v3``, no network).

  cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python -m pytest -q mh/test_gate_v3.py

The full numeric equivalence with the frozen reference implementation is checked against
``reports/v3_golden_fixture_20261119.json`` (15 cases, 1e-9) by
``analysis/v3_operating_dump.py`` + ``analysis/v3_spec_ref.py --verify-operating``; these tests
pin the boundary rules that must never drift and the snapshot safety gate.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("MH_GATE_V3", None)

from mh import gate_v3 as G  # noqa: E402
from mh import mhconfig as C  # noqa: E402


def test_lane_constants_match_mhconfig():
    upy, q = G.lane_params(C.LANE)
    assert (upy, q) == (G.LANE_UPY[C.LANE], G.LANE_Q[C.LANE]), (C.LANE, upy, q)


def test_lane_params_per_lane_by_name():
    """1d needs q=5 days / UPY=365 even though BAR_HOURS >= 4 (the 2026-11-19 review bug)."""
    for lane in ("4h", "1h", "1d"):
        assert G.lane_params(lane) == (G.LANE_UPY[lane], G.LANE_Q[lane])
    assert G.lane_params("1d") == (365, 5)
    assert G.lane_params("4h") == (2190, 6)
    # and the live check must pass under each lane's own MH_TF (subprocess: mhconfig is import-time)
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for lane in ("4h", "1h", "1d"):
        code = ("import sys; sys.path.insert(0, %r); from mh import gate_v3 as G; "
                "print(G.lane_params(%r))" % (src, lane))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=dict(os.environ, MH_TF=lane), cwd=src)
        assert r.returncode == 0, (lane, r.stderr[-400:])
        assert str(G.LANE_UPY[lane]) in r.stdout, (lane, r.stdout)


def test_n_eff_clips_and_counts_clusters():
    rng = np.random.default_rng(1)
    a = rng.normal(size=400)
    ser = [a, a + 0.05 * rng.normal(size=400), rng.normal(size=400), rng.normal(size=400)]
    out = G.n_eff(ser, 10_000)
    assert out["status"] == "ok" and out["K"] == 3 and out["S_used"] == 4
    assert out["n_eff"] == 3 / 4 * 10_000
    small = G.n_eff(ser, 3)                     # N < K -> clipped to N
    assert small["n_eff"] == 3.0


def test_n_eff_boundary_rho_merge_and_equals_discipline():
    n = 200
    s1 = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)])
    s2 = s1.copy(); s2[0:50] *= -1.0            # rho = 0.50 exactly -> merge (>= cut)
    s3 = s1.copy(); s3[100:152] *= -1.0         # rho = 0.48 -> no merge
    rng = np.random.default_rng(20261129)
    s4 = np.sign(rng.normal(size=n)); s4[s4 == 0] = 1.0
    out = G.n_eff([s1, s2, s3, s4], 1000)       # 4 streams, exactly one merge -> K = 3
    assert out["status"] == "ok" and out["K"] == 3, out
    strict = G.n_eff([s1, s3, s4], 1000)        # 0.48 must not merge
    assert strict["K"] == 3, strict


def test_n_eff_fail_closed_paths():
    rng = np.random.default_rng(2)
    assert G.n_eff([rng.normal(size=300)], 1000)["status"] == "fail_closed"
    assert G.n_eff([rng.normal(size=300), rng.normal(size=400), rng.normal(size=300)],
                   1000)["status"] == "fail_closed"
    assert G.n_eff([rng.normal(size=20)] * 4, 1000)["status"] == "fail_closed"
    zero = np.zeros(300)
    assert G.n_eff([rng.normal(size=300), zero, zero], 1000)["status"] == "fail_closed"
    nan = rng.normal(size=300); nan[3] = np.nan
    out = G.n_eff([rng.normal(size=300), nan, rng.normal(size=300), rng.normal(size=300)], 1000)
    assert out["status"] == "ok" and out["dropped_nan"] == 1


def test_dsr_v3_and_holdout_shapes():
    rng = np.random.default_rng(3)
    x = rng.normal(size=1600) + 3.0 / math.sqrt(365.0)
    d = G.dsr_v3(x, 50_000, "1h")
    assert d["status"] == "ok" and 0.0 <= d["dsr"] <= 1.0
    assert d["sr_ann"] == d["sr_u"] * math.sqrt(365)
    assert d["t_eff"] > 0 and d["f"] >= 1.0
    assert G.dsr_v3(np.zeros(1600), 1000, "1h")["status"] == "fail_closed"
    bad = x.copy(); bad[0] = np.nan
    assert G.dsr_v3(bad, 1000, "1h")["status"] == "fail_closed"
    h = G.holdout_stats(rng.normal(size=121) + 0.1, "1d")
    assert h["status"] == "ok" and h["ho_t"] == h["ho_sr"] * math.sqrt(121 / 365.0)
    assert "ho_t_corr" in h


def test_snapshot_must_match_its_hash_and_db():
    d = tempfile.mkdtemp(prefix="v3snap_")
    path = os.path.join(d, "snap.json")
    doc = {"kind": "gate_v3_neff_snapshot", "created_kst": "x", "db": os.path.abspath(C.DB_PATH),
           "n_global_trials": 100000, "lanes": {C.LANE: {"status": "ok", "S": 160, "S_used": 160,
                                                          "K": 18, "n_eff": 71576.4,
                                                          "n_global_trials": 100000}}}
    with open(path, "w") as f:
        json.dump(doc, f)
    good = G._sha256_file(path)
    got, sha = G.load_snapshot(path, good)
    assert sha == good and G.lane_n_eff(got, C.LANE, sha)["n_eff"] == 71576.4
    doc["lanes"][C.LANE]["n_eff"] = 5.0                    # outside [K=18, N] -> fail closed
    with open(path, "w") as f:
        json.dump(doc, f)
    try:
        G.lane_n_eff(doc, C.LANE, G._sha256_file(path))
    except G.GateV3Error:
        pass
    else:
        raise AssertionError("N_eff outside [K, N] must fail closed")
    doc["lanes"][C.LANE]["n_eff"] = 71576.4
    for bad_sha in ("", "0" * 64):
        try:
            G.load_snapshot(path, bad_sha)
        except G.GateV3Error:
            pass
        else:
            raise AssertionError("a snapshot without a matching sha256 must fail closed")
    doc["db"] = "/other/db.sqlite"
    with open(path, "w") as f:
        json.dump(doc, f)
    try:
        G.load_snapshot(path, G._sha256_file(path))
    except G.GateV3Error:
        pass
    else:
        raise AssertionError("a snapshot of another DB must fail closed")


def test_flag_is_env_only():
    os.environ.pop("MH_GATE_V3", None)
    assert G.enabled() is False
    os.environ["MH_GATE_V3"] = "1"
    try:
        assert G.enabled() is True
    finally:
        os.environ.pop("MH_GATE_V3", None)


if __name__ == "__main__":
    import inspect
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, e)
    print("failures:", fails)
    sys.exit(1 if fails else 0)
