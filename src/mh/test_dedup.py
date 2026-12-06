"""Tests for the gate-entry duplicate check and the repaired ``db.dup_of`` (no network).

  cd /opt/v133_evo/src && /opt/v133_evo/venv/bin/python -m pytest -q mh/test_dedup.py
  (or: python mh/test_dedup.py)

Why these exist: until 2026-11-19 ``dup_of`` returned ``None`` on **every** live cycle
(``evolve`` passed only the promoted keys as ``series``, so ``key not in series`` fired for an
elite candidate; and the comparison set was ``status='promoted'``, of which the DB had none).
``gate_log`` proof: 468 cycle attempts, 0 ``demoted_dup``.  These tests pin the fix:
  1. a candidate is compared against a *better elite* (not only a promoted book),
  2. the candidate's own stream is what makes the check possible at all,
  3. ``gate_todo`` blocks a copy before the gate (``skipped_dup``, holdout never read) and
     still queues a distinct book,
  4. a candidate without a cached stream is kept, not silently dropped.
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix="mh_dedup_")
os.environ["MH_DB"] = os.path.join(TMP, "mh.sqlite")
os.environ["MH_PANEL"] = os.path.join(TMP, "panel.npz")
os.environ["MH_STATE_DIR"] = os.path.join(TMP, "state")
os.environ.pop("MH_GATE_V3", None)
os.makedirs(os.environ["MH_STATE_DIR"], exist_ok=True)

from mh import db as D  # noqa: E402
from mh import evolve as E  # noqa: E402
from mh import mhconfig as C  # noqa: E402

COLS = ("key", "island", "kind", "genome", "desc", "gen", "created_ts", "fidelity", "fitness",
        "sr_bar", "pos_folds", "status", "lane", "gated_ts")


def fresh_db():
    path = os.path.join(tempfile.mkdtemp(prefix="mh_dedup_db_"), "mh.sqlite")
    return D.connect(path)


def add(con, key, fitness, status="elite", gated=None, pos_folds=6, lane=None, dsr=None):
    """``dsr`` not None means the holdout was read for this book (it is a dedup reference)."""
    D.insert(con, {"key": key, "island": "free", "kind": "gp", "genome": json.dumps({"kind": "gp"}),
                   "descr": key, "gen": 1, "created_ts": D.now(), "fidelity": 2, "fitness": fitness,
                   "sr_bar": fitness, "pos_folds": pos_folds, "status": status,
                   "lane": lane or C.LANE, "gated_ts": gated, "dsr": dsr})


def gated(con, key, verdict="gated_out"):
    """Mark a book as gated: gate_log row + the statistic that only a holdout read produces.

    The reference rule is ``gated_ts IS NOT NULL AND dsr IS NOT NULL`` — the dsr is what says
    the holdout was read (a ``skipped_dup`` copy and a seed stamp have dsr NULL).
    """
    D.log_gate(con, key=key, ts=D.now(), stage="cycle", verdict=verdict, prev_status="elite",
               new_status="elite", detail='{"lane":"test"}')
    if verdict != "skipped_dup":
        con.execute("UPDATE genomes SET dsr=0.5 WHERE key=?", (key,))
    con.commit()


def put(con, key, x, lo=0, hi=None):
    hi = len(x) if hi is None else hi
    D.put_series(con, key, lo, hi, np.asarray(x, np.float32))


def series(n=1200, seed=0, scale=1.0):
    return np.random.default_rng(seed).normal(size=n) * scale


def dup_pair(n=1200, noise=1e-6):
    """Two streams with |rho| > 0.85 (a copy) plus one unrelated stream."""
    base = series(n, 7)
    return base, base + series(n, 8) * noise * 100, series(n, 9)


def test_dup_of_fires_against_a_better_elite():
    con = fresh_db()
    a, b, c = dup_pair()
    add(con, "better", 3.0, status="elite")
    add(con, "copy", 1.0, status="elite")
    put(con, "better", a)
    put(con, "copy", b)
    streams = D.get_series(con, ["better", "copy"])
    # the defect: with only promoted keys in ``series`` the candidate was never present
    assert D.dup_of(con, "copy", {"better": streams["better"]}, 0.85) is None
    assert D.dup_of(con, "copy", streams, 0.85) == "better"
    con.close()


def test_dup_of_needs_a_better_book():
    con = fresh_db()
    a, b, _ = dup_pair()
    add(con, "worse", 0.5)
    add(con, "cand", 1.0)
    put(con, "worse", b)
    put(con, "cand", a)
    streams = D.get_series(con, ["worse", "cand"])
    assert D.dup_of(con, "cand", streams, 0.85) is None       # only a worse book is a copy
    con.close()


def test_dup_of_ignores_distinct_streams():
    con = fresh_db()
    _, _, c = dup_pair()
    add(con, "better", 3.0)
    add(con, "cand", 1.0)
    put(con, "better", c)
    put(con, "cand", series(1200, 11))
    assert D.dup_of(con, "cand", D.get_series(con, ["better", "cand"]), 0.85) is None
    con.close()


def test_gate_todo_skips_a_copy_without_gating_it():
    con = fresh_db()
    a, b, c = dup_pair()
    add(con, "gated0", 5.0, gated=D.now())
    gated(con, "gated0")
    put(con, "gated0", a)
    add(con, "candcopy", 2.0)
    put(con, "candcopy", b)
    add(con, "candfree", 1.0)
    put(con, "candfree", c)
    stat = {}
    pick = E.gate_todo(con, limit=3, dedup_stat=stat)
    keys = [r["key"] for r in pick]
    assert "candcopy" not in keys, keys
    assert "candfree" in keys, keys
    assert stat["dup"] == 1, stat
    row = con.execute("SELECT verdict, dup_of FROM gate_log WHERE key='candcopy'").fetchone()
    assert row is not None and row[0] == "skipped_dup" and row[1] == "gated0", dict(row)
    g = con.execute("SELECT gated_ts FROM genomes WHERE key='candcopy'").fetchone()[0]
    assert g is not None                       # never re-queued, never holdout-gated
    con.close()


def test_gate_todo_catches_a_copy_inside_one_batch():
    con = fresh_db()
    a, b, c = dup_pair()
    add(con, "first", 3.0)
    put(con, "first", a)
    add(con, "second", 2.0)
    put(con, "second", b)
    stat = {}
    pick = E.gate_todo(con, limit=3, dedup_stat=stat)
    assert [r["key"] for r in pick] == ["first"], pick       # the same-call copy is dropped
    assert stat["dup"] == 1, stat
    con.close()


def test_gate_todo_keeps_an_uncomparable_candidate():
    con = fresh_db()
    add(con, "gated0", 5.0, gated=D.now())
    gated(con, "gated0")
    put(con, "gated0", series(1200, 1))
    add(con, "nostream", 3.0)                 # no elite_returns row for this one
    stat = {}
    pick = E.gate_todo(con, limit=3, dedup_stat=stat)
    assert [r["key"] for r in pick] == ["nostream"], pick
    assert stat["uncomparable"] == 1, stat
    con.close()


def test_seed_stamp_is_not_a_dedup_reference():
    """The 11-20 V2 seed sets gated_ts on elites whose holdout was never read: they must not
    block their own children, and a skipped copy must not become a reference either."""
    con = fresh_db()
    a, b, _ = dup_pair()
    add(con, "seedstamped", 5.0, gated=D.now())     # gated_ts but no gate_log row
    put(con, "seedstamped", a)
    add(con, "skipped", 4.0, gated=D.now())          # a copy that was skipped, not gated
    gated(con, "skipped", verdict="skipped_dup")
    put(con, "skipped", b)
    add(con, "child", 3.0)
    put(con, "child", a)                             # a copy of both, but neither was tested
    stat = {}
    pick = E.gate_todo(con, limit=3, dedup_stat=stat)
    assert [r["key"] for r in pick] == ["child"], pick
    assert stat["dup"] == 0 and stat["ref_no_stream"] == 0, stat
    con.close()


def test_short_overlap_is_not_a_duplicate():
    """Streams whose common window is shorter than the lane minimum cannot be compared."""
    con = fresh_db()
    add(con, "gated0", 5.0, gated=D.now())
    gated(con, "gated0")
    put(con, "gated0", series(100, 3), lo=0, hi=100)
    add(con, "cand", 3.0)
    put(con, "cand", series(100, 3), lo=500, hi=600)        # no overlap at all
    stat = {}
    pick = E.gate_todo(con, limit=1, dedup_stat=stat)
    assert [r["key"] for r in pick] == ["cand"], pick
    assert stat["dup"] == 0, stat
    con.close()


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
