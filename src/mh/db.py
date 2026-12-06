"""SQLite store for the mid-horizon lanes (separate from the arena DB).

Archive rules that protect the Deflated Sharpe Ratio:

* ``trial_ledger`` accumulates every evaluation ever made per (lane, gen).  N is read from
  the ledger, **not** from row counts, so pruning old rows can never lower the hurdle.
* ``keys_seen`` keeps every genome key forever, so a pruned genome is never re-evaluated
  (a horizon limit would let old keys re-enter and inflate N).
* fidelity-1 rows are stored slim (key / lane / gen / op / fitness / sr_bar / pred) and are
  kept ``F1_KEEP_DAYS``; fidelity-2 rows keep ``F2_KEEP_DAYS`` unless elite/promoted/gated.

2026-11-21 upgrade (WP-F, audit A3/A4/G1/G3/G5/G6/G7/G10/G11/I16):

* ``PRAGMA user_version`` = :data:`SCHEMA_VERSION`; the schema script + :func:`migrate` run only
  when a DB is older (not on every connect).  ``migrate`` stays public and idempotent.
* **Shared store** (``mh_shared.sqlite`` next to the lane DB, or ``MH_SHARED_DB``): every mh DB in
  one ``db/`` folder reads the same holdout, so the holdout epochs, their read counters and the
  trial union live there, not per DB.  ``trial_union`` imports each DB's ledger once
  (db-agnostic fingerprints, so a DB forked by copy does not count its shared prefix twice) and
  then mirrors every later ledger row; N for the gate is ``max(local N, union N)`` and never
  falls.
* **Holdout epochs**: epoch 0 is the legacy window (``HOLDOUT_START_MS`` .. ``H2_START_MS``,
  unlimited reads, every read labelled a re-read).  ``python -m mh.db epoch-open`` (dry run by
  default) opens epoch k+1: selection rolls forward to the new holdout start, the new holdout
  must start at or after every earlier seal (never read by any gate) and is read at most
  ``read_budget`` times; a read past the budget is refused, not performed.
* ``gate_attempts``: gate exceptions are counted per key and the key is parked after
  ``GATE_MAX_ERRORS`` (no ``gated_ts`` stamp, visible in the table and the run notes).
* ``elite_anchor`` (key, lo, hi, n, t0_ms, step_ms): absolute anchor of a stored stream.
  ``elite_returns`` keeps its 4 columns and ``lo/hi`` keep their old meaning (the frozen snapshot
  script and positional inserts elsewhere are unaffected); no anchor row = legacy row.
"""
import argparse
import json
import os
import sqlite3
import sys
import time
import zlib

import numpy as np

if __package__ in (None, ""):                # ``python mh/db.py``
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import mhconfig as C  # noqa: E402

# 0 = DB written before 2026-11-21 (no user_version).  1 = this upgrade.
SCHEMA_VERSION = 3          # 2 = review round: holdout_claims, holdout_epoch.reconstruction; 3 = WP-J holdout_claims.lane
SHARED_VERSION = 4          # 2 = wave 2: gate_calibration, lane_selection_start; 3 = review round; 4 = WP-J lane reads
DAY_MS = 86_400_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS genomes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  key TEXT UNIQUE NOT NULL,
  island TEXT, kind TEXT, genome TEXT, descr TEXT,
  parent_a TEXT, parent_b TEXT, op TEXT, gen INTEGER, created_ts INTEGER,
  fidelity INTEGER, fitness REAL, sr REAL, sr_bar REAL, folds TEXT, pos_folds INTEGER,
  turn REAL, ret REAL, mdd REAL, expo REAL, gross REAL, fund REAL, cost REAL, btc_corr REAL,
  pred REAL, status TEXT DEFAULT 'evaluated',
  dsr REAL, null_p REAL, ho_sr REAL, ho_ret REAL, ho_mdd REAL, gated_ts INTEGER,
  paper INTEGER DEFAULT 0, paper_since INTEGER, lane TEXT DEFAULT '4h'
);
CREATE INDEX IF NOT EXISTS ix_g_status ON genomes(status);
CREATE INDEX IF NOT EXISTS ix_g_island_fit ON genomes(island, fitness);
CREATE TABLE IF NOT EXISTS elite_returns (key TEXT PRIMARY KEY, lo INTEGER, hi INTEGER, series BLOB);
CREATE TABLE IF NOT EXISTS runs (
  gen INTEGER PRIMARY KEY, ts INTEGER, duration_s REAL, n_generated INTEGER, n_eval1 INTEGER,
  n_eval2 INTEGER, n_new_elite INTEGER, n_gated INTEGER, n_promoted INTEGER, best_fitness REAL,
  surrogate_rho REAL, n_trials INTEGER, notes TEXT
);
CREATE TABLE IF NOT EXISTS paper (
  key TEXT, ts INTEGER, gross REAL, fund REAL, cost REAL, net REAL, turn REAL, expo REAL,
  PRIMARY KEY (key, ts)
);
CREATE TABLE IF NOT EXISTS paper_pos (key TEXT PRIMARY KEY, ts INTEGER, weights TEXT);
CREATE TABLE IF NOT EXISTS gate_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, ts INTEGER, stage TEXT,
  verdict TEXT, v1_pass INTEGER, v2_pass INTEGER,
  n_trials_v1 INTEGER, n_trials_v2 INTEGER, var_sr REAL,
  dsr_v1 REAL, dsr_v2 REAL, null_p REAL, ho_sr REAL, ho_ret REAL, ho_mdd REAL,
  pos_folds INTEGER, btc_corr REAL, dup_of TEXT, prev_status TEXT, new_status TEXT,
  holdout_start_ms INTEGER, detail TEXT
);
CREATE INDEX IF NOT EXISTS ix_gate_key ON gate_log(key);
CREATE TABLE IF NOT EXISTS trial_ledger (
  lane TEXT NOT NULL, gen INTEGER NOT NULL, ts INTEGER,
  n1 INTEGER DEFAULT 0, n2 INTEGER DEFAULT 0, n_trials INTEGER DEFAULT 0,
  n_rows INTEGER DEFAULT 0, sum_sr REAL DEFAULT 0, sum_sr2 REAL DEFAULT 0, sr_n INTEGER,
  mean_sr_bar REAL, var_sr REAL,
  PRIMARY KEY (lane, gen)
);
CREATE TABLE IF NOT EXISTS keys_seen (key TEXT PRIMARY KEY, lane TEXT, gen INTEGER, ts INTEGER);
CREATE INDEX IF NOT EXISTS ix_keys_lane ON keys_seen(lane);
CREATE TABLE IF NOT EXISTS holdout_epoch (
  epoch_id INTEGER PRIMARY KEY, label TEXT, sel_end_ms INTEGER, ho_start_ms INTEGER,
  ho_end_ms INTEGER, read_budget INTEGER, legacy INTEGER DEFAULT 0, created_ts INTEGER, note TEXT
);
CREATE TABLE IF NOT EXISTS elite_anchor (
  key TEXT PRIMARY KEY, lo INTEGER, hi INTEGER, n INTEGER, t0_ms INTEGER, step_ms INTEGER
);
CREATE TABLE IF NOT EXISTS screen_ledger (
  fp TEXT PRIMARY KEY, lane TEXT, n INTEGER, ts INTEGER, src TEXT
);
CREATE TABLE IF NOT EXISTS gate_attempts (
  key TEXT PRIMARY KEY, lane TEXT, n_err INTEGER DEFAULT 0, last_err TEXT, last_ts INTEGER,
  parked_ts INTEGER
);
CREATE TABLE IF NOT EXISTS holdout_claims (
  epoch_id INTEGER, key TEXT, n INTEGER, reads_before INTEGER, ts INTEGER
);
"""

# columns added by this upgrade (old DBs get them through ``migrate``; a read-only connection
# on an old DB may not have them, so every reader checks with ``_has_col``)
_ADD_COLS = {
    "gate_log": (("epoch_id", "INTEGER"), ("holdout_read", "INTEGER")),
    "trial_ledger": (("epoch_id", "INTEGER"), ("n_screened", "INTEGER DEFAULT 0"),
                     ("sum_sr_f2", "REAL DEFAULT 0"), ("sum_sr2_f2", "REAL DEFAULT 0"),
                     ("sr_n_f2", "INTEGER DEFAULT 0")),
    "runs": (("epoch_id", "INTEGER"),),
    "holdout_epoch": (("reconstruction", "INTEGER DEFAULT 0"),),
    "holdout_claims": (("lane", "TEXT"),),          # WP-J J4: the lane that spent the read
}
_SHARED_ADD_COLS = {
    "holdout_epoch": (("reconstruction", "INTEGER DEFAULT 0"),),
    "gate_calibration": (("lane_tag", "TEXT"), ("gate_mode", "TEXT"), ("terms", "TEXT"), ("db_id", "TEXT"),
                         ("n_units", "INTEGER"), ("n_false_units", "INTEGER"), ("n_replicates", "INTEGER")),
}
# elite_returns keeps its 4 columns: other tools insert into it positionally (spot_fix, tests)
# and the frozen V3 snapshot reads it; the G10 anchors live in ``elite_anchor`` instead.

SHARED_SCHEMA = """
CREATE TABLE IF NOT EXISTS holdout_epoch (
  epoch_id INTEGER PRIMARY KEY, label TEXT, sel_end_ms INTEGER NOT NULL, ho_start_ms INTEGER NOT NULL,
  ho_end_ms INTEGER NOT NULL, read_budget INTEGER, legacy INTEGER DEFAULT 0, active INTEGER DEFAULT 0,
  created_ts INTEGER, note TEXT
);
CREATE TABLE IF NOT EXISTS holdout_reads (
  epoch_id INTEGER NOT NULL, db_id TEXT NOT NULL, n_reads INTEGER DEFAULT 0, n_seeded INTEGER DEFAULT 0,
  last_ts INTEGER, PRIMARY KEY (epoch_id, db_id)
);
CREATE TABLE IF NOT EXISTS trial_union (
  fp TEXT PRIMARY KEY, db_id TEXT, lane TEXT, gen INTEGER, ts INTEGER, n_trials INTEGER,
  n_screened INTEGER DEFAULT 0, epoch_id INTEGER, src TEXT
);
CREATE TABLE IF NOT EXISTS db_attach (
  db_id TEXT PRIMARY KEY, attached_ts INTEGER, n_imported INTEGER, n_dup INTEGER, reads_seeded INTEGER
);
CREATE TABLE IF NOT EXISTS gate_calibration (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, epoch_id INTEGER NOT NULL, lane TEXT NOT NULL,
  panel_version INTEGER NOT NULL, gate_hash TEXT NOT NULL, n_null_books INTEGER, n_false_pass INTEGER,
  fp_ub95 REAL, budget TEXT, method TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS ix_calib_key ON gate_calibration(epoch_id, lane, panel_version, gate_hash);
CREATE TABLE IF NOT EXISTS lane_selection_start (
  epoch_id INTEGER NOT NULL, tag TEXT NOT NULL, start_ms INTEGER NOT NULL, frac REAL, first_ms INTEGER,
  sel_end_ms INTEGER, created_ts INTEGER, PRIMARY KEY (epoch_id, tag)
);
CREATE TABLE IF NOT EXISTS holdout_lane_reads (
  epoch_id INTEGER NOT NULL, lane TEXT NOT NULL, db_id TEXT NOT NULL, n_reads INTEGER DEFAULT 0,
  last_ts INTEGER, PRIMARY KEY (epoch_id, lane, db_id)
);
"""


class SharedStoreError(RuntimeError):
    """The shared epoch / trial store cannot be used: the gate must not run (fail closed)."""


def connect(path=C.DB_PATH, ro=False):
    if ro:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    else:
        con = sqlite3.connect(path, timeout=60)
        con.execute("PRAGMA journal_mode=WAL")
        # I16: the schema script and the migration run only when the DB is older than this
        # code (they used to run on every connect: an ALTER/UPDATE pass under a write lock)
        if int(con.execute("PRAGMA user_version").fetchone()[0]) < SCHEMA_VERSION:
            migrate(con)
    con.row_factory = sqlite3.Row
    return con


def _add_column(con, table, name, decl):
    """ALTER TABLE ADD COLUMN that tolerates a concurrent migration (src/ledger.py pattern)."""
    try:
        con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    except sqlite3.OperationalError as exc:
        if "duplicate column" not in str(exc).lower():
            raise


def _has_col(con, table, col):
    return col in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


def migrate(con):
    """Additive migration: ``lane`` column, ledger seeded from what the 4 h archive already
    holds, and ``keys_seen`` backfilled so pruning can never resurrect an evaluated key.

    Idempotent and safe to call on an up-to-date DB (``v3ind.lane`` calls it directly).  It runs
    in one ``BEGIN IMMEDIATE`` transaction so two processes connecting to an old DB at the same
    moment cannot both add the same column; ``user_version`` is set at the end."""
    con.executescript(SCHEMA)                   # IF NOT EXISTS only (commits, holds no lock)
    if not con.in_transaction:
        con.execute("BEGIN IMMEDIATE")
    cols = {r[1] for r in con.execute("PRAGMA table_info(genomes)")}
    if "lane" not in cols:
        con.execute("ALTER TABLE genomes ADD COLUMN lane TEXT DEFAULT '4h'")
        con.execute("UPDATE genomes SET lane='4h' WHERE lane IS NULL")
    if "ix_g_lane" not in {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index'")}:
        con.execute("CREATE INDEX IF NOT EXISTS ix_g_lane ON genomes(lane, fidelity)")
    lcols = {r[1] for r in con.execute("PRAGMA table_info(trial_ledger)")}
    for name, decl in (("sum_sr", "REAL DEFAULT 0"), ("sum_sr2", "REAL DEFAULT 0"),
                       ("n_rows", "INTEGER DEFAULT 0"), ("sr_n", "INTEGER")):
        if name not in lcols:
            _add_column(con, "trial_ledger", name, decl)
    for table, adds in _ADD_COLS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for name, decl in adds:
            if name not in have:
                _add_column(con, table, name, decl)
    # rows written before ``sr_n`` existed: their sums cover the stage-1 values of that cycle,
    # i.e. n1 of them (the 4 h migration seed row is the exception: this function inserts it
    # with sr_n = 0 so trial_stats leaves it out of the variance)
    con.execute("UPDATE trial_ledger SET sr_n = n1 WHERE sr_n IS NULL")
    n = con.execute("SELECT COUNT(*) FROM trial_ledger").fetchone()[0]
    if n == 0:
        rows = con.execute(
            "SELECT COALESCE(lane,'4h') lane, COALESCE(MAX(gen),0) gen, COUNT(*) n, "
            "SUM(fidelity=2) n2, SUM(CASE WHEN fidelity=2 THEN sr_bar END) s, "
            "SUM(CASE WHEN fidelity=2 THEN sr_bar*sr_bar END) s2, COUNT(*) nrow "
            "FROM genomes WHERE fidelity IN (1,2) AND sr_bar IS NOT NULL "
            "GROUP BY COALESCE(lane,'4h')").fetchall()
        for lane, gen, cnt, n2, s, s2, nrow in rows:
            # the seeded sums are ``SUM(CASE WHEN fidelity=2 THEN sr_bar END)``: stage-2 SRs of a
            # different population, so they are recorded with sr_n = 0 and left out of var_sr
            # (trial_stats).  N still counts them.
            con.execute("INSERT OR REPLACE INTO trial_ledger (lane, gen, ts, n1, n2, n_trials, n_rows, "
                        "sum_sr, sum_sr2, sr_n) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (lane, gen, now(), int(cnt), int(n2 or 0), int(cnt), int(nrow),
                         float(s or 0), float(s2 or 0), 0))
    # every key that already has a row must survive pruning in the permanent ledger
    have = con.execute("SELECT COUNT(*) FROM keys_seen").fetchone()[0]
    if not have:
        con.execute("INSERT OR IGNORE INTO keys_seen (key, lane, gen, ts) "
                    "SELECT key, COALESCE(lane,'4h'), gen, created_ts FROM genomes")
    # legacy elite_returns rows get no elite_anchor row (= "stored before absolute anchors"); no
    # backfill: a daily-lane row written through the short-stream fallback is row-indexed, so a
    # stored ``lo`` cannot be proven to be a day number after the fact.
    con.execute("PRAGMA user_version = %d" % SCHEMA_VERSION)
    con.commit()


def known_keys(con):
    """Every key ever evaluated: archive rows plus the permanent ``keys_seen`` ledger."""
    out = {r[0] for r in con.execute("SELECT key FROM genomes")}
    out |= {r[0] for r in con.execute("SELECT key FROM keys_seen")}
    return out


def insert(con, row):
    cols = ",".join(row)
    q = ",".join("?" * len(row))
    con.execute(f"INSERT OR IGNORE INTO genomes ({cols}) VALUES ({q})", list(row.values()))


def seen(con, keys):
    """Record keys in the permanent ledger (called for every generated candidate)."""
    ts = now()
    con.executemany("INSERT OR IGNORE INTO keys_seen VALUES (?,?,?,?)",
                    [(k, C.LANE, None, ts) for k in keys])


def update(con, key, **kv):
    sets = ",".join(f"{k}=?" for k in kv)
    con.execute(f"UPDATE genomes SET {sets} WHERE key=?", list(kv.values()) + [key])


def elites(con, island=None, lane=None):
    q = "SELECT * FROM genomes WHERE status IN ('elite','promoted')"
    args = []
    if island:
        q += " AND island=?"
        args.append(island)
    if lane:
        q += " AND lane=?"
        args.append(lane)
    return [dict(r) for r in con.execute(q + " ORDER BY fitness DESC", args)]


def put_series(con, key, lo, hi, x, t0_ms=None, step_ms=None):
    """Store a selection-region stream.  ``lo/hi`` keep their historical meaning (panel row on
    4 h / 1 d, UTC day number on daily-stream lanes); ``t0_ms``/``step_ms`` (G10) anchor the first
    element to an absolute instant so a panel whose first row moved still lines streams up."""
    x = np.asarray(x, np.float32)
    b = zlib.compress(x.tobytes(), 6)
    con.execute("INSERT OR REPLACE INTO elite_returns (key, lo, hi, series) VALUES (?,?,?,?)",
                (key, lo, hi, b))
    if not _has_table(con, "elite_anchor"):
        return
    if t0_ms is not None:
        con.execute("INSERT OR REPLACE INTO elite_anchor (key, lo, hi, n, t0_ms, step_ms) VALUES (?,?,?,?,?,?)",
                    (key, int(lo), int(hi), int(len(x)), int(t0_ms), int(step_ms)))
    else:
        con.execute("DELETE FROM elite_anchor WHERE key=?", (key,))


def _has_table(con, name):
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def get_series_abs(con, keys, row_offset=None, daily=None):
    """{key: (abs_lo, abs_hi, series)} on an absolute grid (G10).

    * rows with a matching anchor (``elite_anchor`` with the same lo/hi/length — a row rewritten
      by another tool without an anchor falls back to the legacy rule):
      ``abs_lo = t0_ms // step_ms`` (bar number or UTC day number);
    * legacy rows of a daily-stream lane: ``lo`` already is the day number (as before);
    * legacy row-indexed rows: ``lo + row_offset`` where ``row_offset`` is the absolute bar number
      of row 0 of the panel in use — the assumption the old code made implicitly (the panel start
      did not move since the row was stored).  ``row_offset=None`` returns ``lo`` unchanged.
    ``abs_hi = abs_lo + len(series)``."""
    keys = list(keys)
    if not keys:
        return {}
    daily = C.SERIES_DAILY if daily is None else bool(daily)
    anchored = _has_table(con, "elite_anchor")
    if anchored:
        sel = ("SELECT e.key, e.lo, e.hi, e.series, a.t0_ms, a.step_ms, a.lo, a.hi, a.n FROM elite_returns e "
               "LEFT JOIN elite_anchor a ON a.key = e.key WHERE e.key IN (%s)")
    else:
        sel = "SELECT key, lo, hi, series FROM elite_returns WHERE key IN (%s)"
    out = {}
    for i in range(0, len(keys), 900):
        part = keys[i:i + 900]
        for r in con.execute(sel % ",".join("?" * len(part)), part):
            k, lo, hi, b = r[0], r[1], r[2], r[3]
            x = np.frombuffer(zlib.decompress(b), np.float32)
            t0 = st = None
            if anchored and r[4] is not None and r[6] == lo and r[7] == hi and r[8] == len(x):
                t0, st = r[4], r[5]
            if t0 is not None and st:
                a = int(t0) // int(st)
            elif daily or row_offset is None:
                a = int(lo)
            else:
                a = int(lo) + int(row_offset)
            out[k] = (a, a + len(x), x)
    return out


def get_series(con, keys=None):
    """Return {key: (lo, hi, series)}; ``keys`` loads only the streams the caller needs."""
    if keys is None:
        rows = con.execute("SELECT key, lo, hi, series FROM elite_returns")
    else:
        keys = [k for k in keys]
        if not keys:
            return {}
        q = "SELECT key, lo, hi, series FROM elite_returns WHERE key IN (%s)" % ",".join("?" * len(keys))
        rows = con.execute(q, keys)
    out = {}
    for k, lo, hi, b in rows:
        out[k] = (lo, hi, np.frombuffer(zlib.decompress(b), np.float32))
    return out


def local_trials(con):
    """This DB's N: ledger trials (never below the archive row count) + indicator screening
    tests recorded in ``screen_ledger`` (v3ind H7)."""
    tot = con.execute("SELECT COALESCE(SUM(n_trials),0) FROM trial_ledger").fetchone()[0]
    rows_n = con.execute("SELECT COUNT(*) FROM genomes WHERE fidelity IN (1,2) AND sr_bar IS NOT NULL").fetchone()[0]
    scr = 0
    if _has_table(con, "screen_ledger"):
        scr = con.execute("SELECT COALESCE(SUM(n),0) FROM screen_ledger").fetchone()[0]
    return max(int(tot), int(rows_n)) + int(scr or 0)


def screen_trials_add(con, lane, fp, n, src=None):
    """Record ``n`` screening tests of one selection result (``fp``) once.  Returns True when
    the row is new.  They count in N (local and union) like any other trial."""
    cur = con.execute("INSERT OR IGNORE INTO screen_ledger (fp, lane, n, ts, src) VALUES (?,?,?,?,?)",
                      (str(fp), lane, int(n), now(), src))
    con.commit()
    try:
        sync_union(con)
    except SharedStoreError:
        pass
    return bool(cur.rowcount)


def trial_stats(con, lane=None, union="best"):
    """(N, var of per-period SR) for the Deflated Sharpe Ratio.

    ``N`` is the number of *trials* — one per evaluated key, cheap (fidelity 1) and full
    (fidelity 2) alike — read from the cumulative ``trial_ledger``, so pruning rows does not
    deflate the hurdle.  Global N is used (design: N 전역); ``var_sr`` comes from this lane's
    pooled ledger sums, **never** from another lane: a 4 h per-bar SR variance is ~6x smaller
    than a daily one and would inflate the DSR of a sub-daily lane.
    ``var_sr`` is ``None`` until the lane has enough trials to estimate it, and the gate then
    fails closed.

    Denominator: the sums in ``trial_ledger`` are accumulated over the **stage-1** population
    passed to every cycle (``evolve.py`` -> ``ledger_add(..., sr_bars=res1)``), so they must be
    divided by the number of values actually summed, ``sr_n`` — not by ``n2`` (the old rule:
    mixed populations, a lane with a large stage-1 mean then gets ``sum_sr2/n2 - mu^2 < 0``,
    the variance disappears and every gate of that lane fails closed for good: 2026-11-17
    09:00 round, gen 42 1h promotion on var 3.1e-05, then gate_log 229-254 dead).

    Rows with ``sr_n = 0`` are **left out of the variance**: the migration seed row written by
    :func:`migrate` sums the ``sr_bar`` of fidelity-2 rows, which is the **stage-2** SR of the
    top ~35 % keys — a different population from the stage-1 SRs every ``ledger_add`` row holds
    (4 h gen 16).  Keeping it would lower the 4 h variance by ~12 % (4.113e-04 instead of
    4.661e-04) and loosen the hurdle; ``N`` still counts its trials, so excluding it only ever
    makes the gate stricter.

    G6 (2026-11-21): ``N`` is ``max(local N, shared union N)`` — the union of the trials of every
    mh DB that reads the same holdout (``trial_union`` in the shared store).  ``union`` selects
    how a missing store is handled: ``"best"`` (reports, read-only tools) falls back to the local
    N, ``"required"`` (the promotion gate) raises :class:`SharedStoreError`, ``"off"`` is the
    pre-upgrade local count.  The union only ever raises N.
    """
    tot = local_trials(con)
    if union != "off":
        try:
            tot = max(tot, union_trials(con, create=(union == "required")))
        except SharedStoreError:
            if union == "required":
                raise
    var = None
    if lane:
        nd, s, s2 = con.execute("SELECT COALESCE(SUM(COALESCE(sr_n, n1)),0), "
                                "COALESCE(SUM(sum_sr),0), COALESCE(SUM(sum_sr2),0) "
                                "FROM trial_ledger WHERE lane=? AND COALESCE(sr_n, n1) > 0",
                                (lane,)).fetchone()
        if nd and nd > 30 and s2 > 0:
            mu = s / nd
            var = max(0.0, s2 / nd - mu * mu) * nd / max(1, nd - 1)
    return int(tot), (float(var) if var and var > 0 else None)


def trial_stats_v1(con):
    """Old (defect 2) rule: N = full-fidelity evaluations only.  Kept for gate_log v1/v2."""
    rows = [r[0] for r in con.execute("SELECT sr_bar FROM genomes WHERE fidelity=2 AND sr_bar IS NOT NULL")]
    return len(rows), (float(np.var(rows)) if len(rows) > 2 else 0.0)


def _finite(xs):
    return np.asarray([x for x in (xs or []) if x is not None and np.isfinite(x)], np.float64)


def ledger_add(con, lane, gen, n1, n2, sr_bars=None, sr_bars2=None, n_screened=0, epoch_id=None):
    """Accumulate this cycle's trials (called once per cycle, before the gate).

    ``n_trials`` counts evaluated **keys** (``n1``): every fidelity-2 key was also a
    fidelity-1 evaluation, and the historical N counted distinct keys.  ``n2`` only records
    how many keys got the full-fidelity pass, while ``sum_sr``/``sum_sr2`` are accumulated
    over the stage-1 SRs (``sr_bars``) of the keys sent in; ``sr_n`` is how many values were
    actually summed, and ``trial_stats`` divides by it so ``var_sr`` survives pruning.

    G7 (record only, never fed into the gate statistic): ``n_screened`` = candidates the
    surrogate rejected before stage 1, ``sum_sr_f2``/``sum_sr2_f2``/``sr_n_f2`` = the full
    (6-fold) SRs of the stage-2 keys, so the 3-fold vs 6-fold variance mismatch can be measured
    (:func:`trial_measurements`).  ``epoch_id`` stamps the holdout epoch the trials ran under.
    The row is mirrored into the shared trial union (best effort; :func:`sync_union` repairs a
    missed mirror before the next gate).
    """
    sr = _finite(sr_bars)
    sr2 = _finite(sr_bars2)
    con.execute(
        "INSERT INTO trial_ledger (lane, gen, ts, n1, n2, n_trials, n_rows, sum_sr, sum_sr2, sr_n, "
        "epoch_id, n_screened, sum_sr_f2, sum_sr2_f2, sr_n_f2) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(lane, gen) DO UPDATE SET "
        "n1=n1+excluded.n1, n2=n2+excluded.n2, n_trials=n_trials+excluded.n_trials, "
        "n_rows=n_rows+excluded.n_rows, sum_sr=sum_sr+excluded.sum_sr, sum_sr2=sum_sr2+excluded.sum_sr2, "
        "sr_n=COALESCE(sr_n,0)+excluded.sr_n, epoch_id=COALESCE(excluded.epoch_id, epoch_id), "
        "n_screened=COALESCE(n_screened,0)+excluded.n_screened, "
        "sum_sr_f2=COALESCE(sum_sr_f2,0)+excluded.sum_sr_f2, "
        "sum_sr2_f2=COALESCE(sum_sr2_f2,0)+excluded.sum_sr2_f2, "
        "sr_n_f2=COALESCE(sr_n_f2,0)+excluded.sr_n_f2",
        (lane, int(gen), now(), int(n1), int(n2), int(n1), int(n1),
         float(sr.sum()) if len(sr) else 0.0, float((sr * sr).sum()) if len(sr) else 0.0,
         int(len(sr)), None if epoch_id is None else int(epoch_id), int(n_screened or 0),
         float(sr2.sum()) if len(sr2) else 0.0, float((sr2 * sr2).sum()) if len(sr2) else 0.0,
         int(len(sr2))))
    con.commit()
    try:
        sync_union(con)
    except SharedStoreError:
        pass                                     # the gate re-syncs with union="required"


def trial_measurements(con, lane):
    """G7 measurement block (reporting only): stage-1 (3-fold) vs stage-2 (6-fold) SR variance of
    this lane and the surrogate-screened count.  The gate keeps the stage-1 variance; these
    numbers are what the owner needs to decide whether V2 is over-strict (audit G7)."""
    if not _has_col(con, "trial_ledger", "sr_n_f2"):
        return {}
    r = con.execute("SELECT COALESCE(SUM(sr_n),0), COALESCE(SUM(sum_sr),0), COALESCE(SUM(sum_sr2),0), "
                    "COALESCE(SUM(sr_n_f2),0), COALESCE(SUM(sum_sr_f2),0), COALESCE(SUM(sum_sr2_f2),0), "
                    "COALESCE(SUM(n_screened),0), COALESCE(SUM(n_trials),0) FROM trial_ledger WHERE lane=?",
                    (lane,)).fetchone()

    def _var(n, s, s2):
        if not n or n < 3:
            return None
        mu = s / n
        return max(0.0, s2 / n - mu * mu) * n / (n - 1)
    return {"var_sr_stage1": _var(r[0], r[1], r[2]), "n_stage1": int(r[0]),
            "var_sr_stage2_6fold": _var(r[3], r[4], r[5]), "n_stage2": int(r[3]),
            "n_screened_by_surrogate": int(r[6]), "n_trials_lane": int(r[7]),
            "note": "recorded only; the gate's var_sr is the stage-1 value (G7: do not relax)"}


# ------------------------------------------------------------------ shared store (G6, epochs)
def db_file(con):
    for r in con.execute("PRAGMA database_list"):
        if r[1] == "main":
            return r[2] or ""
    return ""


def db_id(con):
    """Identity of a lane DB inside the shared store: its absolute path (a copied DB gets a new
    identity; its copied ledger rows are deduplicated by fingerprint, not by this id)."""
    f = db_file(con)
    return os.path.normcase(os.path.abspath(f)) if f else ":memory:"


def shared_path(con=None, path=None):
    env = os.environ.get("MH_SHARED_DB", "")
    if env:
        return env
    f = path or (db_file(con) if con is not None else C.DB_PATH)
    if not f:
        raise SharedStoreError("in-memory lane DB has no shared store")
    return os.path.join(os.path.dirname(os.path.abspath(f)), C.SHARED_DB_NAME)


def _legacy_epoch_row():
    return {"epoch_id": int(C.LEGACY_EPOCH_ID), "label": "legacy_holdout_20260718",
            "sel_end_ms": int(C.HOLDOUT_START_MS), "ho_start_ms": int(C.HOLDOUT_START_MS),
            "ho_end_ms": int(getattr(C, "H2_START_MS", 0) or 0), "read_budget": None,
            "legacy": 1, "note": "pre-2026-11-21 constants; reads are re-reads (A4)"}


def _holdout_read_rows(con):
    """gate_log rows that read the legacy holdout (a holdout metric was recorded)."""
    q = ("SELECT COUNT(*) FROM gate_log WHERE ho_sr IS NOT NULL "
         "AND COALESCE(holdout_start_ms, ?) = ?")
    return int(con.execute(q, (C.HOLDOUT_START_MS, C.HOLDOUT_START_MS)).fetchone()[0])


def _lane_epoch_history(con):
    """Evidence in the lane DB that a non-legacy epoch existed: mirrored epochs, gate_log rows or
    local read claims of an epoch > 0 (review MAJOR 5)."""
    out = {}
    try:
        if _has_table(con, "holdout_epoch"):
            out["mirrored"] = int(con.execute("SELECT COUNT(*) FROM holdout_epoch WHERE epoch_id > ?",
                                              (C.LEGACY_EPOCH_ID,)).fetchone()[0])
        if _has_col(con, "gate_log", "epoch_id"):
            out["gate_log"] = int(con.execute("SELECT COUNT(*) FROM gate_log WHERE epoch_id > ?",
                                              (C.LEGACY_EPOCH_ID,)).fetchone()[0])
        if _has_table(con, "holdout_claims"):
            out["claims"] = int(con.execute("SELECT COUNT(*) FROM holdout_claims WHERE epoch_id > ?",
                                            (C.LEGACY_EPOCH_ID,)).fetchone()[0])
    except sqlite3.Error:
        pass
    return {k: v for k, v in out.items() if v}


def _shared_migrate(s):
    """Shared-store schema (``user_version`` = SHARED_VERSION); additive, duplicate-column safe."""
    if int(s.execute("PRAGMA user_version").fetchone()[0]) >= SHARED_VERSION:
        return
    s.executescript(SHARED_SCHEMA)
    for table, adds in _SHARED_ADD_COLS.items():
        have = {r[1] for r in s.execute(f"PRAGMA table_info({table})")}
        for name, decl in adds:
            if name not in have:
                try:
                    s.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise
    s.execute("PRAGMA user_version = %d" % SHARED_VERSION)
    s.commit()


def _union_key(me, att_ts, lane, gen, ts):
    """Union key of one ledger row (review minor 7): rows strictly older than this DB's attach are
    keyed db-agnostically (a DB forked by file copy shares them -> one key); rows from the attach
    second on are keyed per DB (two DBs writing the same lane/gen in the same second stay two)."""
    if att_ts is None or int(ts or 0) < int(att_ts):
        return "K|%s|%s|%s" % (lane, gen, ts)
    return "E|%s|%s|%s|%s" % (me, lane, gen, ts)


def shared_connect(con, create=True, _rebuild=False):
    """Open the shared store of ``con`` and attach ``con`` on first use.

    Attach (once per lane DB): mirror every local ``trial_ledger`` row (see :func:`_union_key`)
    and seed the legacy epoch's read counter with this DB's gate_log rows that recorded a
    holdout metric.  Any failure raises :class:`SharedStoreError`.

    Review MAJOR 5: a missing store is **not** silently recreated when the lane DB shows that a
    non-legacy epoch existed (mirrored epochs, epoch gate_log rows or local read claims): the
    epochs and read counters would restart from zero and the same holdout could be opened and
    read again.  The owner rebuilds it with ``python -m mh.db store-rebuild`` instead."""
    try:
        path = shared_path(con)
        exists = os.path.exists(path)
        if not create and not exists:
            raise SharedStoreError("no shared store at %s" % path)
        if create and not exists and not _rebuild:
            hist = _lane_epoch_history(con)
            if hist:
                raise SharedStoreError(
                    "shared store %s is missing but the lane DB has epoch history %s: refusing to "
                    "recreate it (epochs / read counters would reset); run "
                    "'python -m mh.db store-rebuild --apply'" % (path, hist))
        if create:
            s = sqlite3.connect(path, timeout=60)
        else:
            s = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
        s.row_factory = sqlite3.Row
        if not create:
            return s
        s.execute("PRAGMA journal_mode=WAL")
        _shared_migrate(s)
        me = db_id(con)
        if s.execute("SELECT 1 FROM db_attach WHERE db_id=?", (me,)).fetchone() is None:
            s.execute("BEGIN IMMEDIATE")
            if s.execute("SELECT 1 FROM db_attach WHERE db_id=?", (me,)).fetchone() is None:
                lg = _legacy_epoch_row()
                s.execute("INSERT OR IGNORE INTO holdout_epoch (epoch_id, label, sel_end_ms, ho_start_ms, "
                          "ho_end_ms, read_budget, legacy, active, created_ts, note) "
                          "VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (lg["epoch_id"], lg["label"], lg["sel_end_ms"], lg["ho_start_ms"], lg["ho_end_ms"],
                           None, 1, 0, now(), lg["note"]))
                if s.execute("SELECT COUNT(*) FROM holdout_epoch WHERE active=1").fetchone()[0] == 0:
                    s.execute("UPDATE holdout_epoch SET active=1 WHERE epoch_id=?", (lg["epoch_id"],))
                att = now()
                n_imp = _mirror_ledger(s, con, me, att)
                seeded = _holdout_read_rows(con)
                s.execute("INSERT OR IGNORE INTO holdout_reads (epoch_id, db_id, n_reads, n_seeded, last_ts) "
                          "VALUES (?,?,0,?,?)", (C.LEGACY_EPOCH_ID, me, seeded, now()))
                s.execute("INSERT INTO db_attach VALUES (?,?,?,?,?)", (me, att, n_imp, 0, seeded))
            s.commit()
        return s
    except SharedStoreError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SharedStoreError("%s: %s" % (type(e).__name__, e)) from e


def _mirror_ledger(s, con, me, att_ts):
    """Mirror every local ledger row **by value**: one union key per row (:func:`_union_key`),
    value = MAX(existing, local).  An accumulating (lane, gen) row is updated in place, a
    same-second row is never dropped, and forked copies of a row collapse (review minor 7)."""
    has_ep = _has_col(con, "trial_ledger", "epoch_id")
    rows = con.execute("SELECT lane, gen, ts, n_trials, %s FROM trial_ledger"
                       % ("epoch_id, n_screened" if has_ep else "NULL, 0")).fetchall()
    for r in rows:
        s.execute("INSERT INTO trial_union (fp, db_id, lane, gen, ts, n_trials, n_screened, epoch_id, src) "
                  "VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(fp) DO UPDATE SET "
                  "n_trials=MAX(n_trials, excluded.n_trials), n_screened=MAX(COALESCE(n_screened,0), "
                  "excluded.n_screened), epoch_id=COALESCE(excluded.epoch_id, epoch_id)",
                  (_union_key(me, att_ts, r[0], r[1], r[2]), me, r[0], r[1], r[2], int(r[3] or 0),
                   int(r[5] or 0), r[4] if r[4] is not None else C.LEGACY_EPOCH_ID, "ledger"))
    if _has_table(con, "screen_ledger"):
        for fp, lane, n, ts in con.execute("SELECT fp, lane, n, ts FROM screen_ledger"):
            s.execute("INSERT INTO trial_union (fp, db_id, lane, gen, ts, n_trials, src) "
                      "VALUES (?,?,?,NULL,?,?,?) ON CONFLICT(fp) DO UPDATE SET "
                      "n_trials=MAX(n_trials, excluded.n_trials)",
                      ("S|%s|%s" % (me, fp), me, lane, ts, int(n or 0), "screen"))
    return len(rows)


def sync_union(con):
    """Mirror this DB's ledger into the shared union (by value, idempotent)."""
    s = shared_connect(con)
    try:
        sync_union_with(s, con)
    except SharedStoreError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SharedStoreError("%s: %s" % (type(e).__name__, e)) from e
    finally:
        s.close()


def union_trials(con, create=True):
    """SUM(n_trials) over the shared union (every DB, every epoch: N never resets)."""
    s = shared_connect(con, create=create)
    try:
        if create:
            sync_union_with(s, con)
        r = s.execute("SELECT COALESCE(SUM(n_trials),0) FROM trial_union").fetchone()
        return int(r[0] or 0)
    except SharedStoreError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SharedStoreError("%s: %s" % (type(e).__name__, e)) from e
    finally:
        s.close()


def sync_union_with(s, con):
    """``sync_union`` on an already open shared connection (no reopen)."""
    me = db_id(con)
    att = s.execute("SELECT attached_ts FROM db_attach WHERE db_id=?", (me,)).fetchone()
    if att is None:
        return
    _mirror_ledger(s, con, me, int(att[0]))
    s.commit()


# ------------------------------------------------------------------ holdout epochs
def _epoch_dict(r):
    d = dict(r)
    d["legacy"] = bool(d.get("legacy"))
    d["reconstruction"] = bool(d.get("reconstruction"))
    d["read_budget"] = None if d.get("read_budget") is None else int(d["read_budget"])
    return d


def active_epoch(con, create=True):
    """The active holdout epoch (dict).  The legacy epoch's bounds are the mhconfig constants
    (``validate`` reads them at call time); raises :class:`SharedStoreError` when the store is
    unusable — the caller must then not gate.  ``create=False`` opens the store read-only (no
    attach, nothing written: read-only tools such as the overlay)."""
    s = shared_connect(con, create=create)
    try:
        r = s.execute("SELECT * FROM holdout_epoch WHERE active=1 ORDER BY epoch_id DESC LIMIT 1").fetchone()
        if r is None:
            raise SharedStoreError("no active holdout epoch")
        ep = _epoch_dict(r)
        ep["reads"] = max(_epoch_reads(s, ep["epoch_id"]), _local_claims(con, ep["epoch_id"]))
        return ep
    finally:
        s.close()


def _epoch_reads(s, epoch_id):
    r = s.execute("SELECT COALESCE(SUM(n_reads + n_seeded),0) FROM holdout_reads WHERE epoch_id=?",
                  (int(epoch_id),)).fetchone()
    return int(r[0] or 0)


def _local_claims(con, epoch_id):
    """Reads of ``epoch_id`` this lane DB has claimed (local mirror, written at claim time) or
    logged as read; a floor for the shared counter (review MAJOR 5)."""
    n = 0
    try:
        if _has_table(con, "holdout_claims"):
            n = int(con.execute("SELECT COALESCE(SUM(n),0) FROM holdout_claims WHERE epoch_id=?",
                                (int(epoch_id),)).fetchone()[0] or 0)
        if int(epoch_id) != C.LEGACY_EPOCH_ID and _has_col(con, "gate_log", "holdout_read"):
            g = int(con.execute("SELECT COUNT(*) FROM gate_log WHERE epoch_id=? AND holdout_read=1",
                                (int(epoch_id),)).fetchone()[0])
            n = max(n, g)
    except sqlite3.Error:
        pass
    return n


def epoch_reads(con, epoch_id):
    s = shared_connect(con)
    try:
        return max(_epoch_reads(s, epoch_id), _local_claims(con, epoch_id))
    finally:
        s.close()


# ---- WP-J J4: per-lane read allocation (mhconfig.EPOCH_READ_ALLOC, sum = EPOCH_READ_BUDGET)
def read_alloc(lane=None):
    """Reads lane ``lane`` (default the running lane) may spend on a budgeted epoch; 0 for a lane
    that is not in ``EPOCH_READ_ALLOC``."""
    lane = C.LANE if lane is None else str(lane)
    return int((getattr(C, "EPOCH_READ_ALLOC", None) or {}).get(lane, 0))


def _lane_reads(s, epoch_id, lane):
    r = s.execute("SELECT COALESCE(SUM(n_reads),0) FROM holdout_lane_reads WHERE epoch_id=? AND lane=?",
                  (int(epoch_id), str(lane))).fetchone()
    return int(r[0] or 0)


def _local_lane_claims(con, epoch_id, lane):
    """Reads of ``epoch_id`` this lane DB claimed for ``lane`` (local mirror), or logged as read for
    a genome of that lane; a floor for the shared lane counter (like :func:`_local_claims`)."""
    n = 0
    try:
        if _has_table(con, "holdout_claims") and _has_col(con, "holdout_claims", "lane"):
            n = int(con.execute("SELECT COALESCE(SUM(n),0) FROM holdout_claims WHERE epoch_id=? AND lane=?",
                                (int(epoch_id), str(lane))).fetchone()[0] or 0)
        if int(epoch_id) != C.LEGACY_EPOCH_ID and _has_col(con, "gate_log", "holdout_read"):
            g = int(con.execute("SELECT COUNT(*) FROM gate_log g JOIN genomes x ON x.key = g.key "
                                "WHERE g.epoch_id=? AND g.holdout_read=1 AND x.lane=?",
                                (int(epoch_id), str(lane))).fetchone()[0])
            n = max(n, g)
    except sqlite3.Error:
        pass
    return n


def epoch_lane_reads(con, epoch_id, lane=None):
    """Reads of ``epoch_id`` spent by ``lane`` over every DB of the shared store (never below this
    DB's own evidence)."""
    lane = C.LANE if lane is None else str(lane)
    s = shared_connect(con)
    try:
        return max(_lane_reads(s, epoch_id, lane), _local_lane_claims(con, epoch_id, lane))
    finally:
        s.close()


def reads_left(con, ep, lane=None):
    """Reads ``lane`` may still claim on epoch ``ep``: min(budget - all reads, allocation - this
    lane's reads), never below 0.  ``None`` on an unbudgeted (legacy) epoch."""
    bud = ep.get("read_budget")
    if ep.get("legacy") or bud is None:
        return None
    lane = C.LANE if lane is None else str(lane)
    tot = epoch_reads(con, ep["epoch_id"])
    mine = epoch_lane_reads(con, ep["epoch_id"], lane)
    return max(0, min(int(bud) - tot, read_alloc(lane) - mine))


def mirror_epoch(con, ep):
    """Copy the epoch definition into the lane DB so its gate_log / runs stamps are
    self-describing without the shared store (and a lost store can be rebuilt from it)."""
    con.execute("INSERT OR REPLACE INTO holdout_epoch (epoch_id, label, sel_end_ms, ho_start_ms, ho_end_ms, "
                "read_budget, legacy, created_ts, note, reconstruction) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (int(ep["epoch_id"]), ep.get("label"), ep.get("sel_end_ms"), ep.get("ho_start_ms"),
                 ep.get("ho_end_ms"), ep.get("read_budget"), int(bool(ep.get("legacy"))),
                 ep.get("created_ts"), ep.get("note"), int(bool(ep.get("reconstruction")))))
    con.commit()


def _claim_tx(s, me, ep, n, lane):
    """One atomic claim: the epoch total AND (WP-J J4) the lane's allocation are checked and
    incremented in the same ``BEGIN IMMEDIATE`` transaction.  Legacy / unbudgeted epochs are
    unchanged (everything granted, no lane counter)."""
    s.execute("BEGIN IMMEDIATE")
    before = _epoch_reads(s, ep["epoch_id"])
    bud = ep.get("read_budget")
    budgeted = not (ep.get("legacy") or bud is None)
    if not budgeted:
        granted = n
    else:
        lane_before = _lane_reads(s, ep["epoch_id"], lane)
        granted = max(0, min(n, int(bud) - before, read_alloc(lane) - lane_before))
    if granted:
        s.execute("INSERT INTO holdout_reads (epoch_id, db_id, n_reads, n_seeded, last_ts) VALUES (?,?,?,0,?) "
                  "ON CONFLICT(epoch_id, db_id) DO UPDATE SET n_reads=n_reads+excluded.n_reads, "
                  "last_ts=excluded.last_ts", (int(ep["epoch_id"]), me, granted, now()))
        if budgeted:
            s.execute("INSERT INTO holdout_lane_reads (epoch_id, lane, db_id, n_reads, last_ts) VALUES (?,?,?,?,?) "
                      "ON CONFLICT(epoch_id, lane, db_id) DO UPDATE SET n_reads=n_reads+excluded.n_reads, "
                      "last_ts=excluded.last_ts", (int(ep["epoch_id"]), str(lane), me, granted, now()))
    s.commit()
    return granted, before


def claim_reads(con, ep, n, key=None, lane=None):
    """Claim up to ``n`` holdout reads of epoch ``ep`` (atomic, shared over all DBs).

    Returns ``(granted, reads_before)`` (``reads_before`` = the epoch TOTAL before the claim).  A
    legacy epoch grants everything (every read is a re-read).  A budgeted epoch grants at most
    ``read_budget - reads`` and (WP-J J4) at most ``EPOCH_READ_ALLOC[lane] - reads of that lane``
    (``lane`` defaults to the running lane; reads of a lane are shared over every DB of the store;
    a lane outside the table gets 0); a read that is not granted must not be performed.  Every
    grant is also written to the lane DB's ``holdout_claims`` with its lane (the floor a store
    rebuild and the counters use).  The live gate claims **at the moment it touches the holdout**
    (``claim_reads_path`` from the worker), so a job cut before that point never holds a claim."""
    n = max(0, int(n))
    lane = C.LANE if lane is None else str(lane)
    s = shared_connect(con)
    try:
        # never below what this DB itself has claimed / logged (a rebuilt store is a floor too)
        floor = _local_claims(con, ep["epoch_id"])
        if floor and _epoch_reads(s, ep["epoch_id"]) < floor:
            s.execute("INSERT INTO holdout_reads (epoch_id, db_id, n_reads, n_seeded, last_ts) VALUES (?,?,?,0,?) "
                      "ON CONFLICT(epoch_id, db_id) DO UPDATE SET n_reads=MAX(n_reads, excluded.n_reads)",
                      (int(ep["epoch_id"]), db_id(con), floor, now()))
            s.commit()
        lfloor = _local_lane_claims(con, ep["epoch_id"], lane)
        if lfloor and _lane_reads(s, ep["epoch_id"], lane) < lfloor:
            s.execute("INSERT INTO holdout_lane_reads (epoch_id, lane, db_id, n_reads, last_ts) VALUES (?,?,?,?,?) "
                      "ON CONFLICT(epoch_id, lane, db_id) DO UPDATE SET n_reads=MAX(n_reads, excluded.n_reads)",
                      (int(ep["epoch_id"]), lane, db_id(con), lfloor, now()))
            s.commit()
        granted, before = _claim_tx(s, db_id(con), ep, n, lane)
    except SharedStoreError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SharedStoreError("%s: %s" % (type(e).__name__, e)) from e
    finally:
        s.close()
    if granted:
        con.execute("INSERT INTO holdout_claims (epoch_id, key, n, reads_before, ts, lane) VALUES (?,?,?,?,?,?)",
                    (int(ep["epoch_id"]), key, int(granted), int(before), now(), lane))
        con.commit()
    return granted, before


def claim_reads_path(db_path, ep, n=1, key=None, lane=None):
    """:func:`claim_reads` from a forked worker: opens its own connections (never the parent's)."""
    c = sqlite3.connect(db_path, timeout=60)
    try:
        return claim_reads(c, ep, n, key=key, lane=lane)
    finally:
        c.close()


def refund_reads(con, ep, n, lane=None):
    """Return reads that were claimed but provably not performed (pre-granted test claims, the
    diagnostic scripts).  The live gate no longer needs this: it claims at touch time.  The lane
    counter (WP-J J4) is refunded with the total."""
    n = max(0, int(n))
    if not n:
        return
    lane = C.LANE if lane is None else str(lane)
    s = shared_connect(con)
    try:
        s.execute("UPDATE holdout_reads SET n_reads=MAX(0, n_reads-?), last_ts=? WHERE epoch_id=? AND db_id=?",
                  (n, now(), int(ep["epoch_id"]), db_id(con)))
        s.execute("UPDATE holdout_lane_reads SET n_reads=MAX(0, n_reads-?), last_ts=? WHERE epoch_id=? AND lane=? "
                  "AND db_id=?", (n, now(), int(ep["epoch_id"]), lane, db_id(con)))
        s.commit()
    finally:
        s.close()
    con.execute("INSERT INTO holdout_claims (epoch_id, key, n, reads_before, ts, lane) VALUES (?,?,?,?,?,?)",
                (int(ep["epoch_id"]), "refund", -int(n), None, now(), lane))
    con.commit()


def epoch_plan_forward(con, sel_end_ms=None, label=None, now_ms=None, read_budget=None, panel_last_ms=None,
                       days=None):
    """D2 (the documented default path): selection ends at ``sel_end_ms`` (default: now), the
    holdout is the following ``days`` days (WP-J J3: default ``EPOCH_FORWARD_HOLDOUT_DAYS`` = 365;
    below ``EPOCH_MIN_HOLDOUT_DAYS`` = 121 is rejected; was fixed at
    ``max(HOLDOUT_DAYS, EPOCH_MIN_HOLDOUT_DAYS)`` = 121) — data that does not exist yet — and the
    read budget is the fixed ``EPOCH_READ_BUDGET`` (10).  The epoch matures when the panel covers
    its real end (``validate.h2_index`` on ``ho_end_ms``).  Rejected: a
    selection end more than ``EPOCH_FORWARD_TOL_MS`` before the local clock, or (minor 11) more
    than ``EPOCH_PANEL_TOL_MS`` before the panel's last bar (``panel_last_ms`` is required: the
    CLI loads the lane panel).  H2 needs no acknowledgement: everything before the selection end,
    H2 included, is selection data."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    sel_end_ms = now_ms if sel_end_ms is None else int(sel_end_ms)
    days = float(getattr(C, "EPOCH_FORWARD_HOLDOUT_DAYS", 365) if days is None else days)
    plan = epoch_plan(con, sel_end_ms, days=days, sel_end_ms=sel_end_ms, read_budget=read_budget,
                      label=label, now_ms=now_ms, forward=True)
    if sel_end_ms < now_ms - int(C.EPOCH_FORWARD_TOL_MS):
        plan["errors"].append("forward epoch: selection end %s is in the past (now %s): its holdout "
                              "would be data that already exists" % (_iso(sel_end_ms), _iso(now_ms)))
    if panel_last_ms is None:
        plan["errors"].append("forward epoch: the panel's last bar is needed to check the selection end")
    elif sel_end_ms < int(panel_last_ms) - int(C.EPOCH_PANEL_TOL_MS):
        plan["errors"].append("forward epoch: selection end %s is before the panel's last bar %s: that "
                              "data already exists" % (_iso(sel_end_ms), _iso(panel_last_ms)))
    plan["ok"] = not plan["errors"]
    plan["warnings"] = [w for w in plan["warnings"] if "start is in the past" not in w]
    plan["epoch"]["mode"] = "forward"
    return plan


def _known_epochs(con):
    """Epochs known to the shared store **and** to this lane DB's mirror (review MAJOR 5: the
    next id, the last seal and the selection floor never come from the store alone)."""
    s = shared_connect(con)
    try:
        eps = {int(r["epoch_id"]): _epoch_dict(r) for r in s.execute("SELECT * FROM holdout_epoch")}
    finally:
        s.close()
    if _has_table(con, "holdout_epoch"):
        for r in con.execute("SELECT * FROM holdout_epoch"):
            d = _epoch_dict(r)
            eps.setdefault(int(d["epoch_id"]), dict(d, active=0, mirror_only=True))
    return [eps[k] for k in sorted(eps)]


def epoch_plan(con, ho_start_ms, days=None, sel_end_ms=None, read_budget=None, label=None,
               ack_h2=False, now_ms=None, forward=False, reconstruction=False):
    """Validate a new epoch (no write).  Returns ``{"ok": bool, "errors": [...], "warnings": [...],
    "epoch": {...}}``.

    Rules (none of them can make an earlier gate decision easier):
      * the new holdout starts at or after **every** earlier epoch's seal (``ho_end_ms``, from the
        store and from the lane-DB mirror): no gate has ever read it;
      * it lasts at least ``EPOCH_MIN_HOLDOUT_DAYS`` (121; the V3 ``ho_t`` is scaled by the actual
        holdout length since WP-J J3, a shorter holdout is still refused);
      * the selection window ends at or before the holdout start and does not move backwards;
      * overlapping the H2 region needs ``ack_h2`` (not in forward mode, D2);
      * ``read_budget`` == ``EPOCH_READ_BUDGET`` (10, fixed; other values are rejected);
      * explicit mode: a holdout start in the past is a re-read of seen data and is rejected,
        except for the documented legacy reconstruction (``reconstruction=True``), whose reads
        are labelled ``one_shot=False``."""
    days = float(C.EPOCH_MIN_HOLDOUT_DAYS if days is None else days)
    read_budget = int(C.EPOCH_READ_BUDGET if read_budget is None else read_budget)
    sel_end_ms = int(ho_start_ms if sel_end_ms is None else sel_end_ms)
    ho_start_ms = int(ho_start_ms)
    ho_end_ms = int(ho_start_ms + round(days * DAY_MS))
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    eps = _known_epochs(con)
    errors, warnings = [], []
    last_seal = max([int(e["ho_end_ms"]) for e in eps if e["ho_end_ms"]] or [0])
    last_sel = max([int(e["sel_end_ms"]) for e in eps] or [0])
    if ho_start_ms < last_seal:
        errors.append("holdout start %s is before an earlier seal %s: that data was readable by a gate"
                      % (_iso(ho_start_ms), _iso(last_seal)))
    if days < C.EPOCH_MIN_HOLDOUT_DAYS:
        errors.append("holdout %.1f d < %d d minimum" % (days, C.EPOCH_MIN_HOLDOUT_DAYS))
    if sel_end_ms > ho_start_ms:
        errors.append("selection end after holdout start")
    if sel_end_ms < last_sel:
        errors.append("selection end %s moves backwards (previous %s)" % (_iso(sel_end_ms), _iso(last_sel)))
    if read_budget != int(C.EPOCH_READ_BUDGET):
        errors.append("read_budget %d != %d: the epoch budget is fixed (review decision; changing it is a "
                      "code change, mhconfig.EPOCH_READ_BUDGET)" % (read_budget, int(C.EPOCH_READ_BUDGET)))
    h2 = int(getattr(C, "H2_START_MS", 0) or 0)
    if h2 and ho_end_ms > h2 and not ack_h2 and not forward:
        errors.append("the new holdout overlaps the sealed H2 region (from %s, prereg: opened once on "
                      "2026-12-15); pass --ack-h2 only after the owner decided to spend it" % _iso(h2))
    if not forward and ho_start_ms < now_ms - int(C.EPOCH_FORWARD_TOL_MS):
        if reconstruction:
            warnings.append("legacy reconstruction: the holdout start is in the past; every read of this "
                            "epoch is labelled one_shot=False")
        else:
            errors.append("explicit epoch: holdout start %s is in the past (now %s): reading it is a re-read "
                          "of seen data (use --legacy-reconstruction only for the documented legacy "
                          "reconstruction)" % (_iso(ho_start_ms), _iso(now_ms)))
    if ho_end_ms > now_ms:
        warnings.append("holdout seal %s is in the future: the gate stays closed (immature) until "
                        "the panel covers it" % _iso(ho_end_ms))
    nid = max([int(e["epoch_id"]) for e in eps] or [C.LEGACY_EPOCH_ID]) + 1
    ep = {"epoch_id": nid, "label": label or ("epoch%d_%s" % (nid, time.strftime("%Y%m%d", time.gmtime(ho_start_ms / 1000)))),
          "sel_end_ms": sel_end_ms, "ho_start_ms": ho_start_ms, "ho_end_ms": ho_end_ms,
          "read_budget": read_budget, "legacy": False, "reconstruction": bool(reconstruction and not forward)}
    return {"ok": not errors, "errors": errors, "warnings": warnings, "epoch": ep,
            "previous": [{k: e.get(k) for k in ("epoch_id", "label", "sel_end_ms", "ho_start_ms", "ho_end_ms",
                                                "read_budget", "legacy", "active")} for e in eps]}


def epoch_open(con, plan, note=None):
    """Write a validated plan: insert the epoch, make it the only active one, mirror it locally."""
    if not plan.get("ok"):
        raise SharedStoreError("plan is not valid: %s" % plan.get("errors"))
    ep = plan["epoch"]
    s = shared_connect(con)
    try:
        s.execute("BEGIN IMMEDIATE")
        last = s.execute("SELECT COALESCE(MAX(epoch_id), ?) FROM holdout_epoch", (C.LEGACY_EPOCH_ID,)).fetchone()[0]
        mirror_last = 0
        if _has_table(con, "holdout_epoch"):
            mirror_last = int(con.execute("SELECT COALESCE(MAX(epoch_id), 0) FROM holdout_epoch").fetchone()[0])
        if max(int(last), mirror_last) + 1 != int(ep["epoch_id"]):
            raise SharedStoreError("epoch table changed since the plan was made")
        s.execute("UPDATE holdout_epoch SET active=0")
        s.execute("INSERT INTO holdout_epoch (epoch_id, label, sel_end_ms, ho_start_ms, ho_end_ms, read_budget, "
                  "legacy, active, created_ts, note, reconstruction) VALUES (?,?,?,?,?,?,0,1,?,?,?)",
                  (ep["epoch_id"], ep["label"], ep["sel_end_ms"], ep["ho_start_ms"], ep["ho_end_ms"],
                   ep["read_budget"], now(), note, int(bool(ep.get("reconstruction")))))
        s.commit()
    finally:
        s.close()
    mirror_epoch(con, dict(ep, created_ts=now(), note=note))
    return ep


def store_rebuild(db_paths, apply=False, shared=None):
    """Review MAJOR 5: rebuild a lost shared store from the lane DBs (dry run unless ``apply``).

    Epochs come from the lane-DB mirrors (the highest id becomes active), the trial union from
    every DB's ledger, and the read counter of each (epoch, DB) is set to the **max** of what the
    store already holds and the DB's own evidence (local claims, gate_log rows that read the
    holdout, legacy seed) — a rebuild can only ever raise a read count.  Every action is logged
    in ``store_rebuild_log``.  Returns the plan / result dict."""
    out = {"dbs": [], "epochs": {}, "reads": [], "lane_reads": [], "applied": bool(apply)}
    cons = []
    try:
        for pth in db_paths:
            c = sqlite3.connect(pth, timeout=60)
            c.row_factory = sqlite3.Row
            cons.append(c)
            out["dbs"].append(os.path.normcase(os.path.abspath(pth)))
            if _has_table(c, "holdout_epoch"):
                for r in c.execute("SELECT * FROM holdout_epoch"):
                    d = _epoch_dict(r)
                    out["epochs"].setdefault(int(d["epoch_id"]), d)
            ids = set(out["epochs"]) | {C.LEGACY_EPOCH_ID}
            for e in sorted(ids):
                n = _local_claims(c, e)
                if e == C.LEGACY_EPOCH_ID:
                    n = max(n, _holdout_read_rows(c))
                out["reads"].append({"db": out["dbs"][-1], "epoch_id": e, "min_reads": int(n)})
                if e != C.LEGACY_EPOCH_ID and _has_table(c, "holdout_claims") and _has_col(c, "holdout_claims", "lane"):
                    for ln, nn in c.execute("SELECT lane, COALESCE(SUM(n),0) FROM holdout_claims WHERE epoch_id=? "
                                            "AND lane IS NOT NULL GROUP BY lane", (e,)):
                        if int(nn or 0) > 0:
                            out["lane_reads"].append({"db": out["dbs"][-1], "epoch_id": e, "lane": ln,
                                                      "min_reads": int(nn)})
        if not apply:
            return out
        if shared is not None:
            os.environ["MH_SHARED_DB"] = shared
        s = shared_connect(cons[0], _rebuild=True)
        try:
            s.execute("CREATE TABLE IF NOT EXISTS store_rebuild_log (ts INTEGER, action TEXT, detail TEXT)")
            for e, d in sorted(out["epochs"].items()):
                if d.get("legacy"):
                    continue
                s.execute("INSERT OR IGNORE INTO holdout_epoch (epoch_id, label, sel_end_ms, ho_start_ms, ho_end_ms, "
                          "read_budget, legacy, active, created_ts, note, reconstruction) "
                          "VALUES (?,?,?,?,?,?,0,0,?,?,?)",
                          (e, d.get("label"), d["sel_end_ms"], d["ho_start_ms"], d["ho_end_ms"], d.get("read_budget"),
                           now(), "rebuilt from lane-DB mirror", int(bool(d.get("reconstruction")))))
                s.execute("INSERT INTO store_rebuild_log VALUES (?,?,?)", (now(), "epoch", dumps(d)))
            top = s.execute("SELECT MAX(epoch_id) FROM holdout_epoch").fetchone()[0]
            s.execute("UPDATE holdout_epoch SET active = (epoch_id = ?)", (top,))
            s.commit()
        finally:
            s.close()
        for c in cons:
            s = shared_connect(c, _rebuild=True)
            try:
                me = db_id(c)
                for rr in out["reads"]:
                    if rr["db"] != me or not rr["min_reads"]:
                        continue
                    s.execute("INSERT INTO holdout_reads (epoch_id, db_id, n_reads, n_seeded, last_ts) "
                              "VALUES (?,?,?,0,?) ON CONFLICT(epoch_id, db_id) DO UPDATE SET "
                              "n_reads=MAX(n_reads, excluded.n_reads - n_seeded)",
                              (rr["epoch_id"], me, rr["min_reads"], now()))
                    s.execute("INSERT INTO store_rebuild_log VALUES (?,?,?)", (now(), "reads", dumps(rr)))
                for rr in out["lane_reads"]:                 # WP-J J4: lane counters only ever rise too
                    if rr["db"] != me:
                        continue
                    s.execute("INSERT INTO holdout_lane_reads (epoch_id, lane, db_id, n_reads, last_ts) "
                              "VALUES (?,?,?,?,?) ON CONFLICT(epoch_id, lane, db_id) DO UPDATE SET "
                              "n_reads=MAX(n_reads, excluded.n_reads)", (rr["epoch_id"], rr["lane"], me,
                                                                          rr["min_reads"], now()))
                    s.execute("INSERT INTO store_rebuild_log VALUES (?,?,?)", (now(), "lane_reads", dumps(rr)))
                sync_union_with(s, c)
                s.commit()
            finally:
                s.close()
        return out
    finally:
        for c in cons:
            c.close()


def _iso(ms):
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(int(ms) / 1000)) if ms else "-"


# ------------------------------------------------------------------ null calibration (D3d)
_CALIB_KEY = ("epoch_id", "lane", "lane_tag", "panel_version", "gate_hash", "gate_mode", "terms", "db_id")


def calibration_record(con, key, n_null_books, n_false_pass, n_units=None, n_false_units=None,
                       n_replicates=None, method=None, budget=None, detail=None):
    """Write one calibration record of the whole search+gate path on null panels.  ``key`` is the
    dict from ``evolve.calibration_key`` (the same function the live gate uses)."""
    from mh import validate as _V
    nu = int(n_null_books if n_units is None else n_units)
    nf = int(n_false_pass if n_false_units is None else n_false_units)
    ub = float(_V.cp_upper(nf, nu))
    s = shared_connect(con)
    try:
        s.execute("INSERT INTO gate_calibration (ts, epoch_id, lane, lane_tag, panel_version, gate_hash, "
                  "gate_mode, terms, db_id, n_null_books, n_false_pass, n_units, n_false_units, n_replicates, "
                  "fp_ub95, budget, method, detail) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (now(), int(key["epoch_id"]), str(key["lane"]), str(key.get("lane_tag") or ""),
                   int(key["panel_version"]), str(key["gate_hash"]), str(key["gate_mode"]),
                   str(key["terms"]), str(key["db_id"]), int(n_null_books), int(n_false_pass), nu, nf,
                   None if n_replicates is None else int(n_replicates), ub,
                   dumps(budget) if budget is not None else None, method,
                   dumps(detail) if detail is not None else None))
        s.commit()
    finally:
        s.close()
    return ub


def calibration_ok(con, key, max_ub=None):
    """(ok, latest record) for exactly this calibration ``key`` (review MAJOR 2).

    The **latest** record of the key counts (a good record followed by a bad one blocks), its
    bound is **recomputed** from the stored counts (never the stored ``fp_ub95``), and it must
    use the binding persistence-preserving null (``CALIBRATION_NULL_METHOD``) with at least
    ``CALIBRATION_MIN_REPLICATES`` replicates.  No record or an unreadable store -> not ok."""
    from mh import validate as _V
    lim = float(C.CALIBRATION_MAX_FP_UB if max_ub is None else max_ub)
    try:
        s = shared_connect(con)
    except SharedStoreError:
        return False, None
    try:
        where = " AND ".join("%s=?" % k for k in _CALIB_KEY)
        args = [int(key["epoch_id"]), str(key["lane"]), str(key.get("lane_tag") or ""),
                int(key["panel_version"]), str(key["gate_hash"]), str(key["gate_mode"]),
                str(key["terms"]), str(key["db_id"])]
        r = s.execute("SELECT * FROM gate_calibration WHERE %s ORDER BY id DESC LIMIT 1" % where,
                      args).fetchone()
        rec = dict(r) if r is not None else None
    finally:
        s.close()
    if rec is None:
        return False, None
    nu = rec.get("n_units") if rec.get("n_units") is not None else rec.get("n_null_books")
    nf = rec.get("n_false_units") if rec.get("n_false_units") is not None else rec.get("n_false_pass")
    ub = float(_V.cp_upper(int(nf or 0), int(nu or 0)))
    rec["fp_ub95_recomputed"] = ub
    ok = (ub <= lim and rec.get("method") == C.CALIBRATION_NULL_METHOD
          and int(rec.get("n_replicates") or 0) >= int(C.CALIBRATION_MIN_REPLICATES))
    return bool(ok), rec


# ------------------------------------------------------------------ demotion epoch (D3e)
def demotion_epoch(con, key):
    """Epoch in which ``key`` was demoted (last gate_log row whose new status starts with
    'demoted'); rows written before epochs existed count as the legacy epoch."""
    has = _has_col(con, "gate_log", "epoch_id")
    r = con.execute("SELECT %s FROM gate_log WHERE key=? AND new_status LIKE 'demoted%%' "
                    "ORDER BY id DESC LIMIT 1" % ("COALESCE(epoch_id, %d)" % C.LEGACY_EPOCH_ID if has
                                                  else str(C.LEGACY_EPOCH_ID)), (key,)).fetchone()
    return int(r[0]) if r is not None else int(C.LEGACY_EPOCH_ID)


# ------------------------------------------------------------------ lane selection start (v3ind, D12)
def lane_selection_start(con, epoch_id, tag):
    """Stored absolute GP-selection start of ``tag`` under ``epoch_id`` (ms) or None."""
    s = shared_connect(con)
    try:
        r = s.execute("SELECT start_ms FROM lane_selection_start WHERE epoch_id=? AND tag=?",
                      (int(epoch_id), str(tag))).fetchone()
        return int(r[0]) if r is not None else None
    finally:
        s.close()


def set_lane_selection_start(con, epoch_id, tag, start_ms, frac, first_ms, sel_end_ms):
    """First writer wins (INSERT OR IGNORE): the instant is frozen for the epoch so the split does
    not drift as the panel grows.  Returns the stored value."""
    s = shared_connect(con)
    try:
        s.execute("INSERT OR IGNORE INTO lane_selection_start (epoch_id, tag, start_ms, frac, first_ms, "
                  "sel_end_ms, created_ts) VALUES (?,?,?,?,?,?,?)",
                  (int(epoch_id), str(tag), int(start_ms), float(frac), int(first_ms), int(sel_end_ms), now()))
        s.commit()
        return int(s.execute("SELECT start_ms FROM lane_selection_start WHERE epoch_id=? AND tag=?",
                             (int(epoch_id), str(tag))).fetchone()[0])
    finally:
        s.close()


def stored_lane_start_ms(tag="v3ind", path=None):
    """Read-only lookup for processes that know no epoch (``v3ind/select.py`` through
    ``mhconfig.SELECTION_START_MS``): the active epoch's stored start of ``tag``, else 0."""
    try:
        sp = shared_path(path=path or C.DB_PATH)
        if not os.path.exists(sp):
            return 0
        s = sqlite3.connect(f"file:{sp}?mode=ro", uri=True, timeout=10)
        try:
            ep = s.execute("SELECT epoch_id FROM holdout_epoch WHERE active=1 ORDER BY epoch_id DESC LIMIT 1").fetchone()
            if ep is None:
                return 0
            r = s.execute("SELECT start_ms FROM lane_selection_start WHERE epoch_id=? AND tag=?",
                          (int(ep[0]), str(tag))).fetchone()
            return int(r[0]) if r is not None else 0
        finally:
            s.close()
    except Exception:  # noqa: BLE001 - unknown means "not resolved": the screener fails closed
        return 0


# ------------------------------------------------------------------ gate attempts (G11)
def note_gate_error(con, key, lane, err, max_err=None):
    """Count one gate exception for ``key``; park it at ``max_err``.  Returns True when parked.
    Time-budget cuts (``expired``) are not errors and must not be passed here."""
    max_err = int(C.GATE_MAX_ERRORS if max_err is None else max_err)
    con.execute("INSERT INTO gate_attempts (key, lane, n_err, last_err, last_ts) VALUES (?,?,1,?,?) "
                "ON CONFLICT(key) DO UPDATE SET n_err=n_err+1, last_err=excluded.last_err, "
                "last_ts=excluded.last_ts", (key, lane, str(err)[:300], now()))
    n = con.execute("SELECT n_err FROM gate_attempts WHERE key=?", (key,)).fetchone()[0]
    # review minor 8: parking is decided on this key's own attempt count.  An error text shared
    # with other keys (a lane / panel-level failure such as a panel without has_spot) only DELAYS
    # parking, to max_err * GATE_SYSTEMIC_DELAY attempts, so a generic exception cannot keep a
    # failing key in the queue forever either.
    shared = con.execute("SELECT COUNT(*) FROM gate_attempts WHERE last_err=? AND key<>?",
                         (str(err)[:300], key)).fetchone()[0]
    limit = max_err * int(getattr(C, "GATE_SYSTEMIC_DELAY", 3)) if shared else max_err
    parked = int(n) >= limit
    if parked:
        con.execute("UPDATE gate_attempts SET parked_ts=COALESCE(parked_ts, ?) WHERE key=?", (now(), key))
    con.commit()
    return parked


def unpark(con, key=None, lane=None):
    """Release parked keys (all, one key, or one lane) and reset their error count."""
    q, args = "UPDATE gate_attempts SET parked_ts=NULL, n_err=0 WHERE parked_ts IS NOT NULL", []
    if key:
        q += " AND key=?"
        args.append(key)
    if lane:
        q += " AND lane=?"
        args.append(lane)
    n = con.execute(q, args).rowcount
    con.commit()
    return int(n)


def parked_keys(con, lane=None):
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gate_attempts'").fetchone():
        return set()
    q = "SELECT key FROM gate_attempts WHERE parked_ts IS NOT NULL"
    args = ()
    if lane:
        q += " AND lane=?"
        args = (lane,)
    return {r[0] for r in con.execute(q, args)}


# ------------------------------------------------------------------ WAL (I16)
def checkpoint(con, truncate_bytes=None):
    """Periodic WAL checkpoint (called once per cycle).  PASSIVE never blocks; when the WAL is
    still larger than ``WAL_TRUNCATE_BYTES`` a TRUNCATE is attempted (it waits for readers up to
    the busy timeout and reports ``busy`` instead of failing)."""
    lim = int(C.WAL_TRUNCATE_BYTES if truncate_bytes is None else truncate_bytes)
    out = {}
    try:
        r = con.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        out["passive"] = list(r) if r is not None else None
        f = db_file(con)
        wal = (f + "-wal") if f else ""
        size = os.path.getsize(wal) if wal and os.path.exists(wal) else 0
        out["wal_bytes"] = int(size)
        if size > lim:
            r = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            out["truncate"] = list(r) if r is not None else None
            out["wal_bytes_after"] = int(os.path.getsize(wal)) if os.path.exists(wal) else 0
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def prune(con, f1_days=None, f2_days=None):
    """Drop old non-elite rows.  Safe because N lives in ``trial_ledger`` and every key in
    ``keys_seen`` (the archive is a cache of results, not the trial count)."""
    f1 = C.F1_KEEP_DAYS if f1_days is None else f1_days
    f2 = C.F2_KEEP_DAYS if f2_days is None else f2_days
    t = now()
    cur = con.execute("DELETE FROM genomes WHERE fidelity=1 AND status='evaluated' AND gated_ts IS NULL "
                      "AND created_ts < ?", (t - int(f1 * 86400),))
    n1 = cur.rowcount
    cur = con.execute("DELETE FROM genomes WHERE fidelity=2 AND status='evaluated' AND gated_ts IS NULL "
                      "AND paper=0 AND created_ts < ? "
                      "AND key NOT IN (SELECT key FROM paper)", (t - int(f2 * 86400),))
    n2 = cur.rowcount
    con.execute("DELETE FROM elite_returns WHERE key NOT IN (SELECT key FROM genomes)")
    if _has_table(con, "elite_anchor"):
        con.execute("DELETE FROM elite_anchor WHERE key NOT IN (SELECT key FROM elite_returns)")
    con.commit()
    return int(n1), int(n2)


def vacuum_stats(con):
    try:
        return con.execute("PRAGMA page_count").fetchone()[0] * con.execute("PRAGMA page_size").fetchone()[0]
    except Exception:  # noqa: BLE001
        return 0


def log_gate(con, **kv):
    cols = ",".join(kv)
    q = ",".join("?" * len(kv))
    con.execute(f"INSERT INTO gate_log ({cols}) VALUES ({q})", list(kv.values()))


def dup_of(con, key, series, max_corr, statuses=("promoted", "elite")):
    """Key of a better (fitness, older id) book whose return stream is a near-copy.

    Two defects made this a no-op on the live path (gate_log: 468 cycle attempts, 0
    ``demoted_dup``; the 8 rows that fired are all ``rereview_v2``):

    * ``evolve`` passed only the **promoted** keys as ``series`` while the candidate was an
      elite, so ``key not in series`` returned None on every call.  The caller now passes the
      candidate streams as well (and treats a missing stream as uncomparable, not as "no dup").
    * the comparison set was ``status='promoted'`` only.  A lane with no promoted book (the
      2026-11-17..19 state: every promotion demoted) could never fire, and a copy of a better
      *elite* was invisible.  Any better elite or promoted book now counts — symmetric.

    "Better" is (fitness, older id): two genomes with identical fitness and identical streams
    must still collapse to one, so ties break by insertion order.
    """
    me = con.execute("SELECT fitness, id FROM genomes WHERE key=?", (key,)).fetchone()
    if me is None or me[0] is None or key not in series:
        return None
    lo, hi, x = series[key]
    sts = tuple(statuses)
    best = con.execute("SELECT key, fitness FROM genomes WHERE key<>? AND status IN (%s) "
                       "AND fitness IS NOT NULL AND (fitness>? OR (fitness=? AND id<?)) "
                       "ORDER BY fitness DESC, id ASC" % ",".join("?" * len(sts)),
                       (key,) + sts + (me[0], me[0], me[1])).fetchall()
    for k2, _f in best:
        if k2 not in series:
            continue
        lo2, hi2, y = series[k2]
        a, b = max(lo, lo2), min(hi, hi2)
        if b - a < 200:
            continue
        u = np.asarray(x[a - lo:b - lo], float)
        v = np.asarray(y[a - lo2:b - lo2], float)
        m = np.isfinite(u) & np.isfinite(v)
        if m.sum() < 200 or np.std(u[m]) <= 0 or np.std(v[m]) <= 0:
            continue
        if abs(float(np.corrcoef(u[m], v[m])[0, 1])) > max_corr:
            return k2
    return None


def now():
    return int(time.time())


def dumps(x):
    return json.dumps(x, separators=(",", ":"), sort_keys=True)


def _parse_ms(s):
    """'2026-11-16' / '2026-11-16T00:00' (UTC) or integer ms."""
    s = str(s).strip()
    if s.isdigit():
        return int(s)
    import calendar
    fmt = "%Y-%m-%dT%H:%M" if "T" in s else "%Y-%m-%d"
    return int(calendar.timegm(time.strptime(s, fmt)) * 1000)


def main(argv=None):
    """Holdout epoch tool (dry run unless ``--apply``).

      python -m mh.db epoch-list
      python -m mh.db epoch-open [--sel-end NOW] [--days 365] [--label ...] [--apply]   # D2 forward (default)
      python -m mh.db epoch-open --explicit --ho-start 2027-03-20 [--days 121] [--sel-end ...]
                                 [--ack-h2] [--apply]                         # explicit (rules kept)
      python -m mh.db gate-unpark [--key K] [--lane L] [--apply]
      python -m mh.db lane-selection-start --tag v3ind --panel <npz> [--apply]   # D12 v3ind split
    The read budget is fixed at B = ``EPOCH_READ_BUDGET`` (10; any other ``--budget`` is rejected, D2
    revised), allocated per lane by ``EPOCH_READ_ALLOC`` (WP-J J4).  A forward holdout lasts
    ``--days`` (default ``EPOCH_FORWARD_HOLDOUT_DAYS`` = 365, at least 121; WP-J J3).
    """
    ap = argparse.ArgumentParser(prog="mh.db")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("epoch-list")
    op = sub.add_parser("epoch-open")
    op.add_argument("--explicit", action="store_true")
    op.add_argument("--ho-start", default=None)
    op.add_argument("--days", type=float, default=None,
                    help="holdout length in days (>= %d; forward default %d, explicit default %d)"
                         % (C.EPOCH_MIN_HOLDOUT_DAYS, getattr(C, "EPOCH_FORWARD_HOLDOUT_DAYS", 365),
                            C.EPOCH_MIN_HOLDOUT_DAYS))
    op.add_argument("--sel-end", default=None)
    op.add_argument("--budget", type=int, default=None)
    op.add_argument("--label", default=None)
    op.add_argument("--note", default=None)
    op.add_argument("--ack-h2", action="store_true")
    op.add_argument("--legacy-reconstruction", action="store_true",
                    help="explicit mode only: allow a past holdout start (reads are one_shot=False)")
    op.add_argument("--panel", default=None, help="forward mode: lane panel (default: the lane cache)")
    op.add_argument("--apply", action="store_true")
    rb = sub.add_parser("store-rebuild")
    rb.add_argument("--db", action="append", required=True, help="every lane DB sharing the store")
    rb.add_argument("--apply", action="store_true")
    ls = sub.add_parser("lane-selection-start")
    ls.add_argument("--tag", default="v3ind")
    ls.add_argument("--panel", required=True)
    ls.add_argument("--apply", action="store_true")
    up = sub.add_parser("gate-unpark")
    up.add_argument("--key", default=None)
    up.add_argument("--lane", default=None)
    up.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    con = connect()
    try:
        if a.cmd == "store-rebuild":
            res = store_rebuild(a.db, apply=a.apply)
            print(json.dumps(res, indent=1, default=str))
            print("applied" if a.apply else "dry run: nothing written (add --apply)")
            return 0
        if a.cmd == "gate-unpark":
            rows = [dict(r) for r in con.execute("SELECT * FROM gate_attempts WHERE parked_ts IS NOT NULL")
                    if (not a.key or r["key"] == a.key) and (not a.lane or r["lane"] == a.lane)]
            print(json.dumps({"dry_run": not a.apply, "parked": rows}, indent=1, default=str))
            if a.apply:
                print("unparked", unpark(con, a.key, a.lane))
            return 0
        if a.cmd == "epoch-list":
            s = shared_connect(con)
            try:
                rows = [dict(r) for r in s.execute("SELECT * FROM holdout_epoch ORDER BY epoch_id")]
                for r in rows:
                    r["reads"] = _epoch_reads(s, r["epoch_id"])
                    r["lane_reads"] = {ln: int(nn) for ln, nn in s.execute(
                        "SELECT lane, COALESCE(SUM(n_reads),0) FROM holdout_lane_reads WHERE epoch_id=? "
                        "GROUP BY lane", (r["epoch_id"],))}
                    if r.get("read_budget") is not None and not r.get("legacy"):
                        r["read_alloc"] = dict(getattr(C, "EPOCH_READ_ALLOC", {}))
                    if r.get("ho_end_ms") and r.get("ho_start_ms"):
                        r["holdout_days"] = (int(r["ho_end_ms"]) - int(r["ho_start_ms"])) / DAY_MS
                    for k in ("sel_end_ms", "ho_start_ms", "ho_end_ms"):
                        r[k.replace("_ms", "")] = _iso(r[k])
                n_union = s.execute("SELECT COALESCE(SUM(n_trials),0) FROM trial_union").fetchone()[0]
                dbs = [dict(r) for r in s.execute("SELECT * FROM db_attach")]
            finally:
                s.close()
            print(json.dumps({"shared": shared_path(con), "epochs": rows, "union_trials": n_union,
                              "dbs": dbs}, indent=1, default=str))
            return 0
        if a.cmd == "lane-selection-start":
            from mh import panel as _PN
            from mh import validate as _V
            p = _PN.load(a.panel)
            if p is None:
                print("panel not readable: %s" % a.panel)
                return 2
            ep = active_epoch(con)
            _V.set_epoch(ep)
            plan = _V.lane_selection_plan(p)
            print(json.dumps({"dry_run": not a.apply, "tag": a.tag, "epoch_id": ep["epoch_id"], **plan,
                              "start": _iso(plan["start_ms"])}, indent=1, default=str))
            if a.apply:
                got = set_lane_selection_start(con, ep["epoch_id"], a.tag, plan["start_ms"], plan["frac"],
                                               plan["first_ms"], plan["sel_end_ms"])
                print("stored start %s (first writer wins)" % _iso(got))
            return 0
        if a.explicit:
            if not a.ho_start:
                print("--explicit needs --ho-start")
                return 2
            plan = epoch_plan(con, _parse_ms(a.ho_start), days=a.days,
                              sel_end_ms=None if a.sel_end is None else _parse_ms(a.sel_end),
                              read_budget=a.budget, label=a.label, ack_h2=a.ack_h2,
                              reconstruction=a.legacy_reconstruction)
        else:
            from mh import panel as _PN
            pnl = _PN.load(a.panel) if a.panel else _PN.load()
            last = int(pnl.ts[-1]) if pnl is not None else None
            plan = epoch_plan_forward(con, sel_end_ms=None if a.sel_end is None else _parse_ms(a.sel_end),
                                      label=a.label, read_budget=a.budget, panel_last_ms=last, days=a.days)
        ep = dict(plan["epoch"])
        for k in ("sel_end_ms", "ho_start_ms", "ho_end_ms"):
            ep[k.replace("_ms", "")] = _iso(ep[k])
        print(json.dumps({"dry_run": not a.apply, "ok": plan["ok"], "errors": plan["errors"],
                          "warnings": plan["warnings"], "new_epoch": ep}, indent=1, default=str))
        if not plan["ok"]:
            return 2
        if a.apply:
            epoch_open(con, plan, note=a.note)
            print("epoch %d opened and active (shared store %s)" % (ep["epoch_id"], shared_path(con)))
        else:
            print("dry run: nothing written (add --apply)")
        return 0
    finally:
        con.close()


if __name__ == "__main__":
    sys.exit(main())
