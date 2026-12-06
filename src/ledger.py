"""SQLite ledger shared by the arena, the evolution loop and the dashboard."""
import json
import os
import sqlite3
import time

import config

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS strategies (
    name        TEXT PRIMARY KEY,
    family      TEXT NOT NULL,
    params      TEXT NOT NULL,
    scope       TEXT DEFAULT 'all',
    generation  INTEGER DEFAULT 0,
    status      TEXT DEFAULT 'active',      -- active | candidate | retired
    parent      TEXT,
    created_at  TEXT DEFAULT (datetime('now')),
    note        TEXT
);

CREATE TABLE IF NOT EXISTS trades (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_open     INTEGER NOT NULL,
    ts_close    INTEGER,
    strategy    TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    side        INTEGER NOT NULL,           -- +1 long, -1 short
    notional_usd REAL,
    entry_px    REAL,
    exit_px     REAL,
    gross_bps   REAL,
    fee_bps     REAL,
    slip_bps    REAL,
    net_bps     REAL,
    net_usd     REAL,
    hold_sec    REAL,
    exit_reason TEXT,
    generation  INTEGER DEFAULT 0,
    features    TEXT,
    meta_prob   REAL,
    day         TEXT,
    sim_ver     INTEGER DEFAULT 1,          -- arena fill model (config.SIM_VERSION); NULL/1 = pre-2026-11-21
    funding_bps REAL,                       -- funding during the hold, + paid / - received (sim_ver >= 2)
    funding_src TEXT                        -- settlements from 'feed' / 'grid' / 'mixed'; NULL = none crossed
);
CREATE INDEX IF NOT EXISTS idx_trades_close ON trades(ts_close);
CREATE INDEX IF NOT EXISTS idx_trades_strat ON trades(strategy);
CREATE INDEX IF NOT EXISTS idx_trades_day   ON trades(day);
CREATE INDEX IF NOT EXISTS idx_trades_open  ON trades(ts_open);

CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      INTEGER NOT NULL,
    kind    TEXT,
    who     TEXT,
    msg     TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);

CREATE TABLE IF NOT EXISTS evolution_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          INTEGER NOT NULL,
    generation  INTEGER,
    duration_s  REAL,
    ok          INTEGER,
    payload     TEXT,
    report_md   TEXT,
    error       TEXT
);

CREATE TABLE IF NOT EXISTS champions (
    strategy     TEXT PRIMARY KEY,
    since        TEXT,
    expectancy_bps REAL,
    sharpe       REAL,
    profit_factor REAL,
    trades       INTEGER,
    days         INTEGER,
    tstat        REAL,
    updated_at   TEXT,
    span_days    REAL,                      -- elapsed days first..last trade (days = calendar dates)
    t_cl         REAL                       -- time-clustered t (tstat = per-trade t)
);

CREATE TABLE IF NOT EXISTS strategy_scores (
    strategy     TEXT PRIMARY KEY,
    ts           INTEGER,
    trades       INTEGER,
    expectancy_bps REAL,
    win_rate     REAL,
    sharpe       REAL,
    profit_factor REAL,
    max_dd_bps   REAL,
    tstat        REAL,
    days         INTEGER,
    status       TEXT,
    sim_ver      INTEGER                    -- simulator version of the scored trades (NULL = unknown)
);
"""


# PRAGMA user_version of the arena ledger.  1 = original schema, 2 = trades has
# sim_ver + funding_bps (2026-11-21), 3 = trades.funding_src, strategy_scores.sim_ver,
# champions.span_days/t_cl (2026-11-21 wave 2).  Old trade rows keep sim_ver 1 (column
# default) so the corrected simulator's trades stay distinguishable.
LEDGER_SCHEMA_VERSION = 3
# columns added after the first deployment: table -> ((name, DDL), ...), added by _migrate()
_ADDED_COLUMNS = {
    "trades": (("sim_ver", "INTEGER DEFAULT 1"), ("funding_bps", "REAL"), ("funding_src", "TEXT")),
    "strategy_scores": (("sim_ver", "INTEGER"),),
    "champions": (("span_days", "REAL"), ("t_cl", "REAL")),
}
_ADDED_TRADE_COLUMNS = _ADDED_COLUMNS["trades"]     # wave-1 name, kept for readers
_MIGRATED = set()       # db paths already migrated in this process


def connect(path=None, readonly=False, timeout=None):
    path = path or config.DB_PATH
    config.ensure_dirs()
    if readonly:
        con = sqlite3.connect("file:%s?mode=ro" % path, uri=True,
                              timeout=10 if timeout is None else timeout)
    else:
        con = sqlite3.connect(path, timeout=15 if timeout is None else timeout)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
    con.row_factory = sqlite3.Row
    return con


def _migrate(con):
    """Add the post-launch columns; safe to race with another process.

    A table that does not exist yet is skipped (``init`` creates it from SCHEMA).
    """
    for table, cols in _ADDED_COLUMNS.items():
        have = {r[1] for r in con.execute("PRAGMA table_info(%s)" % table).fetchall()}
        if not have:
            continue
        for name, ddl in cols:
            if name in have:
                continue
            try:
                con.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, name, ddl))
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc).lower():
                    raise
    # restart dedupe / spill replay look trades up by ts_open (was a full scan)
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trades'").fetchone():
        con.execute("CREATE INDEX IF NOT EXISTS idx_trades_open ON trades(ts_open)")
    ver = con.execute("PRAGMA user_version").fetchone()[0]
    if ver < LEDGER_SCHEMA_VERSION:
        con.execute("PRAGMA user_version=%d" % LEDGER_SCHEMA_VERSION)
    con.commit()


def init():
    con = connect()
    con.executescript(SCHEMA)
    _migrate(con)
    con.commit()
    con.close()
    _MIGRATED.add(os.path.abspath(config.DB_PATH))


def _ensure_migrated(con):
    """Add the new trade columns to an initialised ledger that predates them.

    A database nobody ran ``init()`` on is left alone (the insert fails exactly
    as before); only an existing ``trades`` table is migrated.
    """
    key = os.path.abspath(config.DB_PATH)
    if key in _MIGRATED:
        return
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trades'").fetchone():
        _migrate(con)
        _MIGRATED.add(key)


def checkpoint(mode="PASSIVE"):
    """Non-blocking WAL checkpoint (PASSIVE never waits for readers/writers).

    Only evolve's sandbox copy ran a checkpoint before; a long-lived reader
    (dashboard) could let the arena's WAL grow without bound.  Returns the
    (busy, log_frames, checkpointed_frames) triple, or None on failure.
    """
    mode = mode if mode in ("PASSIVE", "FULL", "RESTART", "TRUNCATE") else "PASSIVE"
    try:
        con = connect(timeout=1.0)
        try:
            row = con.execute("PRAGMA wal_checkpoint(%s)" % mode).fetchone()
            return tuple(row) if row is not None else None
        finally:
            con.close()
    except sqlite3.Error:
        return None


def log_event(kind, msg, who="system"):
    try:
        con = connect()
        con.execute("INSERT INTO events(ts,kind,who,msg) VALUES(?,?,?,?)",
                    (int(time.time() * 1000), kind, who, str(msg)[:2000]))
        con.commit()
        con.close()
    except Exception:
        pass


# ---------------------------------------------------------------- strategies

def upsert_strategy(name, family, params, scope="all", generation=0,
                    status="active", parent=None, note=None):
    # private runtime keys (_v133srcs, _v133r, _family ...) are per-process caches
    # the hot loop writes into the params dict; they must never reach the DB.
    params = {k: v for k, v in (params or {}).items() if not str(k).startswith("_")}
    con = connect()
    con.execute(
        """INSERT INTO strategies(name,family,params,scope,generation,status,parent,note)
           VALUES(?,?,?,?,?,?,?,?)
           ON CONFLICT(name) DO UPDATE SET
             params=excluded.params, scope=excluded.scope, status=excluded.status,
             note=excluded.note""",
        (name, family, json.dumps(params, sort_keys=True), scope, generation,
         status, parent, note))
    con.commit()
    con.close()


def load_strategies(statuses=("active", "candidate")):
    con = connect()
    q = "SELECT * FROM strategies WHERE status IN (%s) ORDER BY family,name" % ",".join("?" * len(statuses))
    rows = con.execute(q, statuses).fetchall()
    con.close()
    out = []
    for r in rows:
        out.append(dict(name=r["name"], family=r["family"],
                        params=json.loads(r["params"]), scope=r["scope"],
                        generation=r["generation"], status=r["status"],
                        parent=r["parent"]))
    return out


def set_strategy_status(name, status, note=None):
    con = connect()
    con.execute("UPDATE strategies SET status=?, note=COALESCE(?,note) WHERE name=?",
                (status, note, name))
    con.commit()
    con.close()


# -------------------------------------------------------------------- trades

_TRADE_SQL = """INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,notional_usd,entry_px,
                                 exit_px,gross_bps,fee_bps,slip_bps,net_bps,net_usd,hold_sec,
                                 exit_reason,generation,features,meta_prob,day,sim_ver,
                                 funding_bps,funding_src)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"""


def _trade_tuple(t):
    # a writer that does not say which simulator booked the trade is the old one
    sim_ver = t.get("sim_ver")
    return (t["ts_open"], t["ts_close"], t["strategy"], t["symbol"], t["side"],
            t["notional_usd"], t["entry_px"], t["exit_px"], t["gross_bps"], t["fee_bps"],
            t["slip_bps"], t["net_bps"], t["net_usd"], t["hold_sec"], t["exit_reason"],
            t.get("generation", 0), json.dumps(t.get("features") or {}), t.get("meta_prob"),
            t["day"], int(sim_ver) if sim_ver is not None else 1, t.get("funding_bps"),
            t.get("funding_src"))


def insert_trade(t):
    con = connect()
    try:
        _ensure_migrated(con)
        con.execute(_TRADE_SQL, _trade_tuple(t))
        con.commit()
    finally:
        con.close()


def insert_trades(rows, timeout=None):
    """Insert many closed trades in one transaction (one commit, one fsync).

    A closing tick can close a few hundred positions at once (e.g. right after a
    restart or a volatility spike); one commit per trade made that tick cost more
    than the 2 s snapshot budget.  Batching keeps the arena inside the budget.

    The busy wait defaults to ``config.LEDGER_INSERT_TIMEOUT_SEC`` (3 s) instead of
    the 15 s connect default: the arena keeps unbooked rows and retries next tick,
    so a writer lock held by evolve must not freeze its TP/SL loop (B11).
    """
    if not rows:
        return 0
    if timeout is None:
        timeout = float(getattr(config, "LEDGER_INSERT_TIMEOUT_SEC", 15.0))
    con = connect(timeout=timeout)
    try:
        _ensure_migrated(con)
        con.executemany(_TRADE_SQL, [_trade_tuple(t) for t in rows])
        con.commit()
    finally:
        con.close()
    return len(rows)
