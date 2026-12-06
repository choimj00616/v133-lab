"""Sandbox test: 300-slot pool full, candidate protection vs room-making eviction.

Runs evolve.py against a throwaway EVO_BASE (/tmp/evo_test) with a copy of the
live DB, so the live pool is untouched.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

SB = "/tmp/evo_test"
SRC = "/opt/v133_evo/src"
LIVE = "/opt/v133_evo/db/arena.sqlite"


def setup():
    shutil.rmtree(SB, ignore_errors=True)
    for d in ("db", "state", "reports", "logs", "data/ticks"):
        os.makedirs(os.path.join(SB, d), exist_ok=True)
    shutil.copy(LIVE, os.path.join(SB, "db", "arena.sqlite"))
    for suf in ("-wal", "-shm"):
        if os.path.exists(LIVE + suf):
            shutil.copy(LIVE + suf, os.path.join(SB, "db", "arena.sqlite" + suf))
    for day in os.listdir("/opt/v133_evo/data/ticks"):
        os.symlink(os.path.join("/opt/v133_evo/data/ticks", day),
                   os.path.join(SB, "data/ticks", day))
    # meta filter: copy so evolve has the same shadow model
    for f in ("meta_filter.txt", "meta_filter.json"):
        p = os.path.join("/opt/v133_evo/state", f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(SB, "state", f))


def con():
    c = sqlite3.connect(os.path.join(SB, "db", "arena.sqlite"))
    c.row_factory = sqlite3.Row
    return c


def fill_to(n, age_h, with_trades_for=0):
    c = con()
    row = c.execute("SELECT family, params, scope FROM strategies LIMIT 1").fetchone()
    live, = c.execute("SELECT COUNT(*) FROM strategies WHERE status IN ('active','candidate')").fetchone()
    add = n - live
    created = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() - age_h * 3600))
    i = 0
    while i < add:
        name = "fake_cand_%03d" % i
        c.execute("INSERT OR REPLACE INTO strategies(name,family,params,scope,generation,status,parent,"
                  "created_at,note) VALUES(?,?,?,?,?,?,?,?,?)",
                  (name, row["family"], row["params"], row["scope"], 9, "candidate", "fake", created,
                   "sandbox filler"))
        i += 1
    if with_trades_for:
        for k in range(with_trades_for):
            name = "fake_cand_%03d" % k
            for t in range(25):
                c.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,notional_usd,"
                          "entry_px,exit_px,gross_bps,fee_bps,slip_bps,net_bps,net_usd,hold_sec,"
                          "exit_reason,generation,features,meta_prob,day) "
                          "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          (int((time.time() - 3600) * 1000), int((time.time() - 60) * 1000),
                           name, "BTCUSDT", 1, 100.0, 1.0, 1.0, -2.0, 11.0, 2.0, -13.0, -0.13,
                           60.0, "time", 9, "{}", None,
                           time.strftime("%Y-%m-%d", time.gmtime())))
    c.commit()
    live, = c.execute("SELECT COUNT(*) FROM strategies WHERE status IN ('active','candidate')").fetchone()
    c.close()
    return live


def run(tag):
    env = dict(os.environ, EVO_BASE=SB, PYTHONUNBUFFERED="1")
    t0 = time.time()
    p = subprocess.run(["/opt/v133_evo/venv/bin/python", os.path.join(SRC, "evolve.py"),
                        "--hours", "2", "--children", "5", "--workers", "4"],
                       cwd=SRC, env=env, capture_output=True, text=True, timeout=900)
    out = (p.stdout + p.stderr)
    print("=== %s (rc=%d, %.1fs) ===" % (tag, p.returncode, time.time() - t0))
    for line in out.splitlines():
        if any(k in line for k in ("pool full", "evicted", "protected", "spawned", "retired",
                                   "cull", "done in", "replaying", "Traceback", "Error")):
            print("  " + line.strip())
    c = con()
    st = {r["status"]: r["n"] for r in c.execute(
        "SELECT status, COUNT(*) n FROM strategies GROUP BY status")}
    c.close()
    print("  status:", st)


setup()
print("sandbox db ready:", os.path.exists(os.path.join(SB, "db", "arena.sqlite")))

# A: 300 live, every candidate 2 h old -> all protected, no room can be made
live = fill_to(300, age_h=2)
print("filled to", live, "live with 2h-old candidates")
run("A: pool full, candidates 2h old (protected)")

# B: same 300 live, 40 candidates are 26 h old with 25 trades -> evictable now
c = con()
c.execute("UPDATE strategies SET created_at=? WHERE name LIKE 'fake_cand_%'",
          (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() - 26 * 3600)),))
c.commit()
c.close()
c = con()
row = c.execute("SELECT family, params, scope FROM strategies LIMIT 1").fetchone()
for k in range(40):
    name = "fake_cand_%03d" % k
    for t in range(25):
        c.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,notional_usd,"
                  "entry_px,exit_px,gross_bps,fee_bps,slip_bps,net_bps,net_usd,hold_sec,"
                  "exit_reason,generation,features,meta_prob,day) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (int((time.time() - 3600) * 1000), int((time.time() - 60) * 1000), name,
                   "BTCUSDT", 1, 100.0, 1.0, 1.0, -2.0, 11.0, 2.0, -13.0, -0.13, 60.0,
                   "time", 9, "{}", None, time.strftime("%Y-%m-%d", time.gmtime())))
c.commit()
c.close()
run("B: same pool, 40 candidates 26h old with 25 trades (evictable)")

p = json.load(open(os.path.join(SB, "reports", "latest.json")))
print("payload: pool_after=%s evicted=%d spawned=%d protection=%s" % (
    p.get("pool_after"), len(p.get("evicted", [])), len((p.get("mutation") or {}).get("spawned", [])),
    p.get("candidate_protection")))
print("mutation:", {k: p.get("mutation", {}).get(k) for k in
                    ("admit_cap", "replay_floor_bps", "spawned")})
