"""Sandbox test 2: 30 h zero-signal cull must still fire, protection must not block it."""
import os, shutil, sqlite3, subprocess, time

SB = "/tmp/evo_test2"
SRC = "/opt/v133_evo/src"
LIVE = "/opt/v133_evo/db/arena.sqlite"
shutil.rmtree(SB, ignore_errors=True)
for d in ("db", "state", "reports", "logs", "data/ticks"):
    os.makedirs(os.path.join(SB, d), exist_ok=True)
shutil.copy(LIVE, os.path.join(SB, "db", "arena.sqlite"))
for suf in ("-wal", "-shm"):
    if os.path.exists(LIVE + suf):
        shutil.copy(LIVE + suf, os.path.join(SB, "db", "arena.sqlite" + suf))
for day in os.listdir("/opt/v133_evo/data/ticks"):
    os.symlink(os.path.join("/opt/v133_evo/data/ticks", day), os.path.join(SB, "data/ticks", day))
for f in ("meta_filter.txt", "meta_filter.json"):
    p = os.path.join("/opt/v133_evo/state", f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(SB, "state", f))

c = sqlite3.connect(os.path.join(SB, "db", "arena.sqlite"))
c.row_factory = sqlite3.Row
row = c.execute("SELECT family, params, scope FROM strategies LIMIT 1").fetchone()
t31 = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() - 31 * 3600))
t25 = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() - 25 * 3600))
for name, age in (("dead_a", t31), ("dead_b", t31), ("dead_c", t31), ("thin_but_alive", t31),
                  ("young_loser", t25)):
    c.execute("INSERT OR REPLACE INTO strategies(name,family,params,scope,generation,status,parent,"
              "created_at,note) VALUES(?,?,?,?,?,?,?,?,?)",
              (name, row["family"], row["params"], row["scope"], 9, "candidate", "test", age, "cull test"))
# thin_but_alive: 8 trades (>=5) over 31 h -> keeps running, protected (<20 trades)
# young_loser: 30 trades at -20 bps over 25 h -> fully unprotected -> performance cull
import random
def add_trades(name, n, varied=False):
    for t in range(n):
        net = -random.Random(t).uniform(10, 30) if varied else -20.0
        c.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,notional_usd,entry_px,"
                  "exit_px,gross_bps,fee_bps,slip_bps,net_bps,net_usd,hold_sec,exit_reason,"
                  "generation,features,meta_prob,day) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (int((time.time() - 7200) * 1000), int((time.time() - 60) * 1000), name, "BTCUSDT",
                   1, 100.0, 1.0, 1.0, net + 11.0, 11.0, 2.0, net, net / 1e4 * 100.0, 60.0, "time", 9, "{}", None,
                   time.strftime("%Y-%m-%d", time.gmtime())))
add_trades("thin_but_alive", 8)
add_trades("young_loser", 30, varied=True)
add_trades("old_loser", 0)
c.commit()
c.close()

env = dict(os.environ, EVO_BASE=SB, PYTHONUNBUFFERED="1")
p = subprocess.run(["/opt/v133_evo/venv/bin/python", os.path.join(SRC, "evolve.py"),
                    "--hours", "2", "--children", "1", "--workers", "2"],
                   cwd=SRC, env=env, capture_output=True, text=True, timeout=900)
print("rc=%d" % p.returncode)
for line in (p.stdout + p.stderr).splitlines():
    if any(k in line for k in ("culled", "protected", "done in", "Traceback", "Error")):
        print(" ", line.strip())
c = sqlite3.connect(os.path.join(SB, "db", "arena.sqlite"))
c.row_factory = sqlite3.Row
for r in c.execute("SELECT name,status,note FROM strategies WHERE name IN "
                   "('dead_a','dead_b','dead_c','thin_but_alive','young_loser')"):
    print("  %-16s %-9s %s" % (r["name"], r["status"], r["note"]))
c.close()
shutil.rmtree(SB, ignore_errors=True)
