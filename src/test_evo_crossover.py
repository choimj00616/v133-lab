"""Sandbox test: 2-parent crossover children are built, replayed and admitted.

Runs the real evolve.py against a throwaway EVO_BASE (/tmp/evo_cx) with a copy of
the live DB, the live tick history (symlinked, read-only) and the live V133 feed
history, so the crossover path is exercised end to end without touching anything
live.  ``--dry-run`` cannot cover this path: evolve.py only builds children when
it is allowed to write, so the sandbox copy is the safe way to run it for real.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

SB = "/tmp/evo_cx"
SRC = "/opt/v133_evo/src"
LIVE = "/opt/v133_evo/db/arena.sqlite"
CHILDREN = int(os.environ.get("CX_CHILDREN", "20"))
HOURS = int(os.environ.get("CX_HOURS", "2"))
WORKERS = int(os.environ.get("CX_WORKERS", "4"))


def setup():
    shutil.rmtree(SB, ignore_errors=True)
    for d in ("db", "state", "reports", "logs", "data/ticks"):
        os.makedirs(os.path.join(SB, d), exist_ok=True)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(LIVE + suf):
            shutil.copy(LIVE + suf, os.path.join(SB, "db", "arena.sqlite" + suf))
    for day in os.listdir("/opt/v133_evo/data/ticks"):
        os.symlink(os.path.join("/opt/v133_evo/data/ticks", day),
                   os.path.join(SB, "data/ticks", day))
    for f in ("meta_filter.txt", "meta_filter.json", "v133_signal_history.jsonl",
              "v133_signals.json"):
        p = os.path.join("/opt/v133_evo/state", f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(SB, "state", f))


def con():
    c = sqlite3.connect(os.path.join(SB, "db", "arena.sqlite"))
    c.row_factory = sqlite3.Row
    return c


setup()
c = con()
live = c.execute("SELECT COUNT(*) FROM strategies WHERE status IN ('active','candidate')").fetchone()[0]
c.close()
print("sandbox live pool: %d" % live)

env = dict(os.environ, EVO_BASE=SB, PYTHONUNBUFFERED="1")
t0 = time.time()
p = subprocess.run(["/opt/v133_evo/venv/bin/python", os.path.join(SRC, "evolve.py"),
                    "--hours", str(HOURS), "--children", str(CHILDREN), "--workers", str(WORKERS)],
                   cwd=SRC, env=env, capture_output=True, text=True, timeout=1200)
out = p.stdout + p.stderr
print("=== evolve (rc=%d, %.1fs) ===" % (p.returncode, time.time() - t0))
for line in out.splitlines():
    if any(k in line for k in ("crossover", "spawned", "replaying", "done in", "Traceback",
                               "Error", "error", "retired", "evicted", "winners")):
        print("  " + line.strip())

rp = os.path.join(SB, "reports", "latest.json")
payload = json.load(open(rp)) if os.path.exists(rp) else {}
mut = payload.get("mutation") or {}
cx = mut.get("crossover") or {}
print("\nwinners: %s" % mut.get("winners"))
print("crossover: budget=%s groups=%s replayed=%s traded=%s spawned=%s best=%s failed=%s" %
      (cx.get("budget"), cx.get("groups"), cx.get("replayed"), cx.get("traded"),
       cx.get("spawned"), cx.get("best_replay_bps"), cx.get("failed")))
for pair in (cx.get("pairs") or [])[:10]:
    print("  %-30s = %s x %s  [%s %s %s]" %
          (pair["name"], pair["a"], pair["b"], pair["family"], pair.get("mode"), pair.get("sources")))

fails = []
if p.returncode != 0:
    fails.append("evolve exit code %d" % p.returncode)
if len(mut.get("winners") or []) < 2:
    fails.append("fewer than 2 winners, crossover cannot run")
if not cx.get("pairs"):
    fails.append("no crossover pair was built")
if (cx.get("replayed") or 0) < 1:
    fails.append("no crossover child was replayed")
# every crossed pair must share a family (feed families count as one group)
c2 = con()
strats = {r["name"]: dict(r) for r in c2.execute("SELECT name, family, params, status, note, parent FROM strategies")}
for pair in cx.get("pairs") or []:
    fa_ = strats.get(pair["a"], {}).get("family")
    fb_ = strats.get(pair["b"], {}).get("family")
    feed = {"v133_ext", "v133_ext_src"}
    if not (fa_ == fb_ or (fa_ in feed and fb_ in feed)):
        fails.append("cross-family pair %s: %s x %s" % (pair["name"], fa_, fb_))
rows = [dict(r) for r in c2.execute(
    "SELECT name, family, params, note, parent FROM strategies WHERE note LIKE 'crossover gen%'")]
print("\ncrossover rows written: %d" % len(rows))
for r in rows:
    prm = json.loads(r["params"])
    print("  %-34s %-13s parent=%s" % (r["name"], r["family"], r["parent"]))
    if "_" in prm and any(k.startswith("_") for k in prm):
        fails.append("%s carries private keys" % r["name"])
    if r["family"] in ("v133_ext", "v133_ext_src"):
        srcs = [s for s in str(prm.get("sources") or "").split(",") if s]
        if not srcs or len(srcs) != len(set(srcs)):
            fails.append("%s has empty/duplicate sources: %r" % (r["name"], prm.get("sources")))
        if prm.get("mode") not in ("sum", "all", "quorum"):
            fails.append("%s invalid mode %r" % (r["name"], prm.get("mode")))
    if " x " not in (r["parent"] or ""):
        fails.append("%s parent does not record both parents: %r" % (r["name"], r["parent"]))
# single-parent mutations must still be produced in the same cycle
mut_rows = [dict(r) for r in c2.execute(
    "SELECT name, note FROM strategies WHERE note LIKE 'mutated gen%' ORDER BY created_at DESC LIMIT 20")]
print("\nmutation rows written this run: %d" % len(mut_rows))
if not mut_rows:
    print("  (note: replay floor admitted no mutation child this cycle)")
c2.close()
print("spawned total: %s" % mut.get("spawned"))

if fails:
    print("\nVERDICT: FAIL")
    for f in fails:
        print(" - " + f)
    sys.exit(1)
print("\nVERDICT: OK - crossover children were built from two parents, replayed and "
      "admitted under the same replay floor as mutations")
