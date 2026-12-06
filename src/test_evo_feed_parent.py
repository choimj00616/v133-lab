"""Sandbox test: a V133 combo candidate becomes an evolution parent.

Runs the real evolve.py against a throwaway EVO_BASE (/tmp/evo_fp) with a copy of
the live DB, the live tick history (symlinked, read-only) and the live V133 feed
history, so the combination-mutation path is exercised without touching anything
live.  A combo candidate is aged past the 24 h protection and given 24 trades so
the "feed candidate joins as combination parent" branch fires for real.

The probe combo is **planted in the sandbox copy** (2026-11-17): the measured-panel
shrink (400 -> 100, 2026-11-16 21:00) retired ``v133q_ow_vp_uc`` in the live ledger, so
a test that required it to be live failed on a bookkeeping change, not on a code defect.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

SB = "/tmp/evo_fp"
SRC = "/opt/v133_evo/src"
LIVE = "/opt/v133_evo/db/arena.sqlite"
COMBO = sys.argv[1] if len(sys.argv) > 1 else "v133q_ow_vp_uc"
COMBO_FAMILY = "v133_ext_src"
# the seed shape the branch was originally proven on (past replica of the live row)
COMBO_PARAMS = {"cool": 120, "flip": 0, "hold": 900, "max_spread": 30.0, "min_conf": 0.37,
                "mode": "quorum", "scope": "majors", "sl": 70,
                "sources": "ob_walls,vp,ult_cloud", "tp": 90, "trail": 1, "trail_give": 35}
# feed_parent (evolve.py:1293-1313) considers every feed-aware candidate: FEED_FAMILIES plus
# pair_arb, plus the context families that v133_bridge.register() installs at import time
# (v133_hybrid / v133_swing / v133_swing_mtf).  All of them must be neutralised in the sandbox
# or the probe is not deterministic.
FEED_PARENT_FAMILIES = ("v133_ext", "v133_ext_src", "pair_arb",
                        "v133_hybrid", "v133_swing", "v133_swing_mtf")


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
created = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() - 26 * 3600))
# plant the probe in the sandbox only (live ledger untouched): candidate, aged 26 h, whatever
# the live panel did to this name — retired, re-parameterised or gone entirely
c.execute(
    "INSERT OR REPLACE INTO strategies(name, family, params, scope, generation, status, parent, "
    "created_at, note) VALUES(?,?,?,?,?,?,?,?,?)",
    (COMBO, COMBO_FAMILY, json.dumps(COMBO_PARAMS, sort_keys=True), "majors", 0, "candidate",
     None, created, "v133 combo seed (test fixture)"))
# 픽스처 격리: 조합 부모 후보 조건(24 h 이상 + 20거래 이상)을 만족하는 *다른* 피드
# 후보가 있으면 그쪽이 부모로 뽑혀 이 테스트가 흔들린다(2026-11-15 확인: 500자식
# 사이클 이후 v133q2of_ltz_ow_kl_vp 가 더 높은 기대값으로 뽑힘). 샌드박스에서만
# 그런 후보를 퇴출 상태로 내려 조합 부모 선택을 결정적으로 만든다.
c.execute("UPDATE strategies SET status='retired' WHERE name<>? AND status='candidate' "
          "AND family IN (%s) AND created_at <= ? AND name IN "
          "(SELECT strategy FROM trades GROUP BY strategy HAVING COUNT(*) >= ?)"
          % ",".join("?" * len(FEED_PARENT_FAMILIES)),
          (COMBO,) + FEED_PARENT_FAMILIES + (created, 20))
c.commit()
row = c.execute("SELECT name, family, params, status FROM strategies WHERE name=?", (COMBO,)).fetchone()
print("combo:", row["name"], row["family"], row["status"], json.loads(row["params"])["sources"],
      json.loads(row["params"])["mode"])
# the 26 h age was written with the INSERT above; keep the explicit UPDATE for the ordering
c.execute("UPDATE strategies SET created_at=? WHERE name=?", (created, COMBO))
ts = int((time.time() - 3600) * 1000)
day = time.strftime("%Y-%m-%d", time.gmtime())
# drop the probe's live trades: the retired/old copies carry a 72 h expectancy from the real
# feed (v133q_ow_vp_uc finished at -5.77 bps over 251 trades), which would drag the probe below
# whatever candidate competes with it.  Its own 26 trades below define the record instead.
c.execute("DELETE FROM trades WHERE strategy=?", (COMBO,))
# mixed +/- so the aged candidate is NOT retired (t > -2) and not promoted (exp < 0)
for i in range(26):
    net = 6.0 if i % 2 else -7.0
    c.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,notional_usd,entry_px,exit_px,"
              "gross_bps,fee_bps,slip_bps,net_bps,net_usd,hold_sec,exit_reason,generation,features,"
              "meta_prob,day) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
              (ts - 600000, ts - 60000 + i * 1000, COMBO, "BTCUSDT", 1, 100.0, 1.0, 1.0, net + 11.0,
               11.0, 2.0, net, net / 100.0, 60.0, "time", 0, "{}", None, day))
c.commit()
n = c.execute("SELECT COUNT(*) FROM trades WHERE strategy=?", (COMBO,)).fetchone()[0]
live = c.execute("SELECT COUNT(*) FROM strategies WHERE status IN ('active','candidate')").fetchone()[0]
c.close()
print("aged to 26 h with %d trades; live pool %d" % (n, live))

env = dict(os.environ, EVO_BASE=SB, PYTHONUNBUFFERED="1")
t0 = time.time()
p = subprocess.run(["/opt/v133_evo/venv/bin/python", os.path.join(SRC, "evolve.py"),
                    "--hours", "2", "--children", "12", "--workers", "4"],
                   cwd=SRC, env=env, capture_output=True, text=True, timeout=900)
out = p.stdout + p.stderr
print("=== evolve (rc=%d, %.1fs) ===" % (p.returncode, time.time() - t0))
for line in out.splitlines():
    if any(k in line for k in ("joins as combination parent", "replaying", "feed children",
                               "spawned", "done in", "feed history", "Traceback", "Error",
                               "retired", "evicted")):
        print("  " + line.strip())

payload = json.load(open(os.path.join(SB, "reports", "latest.json")))
mut = payload.get("mutation") or {}
print("\npayload: winners=%s" % mut.get("winners"))
print("feed_children=%s feed_children_traded=%s spawned=%s" %
      (mut.get("feed_children"), mut.get("feed_children_traded"), mut.get("spawned")))
print("v133_feed_replay=%s" % json.dumps(payload.get("v133_feed_replay")))
replayed = mut.get("replayed") or []
_base = COMBO.split("_g")[0]
combo_kids = [n for n in replayed
              if n.startswith(_base + "_g") or n.startswith(_base + "_burst_g")]
print("children of the combo parent replayed:", combo_kids)
print("all replayed:", replayed)
print("v133 children metrics: %s" % [(x["name"], (x["backtest"] or {}).get("expectancy_bps"),
                                     (x["backtest"] or {}).get("trades"))
                                    for x in (mut.get("candidates") or []) if "v133" in x["name"]])

ok = ((COMBO in (mut.get("winners") or [])) and (mut.get("feed_children") or 0) >= 1
      and bool(combo_kids))
print("\nVERDICT:", "OK - combo candidate was used as a parent and its children replayed"
      if ok else "FAIL - combination parent path did not fire")
c = con()
new = [r["name"] for r in c.execute("SELECT name FROM strategies WHERE generation>=1 AND "
                                    "name LIKE 'v133%' ORDER BY created_at DESC LIMIT 8")]
c.close()
print("recent v133 rows in sandbox DB:", new)
sys.exit(0 if ok else 1)
