#!/usr/bin/env python3
"""샌드박스 검증: 풀 상한(6,000) 만원 상태에서 evolve.py 1회 실주기.

확인 항목
 1) 자식 예산 배분: elite 67.5 % / 탐색 32.5 % (성적 비례)
 2) elite 주변 국소 격자 버스트(op=burst) 자식이 실제로 생성·재생됨
 3) 풀이 가득 차 있어도 보호 규칙을 지키며 자리를 만들어 자식을 채택함
 4) 채택 상한(300) / 풀 상한 준수, 리포트에 배분 섹션 포함
 5) 사이클 소요 시간이 evolve.timer 주기(2 h)와 TimeoutStartSec(90 min) 안에 들어옴

라이브 DB/스테이트는 건드리지 않는다 (/tmp 사본, 실틱 심링크, 실피드 사본).

    /opt/v133_evo/venv/bin/python /opt/v133_evo/src/test_evo_allocation.py [children] [hours]
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

SB = os.environ.get("ALLOC_SB", "/tmp/evo_alloc_sb")
SRC = os.environ.get("ALLOC_SRC", "/opt/v133_evo/src")
EVO = os.environ.get("ALLOC_EVO", "/opt/v133_evo")
CHILDREN = int(sys.argv[1]) if len(sys.argv) > 1 else 40
HOURS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
WORKERS = int(os.environ.get("ALLOC_WORKERS", "8"))
LIVE = os.path.join(EVO, "db", "arena.sqlite")
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print("  %s %s %s" % ("ok  " if ok else "FAIL", name, detail))


sys.path.insert(0, SRC)
import config  # noqa: E402
CAP = config.MAX_LIVE_STRATEGIES

shutil.rmtree(SB, ignore_errors=True)
for d in ("db", "state", "reports", "logs", "data/ticks"):
    os.makedirs(os.path.join(SB, d), exist_ok=True)
for suf in ("", "-wal", "-shm"):
    if os.path.exists(LIVE + suf):
        shutil.copy(LIVE + suf, os.path.join(SB, "db", "arena.sqlite" + suf))
for day in os.listdir(os.path.join(EVO, "data", "ticks")):
    os.symlink(os.path.join(EVO, "data", "ticks", day), os.path.join(SB, "data/ticks", day))
for f in ("meta_filter.txt", "meta_filter.json", "v133_signal_history.jsonl", "v133_signals.json"):
    p = os.path.join(EVO, "state", f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(SB, "state", f))


def con():
    c = sqlite3.connect(os.path.join(SB, "db", "arena.sqlite"))
    c.row_factory = sqlite3.Row
    return c


c = con()
row = c.execute("SELECT family, params, scope FROM strategies LIMIT 1").fetchone()
live0 = c.execute("SELECT COUNT(*) FROM strategies WHERE status IN ('active','candidate')").fetchone()[0]
add = max(0, CAP - live0)
old_created = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() - 26 * 3600))
day = time.strftime("%Y-%m-%d", time.gmtime())
for i in range(add):
    nm = "fill_%04d" % i
    c.execute("INSERT OR REPLACE INTO strategies(name,family,params,scope,generation,status,parent,"
              "created_at,note) VALUES(?,?,?,?,?,?,?,?,?)",
              (nm, row["family"], row["params"], row["scope"], 9, "candidate", "sandbox",
               old_created, "sandbox filler"))
    if i % 4 == 0:                       # a quarter of them carry 25 losing trades
        for _t in range(25):
            c.execute("INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,notional_usd,"
                      "entry_px,exit_px,gross_bps,fee_bps,slip_bps,net_bps,net_usd,hold_sec,"
                      "exit_reason,generation,features,meta_prob,day) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (int((time.time() - 3600) * 1000), int((time.time() - 60) * 1000), nm,
                       "BTCUSDT", 1, 100.0, 1.0, 1.0, -2.0, 11.0, 2.0, -13.0, -0.13, 60.0,
                       "time", 9, "{}", None, day))
c.commit()
live = c.execute("SELECT COUNT(*) FROM strategies WHERE status IN ('active','candidate')").fetchone()[0]
c.close()
print("sandbox pool filled to %d / cap %d (children=%d, hours=%d)" % (live, CAP, CHILDREN, HOURS))

env = dict(os.environ, EVO_BASE=SB, PYTHONUNBUFFERED="1")
t0 = time.time()
p = subprocess.run([os.path.join(EVO, "venv/bin/python"), os.path.join(SRC, "evolve.py"),
                    "--hours", str(HOURS), "--children", str(CHILDREN), "--workers", str(WORKERS)],
                   cwd=SRC, env=env, capture_output=True, text=True, timeout=3600)
dur = time.time() - t0
out = (p.stdout or "") + (p.stderr or "")
print("=== evolve (rc=%d, %.1fs) ===" % (p.returncode, dur))
for line in out.splitlines():
    if any(k in line for k in ("child budget", "replaying", "evict", "pool full", "spawned",
                               "crossover children", "feed children", "done in", "Traceback",
                               "Error", "free slot", "history:")):
        print("  " + line.strip()[:200])

rp = os.path.join(SB, "reports", "latest.json")
payload = json.load(open(rp)) if os.path.exists(rp) else {}
mut = payload.get("mutation") or {}
al = payload.get("allocation") or {}
print("\nallocation:", json.dumps({k: al.get(k) for k in
                                   ("budget", "elite_budget", "explore_budget", "cx_budget",
                                    "burst", "mutate")}, ensure_ascii=False))
print("elite:", [(e["name"], e["family"], e.get("exp_bps"), e["children"]) for e in al.get("elite") or []])
print("explore n=%d" % len(al.get("explore") or []))
print("replayed=%d spawned=%d evicted=%d pool_after=%s replay_s=%s" % (
    len(mut.get("replayed") or []), len(mut.get("spawned") or []), len(payload.get("evicted") or []),
    payload.get("pool_after"), payload.get("replay_seconds")))

# 자식 op 분포: 부모/자식 이름이 아니라 job 목록이 payload 에 없다 -> children[:12] 로 확인
kids = mut.get("candidates") or []
ops = {}
for k in kids:
    ops[k.get("op")] = ops.get(k.get("op"), 0) + 1
print("candidate ops (상위 12):", ops)

check("evolve rc=0", p.returncode == 0, out.strip().splitlines()[-1][:160] if out.strip() else "")
check("payload ok", payload.get("ok") is True)
budget = al.get("budget") or 0
check("자식 예산 기록", budget > 0, "budget=%s" % budget)
check("elite 몫 65~70%", budget and 0.64 <= float(al.get("elite_budget") or 0) / budget <= 0.71,
      "elite=%s / %s" % (al.get("elite_budget"), budget))
check("탐색 몫 30~35%", budget and 0.29 <= float(al.get("explore_budget") or 0) / budget <= 0.36,
      "explore=%s / %s" % (al.get("explore_budget"), budget))
check("elite 부모 선정", bool(al.get("elite")), str([e["name"] for e in al.get("elite") or []]))
burst = int(al.get("burst") or 0)
check("국소 격자 버스트 자식 생성", burst > 0, "burst=%s mutate=%s" % (burst, al.get("mutate")))
check("탐색 몫이 여럿 패밀리에 분배", len(al.get("explore") or []) >= 3,
      "%d parents" % len(al.get("explore") or []))
check("풀 상한 준수", (payload.get("pool_after") or {}).get("live", 0) <= CAP,
      str(payload.get("pool_after")))
check("가득 찬 풀에서 자리 만들어 채택", len(payload.get("evicted") or []) > 0
      or len(mut.get("spawned") or []) > 0,
      "evicted=%d spawned=%d" % (len(payload.get("evicted") or []), len(mut.get("spawned") or [])))
check("채택 상한 준수", len(mut.get("spawned") or []) <= config.CHILD_ADMIT_MAX_PER_CYCLE,
      "%d <= %d" % (len(mut.get("spawned") or []), config.CHILD_ADMIT_MAX_PER_CYCLE))
check("사이클 소요 < timer 주기(7200 s)", dur < 7200, "%.1f s" % dur)
md = ""
try:
    md = open(os.path.join(SB, "reports", "latest.md")).read()
except OSError:
    pass
check("리포트에 배분 섹션", "자식 예산 배분" in md and "국소 격자 버스트" in md)
errs = [(k.get("name"), k.get("error")) for k in kids if k.get("error")]
check("자식 재생 오류 없음", not errs, str(errs[:3]))

print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL PASS")
