#!/usr/bin/env python3
"""샌드박스 검증: 실제 DB 사본 + 실틱/피드 이력으로 evolve.py 1회 (신규 5대 축).

라이브 DB/스테이트는 건드리지 않는다. /tmp/evo_axes_sb 에 사본을 만들고
evolve.py 를 그 안에서 실제로 돌려(자식 생성·재생·채점 포함) 신규 패밀리가
리플레이에서 오류 없이 처리되는지 확인한다.

    /opt/v133_evo/venv/bin/python /opt/v133_evo/src/test_evo_new_axes.py
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

SB = os.environ.get("AXES_SB", "/tmp/evo_axes_sb")
SRC = os.environ.get("AXES_SRC", "/opt/v133_evo/src")
EVO = os.environ.get("AXES_EVO", "/opt/v133_evo")
HOURS = int(os.environ.get("AXES_HOURS", "12"))
CHILDREN = int(os.environ.get("AXES_CHILDREN", "24"))
WORKERS = int(os.environ.get("AXES_WORKERS", "6"))
LIVE = os.path.join(EVO, "db", "arena.sqlite")

NEW = {"v133_hybrid", "pair_arb", "whale_burst", "vpin_tox", "wall_pressure",
       "v133_swing", "swing_atr", "funding_settle"}
PASS = []
FAIL = []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print("  %s %s %s" % ("ok  " if ok else "FAIL", name, detail))


def setup():
    shutil.rmtree(SB, ignore_errors=True)
    for d in ("db", "state", "reports", "logs", "data/ticks"):
        os.makedirs(os.path.join(SB, d), exist_ok=True)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(LIVE + suf):
            shutil.copy(LIVE + suf, os.path.join(SB, "db", "arena.sqlite" + suf))
    for day in os.listdir(os.path.join(EVO, "data", "ticks")):
        os.symlink(os.path.join(EVO, "data", "ticks", day),
                   os.path.join(SB, "data/ticks", day))
    for f in ("meta_filter.txt", "meta_filter.json", "v133_signal_history.jsonl",
              "v133_signals.json"):
        p = os.path.join(EVO, "state", f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(SB, "state", f))


def con():
    c = sqlite3.connect(os.path.join(SB, "db", "arena.sqlite"))
    c.row_factory = sqlite3.Row
    return c


setup()
c = con()
live = c.execute("SELECT COUNT(*) FROM strategies WHERE status IN ('active','candidate')").fetchone()[0]
fams = {r["family"]: r["n"] for r in c.execute(
    "SELECT family, COUNT(*) n FROM strategies WHERE status IN ('active','candidate') "
    "GROUP BY family ORDER BY n DESC")}
c.close()
print("sandbox live pool: %d, families: %s" % (live, fams))

env = dict(os.environ, EVO_BASE=SB, PYTHONUNBUFFERED="1")
t0 = time.time()
p = subprocess.run([os.path.join(EVO, "venv/bin/python"), os.path.join(SRC, "evolve.py"),
                    "--hours", str(HOURS), "--children", str(CHILDREN), "--workers", str(WORKERS)],
                   cwd=SRC, env=env, capture_output=True, text=True, timeout=1800)
out = (p.stdout or "") + (p.stderr or "")
print("=== evolve (rc=%d, %.1fs) ===" % (p.returncode, time.time() - t0))
for line in out.splitlines():
    if any(k in line for k in ("replaying", "feed children", "crossover children", "spawned",
                               "done in", "Traceback", "Error", "history:", "feed history",
                               "failed")):
        print("  " + line.strip()[:220])

rp = os.path.join(SB, "reports", "latest.json")
payload = json.load(open(rp)) if os.path.exists(rp) else {}
mut = payload.get("mutation") or {}
kids = mut.get("candidates") or []
print("\nmutation keys:", sorted(mut.keys()))
print("winners:", mut.get("winners"))
print("replayed children:", len(mut.get("replayed") or []))
print("spawned:", mut.get("spawned"))
print("feed-aware children: %s / traded: %s" % (mut.get("feed_children"),
                                                mut.get("feed_children_traded")))
print("families:", json.dumps(payload.get("families") or {}, ensure_ascii=False)[:400])

check("evolve rc=0", p.returncode == 0)
check("payload ok", payload.get("ok") is True)
errs = [(k.get("name"), k.get("error")) for k in kids if k.get("error")]
check("자식 재생 오류 없음", not errs, str(errs[:3]))
replayed_fams = {k.get("family") for k in kids}
axis_parents = mut.get("axis_parents") or []
check("신규 패밀리 자식이 재생됨", bool(replayed_fams & NEW) or bool(axis_parents),
      "children=%s axis_parents=%s" % (sorted(replayed_fams),
                                       [(a["family"], a["name"]) for a in axis_parents]))
check("패밀리 집계 생성", bool(payload.get("families")), "%d families" % len(payload.get("families") or {}))
md = ""
try:
    md = open(os.path.join(SB, "reports", "latest.md")).read()
except OSError:
    pass
check("리포트에 패밀리 표 포함", "패밀리별 성적" in md)
# a child of a gated mode must be a valid genome if present
bad = []
for k in kids:
    prm = k.get("params") or {}
    if k.get("family") == "v133_hybrid" and prm.get("entry") not in (
            "revert_z", "liq_fade", "imb_momo", "cvd_absorb", "squeeze_break",
            "tight_spread", "range_break", "momo_1m"):
        bad.append((k.get("name"), prm.get("entry")))
    if k.get("family") == "pair_arb" and not prm.get("pairs"):
        bad.append((k.get("name"), "no pairs"))
check("자식 게놈 유효", not bad, str(bad[:3]))

print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("SANDBOX OK")
