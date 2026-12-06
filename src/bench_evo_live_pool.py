#!/usr/bin/env python3
"""아레나 틱 벤치마크 — 라이브 풀 / 임의 전략 수 (DB 사본, 페어 포함).

풀 상한 결정용. 2초 틱 예산 대비 처리 시간과 RAM/CPU를 잰다.
라이브 DB는 건드리지 않고 /tmp 사본을 쓴다.

    /opt/v133_evo/venv/bin/python /opt/v133_evo/src/bench_evo_live_pool.py 5000 10000 15000 20000
    SCALAR=1 ... 2000 4000        # 같은 하네스로 예전 스칼라 경로를 재려면

축 3 (2026-11-15): VecArena 는 ``attach_vector_path()`` 로 벡터 신호 경로를
붙인다. SCALAR=1 이면 비우므로 벡터화 전후를 같은 조건에서 비교할 수 있다.
"""
import json
import os
import resource
import shutil
import statistics
import sys
import time

sys.path.insert(0, os.environ.get("AXES_SRC", "/opt/v133_evo/src"))
os.makedirs("/tmp/bench_live_pool", exist_ok=True)
TMP = "/tmp/bench_live_pool/bench_live_pool.sqlite"
for suf in ("", "-wal", "-shm"):
    if os.path.exists(TMP + suf):
        os.remove(TMP + suf)
shutil.copy("/opt/v133_evo/db/arena.sqlite", TMP)

import arena  # noqa: E402
import config  # noqa: E402
import ledger  # noqa: E402
import strategies  # noqa: E402

config.DB_PATH = TMP
strategies.load_plugins()
base = ledger.load_strategies(("active", "candidate"))
batch = json.load(open(os.path.join(config.STATE, "live_snapshot.json")))
rows = batch["rows"]
NS = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [5000, 10000, 15000, 20000]
SCALAR = os.environ.get("SCALAR", "0") == "1"
print("pool=%d, symbols=%d, path=%s" % (len(base), len(rows), "SCALAR" if SCALAR else "VEC"))


def build(a, n):
    strats, buckets, pairs = [], {"all": [], "majors": [], "alts": []}, []
    for i in range(n):
        rt = dict(a._compile(base[i % len(base)]))
        rt["name"] = "%s#%d" % (rt["name"], i)
        if rt["family"] in strategies.PAIR_FAMILIES:
            rt["runner"] = strategies.PairRunner(rt["params"],
                                                 strategies.resolve_pairs(rt["params"]))
            pairs.append(rt)
        else:
            buckets[rt["scope"] if rt["scope"] in buckets else "all"].append(rt)
        strats.append(rt)
    a.strats, a.by_scope, a.pair_strats = strats, buckets, pairs
    a.by_name = {s["name"]: s for s in strats}
    a.active_names = {s["name"] for s in strats}
    a.open_count = {nm: 0 for nm in a.active_names}
    a.pair_runners = {s["name"]: ("bench", s["runner"]) for s in pairs}
    a.scalar_by_scope = {"all": [], "majors": [], "alts": []}
    if not SCALAR:
        a.attach_vector_path()


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    return 0.0


def run(n, iters):
    a = arena.Arena()
    build(a, n)
    times = []
    cpu0 = resource.getrusage(resource.RUSAGE_SELF)
    t_start = time.time()
    for _ in range(iters):
        for r in rows:
            r["ts"] = r["ts"] + 2000
        t0 = time.perf_counter()
        a.on_rows(rows)
        times.append((time.perf_counter() - t0) * 1000.0)
    wall = time.time() - t_start
    cpu1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (cpu1.ru_utime + cpu1.ru_stime) - (cpu0.ru_utime + cpu0.ru_stime)
    s = sorted(times)
    out = {"strategies": n, "pairs": len(a.pair_strats), "ticks": iters,
           "avg_ms": round(statistics.mean(times), 2),
           "p50_ms": round(s[len(s) // 2], 2),
           "p95_ms": round(s[int(len(s) * .95)], 2), "max_ms": round(s[-1], 2),
           "pct_of_2s_budget": round(statistics.mean(times) / 20.0, 2),
           "open_positions": sum(len(v) for v in a.pos.values())
                              + sum(r.open_positions() for _s, r in a.pair_runners.values()),
           "trades_total": a.trades_closed,
           "rss_mb": rss_mb(), "cpu_pct_of_one_core": round(100.0 * cpu / max(wall, 1e-9), 1)}
    print(json.dumps(out))
    return out


print("\n== full hot loop")
ITERS = int(os.environ.get("BENCH_ITERS", "120"))
outs = []
for n in NS:
    outs.append(run(n, ITERS))
print("\nVERDICT for the 2 s tick budget (limit: p95 < 1200 ms):")
for o in outs:
    print("  %6d strategies: avg %7.1f ms  p95 %7.1f ms  max %7.1f ms  rss %6.0f MB  %s"
          % (o["strategies"], o["avg_ms"], o["p95_ms"], o["max_ms"], o["rss_mb"],
             "OK" if o["p95_ms"] < 1200 else "TOO SLOW"))
for suf in ("", "-wal", "-shm"):
    if os.path.exists(TMP + suf):
        os.remove(TMP + suf)
