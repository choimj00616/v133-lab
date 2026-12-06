#!/usr/bin/env python3
"""페어 진입 필터 효과 실측: 최근 12시간 실틱 이력으로 필터 ON/OFF 리플레이 비교.

    /opt/v133_evo/venv/bin/python /opt/v133_evo/src/compare_pair_filter.py [hours]

라이브 DB는 읽기만 한다(체결 기록 없음). 풀의 pair_arb 게놈을 그대로 재생해
- 필터 없음(옛 동작: min_edge_bps=0)
- 필터 있음(min_edge_bps=36 = 24 bps x 1.5)
의 거래 수 / 기대 수렴폭 / 순손익을 비교한다.
"""
import json
import os
import statistics
import sys

HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import evolve  # noqa: E402
import ledger  # noqa: E402
import strategies  # noqa: E402

strategies.load_plugins()
rows = ledger.load_strategies(("active", "candidate"))
pairs = [s for s in rows if s["family"] == "pair_arb"]
print("pair_arb genomes: %d, history %.0f h" % (len(pairs), HOURS))
hist = evolve.load_history(int(HOURS))
print("history: %d symbols, %d rows" % (len(hist), sum(len(v) for v in hist.values())))


def replay(p, min_edge):
    q = dict(p)
    q["min_edge_bps"] = min_edge
    old_mult = config.MIN_EDGE_COST_MULT
    if min_edge == 0:
        config.MIN_EDGE_COST_MULT = 0.0     # 옛 동작 재현(테스트 전용)
    try:
        # 2026-11-21 (WP-C): same replay parity as evolve (mark_open when supported)
        return strategies.simulate_pairs(hist, q, **evolve._sim_kwargs(strategies.simulate_pairs))
    finally:
        config.MIN_EDGE_COST_MULT = old_mult


def summary(trades):
    if not trades:
        return {"n": 0, "gross": 0.0, "net": 0.0, "win": 0.0, "z": 0.0, "edge": 0.0}
    nets = [t["net_bps"] for t in trades]
    edges = [t["edge_bps"] for t in trades if t.get("edge_bps") is not None]
    return {"n": len(trades),
            "gross": round(statistics.mean(t["gross_bps"] for t in trades), 2),
            "net": round(statistics.mean(nets), 2),
            "sum_net": round(sum(nets), 1),
            "win": round(100.0 * sum(1 for x in nets if x > 0) / len(nets), 1),
            "z": round(statistics.mean(abs(t.get("z_entry") or 0) for t in trades), 2),
            "edge": round(statistics.mean(edges), 1) if edges else 0.0}


tot_old = {"n": 0, "sum_net": 0.0, "edges": []}
tot_new = {"n": 0, "sum_net": 0.0, "edges": []}
print("\n%-14s %6s %6s %8s %8s %8s %8s | %6s %6s" % (
    "genome", "n_off", "n_on", "net_off", "net_on", "edge_off", "edge_on", "z_off", "z_on"))
for s in pairs:
    off = replay(s["params"], 0)
    on = replay(s["params"], config.MIN_EDGE_BPS)
    a, b = summary(off), summary(on)
    tot_old["n"] += a["n"]
    tot_old["sum_net"] += sum(t["net_bps"] for t in off)
    tot_old["edges"] += [t.get("edge_bps") for t in off if t.get("edge_bps") is not None]
    tot_new["n"] += b["n"]
    tot_new["sum_net"] += sum(t["net_bps"] for t in on)
    tot_new["edges"] += [t.get("edge_bps") for t in on if t.get("edge_bps") is not None]
    print("%-14s %6d %6d %8.1f %8.1f %8.1f %8.1f | %6.2f %6.2f" % (
        s["name"][:14], a["n"], b["n"], a["net"], b["net"], a["edge"], b["edge"], a["z"], b["z"]))

print("\nTOTAL  filter OFF: %d trades, sum net %.0f bps, mean edge %.1f bps"
      % (tot_old["n"], tot_old["sum_net"],
         statistics.mean(tot_old["edges"]) if tot_old["edges"] else 0.0))
print("TOTAL  filter ON : %d trades, sum net %.0f bps, mean edge %.1f bps"
      % (tot_new["n"], tot_new["sum_net"],
         statistics.mean(tot_new["edges"]) if tot_new["edges"] else 0.0))
if tot_old["edges"]:
    below = sum(1 for e in tot_old["edges"] if e < config.MIN_EDGE_BPS)
    print("옛 진입 중 기대 수렴폭 < %.0f bps: %d/%d (%.0f%%)"
          % (config.MIN_EDGE_BPS, below, len(tot_old["edges"]),
             100.0 * below / len(tot_old["edges"])))
print(json.dumps({"old": {"n": tot_old["n"], "sum_net": round(tot_old["sum_net"], 1)},
                  "new": {"n": tot_new["n"], "sum_net": round(tot_new["sum_net"], 1)}}))
