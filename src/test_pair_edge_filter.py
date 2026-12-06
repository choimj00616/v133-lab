#!/usr/bin/env python3
"""단위테스트 — 페어 트레이딩 기대 수렴폭(edge) 진입 필터.

    EVO_BASE=/tmp/evo_edge_test python3 scripts/test_pair_edge_filter.py

검증:
 1) 기대 수렴폭 < 36 bps -> 진입 차단 (좁은 스프레드에서 z 가 커도)
 2) 기대 수렴폭 >= 36 bps -> 진입 허용
 3) 필터는 변이/교배 자식에도 유지되고, 어떤 게놈도 36 bps 밑으로 내릴 수 없다
 4) simulate_pairs(리플레이) 와 아레나 실체결이 같은 필터를 쓴다
 5) 차단 카운터/기록이 남고, 수렴폭이 좁으면 손실 거래가 사라진다
"""
import math
import os
import random
import sys
import tempfile

BASE = os.environ.get("EVO_BASE") or tempfile.mkdtemp(prefix="evo_edge_")
os.environ["EVO_BASE"] = BASE
os.makedirs(os.path.join(BASE, "state"), exist_ok=True)
os.environ["V133_SIGNAL_FEED"] = os.path.join(BASE, "state", "v133_signals.json")
os.environ["V133_SIGNAL_HISTORY"] = os.path.join(BASE, "state", "v133_signal_history.jsonl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evo_src"))

FAILS = []
N = [0]


def check(name, cond, detail=""):
    N[0] += 1
    if cond:
        print("  ok   %s %s" % (name, detail))
    else:
        print("  FAIL %s %s" % (name, detail))
        FAILS.append(name)


def section(title):
    print("\n== %s" % title)


import config  # noqa: E402
import strategies  # noqa: E402

T0 = 1794700000000
PA = 100.0
PB = 200.0


def make_hist(n=2400, spread_bps=8.0, seed=7, step_ms=2000):
    """Two co-moving legs whose 1:1 log-spread is an AR(1) with the requested
    stationary std in bps, so the z-score and the spread std are both known."""
    rng = random.Random(seed)
    phi = 0.9
    d = spread_bps * 1e-4 * (1.0 - phi ** 2) ** 0.5   # innovation for that std
    rows_a, rows_b = [], []
    s = 0.0
    log_common = 0.0
    for i in range(n):
        ts = T0 + i * step_ms
        # shared market move.  2026-11-21 (C2): a pair now needs a *positive*
        # correlation; with the old 0.2 bps/step common move the spread dominated
        # and the two legs' log levels were anti-correlated (corr ~ -1), which the
        # old |corr| test accepted.  6 bps/step makes them genuinely co-move.
        log_common += rng.gauss(0, 6e-4)
        s = phi * s + rng.gauss(0, d)                 # mean-reverting spread
        pa = math.exp(log_common + s / 2.0)
        pb = math.exp(log_common - s / 2.0)
        rows_a.append({"ts": float(ts), "symbol": "AAAUSDT", "mid": pa, "bid1": pa, "ask1": pa})
        rows_b.append({"ts": float(ts), "symbol": "BBBUSDT", "mid": pb, "bid1": pb, "ask1": pb})
    return {"AAAUSDT": rows_a, "BBBUSDT": rows_b}


def pair_params(**kw):
    p = {"pairs": "AAAUSDT-BBBUSDT", "z_entry": 1.5, "z_exit": 0.2, "window_sec": 1800,
         "hold": 1800, "tp": 400, "sl": 400, "cool": 60, "min_corr": 0.0,
         "max_open_pairs": 1, "cost_bps": config.PAIR_COST_BPS, "scope": "all"}
    p.update(kw)
    return p


section("상수 · 기본값")
check("cost = 24 bps", config.PAIR_COST_BPS == 24.0, str(config.PAIR_COST_BPS))
check("min edge = cost x 1.5 = 36 bps",
      abs(config.MIN_EDGE_BPS - 36.0) < 1e-9 and config.MIN_EDGE_COST_MULT == 1.5,
      str(config.MIN_EDGE_BPS))
r0 = strategies.PairRunner(pair_params(), [("AAAUSDT", "BBBUSDT")])
check("runner default min_edge_bps", abs(r0.min_edge_bps - 36.0) < 1e-9, "%.1f" % r0.min_edge_bps)
r_lo = strategies.PairRunner(pair_params(min_edge_bps=5.0), [("AAAUSDT", "BBBUSDT")])
check("게놈이 36 미만을 요청해도 36 으로 고정", abs(r_lo.min_edge_bps - 36.0) < 1e-9,
      "%.1f" % r_lo.min_edge_bps)
r_hi = strategies.PairRunner(pair_params(min_edge_bps=80.0), [("AAAUSDT", "BBBUSDT")])
check("더 엄격한 요청(80)은 그대로", abs(r_hi.min_edge_bps - 80.0) < 1e-9, "%.1f" % r_hi.min_edge_bps)

section("좁은 스프레드(<36bps 기대 수렴) -> 진입 차단")
narrow = make_hist(spread_bps=6.0)
rn = strategies.PairRunner(pair_params(), [("AAAUSDT", "BBBUSDT")])
pt_narrow = strategies.simulate_pairs(narrow, pair_params())
rn_stats = []
for a, b in zip(narrow["AAAUSDT"], narrow["BBBUSDT"]):
    rn.windows[("AAAUSDT", "BBBUSDT")].push(a["ts"], a["mid"], b["mid"])
sp = rn.windows[("AAAUSDT", "BBBUSDT")].spread_bps()
check("spread std 를 bps 로 계산", sp is not None and 0 < sp[0] < 36.0,
      "std=%.1f bps dev=%.1f bps" % (sp[0], sp[1]) if sp else "None")
check("좁은 스프레드: 필터로 체결 0건", len(pt_narrow) == 0, "%d trades" % len(pt_narrow))

# 같은 데이터에 z_entry 를 낮춰도 (z 가 커져도) 차단되어야 한다
pt_narrow_lo = strategies.simulate_pairs(narrow, pair_params(z_entry=0.9, min_corr=0.0))
check("z_entry 낮춰도 좁은 스프레드는 차단", len(pt_narrow_lo) == 0, "%d trades" % len(pt_narrow_lo))

section("넓은 스프레드(>=36bps 기대 수렴) -> 진입 허용")
wide = make_hist(spread_bps=60.0, seed=11)
pt_wide = strategies.simulate_pairs(wide, pair_params())
check("넓은 스프레드: 체결 발생", len(pt_wide) > 0, "%d trades" % len(pt_wide))
if pt_wide:
    edges = [t.get("edge_bps") for t in pt_wide if t.get("edge_bps") is not None]
    check("모든 체결이 36 bps 이상에서 진입", edges and min(edges) >= 36.0,
          "min=%.1f max=%.1f n=%d" % (min(edges), max(edges), len(edges)))
    check("체결 기록에 edge_bps 남음", len(edges) == len(pt_wide), "%d/%d" % (len(edges), len(pt_wide)))
    # 필터 없는 옛 동작(같은 데이터에서 min_edge 를 0 으로 두면 더 많이 진입)과 비교
    old = strategies.PairRunner(pair_params(), [("AAAUSDT", "BBBUSDT")])
    old.min_edge_bps = 0.0                # 옛 동작 재현(테스트 전용)
    befores = 0
    for a, b in zip(wide["AAAUSDT"], wide["BBBUSDT"]):
        befores += len(old.on_tick(a["ts"], {"AAAUSDT": a["mid"], "BBBUSDT": b["mid"]}))
    check("필터가 진입 수를 줄인다", len(pt_wide) <= befores + 1,
          "filtered=%d unfiltered_closed=%d" % (len(pt_wide), befores))

section("차단 카운터 · 기록")
rr = strategies.PairRunner(pair_params(), [("AAAUSDT", "BBBUSDT")])
blocked_closed = 0
for a, b in zip(narrow["AAAUSDT"], narrow["BBBUSDT"]):
    blocked_closed += len(rr.on_tick(a["ts"], {"AAAUSDT": a["mid"], "BBBUSDT": b["mid"]}))
check("차단 에피소드 카운트", rr.blocked > 0, "blocked=%d closed=%d" % (rr.blocked, blocked_closed))
check("차단 시 체결 없음", blocked_closed == 0, "%d" % blocked_closed)
check("차단 기록에 edge 값", bool(rr.blocked_edges) and rr.blocked_edges[0][1] < 36.0,
      str(rr.blocked_edges[:3]))
check("차단 시 열린 포지션 없음", rr.open_positions() == 0, str(rr.open_positions()))
check("last_edge_bps 기록", bool(rr.last_edge_bps), str(rr.last_edge_bps))

section("변이 · 교배 자식에도 필터 유지")
rng = random.Random(5)
seeds = [g for g in strategies.new_family_genomes() if g["family"] == "pair_arb"]
check("페어 시드에 min_edge_bps 포함",
      all(abs(float(g["params"].get("min_edge_bps", 0)) - config.MIN_EDGE_BPS) < 1e-9 for g in seeds),
      "%d seeds" % len(seeds))
bad = []
for g in seeds:
    for _ in range(20):
        m = strategies.mutate(g["params"], rng, family="pair_arb")
        r = strategies.PairRunner(m, [("BTCUSDT", "ETHUSDT")])
        if r.min_edge_bps < config.MIN_EDGE_BPS - 1e-9:
            bad.append(("mutate", r.min_edge_bps))
    for g2 in seeds:
        c = strategies.crossover(g["params"], g2["params"], rng, family="pair_arb")
        if c is None:
            continue
        r = strategies.PairRunner(c, [("BTCUSDT", "ETHUSDT")])
        if r.min_edge_bps < config.MIN_EDGE_BPS - 1e-9:
            bad.append(("cross", r.min_edge_bps))
check("변이/교배 240+ 자식 모두 36 bps 이상", not bad, str(bad[:3]))

section("아레나 실체결 경로 (PairRunner 공유)")
try:
    import arena  # noqa: E402
    import ledger  # noqa: E402
    ledger.init()
    a = arena.Arena()
    a.reload()
    r = strategies.PairRunner(pair_params(), [("AAAUSDT", "BBBUSDT")])
    a.pair_strats = [{"name": "edge_t", "family": "pair_arb", "params": pair_params(),
                      "scope": "all", "runner": r, "generation": 0,
                      "tp": 400, "sl": 400, "hold_ms": 1800000.0, "trail": 0,
                      "trail_give": 20.0, "flip": 0, "cool_ms": 60000.0,
                      "budget": 250}]
    a.pair_runners = {"edge_t": ("sig", r)}
    recs = 0
    for x, y in zip(narrow["AAAUSDT"], narrow["BBBUSDT"]):
        a.last_px["AAAUSDT"] = x["mid"]
        a.last_px["BBBUSDT"] = y["mid"]
        a._pair_step(x["ts"])
        recs += len(a.pending)
        a.pending = []
    check("아레나도 좁은 스프레드 진입 차단", recs == 0 and r.blocked > 0,
          "booked=%d blocked=%d" % (recs, r.blocked))
except Exception as exc:  # noqa: BLE001
    check("아레나 페어 경로 실행", False, repr(exc)[:200])

print("\n%d checks, %d failed" % (N[0], len(FAILS)))
if FAILS:
    print("FAILED:", FAILS)
    sys.exit(1)
print("ALL PASS")
