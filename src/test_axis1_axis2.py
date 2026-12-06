#!/usr/bin/env python3
"""축 1·2 검증 (2026-11-15).

축 1 (오프라인 알파 발굴)
  * forward_returns 가 미래를 훔쳐보지 않는다 (미래 가격을 바꿔도 과거 라벨 불변)
  * beta_adjust 가 알려진 베타를 제거한다 (합성 데이터)
  * _sampled_stats 가 보유기간 간격으로 진입을 샘플링한다 (중복 진입 없음)
  * simulate_rule 의 tp/sl/time·수수료 의미가 아레나와 같다
  * _rule_params -> sig_disc_rule 왕복: 저장된 규칙이 행마다 같은 방향을 낸다

축 2 (레짐·방향 분리 채점 + 손익비 정책)
  * regime_of 분류 (추세/횡보 x 고/저변동)
  * regime_table + bucket_parents: 한 방향/레짐만 이기는 게놈이 다른 셀을 독점하지 않는다
  * apply_exit_policy: sl <= 0.75 tp, 타이밍 한도 안, 신호 파라미터 불변
  * _fitness_table 손절 비중 벌점

실행 (서버 venv):
    /opt/v133_evo/venv/bin/python /opt/v133_evo/src/test_axis1_axis2.py
"""
import json
import math
import os
import random
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("EVO_BASE", "/opt/v133_evo")

import config  # noqa: E402

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg)


# --------------------------------------------------------------------- 축 1
def test_forward_returns():
    import discover
    mid = np.array([[100.0, 200.0], [101.0, 199.0], [103.0, 198.0], [99.0, 205.0]],
                   dtype=np.float32)
    fwd = discover.forward_returns(mid, 2)
    # row 0 -> row 2: (103/100-1)*1e4 and (198/200-1)*1e4
    check(abs(float(fwd[0, 0]) - 300.0) < 1e-3, "forward_returns row0 sym0")
    check(abs(float(fwd[0, 1]) + 100.0) < 1e-3, "forward_returns row0 sym1")
    check(np.isnan(fwd[3, 0]), "forward_returns leaves the tail NaN")
    # no look-ahead: changing the future must not touch an earlier label
    mid2 = mid.copy()
    mid2[3, 0] = 500.0
    fwd2 = discover.forward_returns(mid2, 2)
    check(fwd2[0, 1] == fwd[0, 1], "forward_returns must not look ahead")
    check(fwd2[1, 1] == fwd[1, 1], "forward_returns must not look ahead (row 1)")


def test_beta_adjust():
    import discover
    rnd = np.random.default_rng(0)
    T = 400
    btc = rnd.normal(0, 50, T)
    beta_true = 1.5
    sym = beta_true * btc + rnd.normal(0, 1e-9, T)        # pure beta, no alpha
    fwd = np.stack([btc, sym], axis=1)
    rows = np.ones(T, dtype=bool)
    alpha, betas = discover.beta_adjust(fwd, btc, rows)
    check(abs(betas[1] - beta_true) < 1e-3, "beta estimate %.4f != %.1f" % (betas[1], beta_true))
    # the cross-sectional median removal leaves btc itself as the residual 0 line
    check(abs(float(np.nanmean(alpha[:, 1]))) < 1e-6,
          "beta-adjusted alpha of a pure-beta symbol must be ~0")
    # with an injected edge, the edge survives
    fwd2 = fwd.copy()
    fwd2[:, 1] += 7.0
    alpha2, _ = discover.beta_adjust(fwd2, btc, rows)
    check(abs(float(np.nanmean(alpha2[:, 1])) - 3.5) < 1e-3,
          "a +7 bps edge on one of two symbols must survive as +3.5 after demeaning")


def test_sampled_stats():
    import discover
    T, N = 20, 2
    score = np.zeros((T, N), dtype=np.float32)
    score[:, :] = 5.0                       # always on
    label = np.full((T, N), 10.0, dtype=np.float32)
    rows = np.ones(T, dtype=bool)
    m, t, n, syms = discover._sampled_stats(score, label, 1.0, rows, +1, 5)
    check(n == 8, "sampled entries %d != 8 (20 rows, step 5, 2 symbols)" % n)
    check(syms == 2, "sampled symbols %d != 2" % syms)
    check(abs(m - 10.0) < 1e-6, "sampled mean %.3f != 10" % m)


def test_simulate_rule():
    import discover
    T = 40
    mid = np.full(T, 100.0)
    bid = mid - 0.01
    ask = mid + 0.01
    px = 100.01                                   # long entry at ask
    # path: +50 bps at bar 3 (tp hit), then falls
    mid[3:] = 101.0
    bid = mid - 0.01
    ask = mid + 0.01
    idx = np.array([0])
    out = discover.simulate_rule(idx, np.array([1]), np.full(T, px), bid, ask,
                                 tp=40.0, sl=40.0, hold_bars=10, spread=np.zeros(T))
    check(len(out) == 1, "simulate_rule should book one trade")
    net, reason = out[0]
    check(reason == "tp", "simulate_rule exit reason %s != tp" % reason)
    gross = (101.0 - 0.01) / px * 1e4 - 1e4
    check(abs(net - (gross - config.FEE_BPS_ROUND_TRIP)) < 0.5,
          "simulate_rule net %.2f != %.2f" % (net, gross - config.FEE_BPS_ROUND_TRIP))
    # down path -> sl
    mid2 = np.full(T, 100.0)
    mid2[2:] = 99.0
    bid2 = mid2 - 0.01
    ask2 = mid2 + 0.01
    out2 = discover.simulate_rule(np.array([0]), np.array([1]), np.full(T, 100.01),
                                  bid2, ask2, 40.0, 30.0, 10, np.zeros(T))
    check(out2 and out2[0][1] == "sl", "down path should stop out")
    # short side: price up -> loss, price down -> tp
    out3 = discover.simulate_rule(np.array([0]), np.array([-1]), np.full(T, 99.99),
                                  bid2, ask2, 40.0, 30.0, 10, np.zeros(T))
    check(out3 and out3[0][1] == "tp", "short into falling price should take profit")
    # a time exit is booked when neither level is touched
    flat = np.full(T, 100.0)
    out4 = discover.simulate_rule(np.array([0]), np.array([1]), np.full(T, 100.01),
                                  flat - 0.01, flat + 0.01, 400.0, 400.0, 5, np.zeros(T))
    check(out4 and out4[0][1] == "time", "flat path should exit on time")


def test_rule_roundtrip():
    import disc_bridge
    import discover
    syms = ["BTCUSDT", "ETHUSDT"]
    feats = ["ret_15s", "imb_l5"]
    norms = {"ret_15s": (np.array([0.0, 0.0]), np.array([1.0, 1.0])),
             "imb_l5": (np.array([0.0, 0.0]), np.array([0.5, 0.5]))}
    data = {"symbols": syms, "norms": norms}
    r = {"kind": "combo2", "feats": [("ret_15s", 1.0), ("imb_l5", -1.0)],
         "thr": 1.0, "horizon_sec": 3600, "oos_bps": 12.0, "oos_t": 2.1,
         "oos_n": 40, "hold": 3600, "tp": 50.0, "sl": 30.0, "exact": {}}
    name, params = discover._rule_params(r, data, feats, 1)
    check(name and params, "rule params must be built")
    check(len(params.get("norm", {})) == 2, "per-symbol normalisation missing")
    row = {"symbol": "BTCUSDT", "spread_bps": 1.0, "ret_15s": 2.0, "imb_l5": -0.0}
    side = disc_bridge.sig_disc_rule(row, params)
    score = 1.0 * (2.0 / 1.0) + (-1.0) * (0.0 / 0.5)
    score /= math.sqrt(2)
    expect = 1 if score >= params["thr"] else (-1 if score <= -params["thr"] else 0)
    check(side == expect, "disc_rule side %d != %d (score %.2f)" % (side, expect, score))
    # unknown symbol -> no trade (no invented normalisation)
    check(disc_bridge.sig_disc_rule({"symbol": "XXXUSDT", "ret_15s": 9.0}, params) == 0,
          "a symbol without normalisation must not trade")
    # wide spread gate
    check(disc_bridge.sig_disc_rule({**row, "spread_bps": 999.0}, params) == 0,
          "disc_rule must respect max_spread")
    # a rule that fires the same way every row (stateless, no hidden cache)
    check(disc_bridge.sig_disc_rule(row, params) == side, "disc_rule must be stateless")


# --------------------------------------------------------------------- 축 2
def test_regime_of():
    import evolve
    check(evolve.regime_of({"ret_300s": 100.0, "vol_ratio": 2.0}) == "trend_hi",
          "trend+high vol bucket")
    check(evolve.regime_of({"ret_300s": 1.0, "vol_ratio": 0.5}) == "range_lo",
          "range+low vol bucket")
    check(evolve.regime_of({}) == "range_lo", "missing features -> range_lo")
    check(evolve.regime_of({"ret_300s": -100.0, "vol_ratio": 0.9}) == "trend_lo",
          "negative trend bucket")


def _seed_db(path):
    import ledger
    config.DB_PATH = path
    ledger.init()
    return ledger


def test_regime_scoring():
    import evolve
    import strategies
    tmp = tempfile.mkdtemp(prefix="axis2_")
    ledger = _seed_db(os.path.join(tmp, "arena.sqlite"))
    # genome A: only wins in a crash short (trend_hi short), loses otherwise
    # genome B: wins in range long
    now = int(__import__("time").time() * 1000)
    rows = []
    for i in range(24):
        rows.append(("A", 60.0, -1, "tp", {"ret_300s": 120.0, "vol_ratio": 2.0}))
    for i in range(20):
        rows.append(("A", -40.0, -1, "sl", {"ret_300s": 5.0, "vol_ratio": 0.9}))
    for i in range(24):
        rows.append(("B", 40.0, 1, "tp", {"ret_300s": 2.0, "vol_ratio": 0.8}))
    for i in range(6):
        rows.append(("B", -30.0, 1, "sl", {"ret_300s": 3.0, "vol_ratio": 0.8}))
    con = ledger.connect()
    for name, family in (("A", "swing_break"), ("B", "swing_mtf")):
        con.execute("INSERT INTO strategies(name,family,params,scope,generation,status)"
                    " VALUES(?,?,?,?,?,?)",
                    (name, family, json.dumps({"tp": 100, "sl": 50, "hold": 3600}),
                     "all", 0, "active"))
    for nm, net, side, reason, feats in rows:
        con.execute("""INSERT INTO trades(ts_open,ts_close,strategy,symbol,side,notional_usd,
                       entry_px,exit_px,gross_bps,fee_bps,slip_bps,net_bps,net_usd,hold_sec,
                       exit_reason,generation,features,meta_prob,day)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (now - 3600000, now, nm, "BTCUSDT", side, 100.0, 1.0, 1.0, net, 11.0,
                     2.0, net, 0.0, 3600.0, reason, 0, json.dumps(feats), None, "2026-11-15"))
    con.commit()
    con.close()

    reg = evolve.regime_table(72)
    check(set(reg) == {"A", "B"}, "regime_table names %s" % sorted(reg))
    cells_a = reg["A"]["b"]
    check(("trend_hi", "short") in cells_a, "A should have a trend_hi short cell")
    check(abs(reg["A"]["sl"] / reg["A"]["n"] - 20 / 44.0) < 1e-6, "A stop-out share")
    summary = evolve.regime_summary(reg)
    check(summary["cells"]["trend_hi|short"]["trades"] == 24,
          "pool cell trend_hi|short trades")
    check(abs(summary["short_share"] - round(44 / 74.0, 3)) < 1e-9,
          "pool short share %.4f" % summary["short_share"])

    status = {"A": {"name": "A", "family": "swing_break", "status": "active"},
              "B": {"name": "B", "family": "swing_mtf", "status": "active"}}
    bp = evolve.bucket_parents(reg, status, {}, limit=8)
    buckets = {x["bucket"]: x["name"] for x in bp}
    check(buckets.get("range_lo|long") == "B", "range_lo long parent should be B")
    check(buckets.get("trend_hi|short") == "A", "trend_hi short parent should be A")
    # A's stop-outs must lower its fitness after the SL penalty
    rec = {"A": {"trades": 44, "expectancy_bps": 5.0},
           "B": {"trades": 30, "expectancy_bps": 20.0}}
    fit_no = evolve._fitness_table(["A", "B"], rec, {})
    fit_pen = evolve._fitness_table(["A", "B"], rec, {}, reg)
    check(fit_pen["A"][0] < fit_no["A"][0], "SL penalty must reduce A's fitness")
    check(fit_pen["B"][0] <= fit_no["B"][0] + 1e-9, "B's fitness must not rise")


def test_exit_policy():
    import strategies
    pol = {"global": {"tp_median": 160.0, "sl_to_tp": 0.65, "hold_median": 3600}}
    p = {"tp": 45.0, "sl": 40.0, "hold": 300, "sources": "prism,cvd", "mode": "sum"}
    q = strategies.apply_exit_policy(p, "v133_swing", pol)
    # 2026-11-21 (C3, WP-B): the policy no longer overwrites a genome's own exit
    # genes; it only enforces the invariants (tp >= cost floor, sl <= 0.75 tp) and
    # fills keys the genome lacks.  (Test updated by WP-C at the coordinator's request.)
    check(q["hold"] == 300, "genome's own hold must be kept: %s" % q["hold"])
    check(q["tp"] >= p["tp"] and abs(q["tp"] - 160.0) > 1e-6,
          "genome's own tp kept (only raised to the cost floor): %s" % q["tp"])
    check(q["sl"] <= 0.75 * q["tp"] + 1e-9, "sl must stay within 75 %% of tp")
    q0 = strategies.apply_exit_policy({"sources": "prism,cvd", "mode": "sum"}, "v133_swing", pol)
    check(abs(q0["tp"] - 160.0) < 1e-6, "missing tp filled from policy: %s" % q0.get("tp"))
    check(abs(q0["sl"] - 104.0) < 1e-6, "missing sl = 160*0.65: %s" % q0.get("sl"))
    check(q0["hold"] == 3600, "missing hold filled from policy: %s" % q0.get("hold"))
    check(q["sources"] == p["sources"] and q["mode"] == p["mode"],
          "exit policy must not touch signal parameters")
    check(p["tp"] == 45.0, "apply_exit_policy must not mutate the input genome")
    # timing limits still apply for a scalp family (hold <= 1800 s)
    q2 = strategies.apply_exit_policy({"tp": 45.0, "sl": 40.0, "hold": 300},
                                     "imb_momo", pol)
    check(q2["hold"] <= 1800, "scalp hold must stay inside its timing limit")
    check(strategies.apply_exit_policy(p, "v133_swing", None) is p,
          "no policy -> unchanged params")


def main():
    import strategies
    strategies.load_plugins()
    tests = [test_forward_returns, test_beta_adjust, test_sampled_stats,
             test_simulate_rule, test_rule_roundtrip, test_regime_of,
             test_regime_scoring, test_exit_policy]
    for t in tests:
        try:
            t()
            print("ok   %s" % t.__name__)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            check(False, "%s raised %r" % (t.__name__, exc))
    print("\n%d failure(s)" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
