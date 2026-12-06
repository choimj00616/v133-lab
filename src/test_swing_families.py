#!/usr/bin/env python3
"""스윙·중기 보유 패밀리 단위테스트 (2026-11-15).

검증 항목:
  * swing_mtf / swing_flow / swing_break / v133_swing_mtf 신호가 15 m/1 h/4 h
    문맥과 흐름 게이트에 맞게만 진입하는지 (추세를 쫓지 않는지),
  * swing_atr 재설계 (1 시간 추세 정렬 + 5 분 되돌림, 5 분 모멘텀 추격 금지),
  * exit_levels 의 sl <= 0.75*tp / tp >= 30 bps / sl <= 250 bps 보정,
  * 스윙 시드 46개가 모두 유효한 게놈이고 (보유 30 m-12 h) 변이·격자·교배를
    통과하는지.

    python3 test_swing_families.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config      # noqa: E402
import strategies as S  # noqa: E402
import v133_bridge as B  # noqa: E402

T0 = 1794700000000
FAILS = []


def check(name, cond, detail=""):
    if not cond:
        FAILS.append(name)
        print("  FAIL %-46s %s" % (name, detail))
    else:
        print("  ok   %-46s %s" % (name, detail))


def row(**kw):
    r = {"ts": float(T0), "symbol": "TESTUSDT", "bid1": 100.0, "ask1": 100.0, "mid": 100.0,
         "spread_bps": 1.0, "depth_usd_25": 500000.0, "vol_ratio": 1.0,
         "vol_60s": 5.0, "vol_300s": 6.0, "atr_60s": 6.0, "atr_300s": 20.0, "atr_3600s": 20.0,
         "ret_60s": 0.0, "ret_300s": 0.0, "ret_900s": 0.0, "ret_3600s": 0.0,
         "ret_14400s": 0.0, "range_3600s_bps": 100.0, "pos_range_3600s": 0.5,
         "pos_14400s": 0.5, "flow_900s": 0.0, "flow_3600s": 0.0,
         "whale_net_60s": 0.0, "wall_imb": 0.0, "liq_long_60s": 0.0, "liq_short_60s": 0.0,
         "oi_d300": 0.0, "delta_60s": 0.0, "funding_bps": 0.0, "hour": 12.0, "dow": 3.0}
    r.update(kw)
    return r


def seed(name):
    for g in S.swing_genomes():
        if g["name"] == name:
            return g
    raise KeyError(name)


# ------------------------------------------------------------------ signals
def test_swing_mtf():
    p = seed("swing_mtf_a")["params"]
    up = dict(ret_3600s=40.0, ret_14400s=30.0, ret_300s=-10.0, ret_900s=5.0, flow_900s=0.0)
    check("swing_mtf long (1h trend + 5m dip)", S.sig_swing_mtf(row(**up), p) == 1)
    dn = dict(ret_3600s=-40.0, ret_14400s=-30.0, ret_300s=10.0, ret_900s=-5.0, flow_900s=0.0)
    check("swing_mtf short (mirror)", S.sig_swing_mtf(row(**dn), p) == -1)
    check("swing_mtf no trend -> no entry",
          S.sig_swing_mtf(row(ret_3600s=0.0, ret_900s=0.0, ret_300s=-10.0), p) == 0)
    check("swing_mtf dip too deep (15m broken) -> no entry",
          S.sig_swing_mtf(row(ret_3600s=40.0, ret_900s=-40.0, ret_300s=-12.0), p) == 0)
    check("swing_mtf flow against -> no entry",
          S.sig_swing_mtf(row(**dict(up, flow_900s=-0.60)), p) == 0)
    check("swing_mtf 4h against -> no entry",
          S.sig_swing_mtf(row(**dict(up, ret_14400s=-40.0)), p) == 0)
    check("swing_mtf atr too small -> no entry",
          S.sig_swing_mtf(row(**dict(up, atr_3600s=1.0)), p) == 0)


def test_swing_flow():
    p = seed("swing_flow_a")["params"]
    ok = dict(ret_3600s=40.0, ret_14400s=20.0, flow_900s=0.20, flow_3600s=0.10,
              whale_net_60s=0.20)
    check("swing_flow long", S.sig_swing_flow(row(**ok), p) == 1)
    check("swing_flow short", S.sig_swing_flow(
        row(**dict(ok, ret_3600s=-40.0, ret_14400s=-20.0, flow_900s=-0.20,
                   flow_3600s=-0.10, whale_net_60s=-0.20)), p) == -1)
    check("swing_flow weak flow -> no entry",
          S.sig_swing_flow(row(**dict(ok, flow_900s=-0.30)), p) == 0)
    check("swing_flow whale against -> no entry",
          S.sig_swing_flow(row(**dict(ok, whale_net_60s=-0.40)), p) == 0)
    check("swing_flow book wall against -> no entry",
          S.sig_swing_flow(row(**dict(ok, wall_imb=-0.60)), p) == 0)


def test_swing_break():
    p = seed("swing_break_a")["params"]
    ok = dict(pos_range_3600s=0.95, pos_14400s=0.70, flow_900s=0.10, vol_ratio=1.2,
              ret_3600s=30.0, atr_3600s=20.0)
    check("swing_break long (1h/4h high break)", S.sig_swing_break(row(**ok), p) == 1)
    check("swing_break short", S.sig_swing_break(
        row(**dict(ok, pos_range_3600s=0.05, pos_14400s=0.30, flow_900s=-0.10,
                   ret_3600s=-30.0)), p) == -1)
    check("swing_break overextended -> no entry",
          S.sig_swing_break(row(**dict(ok, ret_3600s=80.0)), p) == 0)
    check("swing_break no volume expansion -> no entry",
          S.sig_swing_break(row(**dict(ok, vol_ratio=0.9)), p) == 0)
    check("swing_break flow against -> no entry",
          S.sig_swing_break(row(**dict(ok, flow_900s=-0.10)), p) == 0)


def test_swing_atr_no_chase():
    p = dict(S.DEFAULT_TIMING)
    p.update({"r_min": 25.0, "oi_min": 0.05, "vol_max": 1.8, "atr_min": 5.0,
              "max_spread": 15.0, "trend_min": 0.25, "dip_min": 6.0,
              "hold": 7200, "tp_atr": 2.0, "sl_atr": 1.2})
    check("swing_atr long (trend + dip)",
          S.sig_swing_atr(row(ret_3600s=40.0, ret_300s=-8.0, delta_60s=0.1, oi_d300=0.5), p) == 1)
    check("swing_atr does not chase a 5m thrust",
          S.sig_swing_atr(row(ret_3600s=0.0, ret_300s=40.0, delta_60s=0.3), p) == 0)
    check("swing_atr ignores counter-trend thrust",
          S.sig_swing_atr(row(ret_3600s=-40.0, ret_300s=-30.0, delta_60s=-0.3), p) == 0)


def test_v133_swing_mtf():
    p = seed("v133swmtf_uc_kl")["params"]
    entry = {"side": 1, "conf": 0.6, "ts": int(T0), "ttl_sec": 600,
             "votes": {s: 0.6 for s in config.V133_SOURCES}}
    B.push_replay_entry(entry)
    try:
        check("v133_swing_mtf long (feed + 1h trend)", B.sig_v133_swing_mtf(
            row(symbol="TESTUSDT", ret_3600s=40.0, ret_14400s=20.0), dict(p)) == 1)
        check("v133_swing_mtf blocks feed long against the 1h trend",
              B.sig_v133_swing_mtf(row(symbol="TESTUSDT", ret_3600s=-40.0,
                                       ret_14400s=-20.0), dict(p)) == 0)
        check("v133_swing_mtf blocks feed long against the 4h trend",
              B.sig_v133_swing_mtf(row(symbol="TESTUSDT", ret_3600s=5.0,
                                       ret_14400s=-60.0), dict(p)) == 0)
        entry_short = dict(entry, side=-1,
                           votes={k: -0.6 for k in config.V133_SOURCES})
        B.push_replay_entry(entry_short)
        check("v133_swing_mtf short (feed + 1h downtrend)", B.sig_v133_swing_mtf(
            row(symbol="TESTUSDT", ret_3600s=-40.0, ret_14400s=-20.0), dict(p)) == -1)
    finally:
        B.push_replay_entry(None)


# ------------------------------------------------------------------ exits
def test_exit_levels():
    atr_row = row(atr_300s=20.0, vol_300s=6.0)
    for fam in S.DYNAMIC_EXIT_FAMILIES:
        for hold in (1800, 3600, 7200, 21600, 43200):
            for tp_atr, sl_atr in ((2.0, 1.2), (0.6, 3.0), (4.5, 0.4), (1.6, 1.0)):
                lv = S.exit_levels(fam, {"hold": hold, "tp_atr": tp_atr, "sl_atr": sl_atr,
                                        "atr_src": "atr_300s"}, atr_row)
                tp, sl = lv
                ok = (tp >= 30.0 - 1e-9 and sl <= 250.0 + 1e-9
                      and sl <= 0.75 * tp + 1e-6 and sl >= 15.0 - 1e-9)
                if not ok:
                    check("exit_levels %s hold=%d tp_atr=%.1f" % (fam, hold, tp_atr),
                          False, "tp=%.1f sl=%.1f" % (tp, sl))
                    return
    check("exit_levels: tp>=30, 15<=sl<=250, sl<=0.75*tp for every family/preset", True)
    short = S.exit_levels("swing_atr", {"hold": 1800, "tp_atr": 2.0, "sl_atr": 1.0}, atr_row)
    long_ = S.exit_levels("swing_atr", {"hold": 43200, "tp_atr": 2.0, "sl_atr": 1.0}, atr_row)
    check("exit_levels: 12h target wider than 30m", long_[0] > short[0],
          "30m=%s 12h=%s" % (short, long_))
    check("exit_levels: configurable tp_atr raises the target",
          S.exit_levels("swing_mtf", {"hold": 7200, "tp_atr": 3.0, "sl_atr": 1.0},
                        atr_row)[0] > S.exit_levels("swing_mtf", {"hold": 7200, "tp_atr": 1.6,
                                                                  "sl_atr": 1.0}, atr_row)[0])


# ------------------------------------------------------------------ seeds
def test_seeds():
    seeds = S.swing_genomes()
    check("swing seed count >= %d" % config.SWING_SEED_TARGET,
          len(seeds) >= config.SWING_SEED_TARGET, "%d seeds" % len(seeds))
    names = [g["name"] for g in seeds]
    check("swing seed names unique", len(names) == len(set(names)))
    bad = []
    for g in seeds:
        fam = g["family"]
        hold = float(g["params"].get("hold") or 0)
        if fam in S.SIGNALS and S.SIGNALS.get(fam) is None:
            bad.append((g["name"], "unregistered"))
        if not (config.SCALP_HOLD_SEC <= hold <= config.SWING_HOLD_MAX_SEC):
            bad.append((g["name"], "hold %s" % hold))
        if S.horizon_of(fam, g["params"]) != "swing":
            bad.append((g["name"], "horizon"))
        if fam in S.DYNAMIC_EXIT_FAMILIES and "tp_atr" not in g["params"]:
            bad.append((g["name"], "no tp_atr"))
        # the family must be able to price it
        try:
            S.signal(fam, dict(g["params"]), row())
        except Exception as exc:                              # noqa: BLE001
            bad.append((g["name"], repr(exc)))
        try:
            S.grid_burst(g["params"], random.Random(1), family=fam, n=6)
        except Exception as exc:                              # noqa: BLE001
            bad.append((g["name"], "burst %r" % exc))
        try:
            c = S.mutate(g["params"], random.Random(2), family=fam)
            if not (config.SCALP_HOLD_SEC <= float(c.get("hold") or 0)):
                bad.append((g["name"], "mutated below 30m: %s" % c.get("hold")))
        except Exception as exc:                              # noqa: BLE001
            bad.append((g["name"], "mutate %r" % exc))
    check("every swing seed is a valid, mutable 30m-12h genome", not bad, str(bad[:4]))
    fams = {g["family"] for g in seeds}
    check("swing seeds cover every swing family",
          {"swing_mtf", "swing_flow", "swing_break", "swing_atr",
           "v133_swing_mtf", "v133_ext_src"} <= fams, ",".join(sorted(fams)))
    for fam in ("swing_mtf", "swing_flow", "swing_break", "v133_swing_mtf", "swing_atr"):
        check("%s in SWING_TIMING_FAMILIES + NEW_AXIS" % fam,
              fam in S.SWING_TIMING_FAMILIES and fam in S.NEW_AXIS_FAMILIES)


def test_feed_swing_seeds():
    seeds = [g for g in S.swing_genomes() if g["name"].startswith("v133sw_")]
    check("v133 feed swing seeds >= 8", len(seeds) >= 8, "%d" % len(seeds))
    for g in seeds:
        p = g["params"]
        check("%s is horizon swing (hold %ss)" % (g["name"], p["hold"]),
              S.horizon_of(g["family"], p) == "swing" and p["hold"] >= config.SCALP_HOLD_SEC)
        entry = {"side": 1, "conf": 0.6, "ts": int(T0), "ttl_sec": 600,
                 "votes": {s: 0.6 for s in str(p["sources"]).split(",")}}
        B.push_replay_entry(entry)
        try:
            side = S.signal(g["family"], dict(p), row())
        finally:
            B.push_replay_entry(None)
        check("%s prices to a side" % g["name"], side in (-1, 0, 1), str(side))


if __name__ == "__main__":
    for fn in (test_swing_mtf, test_swing_flow, test_swing_break, test_swing_atr_no_chase,
               test_v133_swing_mtf, test_exit_levels, test_seeds, test_feed_swing_seeds):
        print("== %s" % fn.__name__)
        fn()
    print("")
    if FAILS:
        raise SystemExit("FAILED: %s" % FAILS)
    print("OK - swing families")
